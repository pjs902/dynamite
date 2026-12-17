// Exact-KKT Cholesky-Free & Working-Set QP Solver Engine on Precomputed Gram P
//
// Solves:
//   min_{x >= 0, a^T x = m}  0.5 * x^T (P + diag(d_reg)) x + q^T x
// where P is symmetric (p x p) column-major float64, d_reg >= 0 is per-column
// diagonal regularization (KL or scalar ridge), and KKT optimality is certified
// via exact float64 _kkt_gap_bounds in chi2 units:
//   gap_sc <= polish_tol.
//
// Build on Linux node with Intel MKL:
//   g++ -O3 -march=native -fopenmp -shared -fPIC -std=c++20 -DUSE_MKL \
//       -I/opt/intel/oneapi/mkl/latest/include qp_gram_engine.cpp \
//       -L$ENV_MKL/lib -Wl,-rpath,$ENV_MKL/lib -lmkl_rt -lm -o libqp_gram.so
//
// Or with Intel icpx (shares libiomp5 cleanly with MKL):
//   /opt/intel/oneapi/compiler/latest/bin/icpx -O3 -xHost -qopenmp -shared -fPIC \
//       -std=c++20 -DUSE_MKL -I/opt/intel/oneapi/mkl/latest/include qp_gram_engine.cpp \
//       -L$ENV_MKL/lib -Wl,-rpath,$ENV_MKL/lib -lmkl_rt -liomp5 -lm -o libqp_gram.so

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_MKL
#include <mkl.h>
#else
// Minimal fallback Cholesky for macOS local unit tests (small p <= 2000)
static int fallback_dpotrf_upper(int n, double* A) {
    // Column-major upper triangle: A[i + j*n] for i <= j
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < j; ++i) {
            double s = A[i + (size_t)j * n];
            for (int k = 0; k < i; ++k) s -= A[k + (size_t)i * n] * A[k + (size_t)j * n];
            A[i + (size_t)j * n] = s / A[i + (size_t)i * n];
        }
        double d = A[j + (size_t)j * n];
        for (int k = 0; k < j; ++k) {
            double v = A[k + (size_t)j * n];
            d -= v * v;
        }
        if (!(d > 0.0)) return j + 1;
        A[j + (size_t)j * n] = std::sqrt(d);
    }
    return 0;
}

static void fallback_dpotrs_upper(int n, const double* U, double* b) {
    // Solve U^T y = b
    for (int j = 0; j < n; ++j) {
        double s = b[j];
        const double* Uj = U + (size_t)j * n;
        for (int i = 0; i < j; ++i) s -= Uj[i] * b[i];
        b[j] = s / Uj[j];
    }
    // Solve U x = y
    for (int j = n - 1; j >= 0; --j) {
        double xj = b[j] / U[j + (size_t)j * n];
        b[j] = xj;
        const double* Uj = U + (size_t)j * n;
        for (int i = 0; i < j; ++i) b[i] -= Uj[i] * xj;
    }
}

// Portable fallback for LAPACKE_dpstrf('U', n, A, lda, piv, &rank, tol) (1-based piv, col-major upper).
static int fallback_dpstrf_upper(int n, double* A, int* piv, int* rank_out, double tol) {
    // Expand upper to full symmetric for clean pivoting in fallback mode (small test sizes).
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < j; ++i) A[j + (size_t)i * n] = A[i + (size_t)j * n];
        piv[j] = j + 1;
    }
    double max_diag = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = A[i + (size_t)i * n];
        if (d > max_diag) max_diag = d;
    }
    double stop_tol = (tol >= 0.0) ? tol : (double)n * 2.220446049250313e-16 * max_diag;
    int rk = 0;
    for (int k = 0; k < n; ++k) {
        int best = k;
        double best_d = A[k + (size_t)k * n];
        for (int i = k + 1; i < n; ++i) {
            double d = A[i + (size_t)i * n];
            if (d > best_d) { best_d = d; best = i; }
        }
        if (!(best_d > stop_tol)) break;
        if (best != k) {
            std::swap(piv[k], piv[best]);
            for (int r = 0; r < n; ++r) std::swap(A[r + (size_t)k * n], A[r + (size_t)best * n]);
            for (int c = 0; c < n; ++c) std::swap(A[k + (size_t)c * n], A[best + (size_t)c * n]);
        }
        double piv_sqrt = std::sqrt(A[k + (size_t)k * n]);
        A[k + (size_t)k * n] = piv_sqrt;
        for (int j = k + 1; j < n; ++j) A[k + (size_t)j * n] /= piv_sqrt;
        for (int j = k + 1; j < n; ++j) {
            double ukj = A[k + (size_t)j * n];
            for (int i = k + 1; i <= j; ++i) {
                double val = A[i + (size_t)j * n] - A[k + (size_t)i * n] * ukj;
                A[i + (size_t)j * n] = val;
                A[j + (size_t)i * n] = val;
            }
        }
        rk++;
    }
    *rank_out = rk;
    return (rk == n) ? 0 : 1;
}

// Solve U^T X = B in-place (U is k x k col-major upper, B is k x m col-major).
static void fallback_dtrsm_left_upper_trans(int k, int m, const double* U, double* B) {
    for (int c = 0; c < m; ++c) {
        double* bc = B + (size_t)c * k;
        for (int j = 0; j < k; ++j) {
            double s = bc[j];
            const double* Uj = U + (size_t)j * k;
            for (int i = 0; i < j; ++i) s -= Uj[i] * bc[i];
            bc[j] = s / Uj[j];
        }
    }
}

// Compute upper(C) <- upper(C) - X^T X where X is k x m col-major, C is m x m col-major.
static void fallback_dsyrk_upper_downdate(int m, int k, const double* X, double* C) {
    for (int j = 0; j < m; ++j) {
        const double* xj = X + (size_t)j * k;
        double* cj = C + (size_t)j * m;
        for (int i = 0; i <= j; ++i) {
            const double* xi = X + (size_t)i * k;
            double s = 0.0;
            for (int r = 0; r < k; ++r) s += xi[r] * xj[r];
            cj[i] -= s;
        }
    }
}
#endif

namespace {

inline double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Fast 64-bit FNV-1a hash of sorted support indices to detect active-set cycles.
inline uint64_t hash_support(const std::vector<int32_t>& S) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t idx : S) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(idx));
        h *= 1099511628211ULL;
    }
    h ^= static_cast<uint64_t>(S.size()) << 32;
    return h;
}

// Sparse-vector matrix-vector product y = P @ x where P is column-major symmetric (p x p).
// Exploits sparsity of x (typically 8-33% nonzero) with 4-way column blocking and L1-resident row slabs.
void sparse_symv_colmajor(
    const double* __restrict__ P,
    int64_t p,
    const double* __restrict__ x,
    double* __restrict__ y,
    std::vector<int32_t>& nz_idx,
    std::vector<double>& nz_val
) {
    nz_idx.clear();
    nz_val.clear();
    for (int64_t j = 0; j < p; ++j) {
        double xj = x[j];
        if (xj != 0.0) {
            nz_idx.push_back(static_cast<int32_t>(j));
            nz_val.push_back(xj);
        }
    }
    const int64_t k = static_cast<int64_t>(nz_idx.size());
    if (k == 0) {
        std::memset(y, 0, static_cast<size_t>(p) * sizeof(double));
        return;
    }
#ifdef USE_MKL
    // If x is dense (>55% nonzero), MKL dsymv is tuned for full symmetric bandwidth.
    if (k > (p * 11) / 20) {
        cblas_dsymv(
            CblasColMajor, CblasUpper, static_cast<MKL_INT>(p),
            1.0, P, static_cast<MKL_INT>(p), x, 1, 0.0, y, 1
        );
        return;
    }
#endif
    const int32_t* __restrict__ idx = nz_idx.data();
    const double* __restrict__ val = nz_val.data();
    constexpr int64_t ROW_BLK = 2048;

#pragma omp parallel for schedule(static)
    for (int64_t i0 = 0; i0 < p; i0 += ROW_BLK) {
        const int64_t i1 = std::min(i0 + ROW_BLK, p);
        const int64_t m = i1 - i0;
        double* __restrict__ yi = y + i0;
        std::memset(yi, 0, static_cast<size_t>(m) * sizeof(double));

        int64_t t = 0;
        for (; t + 3 < k; t += 4) {
            const double* __restrict__ c0 = P + static_cast<size_t>(idx[t]) * p + i0;
            const double* __restrict__ c1 = P + static_cast<size_t>(idx[t + 1]) * p + i0;
            const double* __restrict__ c2 = P + static_cast<size_t>(idx[t + 2]) * p + i0;
            const double* __restrict__ c3 = P + static_cast<size_t>(idx[t + 3]) * p + i0;
            const double v0 = val[t], v1 = val[t + 1], v2 = val[t + 2], v3 = val[t + 3];
            for (int64_t r = 0; r < m; ++r) {
                yi[r] += c0[r] * v0 + c1[r] * v1 + c2[r] * v2 + c3[r] * v3;
            }
        }
        for (; t < k; ++t) {
            const double* __restrict__ c0 = P + static_cast<size_t>(idx[t]) * p + i0;
            const double v0 = val[t];
            for (int64_t r = 0; r < m; ++r) {
                yi[r] += c0[r] * v0;
            }
        }
    }
}

// Compute y = (P + diag(d_reg)) @ x using sparse_symv_colmajor.
void apply_Preg(
    const double* P,
    const double* d_reg,
    int64_t p,
    const double* x,
    double* y,
    std::vector<int32_t>& nz_idx,
    std::vector<double>& nz_val
) {
    sparse_symv_colmajor(P, p, x, y, nz_idx, nz_val);
    if (d_reg != nullptr) {
        const size_t k = nz_idx.size();
        for (size_t t = 0; t < k; ++t) {
            int32_t j = nz_idx[t];
            y[j] += d_reg[j] * nz_val[t];
        }
    }
}

// Exact Euclidean projection onto weighted simplex {u >= 0, a^T u = m}.
// Solves phi(tau) = sum_j a_j * max(v_j - tau * a_j, 0) = m via safeguarded Newton.
void project_weighted_simplex(
    const double* __restrict__ v,
    const double* __restrict__ a,
    double m,
    int64_t p,
    double* __restrict__ out
) {
    // Upper bound on tau: max_j (v_j / a_j) -> phi = 0.
    // Lower bound: min_j (v_j / a_j) - m / sum(a^2) -> phi >= m.
    double t_hi = -std::numeric_limits<double>::infinity();
    double t_lo = std::numeric_limits<double>::infinity();
    double a2_sum = 0.0;
    double av_sum = 0.0;
    for (int64_t j = 0; j < p; ++j) {
        double aj = a[j];
        double r = v[j] / aj;
        if (r > t_hi) t_hi = r;
        if (r < t_lo) t_lo = r;
        a2_sum += aj * aj;
        av_sum += aj * v[j];
    }
    // Check if unconstrained hyperplane projection (no clipping needed) is already >= 0.
    double tau_lin = (av_sum - m) / a2_sum;
    if (tau_lin <= t_lo) {
        for (int64_t j = 0; j < p; ++j) out[j] = std::max(v[j] - tau_lin * a[j], 0.0);
        return;
    }

    // Tighten lower bound so phi(t_lo) >= m.
    double lo = t_lo - (m / a2_sum) * 2.0 - 1.0;
    double hi = t_hi;
    // Start at an educated guess near the top of the distribution
    double tau = std::max(lo, std::min(hi, tau_lin));

    for (int it = 0; it < 64; ++it) {
        double phi = 0.0;
        double dphi = 0.0;
        for (int64_t j = 0; j < p; ++j) {
            double aj = a[j];
            double diff = v[j] - tau * aj;
            if (diff > 0.0) {
                phi += aj * diff;
                dphi -= aj * aj;
            }
        }
        double err = phi - m;
        if (std::abs(err) <= 1e-14 * std::max(1.0, m)) break;
        if (err > 0.0) {
            lo = tau;
        } else {
            hi = tau;
        }
        if (hi - lo <= 1e-15 * (1.0 + std::abs(tau))) break;
        double tau_new = (dphi < 0.0) ? (tau - err / dphi) : 0.5 * (lo + hi);
        if (!(tau_new > lo && tau_new < hi)) {
            tau_new = 0.5 * (lo + hi);
        }
        tau = tau_new;
    }

    double sum_au = 0.0;
    for (int64_t j = 0; j < p; ++j) {
        double u = v[j] - tau * a[j];
        if (u > 0.0) {
            out[j] = u;
            sum_au += a[j] * u;
        } else {
            out[j] = 0.0;
        }
    }
    // Tiny multiplicative repair for exact equality constraint (preserves exact zeros).
    if (sum_au > 0.0 && std::abs(sum_au - m) > 1e-15 * m) {
        double scale = m / sum_au;
        for (int64_t j = 0; j < p; ++j) out[j] *= scale;
    }
}

// Compute exact _kkt_gap_bounds (gap_sc, gap_lin) in chi2 units.
// Matches weight_solvers.py::_kkt_gap_bounds identically.
std::pair<double, double> compute_kkt_gap(
    const double* g_full,  // P_reg x + q
    const double* x,
    const double* a,       // b_max / col_norm
    const double* d_reg,   // ridge shift in x-space
    double m,
    double chi2_scale,
    int64_t p
) {
    // gr_j = (g_full_j) / a_j; nu = median(gr[x > 0])
    std::vector<double> gr_act;
    gr_act.reserve(static_cast<size_t>(p / 4));
    for (int64_t j = 0; j < p; ++j) {
        if (x[j] > 0.0) gr_act.push_back(g_full[j] / a[j]);
    }
    if (gr_act.empty()) return {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
    size_t mid = gr_act.size() / 2;
    std::nth_element(gr_act.begin(), gr_act.begin() + mid, gr_act.end());
    double nu_med = gr_act[mid];
    if (gr_act.size() % 2 == 0) {
        double prev = *std::max_element(gr_act.begin(), gr_act.begin() + mid);
        nu_med = 0.5 * (nu_med + prev);
    }

    double sum_sc = 0.0;
    double xg = 0.0;
    double min_ga_all = std::numeric_limits<double>::infinity();
    bool all_pos_d = true;
    for (int64_t j = 0; j < p; ++j) {
        double ga = g_full[j] / a[j];
        if (ga < min_ga_all) min_ga_all = ga;
        xg += x[j] * g_full[j];
        double gam = ga - nu_med;
        bool act = x[j] > 0.0;
        double r = act ? gam : std::min(gam, 0.0);
        double dj = d_reg[j];
        if (!(dj > 0.0)) {
            all_pos_d = false;
        } else {
            double ar = a[j] * r;
            sum_sc += (ar * ar) / dj;
        }
    }
    double gap_sc = all_pos_d ? (chi2_scale * sum_sc) : std::numeric_limits<double>::infinity();
    // Rigorous Frank-Wolfe / Wolfe linear duality bound valid for ANY feasible x >= 0, a^T x = m:
    //   f(x) - f(x*) <= g(x)^T (x - x*) <= x^T g(x) - m * min_j (g_j / a_j)
    // Multiplied by 2 to match 2*f = chi2 units!
    double gap_lin = chi2_scale * 2.0 * std::max(0.0, xg - m * min_ga_all);
    return {gap_sc, gap_lin};
}

struct SubSolveResult {
    bool ok = false;
    std::vector<double> xS;
    double nu = 0.0;
    double chol_s = 0.0;
    double gather_s = 0.0;
};

// Solve min 0.5 x_S^T P_reg[S,S] x_S + q_S^T x_S  s.t. a_S^T x_S = m
// with one step of exact submatrix iterative refinement (zero 45k SpMV needed!).
// Leaves the exact upper Cholesky factor U (k x k) in U_buf when ok == true.
SubSolveResult solve_on_support_direct(
    const double* P,
    const double* d_reg,
    const double* q,
    const double* a,
    double m,
    int64_t p,
    const std::vector<int32_t>& S,
    std::vector<double>& U_buf
) {
    SubSolveResult res;
    const int64_t k = static_cast<int64_t>(S.size());
    if (k <= 0) return res;

    double t0 = now_sec();
    U_buf.resize(static_cast<size_t>(k) * static_cast<size_t>(k));
    double* U = U_buf.data();
    const int32_t* s_ptr = S.data();

#pragma omp parallel for schedule(dynamic, 32)
    for (int64_t jj = 0; jj < k; ++jj) {
        int64_t gj = s_ptr[jj];
        const double* P_col = P + static_cast<size_t>(gj) * p;
        double* U_col = U + static_cast<size_t>(jj) * k;
        for (int64_t ii = 0; ii <= jj; ++ii) {
            U_col[ii] = P_col[s_ptr[ii]];
        }
        U_col[jj] += d_reg[gj];
    }
    res.gather_s = now_sec() - t0;

    double t1 = now_sec();
    int info = 0;
#ifdef USE_MKL
    info = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k), U, static_cast<MKL_INT>(k));
#else
    info = fallback_dpotrf_upper(static_cast<int>(k), U);
#endif
    res.chol_s = now_sec() - t1;
    if (info != 0) {
        res.ok = false;
        return res;
    }

    std::vector<double> aS(k), qS(k), y1(k), y2(k);
    for (int64_t i = 0; i < k; ++i) {
        aS[i] = a[s_ptr[i]];
        qS[i] = q[s_ptr[i]];
        y1[i] = qS[i];
        y2[i] = aS[i];
    }

#ifdef USE_MKL
    LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k), 1, U, static_cast<MKL_INT>(k), y1.data(), static_cast<MKL_INT>(k));
    LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k), 1, U, static_cast<MKL_INT>(k), y2.data(), static_cast<MKL_INT>(k));
#else
    fallback_dpotrs_upper(static_cast<int>(k), U, y1.data());
    fallback_dpotrs_upper(static_cast<int>(k), U, y2.data());
#endif

    double s_schur = 0.0, ay1 = 0.0;
    for (int64_t i = 0; i < k; ++i) {
        s_schur += aS[i] * y2[i];
        ay1 += aS[i] * y1[i];
    }
    if (!(s_schur > 0.0)) {
        res.ok = false;
        return res;
    }
    double nu = -(m + ay1) / s_schur;
    res.xS.resize(k);
    for (int64_t i = 0; i < k; ++i) res.xS[i] = -(y1[i] + nu * y2[i]);

    // Fast exact iterative refinement on S only (O(k^2) instead of O(p*k)!).
    std::vector<double> rS(k, 0.0);
#pragma omp parallel for schedule(static)
    for (int64_t ii = 0; ii < k; ++ii) {
        int64_t gi = s_ptr[ii];
        const double* P_col = P + static_cast<size_t>(gi) * p;  // P is symmetric!
        double s_val = d_reg[gi] * res.xS[ii];
        for (int64_t jj = 0; jj < k; ++jj) s_val += P_col[s_ptr[jj]] * res.xS[jj];
        rS[ii] = s_val + qS[ii] + nu * aS[ii];
    }
    double ax = 0.0;
    for (int64_t i = 0; i < k; ++i) ax += aS[i] * res.xS[i];

#ifdef USE_MKL
    LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k), 1, U, static_cast<MKL_INT>(k), rS.data(), static_cast<MKL_INT>(k));
#else
    fallback_dpotrs_upper(static_cast<int>(k), U, rS.data());
#endif
    double ar = 0.0;
    for (int64_t i = 0; i < k; ++i) ar += aS[i] * rS[i];
    double dnu = (ax - m - ar) / s_schur;
    for (int64_t i = 0; i < k; ++i) res.xS[i] -= (rS[i] + dnu * y2[i]);
    res.nu = nu + dnu;
    res.ok = true;
    return res;
}

// Schur-complement Pivoted Cholesky (LAPACKE_dpstrf) candidate filter!
// Given strictly PD support S (size k) with already-factored upper Cholesky U_11 (k x k)
// and candidate violating indices C (size m), computes:
//   U_12 = U_11^{-T} P_{S, C},   S_C = (P_{C, C} + diag(d_C)) - U_12^T U_12
// and runs dpstrf(S_C, tol=1e-12) to extract ALL linearly independent candidates in ONE shot!
std::vector<int32_t> filter_candidates_schur_dpstrf(
    const double* P,
    const double* d_reg,
    int64_t p,
    const std::vector<int32_t>& S,
    const double* U_11,
    const std::vector<int32_t>& C,
    double piv_tol,
    double& t_gather_acc,
    double& t_chol_acc
) {
    const int64_t k = static_cast<int64_t>(S.size());
    const int64_t m = static_cast<int64_t>(C.size());
    if (m <= 0) return {};

    double t0 = now_sec();
    std::vector<double> H12(static_cast<size_t>(k) * static_cast<size_t>(m));
    std::vector<double> H22(static_cast<size_t>(m) * static_cast<size_t>(m), 0.0);
    const int32_t* s_ptr = S.data();
    const int32_t* c_ptr = C.data();

#pragma omp parallel for schedule(static)
    for (int64_t jj = 0; jj < m; ++jj) {
        int64_t gj = c_ptr[jj];
        const double* P_col = P + static_cast<size_t>(gj) * p;
        double* h12_col = H12.data() + static_cast<size_t>(jj) * k;
        for (int64_t ii = 0; ii < k; ++ii) h12_col[ii] = P_col[s_ptr[ii]];
        double* h22_col = H22.data() + static_cast<size_t>(jj) * m;
        for (int64_t ii = 0; ii <= jj; ++ii) h22_col[ii] = P_col[c_ptr[ii]];
        h22_col[jj] += d_reg[gj];
    }
    t_gather_acc += now_sec() - t0;

    double t1 = now_sec();
#ifdef USE_MKL
    if (k > 0) {
        cblas_dtrsm(
            CblasColMajor, CblasLeft, CblasUpper, CblasTrans, CblasNonUnit,
            static_cast<MKL_INT>(k), static_cast<MKL_INT>(m),
            1.0, U_11, static_cast<MKL_INT>(k),
            H12.data(), static_cast<MKL_INT>(k)
        );
        cblas_dsyrk(
            CblasColMajor, CblasUpper, CblasTrans,
            static_cast<MKL_INT>(m), static_cast<MKL_INT>(k),
            -1.0, H12.data(), static_cast<MKL_INT>(k),
            1.0, H22.data(), static_cast<MKL_INT>(m)
        );
    }
    std::vector<lapack_int> piv(m, 0);
    lapack_int rank = 0;
    LAPACKE_dpstrf(
        LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(m),
        H22.data(), static_cast<MKL_INT>(m), piv.data(), &rank, piv_tol
    );
#else
    if (k > 0) {
        fallback_dtrsm_left_upper_trans(static_cast<int>(k), static_cast<int>(m), U_11, H12.data());
        fallback_dsyrk_upper_downdate(static_cast<int>(m), static_cast<int>(k), H12.data(), H22.data());
    }
    std::vector<int> piv(m, 0);
    int rank = 0;
    fallback_dpstrf_upper(static_cast<int>(m), H22.data(), piv.data(), &rank, piv_tol);
#endif
    t_chol_acc += now_sec() - t1;

    std::vector<int32_t> good;
    good.reserve(static_cast<size_t>(rank));
    for (int i = 0; i < static_cast<int>(rank); ++i) {
        good.push_back(C[static_cast<size_t>(piv[i] - 1)]);
    }
    return good;
}

struct PolishStats {
    bool certified = false;
    bool has_feasible = false;
    double gap_sc = std::numeric_limits<double>::infinity();
    double gap_lin = std::numeric_limits<double>::infinity();
    int rounds = 0;
    int max_support = 0;
    double total_s = 0.0;
    double chol_s = 0.0;
    double gather_s = 0.0;
    double symv_s = 0.0;
};

// Exact-KKT Primal-Dual Active-Set Polish with:
//   1. Round-0 dpstrf basis extraction (immune to collinear col_norm=1e14 dust orbits!)
//   2. Fast Cauchy-interlacing drop-only phase to exact feasible face (zero 45k SpMV during drops!)
//   3. Exact Schur-complement LAPACKE_dpstrf candidate filtering (zero wasted non-PD retries!)
PolishStats active_set_polish_on_P(
    const double* P,
    const double* d_reg,
    const double* q,
    const double* a,
    double m,
    double chi2_scale,
    double polish_tol,
    int64_t p,
    const std::vector<double>& w_phys,
    int max_rounds,
    int max_add,
    double* x_out
) {
    double t_start = now_sec();
    PolishStats st;

    // Sort positive orbits by physical mass w_j descending
    std::vector<std::pair<double, int32_t>> ranked;
    ranked.reserve(static_cast<size_t>(p / 4));
    for (int64_t j = 0; j < p; ++j) {
        if (w_phys[j] > 0.0) ranked.emplace_back(w_phys[j], static_cast<int32_t>(j));
    }
    if (ranked.empty()) return st;
    std::sort(ranked.begin(), ranked.end(), [](const auto& x, const auto& y) { return x.first > y.first; });

    // Select prefix covering 99.99% of mass (capped at 8000 for fast Round 0)
    size_t k_init = 0;
    double cum = 0.0;
    const double target_m = 0.9999 * m;
    const size_t max_init = std::min<size_t>(ranked.size(), 8000);
    while (k_init < max_init) {
        cum += ranked[k_init].first;
        k_init++;
        if (cum >= target_m && k_init >= 500 && ranked[k_init - 1].first < 1e-8 * m) break;
    }
    if (k_init == 0) k_init = std::min<size_t>(ranked.size(), 500);

    std::vector<double> U_buf;
    std::vector<double> x_cur(p, 0.0), g_cur(p, 0.0), lam(p, 0.0);
    std::vector<int32_t> nz_idx;
    std::vector<double> nz_val;
    std::unordered_set<uint64_t> seen;

    std::vector<int32_t> S(k_init);
    for (size_t i = 0; i < k_init; ++i) S[i] = ranked[i].second;
    std::sort(S.begin(), S.end());

    // Round-0 solve: try fast dpotrf; if non-PD, extract maximal independent subset via dpstrf in ONE shot!
    SubSolveResult sol = solve_on_support_direct(P, d_reg, q, a, m, p, S, U_buf);
    st.chol_s += sol.chol_s;
    st.gather_s += sol.gather_s;
    if (!sol.ok) {
        std::vector<int32_t> empty_S;
        auto S_indep = filter_candidates_schur_dpstrf(P, d_reg, p, empty_S, nullptr, S, 1e-12, st.gather_s, st.chol_s);
        std::sort(S_indep.begin(), S_indep.end());
        std::fprintf(stderr, "    [QP-pol init] |S0|=%zu non-PD -> dpstrf kept %zu\n", S.size(), S_indep.size());
        std::fflush(stderr);
        S = std::move(S_indep);
        sol = solve_on_support_direct(P, d_reg, q, a, m, p, S, U_buf);
        st.chol_s += sol.chol_s;
        st.gather_s += sol.gather_s;
    }
    if (!sol.ok) {
        st.total_s = now_sec() - t_start;
        return st;
    }

    int feas_checks = 0;
    for (int rd = 0; rd < max_rounds; ++rd) {
        uint64_t h = hash_support(S);
        if (seen.count(h)) break;
        seen.insert(h);
        st.rounds++;
        if (static_cast<int>(S.size()) > st.max_support) st.max_support = static_cast<int>(S.size());

        int n_drop = 0;
        for (size_t i = 0; i < S.size(); ++i) {
            if (!(sol.xS[i] > 0.0)) n_drop++;
        }

        // Phase 1: Fast Cauchy-interlacing drop-only until strictly feasible face (all xS > 0)!
        // Zero 45k SpMV and guaranteed PD on every step!
        if (n_drop > 0) {
            if (rd == 0 || rd % 10 == 0) {
                std::fprintf(
                    stderr, "    [QP-pol rd=%2d] DROP |S|=%5zu -> %5zu (drop=%4d, chol=%.2fs)\n",
                    rd + 1, S.size(), S.size() - static_cast<size_t>(n_drop), n_drop, sol.chol_s
                );
                std::fflush(stderr);
            }
            std::vector<int32_t> S_keep;
            S_keep.reserve(S.size() - static_cast<size_t>(n_drop));
            for (size_t i = 0; i < S.size(); ++i) {
                if (sol.xS[i] > 0.0) S_keep.push_back(S[i]);
            }
            if (S_keep.empty()) break;
            auto nxt = solve_on_support_direct(P, d_reg, q, a, m, p, S_keep, U_buf);
            st.chol_s += nxt.chol_s;
            st.gather_s += nxt.gather_s;
            if (!nxt.ok) break;
            S = std::move(S_keep);
            sol = std::move(nxt);
            continue;
        }

        // Phase 2: Exact feasible face minimum (all xS > 0)! Compute full gradient & exact KKT gap!
        feas_checks++;
        x_cur.assign(p, 0.0);
        for (size_t i = 0; i < S.size(); ++i) x_cur[S[i]] = sol.xS[i];

        double ts = now_sec();
        apply_Preg(P, d_reg, p, x_cur.data(), g_cur.data(), nz_idx, nz_val);
        st.symv_s += now_sec() - ts;

        for (int64_t j = 0; j < p; ++j) {
            g_cur[j] += q[j];
            lam[j] = g_cur[j] + sol.nu * a[j];
        }
        for (int32_t idx : S) lam[idx] = 0.0;

        auto [gsc, glin] = compute_kkt_gap(g_cur.data(), x_cur.data(), a, d_reg, m, chi2_scale, p);
        double gap = std::min(gsc, glin);
        if (gap < std::min(st.gap_sc, st.gap_lin)) {
            st.gap_sc = gsc;
            st.gap_lin = glin;
            std::memcpy(x_out, x_cur.data(), static_cast<size_t>(p) * sizeof(double));
            st.has_feasible = true;
        }
        if (gap <= polish_tol) {
            std::memcpy(x_out, x_cur.data(), static_cast<size_t>(p) * sizeof(double));
            st.certified = true;
            st.total_s = now_sec() - t_start;
            return st;
        }

        // Collect violating indices (lam < 0) sorted by exact 1D steepest decrease score:
        //   lam[j] / sqrt(P_jj + d_reg[j])  (most negative first!)
        std::vector<std::pair<double, int32_t>> neg;
        neg.reserve(4096);
        for (int64_t j = 0; j < p; ++j) {
            if (lam[j] < -1e-15) {
                double hj = P[j + static_cast<size_t>(j) * p] + d_reg[j];
                double sc = lam[j] / std::sqrt(std::max(hj, 1e-30));
                neg.emplace_back(sc, static_cast<int32_t>(j));
            }
        }
        if (neg.empty()) break;
        std::sort(neg.begin(), neg.end(), [](const auto& u, const auto& v) { return u.first < v.first; });

        const int batch_sz = (max_add > 0) ? max_add : 1000;
        std::vector<int32_t> C_good;
        size_t offset = 0;
        int batches_tried = 0;
        while (offset < neg.size() && batches_tried < 4) {
            size_t end = std::min(neg.size(), offset + static_cast<size_t>(batch_sz));
            std::vector<int32_t> C;
            C.reserve(end - offset);
            for (size_t i = offset; i < end; ++i) C.push_back(neg[i].second);
            C_good = filter_candidates_schur_dpstrf(
                P, d_reg, p, S, U_buf.data(), C, 1e-12, st.gather_s, st.chol_s
            );
            batches_tried++;
            if (!C_good.empty()) break;
            offset = end;
        }

        std::fprintf(
            stderr, "    [QP-pol rd=%2d] FEAS#%d |S|=%5zu viol=%5zu add=%4zu gap_sc=%.2e gap_lin=%.2e (t=%.2fs)\n",
            rd + 1, feas_checks, S.size(), neg.size(), C_good.size(), gsc, glin, now_sec() - t_start
        );
        std::fflush(stderr);

        if (rd + 1 >= max_rounds) break;

        if (C_good.empty()) {
            // All remaining violating orbits are numerically collinear with S (Schur pivot <= 1e-12)!
            // Perform an exact Simplex/Lawson-Hanson 1-for-1 basis exchange on the top violating orbit!
            const int64_t k = static_cast<int64_t>(S.size());
            bool exchanged = false;
            std::vector<double> y2(k), x_dep(k);
            for (int64_t i = 0; i < k; ++i) y2[i] = a[S[i]];
#ifdef USE_MKL
            LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k), 1, U_buf.data(), static_cast<MKL_INT>(k), y2.data(), static_cast<MKL_INT>(k));
#else
            fallback_dpotrs_upper(static_cast<int>(k), U_buf.data(), y2.data());
#endif
            double s_schur = 0.0;
            for (int64_t i = 0; i < k; ++i) s_schur += a[S[i]] * y2[i];

            for (size_t try_i = 0; try_i < std::min<size_t>(neg.size(), 16); ++try_i) {
                int32_t j_new = neg[try_i].second;
                const double* P_col = P + static_cast<size_t>(j_new) * p;
                for (int64_t i = 0; i < k; ++i) x_dep[i] = P_col[S[i]];
#ifdef USE_MKL
                LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k), 1, U_buf.data(), static_cast<MKL_INT>(k), x_dep.data(), static_cast<MKL_INT>(k));
#else
                fallback_dpotrs_upper(static_cast<int>(k), U_buf.data(), x_dep.data());
#endif
                double axd = 0.0;
                for (int64_t i = 0; i < k; ++i) axd += a[S[i]] * x_dep[i];
                double dnu = (s_schur > 0.0) ? ((a[j_new] - axd) / s_schur) : 0.0;
                // Step direction in S per +1 unit of x[j_new]: delta_S[i] = -(x_dep[i] + dnu * y2[i]).
                int64_t leave_i = -1;
                double min_ratio = std::numeric_limits<double>::infinity();
                for (int64_t i = 0; i < k; ++i) {
                    double ds = -(x_dep[i] + dnu * y2[i]);
                    if (ds < -1e-14) {
                        double ratio = -sol.xS[i] / ds;
                        if (ratio < min_ratio) {
                            min_ratio = ratio;
                            leave_i = i;
                        }
                    }
                }
                if (leave_i < 0) continue;
                std::vector<int32_t> S_cand = S;
                S_cand[static_cast<size_t>(leave_i)] = j_new;
                std::sort(S_cand.begin(), S_cand.end());
                if (!seen.count(hash_support(S_cand))) {
                    auto nxt = solve_on_support_direct(P, d_reg, q, a, m, p, S_cand, U_buf);
                    st.chol_s += nxt.chol_s;
                    st.gather_s += nxt.gather_s;
                    if (nxt.ok) {
                        S = std::move(S_cand);
                        sol = std::move(nxt);
                        exchanged = true;
                        break;
                    }
                }
            }
            if (!exchanged) break;
            continue;
        }

        // Expand S <- S U C_good; if dpotrf somehow still flags borderline pivot, halve C_good cleanly.
        size_t k_take = C_good.size();
        bool added = false;
        while (k_take >= 1) {
            std::vector<int32_t> S_cand = S;
            S_cand.insert(S_cand.end(), C_good.begin(), C_good.begin() + k_take);
            std::sort(S_cand.begin(), S_cand.end());
            if (!seen.count(hash_support(S_cand))) {
                auto nxt = solve_on_support_direct(P, d_reg, q, a, m, p, S_cand, U_buf);
                st.chol_s += nxt.chol_s;
                st.gather_s += nxt.gather_s;
                if (nxt.ok) {
                    S = std::move(S_cand);
                    sol = std::move(nxt);
                    added = true;
                    break;
                }
            }
            k_take /= 2;
        }
        if (!added) break;
    }

    st.total_s = now_sec() - t_start;
    return st;
}

// Helper: exact y = H @ x for col-major upper-triangular symmetric H (k x k).
inline void symv_sub_upper(int64_t k, const double* H, const double* x, double* y) {
#ifdef USE_MKL
    cblas_dsymv(CblasColMajor, CblasUpper, static_cast<MKL_INT>(k), 1.0, H, static_cast<MKL_INT>(k), x, 1, 0.0, y, 1);
#else
    std::memset(y, 0, static_cast<size_t>(k) * sizeof(double));
    for (int64_t jj = 0; jj < k; ++jj) {
        const double* col = H + static_cast<size_t>(jj) * k;
        double xj = x[jj];
        double acc = 0.0;
        for (int64_t ii = 0; ii < jj; ++ii) {
            y[ii] += col[ii] * xj;
            acc += col[ii] * x[ii];
        }
        y[jj] += col[jj] * xj + acc;
    }
#endif
}

// Inner Working-Set Subproblem Solver on H_W (k x k upper-tri, already includes d_W on diag):
// Solves min_{x_W >= 0, a_W^T x_W = m} 0.5 x_W^T H_W x_W + q_W^T x_W
// strictly monotonically starting from feasible x_W using:
//   1. Fast unit-diagonal SPG-BB on k x k (~3 ms/iter for k=6000!) — immune to collinear dust!
//   2. Optional exact Cholesky snap on S_act = {x_W > 0}, accepted ONLY if strictly feasible AND f_snap <= f_spg!
static void solve_working_set_subproblem(
    int64_t k,
    const double* H_W,        // k x k col-major upper-tri (P_{W,W} + diag(d_W))
    const double* q_W,
    const double* a_W,
    double m,
    double chi2_scale,
    double inner_fw_tol,
    int max_spg_iters,
    bool try_chol_snap,
    int max_snap_rd,
    int max_inner_adds,
    std::vector<double>& x_W,  // in/out feasible warm-start (length k)
    double& t_spg_acc,
    double& t_chol_acc,
    int& spg_iters_acc
) {
    if (k <= 0) return;
    double ts0 = now_sec();

    // Unit-diagonal scaling u_i = x_i / inv_sd[i]
    std::vector<double> inv_sd(k), a_u(k), q_u(k), u(k), u_new(k), g_u(k), d_u(k), Hd_u(k), tmp(k);
    for (int64_t i = 0; i < k; ++i) {
        double d = H_W[i + static_cast<size_t>(i) * k];
        inv_sd[i] = (d > 1e-30) ? (1.0 / std::sqrt(d)) : 1.0;
        a_u[i] = a_W[i] * inv_sd[i];
        q_u[i] = q_W[i] * inv_sd[i];
        u[i] = x_W[i] / inv_sd[i];
    }
    std::vector<double> H_u(static_cast<size_t>(k) * static_cast<size_t>(k), 0.0);
#pragma omp parallel for schedule(dynamic, 32)
    for (int64_t jj = 0; jj < k; ++jj) {
        double sj = inv_sd[jj];
        const double* src = H_W + static_cast<size_t>(jj) * k;
        double* dst = H_u.data() + static_cast<size_t>(jj) * k;
        for (int64_t ii = 0; ii < jj; ++ii) dst[ii] = src[ii] * inv_sd[ii] * sj;
        dst[jj] = 1.0;
    }

    auto eval_u = [&](const std::vector<double>& uv, std::vector<double>& gu) -> double {
        symv_sub_upper(k, H_u.data(), uv.data(), gu.data());
        double f = 0.0;
        for (int64_t i = 0; i < k; ++i) {
            f += 0.5 * uv[i] * gu[i] + q_u[i] * uv[i];
            gu[i] += q_u[i];
        }
        return f;
    };

    double f_cur = eval_u(u, g_u);
    double f_best = f_cur;
    std::vector<double> u_best = u;

    // Initial BB step estimate
    double alpha = 1.0;
    {
        for (int64_t i = 0; i < k; ++i) tmp[i] = u[i] - 1e-3 * g_u[i];
        project_weighted_simplex(tmp.data(), a_u.data(), m, k, u_new.data());
        double ds2 = 0.0;
        for (int64_t i = 0; i < k; ++i) {
            d_u[i] = u_new[i] - u[i];
            ds2 += d_u[i] * d_u[i];
        }
        if (ds2 > 1e-30) {
            symv_sub_upper(k, H_u.data(), d_u.data(), Hd_u.data());
            double dHd = 0.0;
            for (int64_t i = 0; i < k; ++i) dHd += d_u[i] * Hd_u[i];
            if (dHd > 1e-30) alpha = ds2 / dHd;
        }
    }

    constexpr int M_HIST = 10;
    std::vector<double> f_hist(M_HIST, f_cur);
    for (int it = 1; it <= max_spg_iters; ++it) {
        spg_iters_acc++;
        for (int64_t i = 0; i < k; ++i) tmp[i] = u[i] - alpha * g_u[i];
        project_weighted_simplex(tmp.data(), a_u.data(), m, k, u_new.data());

        double gd = 0.0;
        for (int64_t i = 0; i < k; ++i) {
            double di = u_new[i] - u[i];
            d_u[i] = di;
            gd += g_u[i] * di;
        }
        if (gd >= -1e-30) break;

        symv_sub_upper(k, H_u.data(), d_u.data(), Hd_u.data());
        double dHd = 0.0;
        for (int64_t i = 0; i < k; ++i) dHd += d_u[i] * Hd_u[i];

        double f_ref = *std::max_element(f_hist.begin(), f_hist.end());
        double f_full = f_cur + gd + 0.5 * dHd;
        double lam = 1.0;
        if (f_full > f_ref + 1e-4 * gd && dHd > 0.0) {
            lam = std::max(0.0, std::min(1.0, -gd / dHd));
        }

        double ss = 0.0, sy = 0.0, yy = 0.0;
        for (int64_t i = 0; i < k; ++i) {
            double stp = lam * d_u[i];
            double yi = lam * Hd_u[i];
            u[i] += stp;
            g_u[i] += yi;
            ss += stp * stp;
            sy += stp * yi;
            yy += yi * yi;
        }
        if (lam == 1.0) {
            for (int64_t i = 0; i < k; ++i) if (u_new[i] == 0.0) u[i] = 0.0;
        }
        f_cur = f_cur + lam * gd + 0.5 * lam * lam * dHd;
        f_hist[it % M_HIST] = f_cur;
        if (f_cur < f_best) {
            f_best = f_cur;
            u_best = u;
        }
        if (sy > 1e-30) {
            double a_bb = (it % 2 == 1) ? (ss / sy) : (sy / std::max(yy, 1e-30));
            alpha = std::max(1e-24, std::min(1e24, a_bb));
        } else {
            alpha = 1.0;
        }

        if (it % 20 == 0 || it == max_spg_iters) {
            // Refresh exact gradient & check inner Frank-Wolfe gap
            f_cur = eval_u(u, g_u);
            if (f_cur < f_best) { f_best = f_cur; u_best = u; }
            double ug = 0.0, min_ga = std::numeric_limits<double>::infinity();
            for (int64_t i = 0; i < k; ++i) {
                ug += u[i] * g_u[i];
                double ga = g_u[i] / a_u[i];
                if (ga < min_ga) min_ga = ga;
            }
            double fw_gap = chi2_scale * 2.0 * std::max(0.0, ug - m * min_ga);
            if (fw_gap <= inner_fw_tol) break;
        }
    }
    t_spg_acc += now_sec() - ts0;

    // Exact inner active-set Cholesky snap on S_act = {i : u_best[i] > 0}:
    // runs Cauchy-interlacing drops + up to 4 inner add-backs inside W, accepting ONLY if f_snap <= f_best!
    if (try_chol_snap) {
        double tc0 = now_sec();
        std::vector<int32_t> act;
        act.reserve(static_cast<size_t>(k));
        for (int64_t i = 0; i < k; ++i) if (u_best[i] > 0.0) act.push_back(static_cast<int32_t>(i));
        bool used_dpstrf = false;
        int inner_adds = 0;
        std::unordered_set<uint64_t> seen_act;

        for (int snap_rd = 0; snap_rd < max_snap_rd && !act.empty(); ++snap_rd) {
            uint64_t ha = hash_support(act);
            if (seen_act.count(ha)) break;
            seen_act.insert(ha);

            const int64_t ka = static_cast<int64_t>(act.size());
            std::vector<double> U(static_cast<size_t>(ka) * static_cast<size_t>(ka));
#pragma omp parallel for schedule(dynamic, 32)
            for (int64_t jj = 0; jj < ka; ++jj) {
                const double* src = H_u.data() + static_cast<size_t>(act[jj]) * k;
                double* dst = U.data() + static_cast<size_t>(jj) * ka;
                for (int64_t ii = 0; ii <= jj; ++ii) dst[ii] = src[act[ii]];
            }
            int info = 0;
#ifdef USE_MKL
            info = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(ka), U.data(), static_cast<MKL_INT>(ka));
#else
            info = fallback_dpotrf_upper(static_cast<int>(ka), U.data());
#endif
            if (info != 0) {
                if (used_dpstrf) break;  // Never run expensive dpstrf more than once per subproblem!
                used_dpstrf = true;
                std::vector<double> Htmp(static_cast<size_t>(ka) * static_cast<size_t>(ka), 0.0);
#pragma omp parallel for schedule(dynamic, 32)
                for (int64_t jj = 0; jj < ka; ++jj) {
                    const double* src = H_u.data() + static_cast<size_t>(act[jj]) * k;
                    double* dst = Htmp.data() + static_cast<size_t>(jj) * ka;
                    for (int64_t ii = 0; ii <= jj; ++ii) dst[ii] = src[act[ii]];
                }
                std::vector<int32_t> act_indep;
#ifdef USE_MKL
                std::vector<lapack_int> piv(ka, 0);
                lapack_int rank = 0;
                LAPACKE_dpstrf(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(ka), Htmp.data(), static_cast<MKL_INT>(ka), piv.data(), &rank, 1e-12);
                act_indep.reserve(static_cast<size_t>(rank));
                for (int i = 0; i < static_cast<int>(rank); ++i) act_indep.push_back(act[static_cast<size_t>(piv[i] - 1)]);
#else
                std::vector<int> piv(ka, 0);
                int rank = 0;
                fallback_dpstrf_upper(static_cast<int>(ka), Htmp.data(), piv.data(), &rank, 1e-12);
                act_indep.reserve(static_cast<size_t>(rank));
                for (int i = 0; i < rank; ++i) act_indep.push_back(act[static_cast<size_t>(piv[i] - 1)]);
#endif
                if (act_indep.empty() || act_indep.size() == act.size()) break;
                std::sort(act_indep.begin(), act_indep.end());
                act = std::move(act_indep);
                continue;
            }

            std::vector<double> y1(ka), y2(ka), aS(ka), qS(ka);
            for (int64_t i = 0; i < ka; ++i) {
                aS[i] = a_u[act[i]];
                qS[i] = q_u[act[i]];
                y1[i] = qS[i];
                y2[i] = aS[i];
            }
#ifdef USE_MKL
            LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(ka), 1, U.data(), static_cast<MKL_INT>(ka), y1.data(), static_cast<MKL_INT>(ka));
            LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(ka), 1, U.data(), static_cast<MKL_INT>(ka), y2.data(), static_cast<MKL_INT>(ka));
#else
            fallback_dpotrs_upper(static_cast<int>(ka), U.data(), y1.data());
            fallback_dpotrs_upper(static_cast<int>(ka), U.data(), y2.data());
#endif
            double s_schur = 0.0, ay1 = 0.0;
            for (int64_t i = 0; i < ka; ++i) { s_schur += aS[i] * y2[i]; ay1 += aS[i] * y1[i]; }
            if (!(s_schur > 0.0)) break;
            double nu = -(m + ay1) / s_schur;
            std::vector<double> u_snap(k, 0.0);
            int n_neg = 0;
            for (int64_t i = 0; i < ka; ++i) {
                double val = -(y1[i] + nu * y2[i]);
                u_snap[act[i]] = val;
                if (!(val > 0.0)) n_neg++;
            }
            if (n_neg == 0) {
                // One iterative refinement step on H_u!
                std::vector<double> g_snap(k);
                double f_snap = eval_u(u_snap, g_snap);
                std::vector<double> rS(ka);
                double ax = 0.0;
                for (int64_t i = 0; i < ka; ++i) {
                    rS[i] = g_snap[act[i]] + nu * aS[i];
                    ax += aS[i] * u_snap[act[i]];
                }
#ifdef USE_MKL
                LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(ka), 1, U.data(), static_cast<MKL_INT>(ka), rS.data(), static_cast<MKL_INT>(ka));
#else
                fallback_dpotrs_upper(static_cast<int>(ka), U.data(), rS.data());
#endif
                double ar = 0.0;
                for (int64_t i = 0; i < ka; ++i) ar += aS[i] * rS[i];
                double dnu = (ax - m - ar) / s_schur;
                bool ok_pos = true;
                for (int64_t i = 0; i < ka; ++i) {
                    u_snap[act[i]] -= (rS[i] + dnu * y2[i]);
                    if (!(u_snap[act[i]] > 0.0)) ok_pos = false;
                }
                nu += dnu;
                if (ok_pos) {
                    f_snap = eval_u(u_snap, g_snap);
                    if (f_snap <= f_best + 1e-12 * std::abs(f_best)) {
                        u_best = std::move(u_snap);
                        f_best = f_snap;
                    }
                    // Check for any inner violators inside W \ act!
                    if (inner_adds < max_inner_adds) {
                        std::vector<uint8_t> in_act(static_cast<size_t>(k), 0);
                        for (int32_t idx : act) in_act[idx] = 1;
                        std::vector<std::pair<double, int32_t>> neg_in;
                        for (int64_t i = 0; i < k; ++i) {
                            if (in_act[i]) continue;
                            double li = g_snap[i] + nu * a_u[i];
                            if (li < -1e-13) neg_in.emplace_back(li, static_cast<int32_t>(i));
                        }
                        if (!neg_in.empty()) {
                            std::sort(neg_in.begin(), neg_in.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
                            size_t take = std::min<size_t>(neg_in.size(), 400);
                            for (size_t i = 0; i < take; ++i) act.push_back(neg_in[i].second);
                            std::sort(act.begin(), act.end());
                            inner_adds++;
                            continue;
                        }
                    }
                }
                break;
            }
            // Fast Cauchy-interlacing drop (guaranteed strictly PD!)
            std::vector<int32_t> act_next;
            act_next.reserve(static_cast<size_t>(ka - n_neg));
            for (int64_t i = 0; i < ka; ++i) if (u_snap[act[i]] > 0.0) act_next.push_back(act[i]);
            act = std::move(act_next);
        }
        t_chol_acc += now_sec() - tc0;
    }

    for (int64_t i = 0; i < k; ++i) x_W[i] = u_best[i] * inv_sd[i];
}

// Working-Set Exact Subproblem QP (WSEQP):
//   Strictly monotone, zero-cycling, zero-collinear-crash exact-KKT column-generation QP solver!
//   At each outer round:
//     1. Gather H_W = P_{W,W} + diag(d_W) (k x k where k ~ 5k-8k << 45k)
//     2. Solve exact nonnegative simplex QP on W via fast k x k SPG-BB + monotone Cholesky snap!
//     3. Compress S <- {j in W : x_W[j] > 0} (exact same objective f!)
//     4. Compute ONE full 45k gradient g & exact KKT gap; certify if <= polish_tol,
//        else add top max_add steepest-decrease violating orbits to W and repeat!
PolishStats solve_wseqp_on_P(
    const double* P,
    const double* d_reg,
    const double* q,
    const double* a,
    double m,
    double chi2_scale,
    double polish_tol,
    int64_t p,
    const std::vector<double>& x_init,  // feasible x_init >= 0, a^T x_init = m
    int max_outer,
    int max_add,
    double* x_out
) {
    double t_start = now_sec();
    PolishStats st;

    // Initial working set W from positive entries of x_init (keep top mass up to 6000 if huge)
    std::vector<int32_t> W;
    std::vector<double> x_cur = x_init;
    {
        std::vector<std::pair<double, int32_t>> pos;
        pos.reserve(static_cast<size_t>(p / 4));
        for (int64_t j = 0; j < p; ++j) if (x_cur[j] > 0.0) pos.emplace_back(a[j] * x_cur[j], static_cast<int32_t>(j));
        if (pos.empty()) return st;
        if (pos.size() > 6000) {
            std::sort(pos.begin(), pos.end(), [](const auto& u, const auto& v) { return u.first > v.first; });
            pos.resize(6000);
        }
        W.resize(pos.size());
        for (size_t i = 0; i < pos.size(); ++i) W[i] = pos[i].second;
        std::sort(W.begin(), W.end());
        // Renormalize x_cur restricted to W so a^T x_cur == m exactly
        double sw = 0.0;
        for (int32_t idx : W) sw += a[idx] * x_cur[idx];
        x_cur.assign(p, 0.0);
        if (sw > 0.0) {
            double sc = m / sw;
            for (int32_t idx : W) x_cur[idx] = x_init[idx] * sc;
        }
    }

    std::vector<double> g_cur(p, 0.0), lam(p, 0.0);
    std::vector<int32_t> nz_idx;
    std::vector<double> nz_val;
    std::vector<double> H_W;
    double prev_gap = std::numeric_limits<double>::infinity();
    int total_inner_spg = 0;
    bool polish_snap_tried = false;
    bool collinear_face_mode = false;

    for (int outer = 0; outer < max_outer; ++outer) {
        st.rounds++;
        const int64_t k = static_cast<int64_t>(W.size());
        if (static_cast<int>(k) > st.max_support) st.max_support = static_cast<int>(k);

        // 1. Gather symmetric upper-tri H_W (k x k)
        double tg0 = now_sec();
        H_W.resize(static_cast<size_t>(k) * static_cast<size_t>(k));
        std::vector<double> q_W(k), a_W(k), x_W(k);
        for (int64_t i = 0; i < k; ++i) {
            int32_t gi = W[i];
            q_W[i] = q[gi];
            a_W[i] = a[gi];
            x_W[i] = x_cur[gi];
        }
#pragma omp parallel for schedule(dynamic, 32)
        for (int64_t jj = 0; jj < k; ++jj) {
            int64_t gj = W[jj];
            const double* P_col = P + static_cast<size_t>(gj) * p;
            double* H_col = H_W.data() + static_cast<size_t>(jj) * k;
            for (int64_t ii = 0; ii <= jj; ++ii) H_col[ii] = P_col[W[ii]];
            H_col[jj] += d_reg[gj];
        }
        st.gather_s += now_sec() - tg0;

        // 2. Solve working-set subproblem strictly monotonically:
        //    Fast 30-iter SPG support guess + FULL exact Cholesky snap (max_snap_rd=24) so |S| stays razor-tight!
        const bool tight_phase = (prev_gap < 1e2) || collinear_face_mode;
        const double inner_tol = tight_phase
            ? std::max(polish_tol * 0.05, std::min(1e-2, prev_gap * 1e-4))
            : std::max(1e-2, std::min(1e2, prev_gap * 1e-2));
        const int inner_budget = collinear_face_mode ? 4000 : (tight_phase ? 150 : 30);
        const bool do_snap = !collinear_face_mode;
        const int max_snap_rd = 24;
        const int max_in_adds = tight_phase ? 4 : 2;
        double t_spg_sub = 0.0;
        solve_working_set_subproblem(
            k, H_W.data(), q_W.data(), a_W.data(), m, chi2_scale,
            inner_tol, inner_budget, do_snap, max_snap_rd, max_in_adds, x_W, t_spg_sub, st.chol_s, total_inner_spg
        );

        // 3. Compress active support S <- {W[i] : x_W[i] > 0}
        x_cur.assign(p, 0.0);
        std::vector<int32_t> S;
        S.reserve(static_cast<size_t>(k));
        for (int64_t i = 0; i < k; ++i) {
            if (x_W[i] > 0.0) {
                x_cur[W[i]] = x_W[i];
                S.push_back(W[i]);
            }
        }

        // 4. ONE exact 45k SpMV + exact global KKT certification!
        double ts0 = now_sec();
        apply_Preg(P, d_reg, p, x_cur.data(), g_cur.data(), nz_idx, nz_val);
        st.symv_s += now_sec() - ts0;

        double f_val = 0.0;
        for (int64_t j = 0; j < p; ++j) {
            f_val += 0.5 * x_cur[j] * g_cur[j] + q[j] * x_cur[j];
            g_cur[j] += q[j];
        }

        // Compute median multiplier nu on active set S
        std::vector<double> gr_act;
        gr_act.reserve(S.size());
        for (int32_t idx : S) gr_act.push_back(g_cur[idx] / a[idx]);
        size_t mid = gr_act.size() / 2;
        std::nth_element(gr_act.begin(), gr_act.begin() + mid, gr_act.end());
        double nu_med = gr_act[mid];
        if (gr_act.size() % 2 == 0 && mid > 0) {
            double prev = *std::max_element(gr_act.begin(), gr_act.begin() + mid);
            nu_med = 0.5 * (nu_med + prev);
        }

        auto [gsc, glin] = compute_kkt_gap(g_cur.data(), x_cur.data(), a, d_reg, m, chi2_scale, p);
        double gap = std::min(gsc, glin);
        prev_gap = gap;
        if (gap < std::min(st.gap_sc, st.gap_lin)) {
            st.gap_sc = gsc;
            st.gap_lin = glin;
            std::memcpy(x_out, x_cur.data(), static_cast<size_t>(p) * sizeof(double));
            st.has_feasible = true;
        }

        if (gap <= polish_tol) {
            std::fprintf(
                stderr, "    [WSEQP out=%2d] CERTIFIED! |S|=%5zu f=%.8e gap_sc=%.2e gap_lin=%.2e (spg=%d, t=%.2fs)\n",
                outer + 1, S.size(), f_val, gsc, glin, total_inner_spg, now_sec() - t_start
            );
            std::fflush(stderr);
            std::memcpy(x_out, x_cur.data(), static_cast<size_t>(p) * sizeof(double));
            st.certified = true;
            st.total_s = now_sec() - t_start;
            return st;
        }

        // Collect violating inactive orbits sorted by exact steepest 1D decrease!
        std::vector<uint8_t> in_S(static_cast<size_t>(p), 0);
        for (int32_t idx : S) in_S[idx] = 1;
        std::vector<std::pair<double, int32_t>> neg;
        neg.reserve(4096);
        for (int64_t j = 0; j < p; ++j) {
            if (in_S[j]) continue;
            double lj = g_cur[j] - nu_med * a[j];
            if (lj < -1e-15) {
                double hj = P[j + static_cast<size_t>(j) * p] + d_reg[j];
                neg.emplace_back(lj / std::sqrt(std::max(hj, 1e-30)), static_cast<int32_t>(j));
            }
        }
        std::sort(neg.begin(), neg.end(), [](const auto& u, const auto& v) { return u.first < v.first; });

        size_t cur_cap = (max_add > 0) ? static_cast<size_t>(max_add) : 1500;
        if (max_add < 0 && S.size() > 3000 && neg.size() > 3000) {
            cur_cap = std::min<size_t>(4000, std::max<size_t>(1500, neg.size() / 3));
        }
        const size_t n_add = std::min<size_t>(neg.size(), cur_cap);
        std::fprintf(
            stderr, "    [WSEQP out=%2d] |W|=%5lld->|S|=%5zu f=%.8e viol=%5zu add=%4zu gap_sc=%.2e gap_lin=%.2e (t=%.2fs)\n",
            outer + 1, (long long)k, S.size(), f_val, neg.size(), n_add, gsc, glin, now_sec() - t_start
        );
        std::fflush(stderr);

        if (n_add == 0) {
            if (!polish_snap_tried) {
                polish_snap_tried = true;
                std::vector<double> w_phys(p, 0.0);
                for (int64_t j = 0; j < p; ++j) if (x_cur[j] > 0.0) w_phys[j] = a[j] * x_cur[j];
                auto ps_snap = active_set_polish_on_P(
                    P, d_reg, q, a, m, chi2_scale, polish_tol, p, w_phys, 40, 200, x_out
                );
                st.chol_s += ps_snap.chol_s;
                st.gather_s += ps_snap.gather_s;
                st.symv_s += ps_snap.symv_s;
                if (ps_snap.certified) {
                    st.gap_sc = ps_snap.gap_sc;
                    st.gap_lin = ps_snap.gap_lin;
                    st.certified = true;
                    st.total_s = now_sec() - t_start;
                    return st;
                }
                // Collinear face (dpotrf cannot snap all dust orbits): switch to deep Cholesky-free inner SPG!
                collinear_face_mode = true;
            }
            if (outer + 1 >= max_outer) break;
            W = std::move(S);
            prev_gap = 0.0;
            continue;
        }
        collinear_face_mode = false;

        W = std::move(S);
        W.reserve(W.size() + n_add);
        for (size_t i = 0; i < n_add; ++i) W.push_back(neg[i].second);
        std::sort(W.begin(), W.end());
    }

    st.total_s = now_sec() - t_start;
    return st;
}

}  // namespace

extern "C" {

// Load packed column-major upper triangle (j=0..p-1, i=0..j) from binary file into full symmetric F-order P.
int load_upper_bin_to_colmajor_f64(const char* path, double* P, int64_t p) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return -1;
    for (int64_t j = 0; j < p; ++j) {
        size_t want = static_cast<size_t>(j + 1);
        double* col = P + static_cast<size_t>(j) * p;
        if (std::fread(col, sizeof(double), want, f) != want) {
            std::fclose(f);
            return -2;
        }
    }
    std::fclose(f);
    // Mirror upper triangle to lower triangle in parallel blocks.
#pragma omp parallel for schedule(dynamic, 64)
    for (int64_t j = 0; j < p; ++j) {
        const double* col_j = P + static_cast<size_t>(j) * p;
        for (int64_t i = 0; i < j; ++i) {
            P[j + static_cast<size_t>(i) * p] = col_j[i];
        }
    }
    return 0;
}

// Compute Ruiz l_inf equilibration diagonal s (length p) for M = P + diag(d_reg):
// M_scaled = diag(s) * M * diag(s) has unit infinity-norm columns/rows.
void ruiz_equilibrate_f64(const double* P, const double* d_reg, int64_t p, int n_iters, double* s_out) {
    for (int64_t j = 0; j < p; ++j) s_out[j] = 1.0;
    std::vector<double> col_norm(p, 0.0);
    for (int it = 0; it < n_iters; ++it) {
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < p; ++j) {
            const double* col = P + static_cast<size_t>(j) * p;
            double sj = s_out[j];
            double mx = 0.0;
            for (int64_t i = 0; i < p; ++i) {
                double v = col[i];
                if (i == j && d_reg) v += d_reg[j];
                double av = std::abs(v) * s_out[i] * sj;
                if (av > mx) mx = av;
            }
            col_norm[j] = (mx > 1e-30) ? mx : 1.0;
        }
        for (int64_t j = 0; j < p; ++j) {
            s_out[j] /= std::sqrt(col_norm[j]);
        }
    }
}

void sparse_symv_f64_c(const double* P, int64_t p, const double* x, double* y) {
    std::vector<int32_t> nz_idx;
    std::vector<double> nz_val;
    sparse_symv_colmajor(P, p, x, y, nz_idx, nz_val);
}

void project_weighted_simplex_c(const double* v, const double* a, double m, int64_t p, double* out) {
    project_weighted_simplex(v, a, m, p, out);
}

// Unified Cholesky-free exact-KKT QP solver on precomputed P.
//
// method:
//   0 = SPG-BB (Barzilai-Borwein alternating + Dai-Fletcher non-monotone line search) + polish
//   1 = FISTA with adaptive Lipschitz backtracking + gradient restart + polish
//   2 = Moré-Toraldo GPCG (alternating BB GP steps + subspace CG on free face) + polish
//
// scaling vector `s_in` (length p, positive; nullptr => all 1s):
//   change of variable x = s * u  ->  P_u = S P_reg S, q_u = S q, a_u = S a.
//
// Stats written to `stats_out[12]`:
//   [0] certified (0 or 1)
//   [1] total_s
//   [2] first_order_s
//   [3] polish_s
//   [4] polish_chol_s
//   [5] polish_gather_s
//   [6] polish_symv_s
//   [7] fo_iters
//   [8] polish_attempts
//   [9] polish_rounds_total
//   [10] gap_sc
//   [11] max_support
int solve_qp_gram_c(
    const double* P,
    const double* d_reg,
    const double* q,
    const double* a,
    double m,
    double chi2_scale,
    double polish_tol,
    int64_t p,
    int method,
    const double* s_in,
    int max_fo_iters,
    int polish_first_iter,
    int polish_every,
    int polish_max_rounds,
    int polish_max_add,
    double* x_out,
    double* stats_out
) {
    double t_all = now_sec();
#ifdef USE_MKL
#ifdef _OPENMP
    mkl_set_threading_layer(MKL_THREADING_GNU);
    mkl_set_num_threads(omp_get_max_threads());
#endif
#endif

    // Diagonal scaling x = s * u
    std::vector<double> s(p, 1.0);
    if (s_in != nullptr) {
        for (int64_t j = 0; j < p; ++j) s[j] = (s_in[j] > 0.0) ? s_in[j] : 1.0;
    }
    std::vector<double> a_u(p), q_u(p);
    for (int64_t j = 0; j < p; ++j) {
        a_u[j] = s[j] * a[j];
        q_u[j] = s[j] * q[j];
    }

    std::vector<double> u(p, 0.0), u_new(p, 0.0), x(p, 0.0), g_x(p, 0.0), g_u(p, 0.0);
    std::vector<double> u_prev(p, 0.0), g_prev(p, 0.0), tmp(p, 0.0);
    std::vector<int32_t> nz_idx;
    std::vector<double> nz_val;

    // Smart feasible initialization: exact diagonal-Hessian QP optimum!
    // min_{x >= 0, a^T x = m} 0.5 sum_j h_j x_j^2 + q_j x_j  =>  x_j = max((-q_j - nu * a_j) / h_j, 0).
    // This immediately zeroes out ill-conditioned col_norm=1e14 orbits at iter 0!
    {
        std::vector<double> inv_sh(p), v_diag(p), a_diag(p), z_diag(p);
        for (int64_t j = 0; j < p; ++j) {
            double hj = P[j + static_cast<size_t>(j) * p] + (d_reg ? d_reg[j] : 0.0);
            inv_sh[j] = (hj > 1e-30) ? (1.0 / std::sqrt(hj)) : 1.0;
            v_diag[j] = -q[j] * inv_sh[j];
            a_diag[j] = a[j] * inv_sh[j];
        }
        project_weighted_simplex(v_diag.data(), a_diag.data(), m, p, z_diag.data());
        for (int64_t j = 0; j < p; ++j) {
            double xj = z_diag[j] * inv_sh[j];
            u[j] = xj / s[j];
        }
    }

    auto eval_grad_obj = [&](const std::vector<double>& uv, std::vector<double>& gu) -> double {
        for (int64_t j = 0; j < p; ++j) x[j] = s[j] * uv[j];
        apply_Preg(P, d_reg, p, x.data(), g_x.data(), nz_idx, nz_val);
        double f = 0.0;
        for (int64_t j = 0; j < p; ++j) {
            double px = g_x[j];
            gu[j] = s[j] * (px + q[j]);
            f += 0.5 * x[j] * px + q[j] * x[j];
        }
        return f;
    };

    double f_cur = eval_grad_obj(u, g_u);

    // Estimate initial step size from diagonal of P_u or Rayleigh quotient of initial step
    double alpha = 1.0;
    {
        double gn2 = 0.0;
        for (int64_t j = 0; j < p; ++j) gn2 += g_u[j] * g_u[j];
        if (gn2 > 0.0) {
            for (int64_t j = 0; j < p; ++j) tmp[j] = u[j] - 1e-3 * g_u[j];
            project_weighted_simplex(tmp.data(), a_u.data(), m, p, u_new.data());
            double ds2 = 0.0;
            for (int64_t j = 0; j < p; ++j) {
                double d = u_new[j] - u[j];
                ds2 += d * d;
                x[j] = s[j] * d;
            }
            if (ds2 > 1e-30) {
                apply_Preg(P, d_reg, p, x.data(), g_x.data(), nz_idx, nz_val);
                double dPd = 0.0;
                for (int64_t j = 0; j < p; ++j) dPd += x[j] * g_x[j];
                if (dPd > 1e-30) alpha = ds2 / dPd;
            }
        }
    }

    int polish_attempts = 0;
    int polish_rounds_tot = 0;
    double polish_s_tot = 0.0, polish_chol_tot = 0.0, polish_gather_tot = 0.0, polish_symv_tot = 0.0;
    int max_supp_seen = 0;
    double best_gap = std::numeric_limits<double>::infinity();
    bool certified = false;
    int it_done = 0;

    auto try_polish = [&]() -> bool {
        // First check if current FO iterate ALREADY certifies exact float64 KKT!
        for (int64_t j = 0; j < p; ++j) x[j] = s[j] * u[j];
        apply_Preg(P, d_reg, p, x.data(), g_x.data(), nz_idx, nz_val);
        for (int64_t j = 0; j < p; ++j) g_x[j] += q[j];
        auto [gsc0, glin0] = compute_kkt_gap(g_x.data(), x.data(), a, d_reg, m, chi2_scale, p);
        double gap0 = std::min(gsc0, glin0);
        if (gap0 < best_gap) best_gap = gap0;
        if (gap0 <= polish_tol) {
            std::memcpy(x_out, x.data(), static_cast<size_t>(p) * sizeof(double));
            certified = true;
            return true;
        }
        std::vector<double> w_phys(p, 0.0);
        int64_t n_pos = 0;
        for (int64_t j = 0; j < p; ++j) {
            if (u[j] > 0.0) {
                w_phys[j] = a_u[j] * u[j];
                n_pos++;
            }
        }
        if (n_pos == 0) return false;
        polish_attempts++;
        auto ps = active_set_polish_on_P(
            P, d_reg, q, a, m, chi2_scale, polish_tol, p, w_phys,
            polish_max_rounds, polish_max_add, x_out
        );
        polish_s_tot += ps.total_s;
        polish_chol_tot += ps.chol_s;
        polish_gather_tot += ps.gather_s;
        polish_symv_tot += ps.symv_s;
        polish_rounds_tot += ps.rounds;
        if (ps.max_support > max_supp_seen) max_supp_seen = ps.max_support;
        double gbest = std::min(ps.gap_sc, ps.gap_lin);
        if (gbest < best_gap) best_gap = gbest;
        if (ps.certified) {
            certified = true;
            return true;
        }
        // Keep the strictly better feasible iterate from polish so FO warm-starts from it!
        if (ps.has_feasible) {
            double f_pol = 0.0;
            apply_Preg(P, d_reg, p, x_out, g_x.data(), nz_idx, nz_val);
            for (int64_t j = 0; j < p; ++j) f_pol += 0.5 * x_out[j] * g_x[j] + q[j] * x_out[j];
            if (f_pol < f_cur) {
                for (int64_t j = 0; j < p; ++j) {
                    u[j] = x_out[j] / s[j];
                    g_u[j] = s[j] * (g_x[j] + q[j]);
                }
                f_cur = f_pol;
            }
        }
        return false;
    };

    if (method == 4 || method == 5) {
        // method == 4: Pure WSEQP from diagonal-Hessian init (0 outer FO iters!)
        // method == 5: Short SPG-BB warm-start (polish_first_iter iters) -> WSEQP!
        if (method == 5 && polish_first_iter > 0) {
            constexpr int M_HIST = 10;
            std::vector<double> f_hist(M_HIST, f_cur);
            std::vector<double> d_vec(p), Pd_x(p);
            for (int it = 1; it <= polish_first_iter; ++it) {
                it_done = it;
                for (int64_t j = 0; j < p; ++j) tmp[j] = u[j] - alpha * g_u[j];
                project_weighted_simplex(tmp.data(), a_u.data(), m, p, u_new.data());
                double gd = 0.0;
                for (int64_t j = 0; j < p; ++j) {
                    double dj = u_new[j] - u[j];
                    d_vec[j] = dj;
                    gd += g_u[j] * dj;
                    x[j] = s[j] * dj;
                }
                if (gd >= -1e-30) break;
                apply_Preg(P, d_reg, p, x.data(), Pd_x.data(), nz_idx, nz_val);
                double dPd = 0.0;
                for (int64_t j = 0; j < p; ++j) dPd += x[j] * Pd_x[j];
                double f_ref = *std::max_element(f_hist.begin(), f_hist.end());
                double lam = (f_cur + gd + 0.5 * dPd > f_ref + 1e-4 * gd && dPd > 0.0)
                                 ? std::max(0.0, std::min(1.0, -gd / dPd))
                                 : 1.0;
                double ss = 0.0, sy = 0.0, yy = 0.0;
                for (int64_t j = 0; j < p; ++j) {
                    double stp = lam * d_vec[j];
                    double yi = lam * s[j] * Pd_x[j];
                    u[j] += stp;
                    g_u[j] += yi;
                    ss += stp * stp;
                    sy += stp * yi;
                    yy += yi * yi;
                }
                if (lam == 1.0) for (int64_t j = 0; j < p; ++j) if (u_new[j] == 0.0) u[j] = 0.0;
                f_cur = f_cur + lam * gd + 0.5 * lam * lam * dPd;
                f_hist[it % M_HIST] = f_cur;
                alpha = (sy > 1e-30) ? std::max(1e-24, std::min(1e24, (it % 2 == 1) ? (ss / sy) : (sy / std::max(yy, 1e-30)))) : 1.0;
            }
        }
        for (int64_t j = 0; j < p; ++j) x[j] = s[j] * u[j];
        polish_attempts++;
        auto ps = solve_wseqp_on_P(
            P, d_reg, q, a, m, chi2_scale, polish_tol, p, x,
            polish_max_rounds > 0 ? polish_max_rounds : 40,
            polish_max_add != 0 ? polish_max_add : 1500,
            x_out
        );
        polish_s_tot += ps.total_s;
        polish_chol_tot += ps.chol_s;
        polish_gather_tot += ps.gather_s;
        polish_symv_tot += ps.symv_s;
        polish_rounds_tot += ps.rounds;
        max_supp_seen = ps.max_support;
        best_gap = std::min(ps.gap_sc, ps.gap_lin);
        certified = ps.certified;
    } else if (method == 3) {
        // Direct Active-Set / Block Principal Pivoting directly from diagonal-Hessian init (0 FO iters!).
        try_polish();
    } else if (method == 0) {
        // SPG-BB: Alternating BB1/BB2 + Dai-Fletcher non-monotone GLL line search (M=10).
        constexpr int M_HIST = 10;
        std::vector<double> f_hist(M_HIST, f_cur);
        std::vector<double> d_vec(p), Pd_x(p);

        for (int it = 1; it <= max_fo_iters; ++it) {
            it_done = it;
            for (int64_t j = 0; j < p; ++j) tmp[j] = u[j] - alpha * g_u[j];
            project_weighted_simplex(tmp.data(), a_u.data(), m, p, u_new.data());

            double gd = 0.0;
            for (int64_t j = 0; j < p; ++j) {
                double dj = u_new[j] - u[j];
                d_vec[j] = dj;
                gd += g_u[j] * dj;
                x[j] = s[j] * dj;
            }
            if (gd >= -1e-30) {
                if (try_polish()) break;
            }

            // Exact quadratic line search along d = u_new - u!
            // f(u + lam d) = f(u) + lam * g^T d + 0.5 * lam^2 * d^T P_u d
            apply_Preg(P, d_reg, p, x.data(), Pd_x.data(), nz_idx, nz_val);
            double dPd = 0.0;
            for (int64_t j = 0; j < p; ++j) dPd += x[j] * Pd_x[j];

            double f_ref = *std::max_element(f_hist.begin(), f_hist.end());
            double f_full = f_cur + gd + 0.5 * dPd;
            double lam = 1.0;
            if (f_full > f_ref + 1e-4 * gd && dPd > 0.0) {
                // Exact 1D minimizer along feasible segment [0, 1]!
                lam = std::max(0.0, std::min(1.0, -gd / dPd));
            }

            double ss = 0.0, sy = 0.0, yy = 0.0;
            for (int64_t j = 0; j < p; ++j) {
                double step_j = lam * d_vec[j];
                double y_j = lam * s[j] * Pd_x[j];
                u[j] += step_j;
                g_u[j] += y_j;
                ss += step_j * step_j;
                sy += step_j * y_j;
                yy += y_j * y_j;
            }
            // Keep exact zeros after damped step if lam == 1
            if (lam == 1.0) {
                for (int64_t j = 0; j < p; ++j) {
                    if (u_new[j] == 0.0) u[j] = 0.0;
                }
            }
            f_cur = f_cur + lam * gd + 0.5 * lam * lam * dPd;
            f_hist[it % M_HIST] = f_cur;

            // Alternating BB1 (ss/sy) and BB2 (sy/yy)
            if (sy > 1e-30) {
                double a_bb = (it % 2 == 1) ? (ss / sy) : (sy / std::max(yy, 1e-30));
                alpha = std::max(1e-24, std::min(1e24, a_bb));
            } else {
                alpha = 1.0;
            }

            if (it == 1 || it == 10 || it == 30 || it % 50 == 0) {
                int64_t nnz_u = 0;
                for (int64_t j = 0; j < p; ++j) if (u[j] > 0.0) nnz_u++;
                std::fprintf(stderr, "    [QP-SPG it=%3d] nnz=%5lld f=%.6e lam=%.3f alpha=%.2e t=%.2fs\n",
                             it, (long long)nnz_u, f_cur, lam, alpha, now_sec() - t_all);
                std::fflush(stderr);
            }
            // Periodic / scheduled active-set polish attempt
            if (it >= polish_first_iter &&
                (it == polish_first_iter || (polish_every > 0 && (it - polish_first_iter) % polish_every == 0))) {
                if (try_polish()) break;
                // Refresh exact gradient after many incremental updates to prevent drift
                f_cur = eval_grad_obj(u, g_u);
            }
        }
    } else if (method == 1) {
        // FISTA with adaptive Lipschitz backtracking + O'Donoghue-Candes gradient restart.
        double L = (alpha > 0.0) ? (1.0 / alpha) : 1.0;
        double t_k = 1.0;
        std::vector<double> y_u = u;
        std::vector<double> g_y = g_u;

        for (int it = 1; it <= max_fo_iters; ++it) {
            it_done = it;
            double f_y = eval_grad_obj(y_u, g_y);

            // Backtracking line search on L
            double f_next = 0.0;
            for (int bt = 0; bt < 20; ++bt) {
                double invL = 1.0 / L;
                for (int64_t j = 0; j < p; ++j) tmp[j] = y_u[j] - invL * g_y[j];
                project_weighted_simplex(tmp.data(), a_u.data(), m, p, u_new.data());
                double gd = 0.0, d2 = 0.0;
                for (int64_t j = 0; j < p; ++j) {
                    double d = u_new[j] - y_u[j];
                    gd += g_y[j] * d;
                    d2 += d * d;
                    x[j] = s[j] * d;
                }
                apply_Preg(P, d_reg, p, x.data(), g_x.data(), nz_idx, nz_val);
                double dPd = 0.0;
                for (int64_t j = 0; j < p; ++j) dPd += x[j] * g_x[j];
                f_next = f_y + gd + 0.5 * dPd;
                if (dPd <= L * d2 + 1e-14 * std::abs(f_y)) {
                    break;
                }
                L *= 2.0;
            }
            // Adaptive shrinkage of L to allow larger steps
            L = std::max(1e-12, L * 0.9);

            // Gradient restart check: (y - u_new)^T (u_new - u) > 0  <=>  descent broken
            double restart_dot = 0.0;
            for (int64_t j = 0; j < p; ++j) restart_dot += (y_u[j] - u_new[j]) * (u_new[j] - u[j]);
            if (restart_dot > 0.0) {
                t_k = 1.0;
                u = u_new;
                y_u = u;
            } else {
                double t_next = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t_k * t_k));
                double beta = (t_k - 1.0) / t_next;
                for (int64_t j = 0; j < p; ++j) {
                    y_u[j] = u_new[j] + beta * (u_new[j] - u[j]);
                }
                u = u_new;
                t_k = t_next;
            }
            f_cur = f_next;

            if (it >= polish_first_iter &&
                (it == polish_first_iter || (polish_every > 0 && (it - polish_first_iter) % polish_every == 0))) {
                if (try_polish()) break;
            }
        }
    } else if (method == 2) {
        // Moré-Toraldo GPCG: alternate 5 BB-GP steps + 10 subspace CG steps on free face.
        std::vector<double> d_vec(p), Pd_x(p), r_cg(p), p_cg(p);
        int outer = 0;
        while (it_done < max_fo_iters) {
            outer++;
            // Phase A: 5 Barzilai-Borwein projected gradient steps to identify face
            f_cur = eval_grad_obj(u, g_u);
            for (int gp = 0; gp < 5 && it_done < max_fo_iters; ++gp) {
                it_done++;
                for (int64_t j = 0; j < p; ++j) tmp[j] = u[j] - alpha * g_u[j];
                project_weighted_simplex(tmp.data(), a_u.data(), m, p, u_new.data());
                double gd = 0.0;
                for (int64_t j = 0; j < p; ++j) {
                    double dj = u_new[j] - u[j];
                    d_vec[j] = dj;
                    gd += g_u[j] * dj;
                    x[j] = s[j] * dj;
                }
                if (gd >= -1e-30) break;
                apply_Preg(P, d_reg, p, x.data(), Pd_x.data(), nz_idx, nz_val);
                double dPd = 0.0;
                for (int64_t j = 0; j < p; ++j) dPd += x[j] * Pd_x[j];
                double lam = (dPd > 0.0) ? std::max(0.0, std::min(1.0, -gd / dPd)) : 1.0;
                double ss = 0.0, sy = 0.0;
                for (int64_t j = 0; j < p; ++j) {
                    double sj = lam * d_vec[j];
                    double yj = lam * s[j] * Pd_x[j];
                    u[j] += sj;
                    g_u[j] += yj;
                    ss += sj * sj;
                    sy += sj * yj;
                }
                if (lam == 1.0) {
                    for (int64_t j = 0; j < p; ++j) if (u_new[j] == 0.0) u[j] = 0.0;
                }
                if (sy > 1e-30) alpha = std::max(1e-24, std::min(1e24, ss / sy));

                if (it_done >= polish_first_iter &&
                    (it_done == polish_first_iter || (polish_every > 0 && (it_done - polish_first_iter) % polish_every == 0))) {
                    if (try_polish()) goto done_all;
                }
            }

            // Phase B: Subspace CG on free face {j : u[j] > 0} projected onto a_u^T d = 0
            std::vector<int32_t> free_idx;
            double a2_free = 0.0;
            for (int64_t j = 0; j < p; ++j) {
                if (u[j] > 0.0) {
                    free_idx.push_back(static_cast<int32_t>(j));
                    a2_free += a_u[j] * a_u[j];
                }
            }
            if (free_idx.size() <= 1) continue;

            // Projected negative gradient on free face: r = -proj_{a_S^T d = 0}(g_S)
            double ag = 0.0;
            for (int32_t j : free_idx) ag += a_u[j] * g_u[j];
            double nu_f = ag / a2_free;
            r_cg.assign(p, 0.0);
            p_cg.assign(p, 0.0);
            double rr = 0.0;
            for (int32_t j : free_idx) {
                double rj = -(g_u[j] - nu_f * a_u[j]);
                r_cg[j] = rj;
                p_cg[j] = rj;
                rr += rj * rj;
            }

            for (int cg = 0; cg < 12 && it_done < max_fo_iters && rr > 1e-26; ++cg) {
                it_done++;
                x.assign(p, 0.0);
                for (int32_t j : free_idx) x[j] = s[j] * p_cg[j];
                apply_Preg(P, d_reg, p, x.data(), Pd_x.data(), nz_idx, nz_val);
                double pAp = 0.0;
                for (int32_t j : free_idx) pAp += x[j] * Pd_x[j];
                if (!(pAp > 1e-30)) break;

                double step_cg = rr / pAp;
                // Check max feasible step before hitting u_j = 0
                double step_max = std::numeric_limits<double>::infinity();
                int32_t hit_j = -1;
                for (int32_t j : free_idx) {
                    if (p_cg[j] < -1e-30) {
                        double sm = -u[j] / p_cg[j];
                        if (sm < step_max) {
                            step_max = sm;
                            hit_j = j;
                        }
                    }
                }
                bool hit_bound = (step_cg >= step_max);
                double step = hit_bound ? step_max : step_cg;
                for (int32_t j : free_idx) u[j] += step * p_cg[j];
                if (hit_bound && hit_j >= 0) u[hit_j] = 0.0;
                for (int64_t j = 0; j < p; ++j) g_u[j] += step * s[j] * Pd_x[j];

                if (it_done >= polish_first_iter &&
                    (it_done == polish_first_iter || (polish_every > 0 && (it_done - polish_first_iter) % polish_every == 0))) {
                    if (try_polish()) goto done_all;
                }
                if (hit_bound) break;

                double ag_new = 0.0;
                for (int32_t j : free_idx) ag_new += a_u[j] * g_u[j];
                double nu_new = ag_new / a2_free;
                double rr_new = 0.0;
                for (int32_t j : free_idx) {
                    double rj = -(g_u[j] - nu_new * a_u[j]);
                    r_cg[j] = rj;
                    rr_new += rj * rj;
                }
                double beta = rr_new / rr;
                for (int32_t j : free_idx) p_cg[j] = r_cg[j] + beta * p_cg[j];
                rr = rr_new;
            }
        }
    }

done_all:
    if (!certified) {
        // One final polish attempt at end of first-order budget
        try_polish();
    }
    if (!certified) {
        for (int64_t j = 0; j < p; ++j) x_out[j] = s[j] * u[j];
        // Compute final KKT gap on uncertified iterate
        apply_Preg(P, d_reg, p, x_out, g_x.data(), nz_idx, nz_val);
        for (int64_t j = 0; j < p; ++j) g_x[j] += q[j];
        auto [gsc, glin] = compute_kkt_gap(g_x.data(), x_out, a, d_reg, m, chi2_scale, p);
        best_gap = std::min(gsc, glin);
    }

    double total_s = now_sec() - t_all;
    stats_out[0] = certified ? 1.0 : 0.0;
    stats_out[1] = total_s;
    stats_out[2] = total_s - polish_s_tot;
    stats_out[3] = polish_s_tot;
    stats_out[4] = polish_chol_tot;
    stats_out[5] = polish_gather_tot;
    stats_out[6] = polish_symv_tot;
    stats_out[7] = static_cast<double>(it_done);
    stats_out[8] = static_cast<double>(polish_attempts);
    stats_out[9] = static_cast<double>(polish_rounds_tot);
    stats_out[10] = best_gap;
    stats_out[11] = static_cast<double>(max_supp_seen);
    return certified ? 0 : 1;
}

}  // extern "C"
