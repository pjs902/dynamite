// Matrix-Free Compact-A + Incremental Working-Set Exact-KKT NNLS Engine
//
// Solves the exact same convex QP as DYNAMITE's NNLS (ridge_lambda or pearson_kl_mrad):
//   min_{w >= 0, sum(w) = M}  0.5 * ||A w - b||_2^2 + 0.5 * sum_j d_raw[j] * w[j]^2
// WITHOUT EVER forming or factoring the 45,000 x 45,000 Gram matrix!
//
// Architecture:
//   1. Single-pass streaming loader for orblib{,box}_pm_hist.dat -> CompactPMBlock
//      (~7.1 GB float32 values + 250 MB 16-byte bounding-box records; tube orbits
//      mirrored on-the-fly with zero extra memory; unit-stride transposed (nv1, nv0)
//      layout for pure AVX-512 FMA SpMV).
//   2. Compact orbit-major CSC storage for all non-PM rows (intrinsic mass, projected
//      mass, LOSVD/GH sets; ~0.8-1.2 GB).
//   3. Exact float64 matrix-free SpMV (y = A @ w over sparse w, g = A^T @ r over all
//      orbits, L3-resident 3.5 MB residual).
//   4. Phase 1: Fast diagonally-preconditioned matrix-free first-order warm-start
//      (SPG-BB / FISTA-restart / GPCG) to identify the active face S.
//   5. Phase 2: Exact-KKT incremental working-set primal-dual active-set polish:
//      - Builds G_SS = A_S^T A_S ONLY on active orbits |S| << p using aperture-batched
//        active-orbit MKL cblas_dsyrk / cblas_dgemm;
//      - Incrementally updates G_SS across rounds (only computing S_keep x S_add);
//      - Unit-diagonal Cholesky (LAPACKE_dpotrf/dpotrs) + exact matrix-free iterative
//        refinement against A;
//      - Cauchy-interlacing backtracking on rank-deficient bulk adds;
//      - Certified by exact float64 _kkt_gap_bounds in chi2 units (gap_sc <= tol).

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_MKL
#include <mkl.h>
#endif

namespace {

inline double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

inline uint64_t hash_support(const std::vector<int32_t>& S) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t idx : S) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(idx));
        h *= 1099511628211ULL;
    }
    h ^= static_cast<uint64_t>(S.size()) << 32;
    return h;
}

#ifndef USE_MKL
// Minimal fallbacks for local macOS unit tests (small problems)
static void fallback_dsyrk_upper_trans(int n, int k, const double* A, int lda, double* C, int ldc) {
    // C = A^T A, A is (k x n) col-major (lda >= k), C is (n x n) col-major upper
    for (int j = 0; j < n; ++j) {
        const double* aj = A + (size_t)j * lda;
        double* cj = C + (size_t)j * ldc;
        for (int i = 0; i <= j; ++i) {
            const double* ai = A + (size_t)i * lda;
            double s = 0.0;
            for (int r = 0; r < k; ++r) s += ai[r] * aj[r];
            cj[i] = s;
        }
    }
}

static void fallback_dgemm_trans_notrans(
    int m, int n, int k, const double* A, int lda, const double* B, int ldb, double* C, int ldc
) {
    // C (m x n) = A^T (m x k) * B (k x n), all col-major
    for (int j = 0; j < n; ++j) {
        const double* bj = B + (size_t)j * ldb;
        double* cj = C + (size_t)j * ldc;
        for (int i = 0; i < m; ++i) {
            const double* ai = A + (size_t)i * lda;
            double s = 0.0;
            for (int r = 0; r < k; ++r) s += ai[r] * bj[r];
            cj[i] = s;
        }
    }
}

static int fallback_dpotrf_upper(int n, double* A) {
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
    for (int j = 0; j < n; ++j) {
        double s = b[j];
        const double* Uj = U + (size_t)j * n;
        for (int i = 0; i < j; ++i) s -= Uj[i] * b[i];
        b[j] = s / Uj[j];
    }
    for (int j = n - 1; j >= 0; --j) {
        double xj = b[j] / U[j + (size_t)j * n];
        b[j] = xj;
        const double* Uj = U + (size_t)j * n;
        for (int i = 0; i < j; ++i) b[i] -= Uj[i] * xj;
    }
}

static int fallback_dpstrf_upper(int n, double* A, int* piv, int* rank_out, double tol) {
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

static void fallback_ssyrk_upper_trans(int n, int k, const float* A, int lda, float* C, int ldc) {
    for (int j = 0; j < n; ++j) {
        const float* aj = A + (size_t)j * lda;
        float* cj = C + (size_t)j * ldc;
        for (int i = 0; i <= j; ++i) {
            const float* ai = A + (size_t)i * lda;
            float s = 0.0f;
            for (int r = 0; r < k; ++r) s += ai[r] * aj[r];
            cj[i] = s;
        }
    }
}

static void fallback_sgemm_trans_notrans(int m, int n, int k, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
    for (int j = 0; j < n; ++j) {
        const float* bj = B + (size_t)j * ldb;
        float* cj = C + (size_t)j * ldc;
        for (int i = 0; i < m; ++i) {
            const float* ai = A + (size_t)i * lda;
            float s = 0.0f;
            for (int r = 0; r < k; ++r) s += ai[r] * bj[r];
            cj[i] = s;
        }
    }
}
#endif

// Compact 16-byte bounding-box record for one non-empty (orbit, aperture) PM histogram.
struct PMRec {
    uint64_t val_off;   // offset into float32 vals[] (Fortran column-major len0 x len1)
    uint16_t ap_slot;   // aperture index in PM file (0..n_ap_file-1)
    uint8_t r0;         // ivmin0 + centre0
    uint8_t c0;         // ivmin1 + centre1
    uint8_t len0;       // i_max0 - i_min0 + 1
    uint8_t len1;       // i_max1 - i_min1 + 1
    uint16_t pad;
};

struct CompactPMFile {
    int64_t n_orbs = 0;
    std::vector<uint64_t> orb_ptr;  // length n_orbs + 1
    std::vector<PMRec> recs;        // sorted by ap_slot within each orbit
    std::vector<float> vals;        // float32 histogram entries
};

// Orbit-major exact float64 CSC block (values ALREADY multiplied by inv_e[row]).
struct CompactCSC {
    int64_t n_rows = 0;
    int64_t n_cols = 0;
    std::vector<uint64_t> col_ptr;  // length n_cols + 1
    std::vector<int32_t> row_idx;   // sorted ascending within each column
    std::vector<double> vals;
    std::vector<double> b;          // length n_rows (con / econ)
    std::vector<uint8_t> is_mass;   // length n_rows (1 for intrinsic/projected mass, 0 for kin)
};

// Streaming buffered reader for Fortran unformatted PM histogram files.
struct StreamReader {
    int fd = -1;
    std::vector<uint8_t> buf;
    size_t pos = 0;
    size_t len = 0;
    bool eof = false;

    explicit StreamReader(const char* path, size_t chunk_bytes = 64u << 20) : buf(chunk_bytes) {
        fd = open(path, O_RDONLY);
#ifdef POSIX_FADV_SEQUENTIAL
        if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    }
    ~StreamReader() {
        if (fd >= 0) close(fd);
    }

    bool ensure(size_t need) {
        if (len - pos >= need) return true;
        size_t rem = len - pos;
        if (rem > 0 && pos > 0) std::memmove(buf.data(), buf.data() + pos, rem);
        pos = 0;
        len = rem;
        while (len < need) {
            ssize_t r = read(fd, buf.data() + len, buf.size() - len);
            if (r <= 0) {
                eof = true;
                return false;
            }
            len += static_cast<size_t>(r);
        }
        return true;
    }

    bool read_bytes(void* dst, size_t n) {
        uint8_t* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (pos < len) {
                size_t take = std::min(n, len - pos);
                std::memcpy(out, buf.data() + pos, take);
                out += take;
                pos += take;
                n -= take;
            } else {
                if (n >= buf.size()) {
                    ssize_t r = read(fd, out, n);
                    if (r <= 0) return false;
                    out += r;
                    n -= static_cast<size_t>(r);
                } else {
                    if (!ensure(1)) return false;
                }
            }
        }
        return true;
    }
};

// Fast 2-pass mmap + 16-core OpenMP loader for orblib{,box}_pm_hist.dat.
// Pass 1 (~0.2s): walk only record headers to compute exact byte offsets and counts per orbit.
// Pass 2 (~1.5s on 16 cores): parallel double->float conversion, PMRec fill, and projected mass sum.
int load_pm_file_streaming(
    const char* path,
    int64_t n_orbs,
    int64_t n_ap_file,
    const int32_t* ap_centre0,
    const int32_t* ap_centre1,
    const int32_t* ap_row_base,  // < 0 means aperture excluded from PM rows
    CompactPMFile& out,
    float* prj_mass_out          // optional (n_orbs x n_ap_file) float32, row-major
) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return -2;
    }
    size_t file_bytes = static_cast<size_t>(st.st_size);
    if (file_bytes == 0) {
        close(fd);
        return -3;
    }
    const uint8_t* base = static_cast<const uint8_t*>(mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    if (base == MAP_FAILED) return -4;
    madvise(const_cast<uint8_t*>(base), file_bytes, MADV_SEQUENTIAL);

    // Pass 1: header walk (touches only 28 bytes per record, skips nb payload bytes).
    std::vector<uint64_t> orb_byte_off(static_cast<size_t>(n_orbs) + 1, 0);
    std::vector<uint64_t> orb_rec_off(static_cast<size_t>(n_orbs) + 1, 0);
    std::vector<uint64_t> orb_val_off(static_cast<size_t>(n_orbs) + 1, 0);

    size_t pos = 0;
    uint64_t tot_recs = 0, tot_vals = 0;
    for (int64_t o = 0; o < n_orbs; ++o) {
        orb_byte_off[o] = pos;
        orb_rec_off[o] = tot_recs;
        orb_val_off[o] = tot_vals;
        for (int64_t a = 0; a < n_ap_file; ++a) {
            if (pos + 24 > file_bytes) {
                munmap(const_cast<uint8_t*>(base), file_bytes);
                return -5;
            }
            const int32_t* hdr = reinterpret_cast<const int32_t*>(base + pos);
            if (hdr[0] != 16 || hdr[5] != 16) {
                munmap(const_cast<uint8_t*>(base), file_bytes);
                return -8;
            }
            int32_t i_min0 = hdr[1], i_min1 = hdr[2], i_max0 = hdr[3], i_max1 = hdr[4];
            pos += 24;
            if (i_min0 <= i_max0 && i_min1 <= i_max1) {
                if (pos + 4 > file_bytes) {
                    munmap(const_cast<uint8_t*>(base), file_bytes);
                    return -6;
                }
                int32_t nb = *reinterpret_cast<const int32_t*>(base + pos);
                int64_t len0 = static_cast<int64_t>(i_max0 - i_min0 + 1);
                int64_t len1 = static_cast<int64_t>(i_max1 - i_min1 + 1);
                int64_t cnt = len0 * len1;
                if (nb < 0 || (static_cast<int64_t>(nb) != cnt * 8 && static_cast<int64_t>(nb) != cnt * 4) ||
                    pos + 8 + static_cast<size_t>(nb) > file_bytes) {
                    munmap(const_cast<uint8_t*>(base), file_bytes);
                    return -7;
                }
                int64_t r0_chk = static_cast<int64_t>(i_min0) + ap_centre0[a];
                int64_t c0_chk = static_cast<int64_t>(i_min1) + ap_centre1[a];
                int64_t max_nv0 = 2 * static_cast<int64_t>(ap_centre0[a]) + 1;
                int64_t max_nv1 = 2 * static_cast<int64_t>(ap_centre1[a]) + 1;
                if (r0_chk < 0 || c0_chk < 0 || r0_chk + len0 > max_nv0 || c0_chk + len1 > max_nv1 ||
                    len0 > 255 || len1 > 255) {
                    munmap(const_cast<uint8_t*>(base), file_bytes);
                    return -9;
                }
                int64_t nv = cnt;
                if (ap_row_base[a] >= 0 && nv > 0) {
                    tot_recs++;
                    tot_vals += static_cast<uint64_t>(nv);
                }
                pos += 8 + static_cast<size_t>(nb);
            }
        }
    }
    orb_byte_off[n_orbs] = pos;
    orb_rec_off[n_orbs] = tot_recs;
    orb_val_off[n_orbs] = tot_vals;

    out.n_orbs = n_orbs;
    out.orb_ptr = std::move(orb_rec_off);
    out.recs.resize(tot_recs);
    out.vals.resize(tot_vals);

    // Pass 2: 16-core OpenMP parallel parse + self-describing float64/float32 -> float conversion!
#pragma omp parallel for schedule(dynamic, 32)
    for (int64_t o = 0; o < n_orbs; ++o) {
        size_t p = orb_byte_off[o];
        uint64_t rpos = out.orb_ptr[o];
        uint64_t vpos = orb_val_off[o];
        float* prj_o = prj_mass_out ? (prj_mass_out + static_cast<size_t>(o) * n_ap_file) : nullptr;
        for (int64_t a = 0; a < n_ap_file; ++a) {
            const int32_t* hdr = reinterpret_cast<const int32_t*>(base + p);
            int32_t i_min0 = hdr[1], i_min1 = hdr[2], i_max0 = hdr[3], i_max1 = hdr[4];
            p += 24;
            if (i_min0 <= i_max0 && i_min1 <= i_max1) {
                int32_t nb = *reinterpret_cast<const int32_t*>(base + p);
                int64_t len0 = static_cast<int64_t>(i_max0 - i_min0 + 1);
                int64_t len1 = static_cast<int64_t>(i_max1 - i_min1 + 1);
                int64_t nv = len0 * len1;
                bool is_f32 = (static_cast<int64_t>(nb) == nv * 4);
                const uint8_t* payload = base + p + 4;
                p += 8 + static_cast<size_t>(nb);

                if (ap_row_base[a] >= 0 && nv > 0) {
                    float* dst = out.vals.data() + vpos;
                    double psum_d = 0.0;
                    if (is_f32) {
                        const float* src_f = reinterpret_cast<const float*>(payload);
                        for (int64_t i = 0; i < nv; ++i) {
                            float fv = src_f[i];
                            dst[i] = fv;
                            psum_d += static_cast<double>(fv);
                        }
                    } else {
                        const double* src_d = reinterpret_cast<const double*>(payload);
                        for (int64_t i = 0; i < nv; ++i) {
                            float fv = static_cast<float>(src_d[i]);
                            dst[i] = fv;
                            psum_d += static_cast<double>(fv);
                        }
                    }
                    if (prj_o) prj_o[a] = static_cast<float>(psum_d);
                    PMRec& rec = out.recs[rpos++];
                    rec.val_off = vpos;
                    rec.ap_slot = static_cast<uint16_t>(a);
                    rec.r0 = static_cast<uint8_t>(i_min0 + ap_centre0[a]);
                    rec.c0 = static_cast<uint8_t>(i_min1 + ap_centre1[a]);
                    rec.len0 = static_cast<uint8_t>(len0);
                    rec.len1 = static_cast<uint8_t>(len1);
                    rec.pad = 0;
                    vpos += static_cast<uint64_t>(nv);
                } else if (prj_o) {
                    double psum_d = 0.0;
                    if (is_f32) {
                        const float* src_f = reinterpret_cast<const float*>(payload);
                        for (int64_t i = 0; i < nv; ++i) psum_d += static_cast<double>(src_f[i]);
                    } else {
                        const double* src_d = reinterpret_cast<const double*>(payload);
                        for (int64_t i = 0; i < nv; ++i) psum_d += static_cast<double>(static_cast<float>(src_d[i]));
                    }
                    prj_o[a] = static_cast<float>(psum_d);
                }
            } else {
                if (prj_o) prj_o[a] = 0.0f;
            }
        }
    }

    munmap(const_cast<uint8_t*>(base), file_bytes);
    return 0;
}

// Safeguarded Newton projection onto weighted simplex {u >= 0, a^T u = m}.
void project_weighted_simplex(
    const double* __restrict__ v,
    const double* __restrict__ a,
    double m,
    int64_t p,
    double* __restrict__ out
) {
    double t_hi = -std::numeric_limits<double>::infinity();
    double t_lo = std::numeric_limits<double>::infinity();
    double a2_sum = 0.0, av_sum = 0.0;
    for (int64_t j = 0; j < p; ++j) {
        double aj = a[j];
        double r = v[j] / aj;
        if (r > t_hi) t_hi = r;
        if (r < t_lo) t_lo = r;
        a2_sum += aj * aj;
        av_sum += aj * v[j];
    }
    double tau_lin = (av_sum - m) / a2_sum;
    if (tau_lin <= t_lo) {
        for (int64_t j = 0; j < p; ++j) out[j] = std::max(v[j] - tau_lin * a[j], 0.0);
        return;
    }

    double lo = t_lo - (m / a2_sum) * 2.0 - 1.0;
    double hi = t_hi;
    double tau = std::max(lo, std::min(hi, tau_lin));
    for (int it = 0; it < 64; ++it) {
        double phi = 0.0, dphi = 0.0;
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
        if (err > 0.0) lo = tau;
        else hi = tau;
        if (hi - lo <= 1e-15 * (1.0 + std::abs(tau))) break;
        double tau_new = (dphi < 0.0) ? (tau - err / dphi) : 0.5 * (lo + hi);
        if (!(tau_new > lo && tau_new < hi)) tau_new = 0.5 * (lo + hi);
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
    if (sum_au > 0.0 && std::abs(sum_au - m) > 1e-15 * m) {
        double scale = m / sum_au;
        for (int64_t j = 0; j < p; ++j) out[j] *= scale;
    }
}

struct ApBatch {
    int32_t a0;         // first ap_slot in batch
    int32_t a1;         // exclusive end ap_slot
    int32_t n_rows;     // total cells in [a0, a1)
    std::vector<int32_t> ap_local_off;  // offset inside batch for each ap in [a0, a1), -1 if excluded
};

// Separable 2D CDF-spline velocity regridding matrices for velocity_scaling_factor != 1.0
// (or mismatched orblib vs data PM velocity grids): Y' = Rx @ Y @ Ry^T, column-major.
struct PMRebinSpec {
    int32_t d0 = 0, s0 = 0;  // rx is (d0 x s0) col-major: rx(i, u) = rx_cm[u * d0 + i]
    int32_t d1 = 0, s1 = 0;  // ry is (d1 x s1) col-major: ry(j, v) = ry_cm[v * d1 + j]
    std::vector<double> rx_cm;
    std::vector<double> ry_cm;
    std::vector<float> rx_cm_f32;
    std::vector<float> ry_cm_f32;
};

}  // namespace

struct CompactProblem {
    int64_t n_tube = 0;
    int64_t n_box = 0;
    int64_t n_orbs = 0;     // 2*n_tube + n_box (if mirror) else n_tube + n_box
    int64_t n_unique = 0;   // n_tube + n_box
    int mirror = 1;

    // PM data (stored in transposed (c * nv0 + r) order per aperture for unit-stride AVX-512)
    int64_t n_ap_file = 0;
    int64_t n_pm_rows = 0;
    int64_t n_pm_src_rows = 0;
    std::vector<int32_t> ap_nv0, ap_nv1, ap_row_base;
    std::vector<int32_t> ap_src_nv0, ap_src_nv1, ap_src_row_base;
    std::vector<int32_t> ap_rebin_id;  // length n_ap_file; -1 => identity
    std::vector<PMRebinSpec> pm_rebin_specs;
    bool has_pm_rebin = false;
    std::vector<double> inv_e_pm_T;  // length n_pm_rows
    std::vector<float> inv_e_pm_f32_norm;  // per-aperture unit-max normalized float32 inv_e (for fast f32 discovery!)
    std::vector<double> ap_scale_f64;      // length n_ap_file: max |inv_e_pm_T| per aperture
    std::vector<double> b_pm_T;      // length n_pm_rows (con / econ)
    CompactPMFile tube_pm;
    CompactPMFile box_pm;
    std::vector<ApBatch> pm_batches;

    // Non-PM blocks (already scaled by inv_e)
    CompactCSC sym_csc;   // n_unique cols (intrinsic + projected mass; tube duplicated identically)
    CompactCSC asym_csc;  // n_orbs cols (LOSVD / GH sets)

    // Precomputed exact column norms^2, cross-term v = A^T b, and b_sq_sum
    std::vector<double> diag_A;  // diag(A^T A), length n_orbs
    std::vector<double> v_A;     // A^T b, length n_orbs
    double b_sq_sum = 0.0;
    double b_max = 0.0;

    // Persistent thread-local SpMV workspace buffers (eliminates per-SpMV 200 MB mmap/munmap!)
    mutable int ws_nthreads = 0;
    mutable std::vector<std::vector<double>> ws_loc_fwd;
    mutable std::vector<std::vector<double>> ws_loc_rev;
    mutable std::vector<std::vector<double>> ws_loc_sym;
    mutable std::vector<std::vector<double>> ws_loc_asym;
    mutable std::vector<double> ws_rs_T;
    mutable std::vector<double> ws_rs_rev;

    // Fine-grained sub-Gram profiling accumulators (reset at start of each mf_solve_nnls)
    mutable double prof_pm_big_s = 0.0;
    mutable double prof_pm_small_s = 0.0;
    mutable double prof_csc_s = 0.0;
    mutable double prof_flops_pm = 0.0;
    mutable int64_t prof_n_big = 0;
    mutable int64_t prof_n_small = 0;
    mutable int64_t prof_max_ka = 0;

    void ensure_spmv_ws() const {
        int nt = 1;
#ifdef _OPENMP
        nt = omp_get_max_threads();
#endif
        if (ws_nthreads == nt &&
            static_cast<int64_t>(ws_rs_T.size()) == n_pm_src_rows &&
            (sym_csc.n_rows == 0 || (!ws_loc_sym.empty() && static_cast<int64_t>(ws_loc_sym[0].size()) == sym_csc.n_rows)) &&
            (asym_csc.n_rows == 0 || (!ws_loc_asym.empty() && static_cast<int64_t>(ws_loc_asym[0].size()) == asym_csc.n_rows))) {
            return;
        }
        ws_nthreads = nt;
        ws_loc_fwd.assign(nt, std::vector<double>(n_pm_src_rows, 0.0));
        if (mirror) ws_loc_rev.assign(nt, std::vector<double>(n_pm_src_rows, 0.0));
        else ws_loc_rev.clear();
        ws_loc_sym.assign(nt, std::vector<double>(sym_csc.n_rows, 0.0));
        ws_loc_asym.assign(nt, std::vector<double>(asym_csc.n_rows, 0.0));
        ws_rs_T.resize(n_pm_src_rows);
        if (mirror) ws_rs_rev.resize(n_pm_src_rows);
        else ws_rs_rev.clear();
    }

    // Prepare ws_rs_T (and ws_rs_rev if mirrored) from r_pm_T, applying adjoint rebin Rx^T @ (inv_e * r) @ Ry when needed.
    void prepare_pm_adjoint_vectors(const double* __restrict__ r_pm_T) const {
#pragma omp parallel for schedule(static)
        for (int64_t a = 0; a < n_ap_file; ++a) {
            int32_t dst_base = ap_row_base[a];
            if (dst_base < 0) continue;
            int32_t src_base = ap_src_row_base[a];
            int32_t rid = ap_rebin_id[a];
            if (rid < 0) {
                int32_t nc = ap_nv0[a] * ap_nv1[a];
                for (int32_t i = 0; i < nc; ++i) {
                    double val = r_pm_T[dst_base + i] * inv_e_pm_T[dst_base + i];
                    ws_rs_T[src_base + i] = val;
                    if (mirror) ws_rs_rev[src_base + (nc - 1 - i)] = val;
                }
            } else {
                const PMRebinSpec& sp = pm_rebin_specs[rid];
                const int32_t s0 = sp.s0, s1 = sp.s1, d0 = sp.d0, d1 = sp.d1;
                const int32_t d_nc = d0 * d1, s_nc = s0 * s1;
                double Q_stack[4096], U_stack[4096];
                std::vector<double> Q_heap, U_heap;
                double* Q = (d_nc <= 4096) ? Q_stack : (Q_heap.resize(static_cast<size_t>(d_nc)), Q_heap.data());
                const int32_t u_sz = s0 * d1;
                double* U = (u_sz <= 4096) ? U_stack : (U_heap.resize(static_cast<size_t>(u_sz)), U_heap.data());
                for (int32_t idx = 0; idx < d_nc; ++idx) {
                    Q[idx] = r_pm_T[dst_base + idx] * inv_e_pm_T[dst_base + idx];
                }
                // U (s0 x d1) = Rx^T (s0 x d0) @ Q (d0 x d1)
                for (int32_t j = 0; j < d1; ++j) {
                    const double* Q_col = Q + static_cast<size_t>(j) * d0;
                    double* U_col = U + static_cast<size_t>(j) * s0;
                    for (int32_t u = 0; u < s0; ++u) {
                        const double* rx_u = sp.rx_cm.data() + static_cast<size_t>(u) * d0;
                        double acc = 0.0;
                        for (int32_t i = 0; i < d0; ++i) acc += rx_u[i] * Q_col[i];
                        U_col[u] = acc;
                    }
                }
                // P (s0 x s1) = U (s0 x d1) @ Ry (d1 x s1)
                for (int32_t v = 0; v < s1; ++v) {
                    const double* ry_v = sp.ry_cm.data() + static_cast<size_t>(v) * d1;
                    for (int32_t u = 0; u < s0; ++u) {
                        double acc = 0.0;
                        for (int32_t j = 0; j < d1; ++j) acc += U[static_cast<size_t>(j) * s0 + u] * ry_v[j];
                        int32_t idx = v * s0 + u;
                        ws_rs_T[src_base + idx] = acc;
                        if (mirror) ws_rs_rev[src_base + (s_nc - 1 - idx)] = acc;
                    }
                }
            }
        }
    }

    // Helper: build aperture batches of <= 5000 rows for cache-friendly BLAS-3 G_SS assembly
    void build_pm_batches(int32_t max_rows_per_batch = 4500) {
        pm_batches.clear();
        int32_t a = 0;
        while (a < n_ap_file) {
            ApBatch bt;
            bt.a0 = a;
            int32_t r = 0;
            while (a < n_ap_file) {
                int32_t cells = (ap_row_base[a] >= 0) ? (ap_nv0[a] * ap_nv1[a]) : 0;
                if (r > 0 && r + cells > max_rows_per_batch) break;
                bt.ap_local_off.push_back((ap_row_base[a] >= 0) ? r : -1);
                r += cells;
                a++;
            }
            bt.a1 = a;
            bt.n_rows = r;
            if (bt.n_rows > 0) pm_batches.push_back(std::move(bt));
        }
    }

    // Exact float64 forward SpMV: y = A @ w (skips zero entries of w!).
    void matvec_A(
        const double* __restrict__ w,
        double* __restrict__ y_pm_T,
        double* __restrict__ y_sym,
        double* __restrict__ y_asym
    ) const {
        ensure_spmv_ws();
        const int nthreads = ws_nthreads;
        // 1. PM part: parallel across threads with persistent zero-alloc thread-local buffers
        if (n_pm_rows > 0) {
            std::memset(y_pm_T, 0, static_cast<size_t>(n_pm_rows) * sizeof(double));
            std::vector<int32_t> act_tube;
            std::vector<int32_t> act_box;
            act_tube.reserve(static_cast<size_t>(n_tube / 4));
            act_box.reserve(static_cast<size_t>(n_box / 4));
            if (mirror) {
                for (int64_t o = 0; o < n_tube; ++o) {
                    if (w[2 * o] != 0.0 || w[2 * o + 1] != 0.0) act_tube.push_back(static_cast<int32_t>(o));
                }
            } else {
                for (int64_t o = 0; o < n_tube; ++o) {
                    if (w[o] != 0.0) act_tube.push_back(static_cast<int32_t>(o));
                }
            }
            const int64_t box_off = mirror ? (2 * n_tube) : n_tube;
            for (int64_t o = 0; o < n_box; ++o) {
                if (w[box_off + o] != 0.0) act_box.push_back(static_cast<int32_t>(o));
            }

            if (!act_tube.empty() || !act_box.empty()) {
                const int32_t* nv0 = ap_src_nv0.data();
                const int32_t* rbase = ap_src_row_base.data();

#pragma omp parallel
                {
                    int tid = 0;
#ifdef _OPENMP
                    tid = omp_get_thread_num();
#endif
                    double* __restrict__ yf = ws_loc_fwd[tid].data();
                    double* __restrict__ yr = mirror ? ws_loc_rev[tid].data() : nullptr;
                    std::memset(yf, 0, static_cast<size_t>(n_pm_src_rows) * sizeof(double));
                    if (mirror) std::memset(yr, 0, static_cast<size_t>(n_pm_src_rows) * sizeof(double));

                    const uint64_t* t_ptr = tube_pm.orb_ptr.data();
                    const PMRec* t_recs = tube_pm.recs.data();
                    const float* t_vals = tube_pm.vals.data();

#pragma omp for schedule(dynamic, 32) nowait
                    for (size_t idx_t = 0; idx_t < act_tube.size(); ++idx_t) {
                        int64_t o = act_tube[idx_t];
                        double w0 = mirror ? w[2 * o] : w[o];
                        double w1 = mirror ? w[2 * o + 1] : 0.0;
                        for (uint64_t k = t_ptr[o]; k < t_ptr[o + 1]; ++k) {
                            const PMRec& rec = t_recs[k];
                            int32_t ap = rec.ap_slot;
                            int32_t base = rbase[ap];
                            int32_t n0 = nv0[ap];
                            const float* v = t_vals + rec.val_off;
                            if (w0 != 0.0 && w1 != 0.0) {
                                for (int i1 = 0; i1 < rec.len1; ++i1) {
                                    int32_t off = base + (rec.c0 + i1) * n0 + rec.r0;
                                    const float* vc = v + i1 * rec.len0;
                                    double* __restrict__ df = yf + off;
                                    double* __restrict__ dr = yr + off;
                                    for (int i0 = 0; i0 < rec.len0; ++i0) {
                                        double val = static_cast<double>(vc[i0]);
                                        df[i0] += w0 * val;
                                        dr[i0] += w1 * val;
                                    }
                                }
                            } else if (w0 != 0.0) {
                                for (int i1 = 0; i1 < rec.len1; ++i1) {
                                    int32_t off = base + (rec.c0 + i1) * n0 + rec.r0;
                                    const float* vc = v + i1 * rec.len0;
                                    double* __restrict__ df = yf + off;
                                    for (int i0 = 0; i0 < rec.len0; ++i0) df[i0] += w0 * static_cast<double>(vc[i0]);
                                }
                            } else {
                                for (int i1 = 0; i1 < rec.len1; ++i1) {
                                    int32_t off = base + (rec.c0 + i1) * n0 + rec.r0;
                                    const float* vc = v + i1 * rec.len0;
                                    double* __restrict__ dr = yr + off;
                                    for (int i0 = 0; i0 < rec.len0; ++i0) dr[i0] += w1 * static_cast<double>(vc[i0]);
                                }
                            }
                        }
                    }

                    const uint64_t* b_ptr = box_pm.orb_ptr.data();
                    const PMRec* b_recs = box_pm.recs.data();
                    const float* b_vals = box_pm.vals.data();

#pragma omp for schedule(dynamic, 32)
                    for (size_t idx_b = 0; idx_b < act_box.size(); ++idx_b) {
                        int64_t o = act_box[idx_b];
                        double wb = w[box_off + o];
                        for (uint64_t k = b_ptr[o]; k < b_ptr[o + 1]; ++k) {
                            const PMRec& rec = b_recs[k];
                            int32_t ap = rec.ap_slot;
                            int32_t base = rbase[ap];
                            int32_t n0 = nv0[ap];
                            const float* v = b_vals + rec.val_off;
                            for (int i1 = 0; i1 < rec.len1; ++i1) {
                                int32_t off = base + (rec.c0 + i1) * n0 + rec.r0;
                                const float* vc = v + i1 * rec.len0;
                                double* __restrict__ df = yf + off;
                                for (int i0 = 0; i0 < rec.len0; ++i0) df[i0] += wb * static_cast<double>(vc[i0]);
                            }
                        }
                    }
                }

                // Parallel reduction over apertures: fold ws_loc_fwd + reversed ws_loc_rev, apply optional Rx @ Z @ Ry^T, and scale by inv_e_pm_T
#pragma omp parallel for schedule(static)
                for (int64_t a = 0; a < n_ap_file; ++a) {
                    int32_t dst_base = ap_row_base[a];
                    if (dst_base < 0) continue;
                    int32_t src_base = ap_src_row_base[a];
                    int32_t rid = ap_rebin_id[a];
                    if (rid < 0) {
                        int32_t nc = ap_nv0[a] * ap_nv1[a];
                        for (int32_t i = 0; i < nc; ++i) {
                            double s = 0.0;
                            int32_t idx_f = src_base + i;
                            int32_t idx_r = src_base + (nc - 1 - i);
                            for (int t = 0; t < nthreads; ++t) s += ws_loc_fwd[t][idx_f];
                            if (mirror) {
                                for (int t = 0; t < nthreads; ++t) s += ws_loc_rev[t][idx_r];
                            }
                            y_pm_T[dst_base + i] = s * inv_e_pm_T[dst_base + i];
                        }
                    } else {
                        const PMRebinSpec& sp = pm_rebin_specs[rid];
                        const int32_t s0 = sp.s0, s1 = sp.s1, d0 = sp.d0, d1 = sp.d1;
                        const int32_t s_nc = s0 * s1, t_sz = d0 * s1, d_nc = d0 * d1;
                        double Z_stack[4096], T_stack[4096];
                        std::vector<double> Z_heap, T_heap;
                        double* Z = (s_nc <= 4096) ? Z_stack : (Z_heap.resize(static_cast<size_t>(s_nc)), Z_heap.data());
                        double* T = (t_sz <= 4096) ? T_stack : (T_heap.resize(static_cast<size_t>(t_sz)), T_heap.data());
                        for (int32_t i = 0; i < s_nc; ++i) {
                            double s = 0.0;
                            int32_t idx_f = src_base + i;
                            int32_t idx_r = src_base + (s_nc - 1 - i);
                            for (int t = 0; t < nthreads; ++t) s += ws_loc_fwd[t][idx_f];
                            if (mirror) {
                                for (int t = 0; t < nthreads; ++t) s += ws_loc_rev[t][idx_r];
                            }
                            Z[i] = s;
                        }
                        std::memset(T, 0, static_cast<size_t>(t_sz) * sizeof(double));
                        for (int32_t v = 0; v < s1; ++v) {
                            double* T_col = T + static_cast<size_t>(v) * d0;
                            const double* Z_col = Z + static_cast<size_t>(v) * s0;
                            for (int32_t u = 0; u < s0; ++u) {
                                double zuv = Z_col[u];
                                if (zuv == 0.0) continue;
                                const double* rx_u = sp.rx_cm.data() + static_cast<size_t>(u) * d0;
                                for (int32_t i = 0; i < d0; ++i) T_col[i] += zuv * rx_u[i];
                            }
                        }
                        double* y_ap = y_pm_T + dst_base;
                        std::memset(y_ap, 0, static_cast<size_t>(d_nc) * sizeof(double));
                        for (int32_t v = 0; v < s1; ++v) {
                            const double* T_col = T + static_cast<size_t>(v) * d0;
                            const double* ry_v = sp.ry_cm.data() + static_cast<size_t>(v) * d1;
                            for (int32_t j = 0; j < d1; ++j) {
                                double rjv = ry_v[j];
                                if (rjv == 0.0) continue;
                                double* y_col = y_ap + static_cast<size_t>(j) * d0;
                                for (int32_t i = 0; i < d0; ++i) y_col[i] += rjv * T_col[i];
                            }
                        }
                        const double* ie_ap = inv_e_pm_T.data() + dst_base;
                        for (int32_t idx = 0; idx < d_nc; ++idx) y_ap[idx] *= ie_ap[idx];
                    }
                }
            }
        }

        // 2. Symmetric CSC block (intrinsic + projected mass: tube 2*o and 2*o+1 share column o)
        if (sym_csc.n_rows > 0) {
            std::vector<double> w_u(n_unique, 0.0);
            if (mirror) {
                for (int64_t o = 0; o < n_tube; ++o) w_u[o] = w[2 * o] + w[2 * o + 1];
                for (int64_t o = 0; o < n_box; ++o) w_u[n_tube + o] = w[2 * n_tube + o];
            } else {
                for (int64_t o = 0; o < n_unique; ++o) w_u[o] = w[o];
            }
#pragma omp parallel
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                double* __restrict__ yl = ws_loc_sym[tid].data();
                std::memset(yl, 0, static_cast<size_t>(sym_csc.n_rows) * sizeof(double));
#pragma omp for schedule(dynamic, 64)
                for (int64_t c = 0; c < n_unique; ++c) {
                    double wc = w_u[c];
                    if (wc == 0.0) continue;
                    uint64_t p0 = sym_csc.col_ptr[c], p1 = sym_csc.col_ptr[c + 1];
                    const int32_t* ri = sym_csc.row_idx.data();
                    const double* vv = sym_csc.vals.data();
                    for (uint64_t p = p0; p < p1; ++p) yl[ri[p]] += wc * vv[p];
                }
            }
#pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < sym_csc.n_rows; ++r) {
                double s = 0.0;
                for (int t = 0; t < nthreads; ++t) s += ws_loc_sym[t][r];
                y_sym[r] = s;
            }
        }

        // 3. Asymmetric CSC block (LOSVD / GH sets)
        if (asym_csc.n_rows > 0) {
#pragma omp parallel
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                double* __restrict__ yl = ws_loc_asym[tid].data();
                std::memset(yl, 0, static_cast<size_t>(asym_csc.n_rows) * sizeof(double));
#pragma omp for schedule(dynamic, 64)
                for (int64_t c = 0; c < n_orbs; ++c) {
                    double wc = w[c];
                    if (wc == 0.0) continue;
                    uint64_t p0 = asym_csc.col_ptr[c], p1 = asym_csc.col_ptr[c + 1];
                    const int32_t* ri = asym_csc.row_idx.data();
                    const double* vv = asym_csc.vals.data();
                    for (uint64_t p = p0; p < p1; ++p) yl[ri[p]] += wc * vv[p];
                }
            }
#pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < asym_csc.n_rows; ++r) {
                double s = 0.0;
                for (int t = 0; t < nthreads; ++t) s += ws_loc_asym[t][r];
                y_asym[r] = s;
            }
        }
    }

    // Exact float64 adjoint SpMV: g = A^T @ r over ALL n_orbs (zero locks, 100% unit-stride AVX-512!).
    void matvec_AT(
        const double* __restrict__ r_pm_T,
        const double* __restrict__ r_sym,
        const double* __restrict__ r_asym,
        double* __restrict__ g
    ) const {
        ensure_spmv_ws();
        std::memset(g, 0, static_cast<size_t>(n_orbs) * sizeof(double));
        const int64_t box_off = mirror ? (2 * n_tube) : n_tube;

        // 1. PM part: pre-scale r_pm_T by inv_e_pm_T, apply optional adjoint rebin, AND build reversed vector!
        if (n_pm_rows > 0) {
            prepare_pm_adjoint_vectors(r_pm_T);

            const double* __restrict__ rf = ws_rs_T.data();
            const double* __restrict__ rr = mirror ? ws_rs_rev.data() : nullptr;
            const int32_t* nv0 = ap_src_nv0.data();
            const int32_t* rbase = ap_src_row_base.data();

            // Tube orbits: compute BOTH g[2*o] and g[2*o+1] in ONE sequential memory pass!
            const uint64_t* t_ptr = tube_pm.orb_ptr.data();
            const PMRec* t_recs = tube_pm.recs.data();
            const float* t_vals = tube_pm.vals.data();

#pragma omp parallel for schedule(dynamic, 32)
            for (int64_t o = 0; o < n_tube; ++o) {
                double g0 = 0.0, g1 = 0.0;
                for (uint64_t k = t_ptr[o]; k < t_ptr[o + 1]; ++k) {
                    const PMRec& rec = t_recs[k];
                    int32_t ap = rec.ap_slot;
                    int32_t base = rbase[ap];
                    int32_t n0 = nv0[ap];
                    const float* v = t_vals + rec.val_off;
                    if (mirror) {
                        for (int i1 = 0; i1 < rec.len1; ++i1) {
                            int32_t off = base + (rec.c0 + i1) * n0 + rec.r0;
                            const float* __restrict__ vc = v + i1 * rec.len0;
                            const double* __restrict__ pf = rf + off;
                            const double* __restrict__ pr = rr + off;
                            for (int i0 = 0; i0 < rec.len0; ++i0) {
                                double val = static_cast<double>(vc[i0]);
                                g0 += val * pf[i0];
                                g1 += val * pr[i0];
                            }
                        }
                    } else {
                        for (int i1 = 0; i1 < rec.len1; ++i1) {
                            int32_t off = base + (rec.c0 + i1) * n0 + rec.r0;
                            const float* __restrict__ vc = v + i1 * rec.len0;
                            const double* __restrict__ pf = rf + off;
                            for (int i0 = 0; i0 < rec.len0; ++i0) g0 += static_cast<double>(vc[i0]) * pf[i0];
                        }
                    }
                }
                if (mirror) {
                    g[2 * o] += g0;
                    g[2 * o + 1] += g1;
                } else {
                    g[o] += g0;
                }
            }

            // Box orbits
            const uint64_t* b_ptr = box_pm.orb_ptr.data();
            const PMRec* b_recs = box_pm.recs.data();
            const float* b_vals = box_pm.vals.data();

#pragma omp parallel for schedule(dynamic, 32)
            for (int64_t o = 0; o < n_box; ++o) {
                double gb = 0.0;
                for (uint64_t k = b_ptr[o]; k < b_ptr[o + 1]; ++k) {
                    const PMRec& rec = b_recs[k];
                    int32_t ap = rec.ap_slot;
                    int32_t base = rbase[ap];
                    int32_t n0 = nv0[ap];
                    const float* v = b_vals + rec.val_off;
                    for (int i1 = 0; i1 < rec.len1; ++i1) {
                        int32_t off = base + (rec.c0 + i1) * n0 + rec.r0;
                        const float* __restrict__ vc = v + i1 * rec.len0;
                        const double* __restrict__ pf = rf + off;
                        for (int i0 = 0; i0 < rec.len0; ++i0) gb += static_cast<double>(vc[i0]) * pf[i0];
                    }
                }
                g[box_off + o] += gb;
            }
        }

        // 2. Symmetric CSC block
        if (sym_csc.n_rows > 0) {
            const int32_t* ri = sym_csc.row_idx.data();
            const double* vv = sym_csc.vals.data();
#pragma omp parallel for schedule(dynamic, 64)
            for (int64_t c = 0; c < n_unique; ++c) {
                double s = 0.0;
                for (uint64_t p = sym_csc.col_ptr[c]; p < sym_csc.col_ptr[c + 1]; ++p) {
                    s += vv[p] * r_sym[ri[p]];
                }
                if (mirror && c < n_tube) {
                    g[2 * c] += s;
                    g[2 * c + 1] += s;
                } else if (mirror) {
                    g[2 * n_tube + (c - n_tube)] += s;
                } else {
                    g[c] += s;
                }
            }
        }

        // 3. Asymmetric CSC block
        if (asym_csc.n_rows > 0) {
            const int32_t* ri = asym_csc.row_idx.data();
            const double* vv = asym_csc.vals.data();
#pragma omp parallel for schedule(dynamic, 64)
            for (int64_t c = 0; c < n_orbs; ++c) {
                double s = 0.0;
                for (uint64_t p = asym_csc.col_ptr[c]; p < asym_csc.col_ptr[c + 1]; ++p) {
                    s += vv[p] * r_asym[ri[p]];
                }
                g[c] += s;
            }
        }
    }

    // Exact float64 restricted adjoint SpMV: g_sub[i] = (A^T r)[sub_orbs[i]] for i=0..k-1!
    // Reads ONLY k/45000 (~10%) of PM + CSC with 1 single OpenMP loop (~25ms vs 350ms full 45k!).
    void matvec_AT_subset(
        const double* __restrict__ r_pm_T,
        const double* __restrict__ r_sym,
        const double* __restrict__ r_asym,
        const std::vector<int32_t>& sub_orbs,
        double* __restrict__ g_sub
    ) const {
        ensure_spmv_ws();
        const int64_t k = static_cast<int64_t>(sub_orbs.size());
        if (k == 0) return;
        const int64_t box_off = mirror ? (2 * n_tube) : n_tube;

        if (n_pm_rows > 0) {
            prepare_pm_adjoint_vectors(r_pm_T);
        }

        const double* __restrict__ rf = (n_pm_rows > 0) ? ws_rs_T.data() : nullptr;
        const double* __restrict__ rr = (n_pm_rows > 0 && mirror) ? ws_rs_rev.data() : nullptr;
        const int32_t* nv0 = ap_src_nv0.data();
        const int32_t* rbase = ap_src_row_base.data();
        const int32_t* s_ri = sym_csc.row_idx.data();
        const double* s_vv = sym_csc.vals.data();
        const int32_t* a_ri = asym_csc.row_idx.data();
        const double* a_vv = asym_csc.vals.data();

#pragma omp parallel for schedule(dynamic, 32)
        for (int64_t idx = 0; idx < k; ++idx) {
            int32_t orb = sub_orbs[idx];
            bool is_box = (orb >= box_off);
            bool is_flip = (!is_box && mirror && (orb & 1));
            int64_t u_orb = is_box ? (orb - box_off) : (mirror ? (orb >> 1) : orb);
            double acc = 0.0;

            if (n_pm_rows > 0) {
                const CompactPMFile& pm = is_box ? box_pm : tube_pm;
                const PMRec* recs = pm.recs.data();
                const float* vals = pm.vals.data();
                const double* __restrict__ r_ptr = is_flip ? rr : rf;
                for (uint64_t r = pm.orb_ptr[u_orb]; r < pm.orb_ptr[u_orb + 1]; ++r) {
                    const PMRec& rec = recs[r];
                    int32_t ap = rec.ap_slot;
                    int32_t base = rbase[ap];
                    int32_t n0 = nv0[ap];
                    const float* v = vals + rec.val_off;
                    for (int i1 = 0; i1 < rec.len1; ++i1) {
                        int32_t off = base + (rec.c0 + i1) * n0 + rec.r0;
                        const float* __restrict__ vc = v + i1 * rec.len0;
                        const double* __restrict__ pr = r_ptr + off;
                        for (int i0 = 0; i0 < rec.len0; ++i0) acc += static_cast<double>(vc[i0]) * pr[i0];
                    }
                }
            }
            if (sym_csc.n_rows > 0) {
                int64_t c_sym = is_box ? (n_tube + u_orb) : u_orb;
                for (uint64_t p = sym_csc.col_ptr[c_sym]; p < sym_csc.col_ptr[c_sym + 1]; ++p) {
                    acc += s_vv[p] * r_sym[s_ri[p]];
                }
            }
            if (asym_csc.n_rows > 0) {
                for (uint64_t p = asym_csc.col_ptr[orb]; p < asym_csc.col_ptr[orb + 1]; ++p) {
                    acc += a_vv[p] * r_asym[a_ri[p]];
                }
            }
            g_sub[idx] = acc;
        }
    }

    // Precompute exact diag(A^T A), v = A^T b, b_sq_sum, b_max.
    void precompute_diag_and_v() {
        diag_A.assign(n_orbs, 0.0);
        v_A.assign(n_orbs, 0.0);
        b_sq_sum = 0.0;
        b_max = 0.0;

        for (double bv : b_pm_T) {
            b_sq_sum += bv * bv;
            if (std::abs(bv) > b_max) b_max = std::abs(bv);
        }
        for (double bv : sym_csc.b) {
            b_sq_sum += bv * bv;
            if (std::abs(bv) > b_max) b_max = std::abs(bv);
        }
        for (double bv : asym_csc.b) {
            b_sq_sum += bv * bv;
            if (std::abs(bv) > b_max) b_max = std::abs(bv);
        }

        // v_A = A^T b
        matvec_AT(b_pm_T.data(), sym_csc.b.data(), asym_csc.b.data(), v_A.data());

        // diag(A^T A) + per-aperture normalized float32 inv_e for ~500 GF/s mixed-precision support discovery!
        const int64_t box_off = mirror ? (2 * n_tube) : n_tube;
        if (n_pm_rows > 0) {
            inv_e_pm_f32_norm.assign(static_cast<size_t>(n_pm_rows), 0.0f);
            ap_scale_f64.assign(static_cast<size_t>(n_ap_file), 1.0);
#pragma omp parallel for schedule(static)
            for (int64_t a = 0; a < n_ap_file; ++a) {
                int32_t base = ap_row_base[a];
                if (base < 0) continue;
                int32_t nc = ap_nv0[a] * ap_nv1[a];
                double mx = 0.0;
                for (int32_t i = 0; i < nc; ++i) mx = std::max(mx, std::abs(inv_e_pm_T[base + i]));
                double sc = (mx > 0.0) ? mx : 1.0;
                ap_scale_f64[a] = sc;
                double inv_sc = 1.0 / sc;
                for (int32_t i = 0; i < nc; ++i) inv_e_pm_f32_norm[base + i] = static_cast<float>(inv_e_pm_T[base + i] * inv_sc);
            }
            if (!has_pm_rebin) {
                std::vector<double> inv_e2(n_pm_rows);
                std::vector<double> inv_e2_rev;
                if (mirror) inv_e2_rev.resize(n_pm_rows);
#pragma omp parallel for schedule(static)
                for (int64_t a = 0; a < n_ap_file; ++a) {
                    int32_t base = ap_row_base[a];
                    if (base < 0) continue;
                    int32_t nc = ap_nv0[a] * ap_nv1[a];
                    for (int32_t i = 0; i < nc; ++i) {
                        double e2 = inv_e_pm_T[base + i] * inv_e_pm_T[base + i];
                        inv_e2[base + i] = e2;
                        if (mirror) inv_e2_rev[base + (nc - 1 - i)] = e2;
                    }
                }
                const int32_t* nv0 = ap_nv0.data();
                const int32_t* rbase = ap_row_base.data();

#pragma omp parallel for schedule(dynamic, 32)
                for (int64_t o = 0; o < n_tube; ++o) {
                    double d0 = 0.0, d1 = 0.0;
                    for (uint64_t k = tube_pm.orb_ptr[o]; k < tube_pm.orb_ptr[o + 1]; ++k) {
                        const PMRec& rec = tube_pm.recs[k];
                        int32_t ap = rec.ap_slot, base = rbase[ap], n0 = nv0[ap];
                        const float* v = tube_pm.vals.data() + rec.val_off;
                        for (int i1 = 0; i1 < rec.len1; ++i1) {
                            int32_t off = base + (rec.c0 + i1) * n0 + rec.r0;
                            const float* vc = v + i1 * rec.len0;
                            for (int i0 = 0; i0 < rec.len0; ++i0) {
                                double val2 = static_cast<double>(vc[i0]) * static_cast<double>(vc[i0]);
                                d0 += val2 * inv_e2[off + i0];
                                if (mirror) d1 += val2 * inv_e2_rev[off + i0];
                            }
                        }
                    }
                    if (mirror) {
                        diag_A[2 * o] += d0;
                        diag_A[2 * o + 1] += d1;
                    } else {
                        diag_A[o] += d0;
                    }
                }

#pragma omp parallel for schedule(dynamic, 32)
                for (int64_t o = 0; o < n_box; ++o) {
                    double db = 0.0;
                    for (uint64_t k = box_pm.orb_ptr[o]; k < box_pm.orb_ptr[o + 1]; ++k) {
                        const PMRec& rec = box_pm.recs[k];
                        int32_t ap = rec.ap_slot, base = rbase[ap], n0 = nv0[ap];
                        const float* v = box_pm.vals.data() + rec.val_off;
                        for (int i1 = 0; i1 < rec.len1; ++i1) {
                            int32_t off = base + (rec.c0 + i1) * n0 + rec.r0;
                            const float* vc = v + i1 * rec.len0;
                            for (int i0 = 0; i0 < rec.len0; ++i0) {
                                double val2 = static_cast<double>(vc[i0]) * static_cast<double>(vc[i0]);
                                db += val2 * inv_e2[off + i0];
                            }
                        }
                    }
                    diag_A[box_off + o] += db;
                }
            } else {
                int32_t max_nc = 1;
                for (int64_t a = 0; a < n_ap_file; ++a) {
                    if (ap_row_base[a] >= 0) max_nc = std::max(max_nc, ap_nv0[a] * ap_nv1[a]);
                }
#pragma omp parallel
                {
                    std::vector<double> col_buf(static_cast<size_t>(max_nc));
#pragma omp for schedule(dynamic, 32)
                    for (int64_t o = 0; o < n_tube; ++o) {
                        double d0 = 0.0, d1 = 0.0;
                        int32_t orb0 = static_cast<int32_t>(mirror ? (2 * o) : o);
                        int32_t orb1 = static_cast<int32_t>(2 * o + 1);
                        for (uint64_t k = tube_pm.orb_ptr[o]; k < tube_pm.orb_ptr[o + 1]; ++k) {
                            const PMRec& rec = tube_pm.recs[k];
                            int32_t ap = rec.ap_slot;
                            if (ap_row_base[ap] < 0) continue;
                            int32_t nc = ap_nv0[ap] * ap_nv1[ap];
                            std::memset(col_buf.data(), 0, static_cast<size_t>(nc) * sizeof(double));
                            scatter_single_pm_rec(orb0, rec, col_buf.data());
                            for (int32_t i = 0; i < nc; ++i) d0 += col_buf[i] * col_buf[i];
                            if (mirror) {
                                std::memset(col_buf.data(), 0, static_cast<size_t>(nc) * sizeof(double));
                                scatter_single_pm_rec(orb1, rec, col_buf.data());
                                for (int32_t i = 0; i < nc; ++i) d1 += col_buf[i] * col_buf[i];
                            }
                        }
                        if (mirror) {
                            diag_A[2 * o] += d0;
                            diag_A[2 * o + 1] += d1;
                        } else {
                            diag_A[o] += d0;
                        }
                    }
#pragma omp for schedule(dynamic, 32)
                    for (int64_t o = 0; o < n_box; ++o) {
                        double db = 0.0;
                        int32_t orbb = static_cast<int32_t>(box_off + o);
                        for (uint64_t k = box_pm.orb_ptr[o]; k < box_pm.orb_ptr[o + 1]; ++k) {
                            const PMRec& rec = box_pm.recs[k];
                            int32_t ap = rec.ap_slot;
                            if (ap_row_base[ap] < 0) continue;
                            int32_t nc = ap_nv0[ap] * ap_nv1[ap];
                            std::memset(col_buf.data(), 0, static_cast<size_t>(nc) * sizeof(double));
                            scatter_single_pm_rec(orbb, rec, col_buf.data());
                            for (int32_t i = 0; i < nc; ++i) db += col_buf[i] * col_buf[i];
                        }
                        diag_A[box_off + o] += db;
                    }
                }
            }
        }

        if (sym_csc.n_rows > 0) {
#pragma omp parallel for schedule(dynamic, 64)
            for (int64_t c = 0; c < n_unique; ++c) {
                double s = 0.0;
                for (uint64_t p = sym_csc.col_ptr[c]; p < sym_csc.col_ptr[c + 1]; ++p) {
                    double v = sym_csc.vals[p];
                    s += v * v;
                }
                if (mirror && c < n_tube) {
                    diag_A[2 * c] += s;
                    diag_A[2 * c + 1] += s;
                } else if (mirror) {
                    diag_A[2 * n_tube + (c - n_tube)] += s;
                } else {
                    diag_A[c] += s;
                }
            }
        }
        if (asym_csc.n_rows > 0) {
#pragma omp parallel for schedule(dynamic, 64)
            for (int64_t c = 0; c < n_orbs; ++c) {
                double s = 0.0;
                for (uint64_t p = asym_csc.col_ptr[c]; p < asym_csc.col_ptr[c + 1]; ++p) {
                    double v = asym_csc.vals[p];
                    s += v * v;
                }
                diag_A[c] += s;
            }
        }
    }

    // Helper: scatter one orbit column `orb` into dense column `dst` (length bt.n_rows) for PM batch `bt`.
    void scatter_pm_orbit_batch(
        int32_t orb,
        const ApBatch& bt,
        uint64_t& cursor,
        double* __restrict__ dst
    ) const {
        const int64_t box_off = mirror ? (2 * n_tube) : n_tube;
        const bool is_box = (orb >= box_off);
        const bool is_flip = (!is_box && mirror && (orb & 1));
        const int64_t u_orb = is_box ? (orb - box_off) : (mirror ? (orb >> 1) : orb);
        const CompactPMFile& pm = is_box ? box_pm : tube_pm;
        const uint64_t end_rec = pm.orb_ptr[u_orb + 1];
        const PMRec* recs = pm.recs.data();
        const float* vals = pm.vals.data();

        // Advance cursor to first record with ap_slot >= bt.a0
        while (cursor < end_rec && recs[cursor].ap_slot < bt.a0) cursor++;
        uint64_t k = cursor;
        while (k < end_rec && recs[k].ap_slot < bt.a1) {
            const PMRec& rec = recs[k];
            int32_t loc_off = bt.ap_local_off[rec.ap_slot - bt.a0];
            if (loc_off >= 0) {
                int32_t base_g = ap_row_base[rec.ap_slot];
                int32_t n0 = ap_nv0[rec.ap_slot];
                int32_t nc = n0 * ap_nv1[rec.ap_slot];
                const float* v = vals + rec.val_off;
                if (!is_flip) {
                    for (int i1 = 0; i1 < rec.len1; ++i1) {
                        int32_t in_ap = (rec.c0 + i1) * n0 + rec.r0;
                        const float* vc = v + i1 * rec.len0;
                        const double* ie = inv_e_pm_T.data() + base_g + in_ap;
                        double* d = dst + loc_off + in_ap;
                        for (int i0 = 0; i0 < rec.len0; ++i0) d[i0] = static_cast<double>(vc[i0]) * ie[i0];
                    }
                } else {
                    for (int i1 = 0; i1 < rec.len1; ++i1) {
                        int32_t in_ap = (rec.c0 + i1) * n0 + rec.r0;
                        const float* vc = v + i1 * rec.len0;
                        for (int i0 = 0; i0 < rec.len0; ++i0) {
                            int32_t rev_ap = (nc - 1) - (in_ap + i0);
                            dst[loc_off + rev_ap] = static_cast<double>(vc[i0]) * inv_e_pm_T[base_g + rev_ap];
                        }
                    }
                }
            }
            k++;
        }
        cursor = k;
    }

    // Check whether orbit `orb` has any PM record in batch `bt` (advancing cursor to bt.a0).
    bool has_pm_in_batch(int32_t orb, const ApBatch& bt, uint64_t& cursor) const {
        const int64_t box_off = mirror ? (2 * n_tube) : n_tube;
        const bool is_box = (orb >= box_off);
        const int64_t u_orb = is_box ? (orb - box_off) : (mirror ? (orb >> 1) : orb);
        const CompactPMFile& pm = is_box ? box_pm : tube_pm;
        const uint64_t end_rec = pm.orb_ptr[u_orb + 1];
        const PMRec* recs = pm.recs.data();
        while (cursor < end_rec && recs[cursor].ap_slot < bt.a0) cursor++;
        return (cursor < end_rec && recs[cursor].ap_slot < bt.a1);
    }

    // Scatter one single PMRec for orbit `orb` into zero-initialized column `dst` (length nc = nv0 * nv1).
    inline void scatter_single_pm_rec(int32_t orb, const PMRec& rec, double* __restrict__ dst) const {
        const int64_t box_off = mirror ? (2 * n_tube) : n_tube;
        const bool is_box = (orb >= box_off);
        const bool is_flip = (!is_box && mirror && (orb & 1));
        const CompactPMFile& pm = is_box ? box_pm : tube_pm;
        const int32_t ap = rec.ap_slot;
        const int32_t base_g = ap_row_base[ap];
        const int32_t rid = ap_rebin_id[ap];
        const float* v = pm.vals.data() + rec.val_off;
        if (rid < 0) {
            const int32_t n0 = ap_nv0[ap];
            const int32_t nc = n0 * ap_nv1[ap];
            if (!is_flip) {
                for (int i1 = 0; i1 < rec.len1; ++i1) {
                    int32_t in_ap = (rec.c0 + i1) * n0 + rec.r0;
                    const float* vc = v + i1 * rec.len0;
                    const double* ie = inv_e_pm_T.data() + base_g + in_ap;
                    double* d = dst + in_ap;
                    for (int i0 = 0; i0 < rec.len0; ++i0) d[i0] = static_cast<double>(vc[i0]) * ie[i0];
                }
            } else {
                for (int i1 = 0; i1 < rec.len1; ++i1) {
                    int32_t in_ap = (rec.c0 + i1) * n0 + rec.r0;
                    const float* vc = v + i1 * rec.len0;
                    for (int i0 = 0; i0 < rec.len0; ++i0) {
                        int32_t rev_ap = (nc - 1) - (in_ap + i0);
                        dst[rev_ap] = static_cast<double>(vc[i0]) * inv_e_pm_T[base_g + rev_ap];
                    }
                }
            }
        } else {
            const PMRebinSpec& sp = pm_rebin_specs[rid];
            const int32_t d0 = sp.d0, d1 = sp.d1, s0 = sp.s0, s1 = sp.s1;
            const int32_t d_nc = d0 * d1;
            const int32_t t_sz = d0 * rec.len1;
            double T_stack[4096];
            std::vector<double> T_heap;
            double* T = (t_sz <= 4096) ? T_stack : (T_heap.resize(static_cast<size_t>(t_sz)), T_heap.data());
            std::memset(T, 0, static_cast<size_t>(t_sz) * sizeof(double));
            for (int i1 = 0; i1 < rec.len1; ++i1) {
                const float* vc = v + i1 * rec.len0;
                double* T_col = T + static_cast<size_t>(i1) * d0;
                for (int i0 = 0; i0 < rec.len0; ++i0) {
                    double val = static_cast<double>(vc[i0]);
                    if (val == 0.0) continue;
                    int32_t u = is_flip ? (s0 - 1 - (rec.r0 + i0)) : (rec.r0 + i0);
                    const double* rx_u = sp.rx_cm.data() + static_cast<size_t>(u) * d0;
                    for (int32_t i = 0; i < d0; ++i) T_col[i] += val * rx_u[i];
                }
            }
            for (int i1 = 0; i1 < rec.len1; ++i1) {
                const double* T_col = T + static_cast<size_t>(i1) * d0;
                int32_t v_src = is_flip ? (s1 - 1 - (rec.c0 + i1)) : (rec.c0 + i1);
                const double* ry_v = sp.ry_cm.data() + static_cast<size_t>(v_src) * d1;
                for (int32_t j = 0; j < d1; ++j) {
                    double rjv = ry_v[j];
                    if (rjv == 0.0) continue;
                    double* d_col = dst + static_cast<size_t>(j) * d0;
                    for (int32_t i = 0; i < d0; ++i) d_col[i] += rjv * T_col[i];
                }
            }
            const double* ie = inv_e_pm_T.data() + base_g;
            for (int32_t idx = 0; idx < d_nc; ++idx) dst[idx] *= ie[idx];
        }
    }

    // Scatter one single PMRec into float32 column using per-aperture normalized inv_e (for ~500 GF/s ssyrk/sgemm!).
    inline void scatter_single_pm_rec_f32(int32_t orb, const PMRec& rec, float* __restrict__ dst) const {
        const int64_t box_off = mirror ? (2 * n_tube) : n_tube;
        const bool is_box = (orb >= box_off);
        const bool is_flip = (!is_box && mirror && (orb & 1));
        const CompactPMFile& pm = is_box ? box_pm : tube_pm;
        const int32_t ap = rec.ap_slot;
        const int32_t base_g = ap_row_base[ap];
        const int32_t rid = ap_rebin_id[ap];
        const float* v = pm.vals.data() + rec.val_off;
        if (rid < 0) {
            const int32_t n0 = ap_nv0[ap];
            const int32_t nc = n0 * ap_nv1[ap];
            if (!is_flip) {
                for (int i1 = 0; i1 < rec.len1; ++i1) {
                    int32_t in_ap = (rec.c0 + i1) * n0 + rec.r0;
                    const float* vc = v + i1 * rec.len0;
                    const float* ie = inv_e_pm_f32_norm.data() + base_g + in_ap;
                    float* d = dst + in_ap;
                    for (int i0 = 0; i0 < rec.len0; ++i0) d[i0] = vc[i0] * ie[i0];
                }
            } else {
                for (int i1 = 0; i1 < rec.len1; ++i1) {
                    int32_t in_ap = (rec.c0 + i1) * n0 + rec.r0;
                    const float* vc = v + i1 * rec.len0;
                    for (int i0 = 0; i0 < rec.len0; ++i0) {
                        int32_t rev_ap = (nc - 1) - (in_ap + i0);
                        dst[rev_ap] = vc[i0] * inv_e_pm_f32_norm[base_g + rev_ap];
                    }
                }
            }
        } else {
            const PMRebinSpec& sp = pm_rebin_specs[rid];
            const int32_t d0 = sp.d0, d1 = sp.d1, s0 = sp.s0, s1 = sp.s1;
            const int32_t d_nc = d0 * d1;
            const int32_t t_sz = d0 * rec.len1;
            float T_stack[4096];
            std::vector<float> T_heap;
            float* T = (t_sz <= 4096) ? T_stack : (T_heap.resize(static_cast<size_t>(t_sz)), T_heap.data());
            std::memset(T, 0, static_cast<size_t>(t_sz) * sizeof(float));
            for (int i1 = 0; i1 < rec.len1; ++i1) {
                const float* vc = v + i1 * rec.len0;
                float* T_col = T + static_cast<size_t>(i1) * d0;
                for (int i0 = 0; i0 < rec.len0; ++i0) {
                    float val = vc[i0];
                    if (val == 0.0f) continue;
                    int32_t u = is_flip ? (s0 - 1 - (rec.r0 + i0)) : (rec.r0 + i0);
                    const float* rx_u = sp.rx_cm_f32.data() + static_cast<size_t>(u) * d0;
                    for (int32_t i = 0; i < d0; ++i) T_col[i] += val * rx_u[i];
                }
            }
            for (int i1 = 0; i1 < rec.len1; ++i1) {
                const float* T_col = T + static_cast<size_t>(i1) * d0;
                int32_t v_src = is_flip ? (s1 - 1 - (rec.c0 + i1)) : (rec.c0 + i1);
                const float* ry_v = sp.ry_cm_f32.data() + static_cast<size_t>(v_src) * d1;
                for (int32_t j = 0; j < d1; ++j) {
                    float rjv = ry_v[j];
                    if (rjv == 0.0f) continue;
                    float* d_col = dst + static_cast<size_t>(j) * d0;
                    for (int32_t i = 0; i < d0; ++i) d_col[i] += rjv * T_col[i];
                }
            }
            const float* ie = inv_e_pm_f32_norm.data() + base_g;
            for (int32_t idx = 0; idx < d_nc; ++idx) dst[idx] *= ie[idx];
        }
    }

    // Compute upper triangle G_SS = A_S^T A_S (col-major k x k) directly from CompactProblem.
    // use_f32_pm=false: 100% exact float64 everywhere (used for final KKT certification!).
    // use_f32_pm=true:  fast ~500 GF/s float32 ssyrk for PM during support discovery (CSC stays exact f64!).
    void build_gram_full(const std::vector<int32_t>& S, std::vector<double>& G_out, bool use_f32_pm = false) const {
        const int64_t k = static_cast<int64_t>(S.size());
        G_out.assign(static_cast<size_t>(k) * static_cast<size_t>(k), 0.0);
        if (k == 0) return;

        // 1. PM contribution via Hybrid 2-Tier Dispatch
        if (n_pm_rows > 0) {
            const int64_t box_off = mirror ? (2 * n_tube) : n_tube;
            struct ApEntry { int32_t pos; uint32_t rec_idx; };
            std::vector<std::vector<ApEntry>> ap_list(static_cast<size_t>(n_ap_file));
            for (int64_t j = 0; j < k; ++j) {
                int32_t orb = S[j];
                bool is_box = (orb >= box_off);
                int64_t u_orb = is_box ? (orb - box_off) : (mirror ? (orb >> 1) : orb);
                const CompactPMFile& pm = is_box ? box_pm : tube_pm;
                uint64_t r0 = pm.orb_ptr[u_orb], r1 = pm.orb_ptr[u_orb + 1];
                const PMRec* recs = pm.recs.data();
                for (uint64_t r = r0; r < r1; ++r) {
                    int32_t ap = recs[r].ap_slot;
                    if (ap_row_base[ap] >= 0) ap_list[ap].push_back({static_cast<int32_t>(j), static_cast<uint32_t>(r)});
                }
            }
            std::vector<int32_t> big_aps, small_aps;
            big_aps.reserve(256);
            small_aps.reserve(static_cast<size_t>(n_ap_file));
            for (int64_t a = 0; a < n_ap_file; ++a) {
                int64_t ka = static_cast<int64_t>(ap_list[a].size());
                if (ka == 0) continue;
                int32_t nc = ap_nv0[a] * ap_nv1[a];
                prof_flops_pm += static_cast<double>(ka) * static_cast<double>(ka) * static_cast<double>(nc);
                if (ka > prof_max_ka) prof_max_ka = ka;
                if (!use_f32_pm && ka >= 2000 && nc >= 1000) big_aps.push_back(static_cast<int32_t>(a));
                else small_aps.push_back(static_cast<int32_t>(a));
            }
            prof_n_big += static_cast<int64_t>(big_aps.size());
            prof_n_small += static_cast<int64_t>(small_aps.size());

            // Tier 1: big_aps with full 16-thread MKL AVX512_E4 dsyrk
            if (!big_aps.empty()) {
                double tb0 = now_sec();
                std::vector<double> slab, G_sub;
                for (int32_t ap : big_aps) {
                    const auto& ents = ap_list[ap];
                    const int64_t ka = static_cast<int64_t>(ents.size());
                    const int32_t nc = ap_nv0[ap] * ap_nv1[ap];
                    size_t need = static_cast<size_t>(nc) * static_cast<size_t>(ka);
                    if (slab.size() < need) slab.resize(need);
#pragma omp parallel for schedule(dynamic, 32)
                    for (int64_t jj = 0; jj < ka; ++jj) {
                        double* col = slab.data() + static_cast<size_t>(jj) * nc;
                        std::memset(col, 0, static_cast<size_t>(nc) * sizeof(double));
                        int32_t orb = S[ents[jj].pos];
                        const CompactPMFile& pm = (orb >= box_off) ? box_pm : tube_pm;
                        scatter_single_pm_rec(orb, pm.recs[ents[jj].rec_idx], col);
                    }
                    size_t gneed = static_cast<size_t>(ka) * static_cast<size_t>(ka);
                    if (G_sub.size() < gneed) G_sub.resize(gneed);
#ifdef USE_MKL
                    cblas_dsyrk(
                        CblasColMajor, CblasUpper, CblasTrans,
                        static_cast<MKL_INT>(ka), static_cast<MKL_INT>(nc),
                        1.0, slab.data(), static_cast<MKL_INT>(nc),
                        0.0, G_sub.data(), static_cast<MKL_INT>(ka)
                    );
#else
                    fallback_dsyrk_upper_trans(static_cast<int>(ka), nc, slab.data(), nc, G_sub.data(), static_cast<int>(ka));
#endif
#pragma omp parallel for schedule(dynamic, 32)
                    for (int64_t jj = 0; jj < ka; ++jj) {
                        double* G_col = G_out.data() + static_cast<size_t>(ents[jj].pos) * k;
                        const double* S_col = G_sub.data() + static_cast<size_t>(jj) * ka;
                        for (int64_t ii = 0; ii <= jj; ++ii) G_col[ents[ii].pos] += S_col[ii];
                    }
                }
                prof_pm_big_s += now_sec() - tb0;
            }

            // Tier 2: small_aps sorted descending by flops, lock-free WAVE=64 outer-parallel (1t MKL)
            if (!small_aps.empty()) {
                double ts0 = now_sec();
                std::sort(small_aps.begin(), small_aps.end(), [&](int32_t a, int32_t b) {
                    int64_t wa = static_cast<int64_t>(ap_list[a].size());
                    int64_t wb = static_cast<int64_t>(ap_list[b].size());
                    return wa * wa * (ap_nv0[a] * ap_nv1[a]) > wb * wb * (ap_nv0[b] * ap_nv1[b]);
                });
                constexpr int WAVE = 128;
                const int64_t n_act_ap = static_cast<int64_t>(small_aps.size());
                std::vector<std::vector<double>> wave_G;
                std::vector<std::vector<float>> wave_Gf;
                if (use_f32_pm) wave_Gf.resize(WAVE);
                else wave_G.resize(WAVE);
                std::vector<std::vector<int32_t>> wave_inv(WAVE, std::vector<int32_t>(static_cast<size_t>(k), -1));

#pragma omp parallel
                {
#ifdef USE_MKL
                    mkl_set_num_threads_local(1);
#endif
                    std::vector<double> slab;
                    std::vector<float> slab_f;
                    for (int64_t w0 = 0; w0 < n_act_ap; w0 += WAVE) {
                        int w_cnt = static_cast<int>(std::min<int64_t>(WAVE, n_act_ap - w0));

#pragma omp for schedule(dynamic, 1)
                        for (int s = 0; s < w_cnt; ++s) {
                            int32_t ap = small_aps[w0 + s];
                            const auto& ents = ap_list[ap];
                            const int64_t ka = static_cast<int64_t>(ents.size());
                            const int32_t nc = ap_nv0[ap] * ap_nv1[ap];
                            auto& inv = wave_inv[s];
                            if (use_f32_pm) {
                                slab_f.assign(static_cast<size_t>(nc) * static_cast<size_t>(ka), 0.0f);
                                for (int64_t jj = 0; jj < ka; ++jj) {
                                    int32_t pos = ents[jj].pos;
                                    inv[pos] = static_cast<int32_t>(jj);
                                    int32_t orb = S[pos];
                                    const CompactPMFile& pm = (orb >= box_off) ? box_pm : tube_pm;
                                    scatter_single_pm_rec_f32(orb, pm.recs[ents[jj].rec_idx], slab_f.data() + static_cast<size_t>(jj) * nc);
                                }
                                wave_Gf[s].resize(static_cast<size_t>(ka) * static_cast<size_t>(ka));
#ifdef USE_MKL
                                cblas_ssyrk(
                                    CblasColMajor, CblasUpper, CblasTrans,
                                    static_cast<MKL_INT>(ka), static_cast<MKL_INT>(nc),
                                    1.0f, slab_f.data(), static_cast<MKL_INT>(nc),
                                    0.0f, wave_Gf[s].data(), static_cast<MKL_INT>(ka)
                                );
#else
                                fallback_ssyrk_upper_trans(static_cast<int>(ka), nc, slab_f.data(), nc, wave_Gf[s].data(), static_cast<int>(ka));
#endif
                            } else {
                                slab.assign(static_cast<size_t>(nc) * static_cast<size_t>(ka), 0.0);
                                for (int64_t jj = 0; jj < ka; ++jj) {
                                    int32_t pos = ents[jj].pos;
                                    inv[pos] = static_cast<int32_t>(jj);
                                    int32_t orb = S[pos];
                                    const CompactPMFile& pm = (orb >= box_off) ? box_pm : tube_pm;
                                    scatter_single_pm_rec(orb, pm.recs[ents[jj].rec_idx], slab.data() + static_cast<size_t>(jj) * nc);
                                }
                                wave_G[s].resize(static_cast<size_t>(ka) * static_cast<size_t>(ka));
#ifdef USE_MKL
                                cblas_dsyrk(
                                    CblasColMajor, CblasUpper, CblasTrans,
                                    static_cast<MKL_INT>(ka), static_cast<MKL_INT>(nc),
                                    1.0, slab.data(), static_cast<MKL_INT>(nc),
                                    0.0, wave_G[s].data(), static_cast<MKL_INT>(ka)
                                );
#else
                                fallback_dsyrk_upper_trans(static_cast<int>(ka), nc, slab.data(), nc, wave_G[s].data(), static_cast<int>(ka));
#endif
                            }
                        }

#pragma omp for schedule(dynamic, 32)
                        for (int64_t gj = 0; gj < k; ++gj) {
                            double* G_col = G_out.data() + static_cast<size_t>(gj) * k;
                            for (int s = 0; s < w_cnt; ++s) {
                                int32_t lj = wave_inv[s][gj];
                                if (lj < 0) continue;
                                int32_t ap = small_aps[w0 + s];
                                const auto& ents = ap_list[ap];
                                const int64_t ka = static_cast<int64_t>(ents.size());
                                if (use_f32_pm) {
                                    double sc2 = ap_scale_f64[ap] * ap_scale_f64[ap];
                                    const float* S_col = wave_Gf[s].data() + static_cast<size_t>(lj) * ka;
                                    for (int32_t li = 0; li <= lj; ++li) G_col[ents[li].pos] += sc2 * static_cast<double>(S_col[li]);
                                } else {
                                    const double* S_col = wave_G[s].data() + static_cast<size_t>(lj) * ka;
                                    for (int32_t li = 0; li <= lj; ++li) G_col[ents[li].pos] += S_col[li];
                                }
                            }
                        }

#pragma omp for schedule(static)
                        for (int s = 0; s < w_cnt; ++s) {
                            auto& inv = wave_inv[s];
                            for (const auto& e : ap_list[small_aps[w0 + s]]) inv[e.pos] = -1;
                        }
                    }
#ifdef USE_MKL
                    mkl_set_num_threads_local(0);
#endif
                }
                prof_pm_small_s += now_sec() - ts0;
            }
        }

        // 2. Misc CSC blocks via row-chunked BLAS-3 dsyrk (CHUNK = 2048 for 4x fewer barriers!)
        double tc0 = now_sec();
        auto add_csc_gram = [&](const CompactCSC& csc, bool is_sym) {
            if (csc.n_rows == 0) return;
            constexpr int64_t CHUNK = 2048;
            const int64_t box_off = mirror ? (2 * n_tube) : n_tube;
            std::vector<uint64_t> cur(k);
            std::vector<int64_t> col_id(k);
            for (int64_t j = 0; j < k; ++j) {
                int32_t orb = S[j];
                if (is_sym) {
                    col_id[j] = (orb >= box_off) ? (n_tube + (orb - box_off)) : (mirror ? (orb >> 1) : orb);
                } else {
                    col_id[j] = orb;
                }
                cur[j] = csc.col_ptr[col_id[j]];
            }
            std::vector<double> slab, G_sub;
            std::vector<int32_t> act_pos;
            act_pos.reserve(k);

            for (int64_t r0 = 0; r0 < csc.n_rows; r0 += CHUNK) {
                int64_t r1 = std::min(r0 + CHUNK, csc.n_rows);
                int64_t m = r1 - r0;
                act_pos.clear();
                for (int64_t j = 0; j < k; ++j) {
                    uint64_t endp = csc.col_ptr[col_id[j] + 1];
                    while (cur[j] < endp && csc.row_idx[cur[j]] < r0) cur[j]++;
                    if (cur[j] < endp && csc.row_idx[cur[j]] < r1) act_pos.push_back(static_cast<int32_t>(j));
                }
                int64_t ka = static_cast<int64_t>(act_pos.size());
                if (ka == 0) continue;

                size_t need = static_cast<size_t>(m) * static_cast<size_t>(ka);
                if (slab.size() < need) slab.resize(need);
#pragma omp parallel for schedule(dynamic, 32)
                for (int64_t jj = 0; jj < ka; ++jj) {
                    int32_t pos = act_pos[jj];
                    uint64_t p = cur[pos], endp = csc.col_ptr[col_id[pos] + 1];
                    double* d = slab.data() + static_cast<size_t>(jj) * m;
                    std::memset(d, 0, static_cast<size_t>(m) * sizeof(double));
                    while (p < endp && csc.row_idx[p] < r1) {
                        d[csc.row_idx[p] - r0] = csc.vals[p];
                        p++;
                    }
                    cur[pos] = p;
                }
                size_t gneed = static_cast<size_t>(ka) * static_cast<size_t>(ka);
                if (G_sub.size() < gneed) G_sub.resize(gneed);
#ifdef USE_MKL
                cblas_dsyrk(
                    CblasColMajor, CblasUpper, CblasTrans,
                    static_cast<MKL_INT>(ka), static_cast<MKL_INT>(m),
                    1.0, slab.data(), static_cast<MKL_INT>(m),
                    0.0, G_sub.data(), static_cast<MKL_INT>(ka)
                );
#else
                fallback_dsyrk_upper_trans(static_cast<int>(ka), static_cast<int>(m), slab.data(), static_cast<int>(m), G_sub.data(), static_cast<int>(ka));
#endif
#pragma omp parallel for schedule(dynamic, 32)
                for (int64_t jj = 0; jj < ka; ++jj) {
                    int64_t gj = act_pos[jj];
                    double* G_col = G_out.data() + static_cast<size_t>(gj) * k;
                    const double* S_col = G_sub.data() + static_cast<size_t>(jj) * ka;
                    for (int64_t ii = 0; ii <= jj; ++ii) G_col[act_pos[ii]] += S_col[ii];
                }
            }
        };

        add_csc_gram(sym_csc, true);
        add_csc_gram(asym_csc, false);
        prof_csc_s += now_sec() - tc0;
    }

    // Incremental Gram update: given previous (S_prev, G_prev upper-tri), compute exact
    // upper-tri G_next for sorted S_next by copying S_keep x S_keep and computing ONLY
    // S_keep x S_add (dgemm) and S_add x S_add (dsyrk)!
    void update_gram_incremental(
        const std::vector<int32_t>& S_prev,
        const std::vector<double>& G_prev,
        const std::vector<int32_t>& S_next,
        std::vector<double>& G_next,
        bool use_f32_pm = false
    ) const {
        const int64_t kn = static_cast<int64_t>(S_next.size());
        const int64_t kp = static_cast<int64_t>(S_prev.size());
        if (kp == 0 || kn == 0) {
            build_gram_full(S_next, G_next, use_f32_pm);
            return;
        }

        // Map S_prev orbits -> old positions
        std::unordered_map<int32_t, int32_t> old_pos_map;
        old_pos_map.reserve(kp * 2);
        for (int64_t i = 0; i < kp; ++i) old_pos_map[S_prev[i]] = static_cast<int32_t>(i);

        std::vector<int32_t> keep_new_pos, keep_old_pos, add_new_pos;
        std::vector<int32_t> S_keep, S_add;
        keep_new_pos.reserve(kn);
        keep_old_pos.reserve(kn);
        S_keep.reserve(kn);
        for (int64_t i = 0; i < kn; ++i) {
            auto it = old_pos_map.find(S_next[i]);
            if (it != old_pos_map.end()) {
                keep_new_pos.push_back(static_cast<int32_t>(i));
                keep_old_pos.push_back(it->second);
                S_keep.push_back(S_next[i]);
            } else {
                add_new_pos.push_back(static_cast<int32_t>(i));
                S_add.push_back(S_next[i]);
            }
        }

        const int64_t k_keep = static_cast<int64_t>(S_keep.size());
        const int64_t k_add = static_cast<int64_t>(S_add.size());
        // Always reuse S_keep (NEVER discard already-computed Gram blocks)!
        if (k_keep == 0) {
            build_gram_full(S_next, G_next, use_f32_pm);
            return;
        }

        G_next.assign(static_cast<size_t>(kn) * static_cast<size_t>(kn), 0.0);

        // 1. Copy kept upper triangle from G_prev (keep_old_pos is strictly increasing because both S_prev and S_next are sorted!)
#pragma omp parallel for schedule(dynamic, 32)
        for (int64_t jj = 0; jj < k_keep; ++jj) {
            int64_t nj = keep_new_pos[jj];
            int64_t oj = keep_old_pos[jj];
            double* dst_col = G_next.data() + static_cast<size_t>(nj) * kn;
            const double* src_col = G_prev.data() + static_cast<size_t>(oj) * kp;
            for (int64_t ii = 0; ii <= jj; ++ii) {
                dst_col[keep_new_pos[ii]] = src_col[keep_old_pos[ii]];
            }
        }
        if (k_add == 0) return;

        // 2. Compute cross block G_cross = A_keep^T A_add (k_keep x k_add) and diag block G_diag = A_add^T A_add (k_add x k_add)
        std::vector<double> G_cross, G_diag;
        compute_gram_blocks(S_keep, S_add, G_cross, G_diag, use_f32_pm);

        // 3. Scatter G_diag and G_cross into the upper triangle of G_next!
        for (int64_t jj = 0; jj < k_add; ++jj) {
            int64_t nj = add_new_pos[jj];
            double* dst_col = G_next.data() + static_cast<size_t>(nj) * kn;
            const double* D_col = G_diag.data() + static_cast<size_t>(jj) * k_add;
            for (int64_t ii = 0; ii <= jj; ++ii) dst_col[add_new_pos[ii]] = D_col[ii];
        }
        for (int64_t jj = 0; jj < k_add; ++jj) {
            int64_t nj = add_new_pos[jj];
            const double* C_col = G_cross.data() + static_cast<size_t>(jj) * k_keep;
            for (int64_t ii = 0; ii < k_keep; ++ii) {
                int64_t ni = keep_new_pos[ii];
                if (ni <= nj) {
                    G_next[ni + static_cast<size_t>(nj) * kn] = C_col[ii];
                } else {
                    G_next[nj + static_cast<size_t>(ni) * kn] = C_col[ii];
                }
            }
        }
    }

    // Compute exact cross block G_cross = A_keep^T A_add (k_keep x k_add) and upper-tri
    // diag block G_diag = A_add^T A_add (k_add x k_add) directly from compact sparse A.
    void compute_gram_blocks(
        const std::vector<int32_t>& S_keep,
        const std::vector<int32_t>& S_add,
        std::vector<double>& G_cross,
        std::vector<double>& G_diag,
        bool use_f32_pm = false
    ) const {
        const int64_t k_keep = static_cast<int64_t>(S_keep.size());
        const int64_t k_add = static_cast<int64_t>(S_add.size());
        G_cross.assign(static_cast<size_t>(k_keep) * static_cast<size_t>(k_add), 0.0);
        G_diag.assign(static_cast<size_t>(k_add) * static_cast<size_t>(k_add), 0.0);
        if (k_add == 0) return;

        const int64_t box_off = mirror ? (2 * n_tube) : n_tube;
        if (n_pm_rows > 0) {
            struct ApEntry { int32_t pos; uint32_t rec_idx; };
            std::vector<std::vector<ApEntry>> ap_a(static_cast<size_t>(n_ap_file));
            std::vector<std::vector<ApEntry>> ap_k(static_cast<size_t>(n_ap_file));
            for (int64_t j = 0; j < k_add; ++j) {
                int32_t orb = S_add[j];
                bool is_box = (orb >= box_off);
                int64_t u_orb = is_box ? (orb - box_off) : (mirror ? (orb >> 1) : orb);
                const CompactPMFile& pm = is_box ? box_pm : tube_pm;
                for (uint64_t r = pm.orb_ptr[u_orb]; r < pm.orb_ptr[u_orb + 1]; ++r) {
                    int32_t ap = pm.recs[r].ap_slot;
                    if (ap_row_base[ap] >= 0) ap_a[ap].push_back({static_cast<int32_t>(j), static_cast<uint32_t>(r)});
                }
            }
            std::vector<int32_t> active_aps;
            active_aps.reserve(static_cast<size_t>(n_ap_file));
            std::vector<uint8_t> ap_needed(static_cast<size_t>(n_ap_file), 0);
            for (int64_t a = 0; a < n_ap_file; ++a) {
                if (!ap_a[a].empty()) { active_aps.push_back(static_cast<int32_t>(a)); ap_needed[a] = 1; }
            }
            for (int64_t j = 0; j < k_keep; ++j) {
                int32_t orb = S_keep[j];
                bool is_box = (orb >= box_off);
                int64_t u_orb = is_box ? (orb - box_off) : (mirror ? (orb >> 1) : orb);
                const CompactPMFile& pm = is_box ? box_pm : tube_pm;
                for (uint64_t r = pm.orb_ptr[u_orb]; r < pm.orb_ptr[u_orb + 1]; ++r) {
                    int32_t ap = pm.recs[r].ap_slot;
                    if (ap_needed[ap]) ap_k[ap].push_back({static_cast<int32_t>(j), static_cast<uint32_t>(r)});
                }
            }

            std::vector<int32_t> big_aps, small_aps;
            big_aps.reserve(256);
            small_aps.reserve(static_cast<size_t>(n_ap_file));
            for (int32_t ap : active_aps) {
                int64_t ka = static_cast<int64_t>(ap_a[ap].size());
                int64_t kk = static_cast<int64_t>(ap_k[ap].size());
                int32_t nc = ap_nv0[ap] * ap_nv1[ap];
                prof_flops_pm += (static_cast<double>(ka) * static_cast<double>(ka) + 2.0 * static_cast<double>(ka) * static_cast<double>(kk)) * static_cast<double>(nc);
                if (ka + kk > prof_max_ka) prof_max_ka = ka + kk;
                if (!use_f32_pm && ka >= 1500 && (ka + kk) >= 3000 && nc >= 1000) big_aps.push_back(ap);
                else small_aps.push_back(ap);
            }
            prof_n_big += static_cast<int64_t>(big_aps.size());
            prof_n_small += static_cast<int64_t>(small_aps.size());

            // Tier 1: big_aps with full 16-thread MKL AVX512_E4 dsyrk/dgemm
            if (!big_aps.empty()) {
                double tb0 = now_sec();
                std::vector<double> slab_a, slab_k, sub_d, sub_c;
                for (int32_t ap : big_aps) {
                    const auto& ea = ap_a[ap];
                    const auto& ek = ap_k[ap];
                    const int64_t ka = static_cast<int64_t>(ea.size());
                    const int64_t kk = static_cast<int64_t>(ek.size());
                    const int32_t nc = ap_nv0[ap] * ap_nv1[ap];

                    size_t na_need = static_cast<size_t>(nc) * static_cast<size_t>(ka);
                    if (slab_a.size() < na_need) slab_a.resize(na_need);
#pragma omp parallel for schedule(dynamic, 16)
                    for (int64_t jj = 0; jj < ka; ++jj) {
                        double* col = slab_a.data() + static_cast<size_t>(jj) * nc;
                        std::memset(col, 0, static_cast<size_t>(nc) * sizeof(double));
                        int32_t orb = S_add[ea[jj].pos];
                        const CompactPMFile& pm = (orb >= box_off) ? box_pm : tube_pm;
                        scatter_single_pm_rec(orb, pm.recs[ea[jj].rec_idx], col);
                    }
                    size_t dneed = static_cast<size_t>(ka) * static_cast<size_t>(ka);
                    if (sub_d.size() < dneed) sub_d.resize(dneed);
#ifdef USE_MKL
                    cblas_dsyrk(
                        CblasColMajor, CblasUpper, CblasTrans,
                        static_cast<MKL_INT>(ka), static_cast<MKL_INT>(nc),
                        1.0, slab_a.data(), static_cast<MKL_INT>(nc),
                        0.0, sub_d.data(), static_cast<MKL_INT>(ka)
                    );
#else
                    fallback_dsyrk_upper_trans(static_cast<int>(ka), nc, slab_a.data(), nc, sub_d.data(), static_cast<int>(ka));
#endif
#pragma omp parallel for schedule(dynamic, 16)
                    for (int64_t jj = 0; jj < ka; ++jj) {
                        double* D_col = G_diag.data() + static_cast<size_t>(ea[jj].pos) * k_add;
                        const double* SD = sub_d.data() + static_cast<size_t>(jj) * ka;
                        for (int64_t ii = 0; ii <= jj; ++ii) D_col[ea[ii].pos] += SD[ii];
                    }

                    if (kk > 0) {
                        size_t nk_need = static_cast<size_t>(nc) * static_cast<size_t>(kk);
                        if (slab_k.size() < nk_need) slab_k.resize(nk_need);
#pragma omp parallel for schedule(dynamic, 32)
                        for (int64_t jj = 0; jj < kk; ++jj) {
                            double* col = slab_k.data() + static_cast<size_t>(jj) * nc;
                            std::memset(col, 0, static_cast<size_t>(nc) * sizeof(double));
                            int32_t orb = S_keep[ek[jj].pos];
                            const CompactPMFile& pm = (orb >= box_off) ? box_pm : tube_pm;
                            scatter_single_pm_rec(orb, pm.recs[ek[jj].rec_idx], col);
                        }
                        size_t cneed = static_cast<size_t>(kk) * static_cast<size_t>(ka);
                        if (sub_c.size() < cneed) sub_c.resize(cneed);
#ifdef USE_MKL
                        cblas_dgemm(
                            CblasColMajor, CblasTrans, CblasNoTrans,
                            static_cast<MKL_INT>(kk), static_cast<MKL_INT>(ka), static_cast<MKL_INT>(nc),
                            1.0, slab_k.data(), static_cast<MKL_INT>(nc),
                            slab_a.data(), static_cast<MKL_INT>(nc),
                            0.0, sub_c.data(), static_cast<MKL_INT>(kk)
                        );
#else
                        fallback_dgemm_trans_notrans(
                            static_cast<int>(kk), static_cast<int>(ka), nc,
                            slab_k.data(), nc, slab_a.data(), nc, sub_c.data(), static_cast<int>(kk)
                        );
#endif
#pragma omp parallel for schedule(dynamic, 16)
                        for (int64_t jj = 0; jj < ka; ++jj) {
                            double* C_col = G_cross.data() + static_cast<size_t>(ea[jj].pos) * k_keep;
                            const double* SC = sub_c.data() + static_cast<size_t>(jj) * kk;
                            for (int64_t ii = 0; ii < kk; ++ii) C_col[ek[ii].pos] += SC[ii];
                        }
                    }
                }
                prof_pm_big_s += now_sec() - tb0;
            }

            // Tier 2: small_aps sorted descending by flops, lock-free WAVE=64 outer-parallel (1t MKL)
            if (!small_aps.empty()) {
                double ts0 = now_sec();
                std::sort(small_aps.begin(), small_aps.end(), [&](int32_t a, int32_t b) {
                    int64_t wa = static_cast<int64_t>(ap_a[a].size()) * static_cast<int64_t>(ap_a[a].size() + ap_k[a].size()) * (ap_nv0[a] * ap_nv1[a]);
                    int64_t wb = static_cast<int64_t>(ap_a[b].size()) * static_cast<int64_t>(ap_a[b].size() + ap_k[b].size()) * (ap_nv0[b] * ap_nv1[b]);
                    return wa > wb;
                });
                constexpr int WAVE = 128;
                const int64_t n_act_ap = static_cast<int64_t>(small_aps.size());
                std::vector<std::vector<double>> wave_D, wave_C;
                std::vector<std::vector<float>> wave_Df, wave_Cf;
                if (use_f32_pm) { wave_Df.resize(WAVE); wave_Cf.resize(WAVE); }
                else { wave_D.resize(WAVE); wave_C.resize(WAVE); }
                std::vector<std::vector<int32_t>> wave_inv_a(WAVE, std::vector<int32_t>(static_cast<size_t>(k_add), -1));

#pragma omp parallel
                {
#ifdef USE_MKL
                    mkl_set_num_threads_local(1);
#endif
                    std::vector<double> slab_a, slab_k;
                    std::vector<float> slab_af, slab_kf;
                    for (int64_t w0 = 0; w0 < n_act_ap; w0 += WAVE) {
                        int w_cnt = static_cast<int>(std::min<int64_t>(WAVE, n_act_ap - w0));

#pragma omp for schedule(dynamic, 1)
                        for (int s = 0; s < w_cnt; ++s) {
                            int32_t ap = small_aps[w0 + s];
                            const auto& ea = ap_a[ap];
                            const auto& ek = ap_k[ap];
                            const int64_t ka = static_cast<int64_t>(ea.size());
                            const int64_t kk = static_cast<int64_t>(ek.size());
                            const int32_t nc = ap_nv0[ap] * ap_nv1[ap];
                            auto& inv_a = wave_inv_a[s];

                            if (use_f32_pm) {
                                slab_af.assign(static_cast<size_t>(nc) * static_cast<size_t>(ka), 0.0f);
                                for (int64_t jj = 0; jj < ka; ++jj) {
                                    int32_t pos = ea[jj].pos;
                                    inv_a[pos] = static_cast<int32_t>(jj);
                                    int32_t orb = S_add[pos];
                                    const CompactPMFile& pm = (orb >= box_off) ? box_pm : tube_pm;
                                    scatter_single_pm_rec_f32(orb, pm.recs[ea[jj].rec_idx], slab_af.data() + static_cast<size_t>(jj) * nc);
                                }
                                wave_Df[s].resize(static_cast<size_t>(ka) * static_cast<size_t>(ka));
#ifdef USE_MKL
                                cblas_ssyrk(
                                    CblasColMajor, CblasUpper, CblasTrans,
                                    static_cast<MKL_INT>(ka), static_cast<MKL_INT>(nc),
                                    1.0f, slab_af.data(), static_cast<MKL_INT>(nc),
                                    0.0f, wave_Df[s].data(), static_cast<MKL_INT>(ka)
                                );
#else
                                fallback_ssyrk_upper_trans(static_cast<int>(ka), nc, slab_af.data(), nc, wave_Df[s].data(), static_cast<int>(ka));
#endif
                                if (kk > 0) {
                                    slab_kf.assign(static_cast<size_t>(nc) * static_cast<size_t>(kk), 0.0f);
                                    for (int64_t jj = 0; jj < kk; ++jj) {
                                        int32_t orb = S_keep[ek[jj].pos];
                                        const CompactPMFile& pm = (orb >= box_off) ? box_pm : tube_pm;
                                        scatter_single_pm_rec_f32(orb, pm.recs[ek[jj].rec_idx], slab_kf.data() + static_cast<size_t>(jj) * nc);
                                    }
                                    wave_Cf[s].resize(static_cast<size_t>(kk) * static_cast<size_t>(ka));
#ifdef USE_MKL
                                    cblas_sgemm(
                                        CblasColMajor, CblasTrans, CblasNoTrans,
                                        static_cast<MKL_INT>(kk), static_cast<MKL_INT>(ka), static_cast<MKL_INT>(nc),
                                        1.0f, slab_kf.data(), static_cast<MKL_INT>(nc),
                                        slab_af.data(), static_cast<MKL_INT>(nc),
                                        0.0f, wave_Cf[s].data(), static_cast<MKL_INT>(kk)
                                    );
#else
                                    fallback_sgemm_trans_notrans(
                                        static_cast<int>(kk), static_cast<int>(ka), nc,
                                        slab_kf.data(), nc, slab_af.data(), nc, wave_Cf[s].data(), static_cast<int>(kk)
                                    );
#endif
                                }
                            } else {
                                slab_a.assign(static_cast<size_t>(nc) * static_cast<size_t>(ka), 0.0);
                                for (int64_t jj = 0; jj < ka; ++jj) {
                                    int32_t pos = ea[jj].pos;
                                    inv_a[pos] = static_cast<int32_t>(jj);
                                    int32_t orb = S_add[pos];
                                    const CompactPMFile& pm = (orb >= box_off) ? box_pm : tube_pm;
                                    scatter_single_pm_rec(orb, pm.recs[ea[jj].rec_idx], slab_a.data() + static_cast<size_t>(jj) * nc);
                                }
                                wave_D[s].resize(static_cast<size_t>(ka) * static_cast<size_t>(ka));
#ifdef USE_MKL
                                cblas_dsyrk(
                                    CblasColMajor, CblasUpper, CblasTrans,
                                    static_cast<MKL_INT>(ka), static_cast<MKL_INT>(nc),
                                    1.0, slab_a.data(), static_cast<MKL_INT>(nc),
                                    0.0, wave_D[s].data(), static_cast<MKL_INT>(ka)
                                );
#else
                                fallback_dsyrk_upper_trans(static_cast<int>(ka), nc, slab_a.data(), nc, wave_D[s].data(), static_cast<int>(ka));
#endif
                                if (kk > 0) {
                                    slab_k.assign(static_cast<size_t>(nc) * static_cast<size_t>(kk), 0.0);
                                    for (int64_t jj = 0; jj < kk; ++jj) {
                                        int32_t orb = S_keep[ek[jj].pos];
                                        const CompactPMFile& pm = (orb >= box_off) ? box_pm : tube_pm;
                                        scatter_single_pm_rec(orb, pm.recs[ek[jj].rec_idx], slab_k.data() + static_cast<size_t>(jj) * nc);
                                    }
                                    wave_C[s].resize(static_cast<size_t>(kk) * static_cast<size_t>(ka));
#ifdef USE_MKL
                                    cblas_dgemm(
                                        CblasColMajor, CblasTrans, CblasNoTrans,
                                        static_cast<MKL_INT>(kk), static_cast<MKL_INT>(ka), static_cast<MKL_INT>(nc),
                                        1.0, slab_k.data(), static_cast<MKL_INT>(nc),
                                        slab_a.data(), static_cast<MKL_INT>(nc),
                                        0.0, wave_C[s].data(), static_cast<MKL_INT>(kk)
                                    );
#else
                                    fallback_dgemm_trans_notrans(
                                        static_cast<int>(kk), static_cast<int>(ka), nc,
                                        slab_k.data(), nc, slab_a.data(), nc, wave_C[s].data(), static_cast<int>(kk)
                                    );
#endif
                                }
                            }
                        }

#pragma omp for schedule(dynamic, 16)
                        for (int64_t gj = 0; gj < k_add; ++gj) {
                            double* D_col = G_diag.data() + static_cast<size_t>(gj) * k_add;
                            double* C_col = G_cross.data() + static_cast<size_t>(gj) * k_keep;
                            for (int s = 0; s < w_cnt; ++s) {
                                int32_t lj = wave_inv_a[s][gj];
                                if (lj < 0) continue;
                                int32_t ap = small_aps[w0 + s];
                                const auto& ea = ap_a[ap];
                                const auto& ek = ap_k[ap];
                                const int64_t ka = static_cast<int64_t>(ea.size());
                                const int64_t kk = static_cast<int64_t>(ek.size());
                                if (use_f32_pm) {
                                    double sc2 = ap_scale_f64[ap] * ap_scale_f64[ap];
                                    const float* SD = wave_Df[s].data() + static_cast<size_t>(lj) * ka;
                                    for (int32_t li = 0; li <= lj; ++li) D_col[ea[li].pos] += sc2 * static_cast<double>(SD[li]);
                                    if (kk > 0) {
                                        const float* SC = wave_Cf[s].data() + static_cast<size_t>(lj) * kk;
                                        for (int64_t li = 0; li < kk; ++li) C_col[ek[li].pos] += sc2 * static_cast<double>(SC[li]);
                                    }
                                } else {
                                    const double* SD = wave_D[s].data() + static_cast<size_t>(lj) * ka;
                                    for (int32_t li = 0; li <= lj; ++li) D_col[ea[li].pos] += SD[li];
                                    if (kk > 0) {
                                        const double* SC = wave_C[s].data() + static_cast<size_t>(lj) * kk;
                                        for (int64_t li = 0; li < kk; ++li) C_col[ek[li].pos] += SC[li];
                                    }
                                }
                            }
                        }

#pragma omp for schedule(static)
                        for (int s = 0; s < w_cnt; ++s) {
                            auto& inv_a = wave_inv_a[s];
                            for (const auto& e : ap_a[small_aps[w0 + s]]) inv_a[e.pos] = -1;
                        }
                    }
#ifdef USE_MKL
                    mkl_set_num_threads_local(0);
#endif
                }
                prof_pm_small_s += now_sec() - ts0;
            }
        }

        // Misc CSC incremental blocks (CHUNK = 2048!)
        double tc0 = now_sec();
        auto add_csc_inc = [&](const CompactCSC& csc, bool is_sym) {
            if (csc.n_rows == 0) return;
            constexpr int64_t CHUNK = 2048;
            std::vector<uint64_t> cur_k(k_keep), cur_a(k_add);
            std::vector<int64_t> cid_k(k_keep), cid_a(k_add);
            for (int64_t j = 0; j < k_keep; ++j) {
                int32_t o = S_keep[j];
                cid_k[j] = is_sym ? ((o >= box_off) ? (n_tube + (o - box_off)) : (mirror ? (o >> 1) : o)) : o;
                cur_k[j] = csc.col_ptr[cid_k[j]];
            }
            for (int64_t j = 0; j < k_add; ++j) {
                int32_t o = S_add[j];
                cid_a[j] = is_sym ? ((o >= box_off) ? (n_tube + (o - box_off)) : (mirror ? (o >> 1) : o)) : o;
                cur_a[j] = csc.col_ptr[cid_a[j]];
            }
            std::vector<double> slab_k, slab_a, sub_c, sub_d;
            std::vector<int32_t> act_k, act_a;

            for (int64_t r0 = 0; r0 < csc.n_rows; r0 += CHUNK) {
                int64_t r1 = std::min(r0 + CHUNK, csc.n_rows);
                int64_t m = r1 - r0;
                act_a.clear();
                for (int64_t j = 0; j < k_add; ++j) {
                    uint64_t ep = csc.col_ptr[cid_a[j] + 1];
                    while (cur_a[j] < ep && csc.row_idx[cur_a[j]] < r0) cur_a[j]++;
                    if (cur_a[j] < ep && csc.row_idx[cur_a[j]] < r1) act_a.push_back(static_cast<int32_t>(j));
                }
                int64_t ka = static_cast<int64_t>(act_a.size());
                if (ka == 0) continue;

                act_k.clear();
                for (int64_t j = 0; j < k_keep; ++j) {
                    uint64_t ep = csc.col_ptr[cid_k[j] + 1];
                    while (cur_k[j] < ep && csc.row_idx[cur_k[j]] < r0) cur_k[j]++;
                    if (cur_k[j] < ep && csc.row_idx[cur_k[j]] < r1) act_k.push_back(static_cast<int32_t>(j));
                }
                int64_t kk = static_cast<int64_t>(act_k.size());

                slab_a.assign(static_cast<size_t>(m) * static_cast<size_t>(ka), 0.0);
#pragma omp parallel for schedule(dynamic, 16)
                for (int64_t jj = 0; jj < ka; ++jj) {
                    int32_t pos = act_a[jj];
                    uint64_t p = cur_a[pos], ep = csc.col_ptr[cid_a[pos] + 1];
                    double* d = slab_a.data() + static_cast<size_t>(jj) * m;
                    while (p < ep && csc.row_idx[p] < r1) {
                        d[csc.row_idx[p] - r0] = csc.vals[p];
                        p++;
                    }
                    cur_a[pos] = p;
                }
                sub_d.resize(static_cast<size_t>(ka) * static_cast<size_t>(ka));
#ifdef USE_MKL
                cblas_dsyrk(CblasColMajor, CblasUpper, CblasTrans, static_cast<MKL_INT>(ka), static_cast<MKL_INT>(m),
                            1.0, slab_a.data(), static_cast<MKL_INT>(m), 0.0, sub_d.data(), static_cast<MKL_INT>(ka));
#else
                fallback_dsyrk_upper_trans(static_cast<int>(ka), static_cast<int>(m), slab_a.data(), static_cast<int>(m), sub_d.data(), static_cast<int>(ka));
#endif
                for (int64_t jj = 0; jj < ka; ++jj) {
                    double* D_col = G_diag.data() + static_cast<size_t>(act_a[jj]) * k_add;
                    const double* S_col = sub_d.data() + static_cast<size_t>(jj) * ka;
                    for (int64_t ii = 0; ii <= jj; ++ii) D_col[act_a[ii]] += S_col[ii];
                }

                if (kk > 0) {
                    slab_k.assign(static_cast<size_t>(m) * static_cast<size_t>(kk), 0.0);
#pragma omp parallel for schedule(dynamic, 16)
                    for (int64_t jj = 0; jj < kk; ++jj) {
                        int32_t pos = act_k[jj];
                        uint64_t p = cur_k[pos], ep = csc.col_ptr[cid_k[pos] + 1];
                        double* d = slab_k.data() + static_cast<size_t>(jj) * m;
                        while (p < ep && csc.row_idx[p] < r1) {
                            d[csc.row_idx[p] - r0] = csc.vals[p];
                            p++;
                        }
                        cur_k[pos] = p;
                    }
                    sub_c.resize(static_cast<size_t>(kk) * static_cast<size_t>(ka));
#ifdef USE_MKL
                    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                                static_cast<MKL_INT>(kk), static_cast<MKL_INT>(ka), static_cast<MKL_INT>(m),
                                1.0, slab_k.data(), static_cast<MKL_INT>(m),
                                slab_a.data(), static_cast<MKL_INT>(m),
                                0.0, sub_c.data(), static_cast<MKL_INT>(kk));
#else
                    fallback_dgemm_trans_notrans(static_cast<int>(kk), static_cast<int>(ka), static_cast<int>(m),
                                                 slab_k.data(), static_cast<int>(m), slab_a.data(), static_cast<int>(m),
                                                 sub_c.data(), static_cast<int>(kk));
#endif
                    for (int64_t jj = 0; jj < ka; ++jj) {
                        double* C_col = G_cross.data() + static_cast<size_t>(act_a[jj]) * k_keep;
                        const double* S_col = sub_c.data() + static_cast<size_t>(jj) * kk;
                        for (int64_t ii = 0; ii < kk; ++ii) C_col[act_k[ii]] += S_col[ii];
                    }
                }
            }
        };

        add_csc_inc(sym_csc, true);
        add_csc_inc(asym_csc, false);
        prof_csc_s += now_sec() - tc0;
    }
};

extern "C" {

void* mf_create_problem(int64_t n_tube, int64_t n_box, int mirror) {
    auto* prob = new CompactProblem();
    prob->n_tube = n_tube;
    prob->n_box = n_box;
    prob->mirror = mirror ? 1 : 0;
    prob->n_unique = n_tube + n_box;
    prob->n_orbs = prob->mirror ? (2 * n_tube + n_box) : (n_tube + n_box);
    prob->sym_csc.n_cols = prob->n_unique;
    prob->sym_csc.col_ptr.assign(prob->n_unique + 1, 0);
    prob->asym_csc.n_cols = prob->n_orbs;
    prob->asym_csc.col_ptr.assign(prob->n_orbs + 1, 0);
    return prob;
}

void mf_destroy_problem(void* handle) {
    delete static_cast<CompactProblem*>(handle);
}

// Load both PM files in parallel, permute inv_e/b into transposed (c*nv0 + r) order,
// and fill projected masses (float32, shape (n_unique, n_ap_file)).
int mf_load_pm_files(
    void* handle,
    const char* tube_path,
    const char* box_path,
    int64_t n_ap_file,
    const int32_t* ap_nv0,
    const int32_t* ap_nv1,
    const int32_t* ap_centre0,
    const int32_t* ap_centre1,
    const int32_t* ap_row_base_orig,  // starting row offset in orig (v0*nv1+v1) array, -1 if excluded
    int64_t n_pm_rows,
    const double* inv_e_orig,
    const double* b_orig,
    float* prj_mass_out               // (n_unique * n_ap_file) float32 or nullptr
) {
    auto* prob = static_cast<CompactProblem*>(handle);
    prob->n_ap_file = n_ap_file;
    prob->n_pm_rows = n_pm_rows;
    prob->n_pm_src_rows = n_pm_rows;
    prob->ap_nv0.assign(ap_nv0, ap_nv0 + n_ap_file);
    prob->ap_nv1.assign(ap_nv1, ap_nv1 + n_ap_file);
    prob->ap_row_base.assign(ap_row_base_orig, ap_row_base_orig + n_ap_file);
    prob->ap_src_nv0.assign(ap_nv0, ap_nv0 + n_ap_file);
    prob->ap_src_nv1.assign(ap_nv1, ap_nv1 + n_ap_file);
    prob->ap_src_row_base.assign(ap_row_base_orig, ap_row_base_orig + n_ap_file);
    prob->ap_rebin_id.assign(static_cast<size_t>(n_ap_file), -1);
    prob->pm_rebin_specs.clear();
    prob->has_pm_rebin = false;

    // Permute inv_e_orig and b_orig from (v0*nv1 + v1) to transposed (v1*nv0 + v0) per aperture!
    prob->inv_e_pm_T.assign(n_pm_rows, 0.0);
    prob->b_pm_T.assign(n_pm_rows, 0.0);
    for (int64_t a = 0; a < n_ap_file; ++a) {
        int32_t base = ap_row_base_orig[a];
        if (base < 0) continue;
        int32_t n0 = ap_nv0[a], n1 = ap_nv1[a];
        for (int32_t v0 = 0; v0 < n0; ++v0) {
            for (int32_t v1 = 0; v1 < n1; ++v1) {
                int32_t idx_orig = base + v0 * n1 + v1;
                int32_t idx_T = base + v1 * n0 + v0;
                prob->inv_e_pm_T[idx_T] = inv_e_orig[idx_orig];
                prob->b_pm_T[idx_T] = b_orig[idx_orig];
            }
        }
    }

    float* prj_tube = prj_mass_out;
    float* prj_box = prj_mass_out ? (prj_mass_out + static_cast<size_t>(prob->n_tube) * n_ap_file) : nullptr;

    // Load tube then box using ALL OpenMP threads for Pass 2 parallel double->float conversion!
    int rc_t = load_pm_file_streaming(
        tube_path, prob->n_tube, n_ap_file, ap_centre0, ap_centre1, ap_row_base_orig, prob->tube_pm, prj_tube
    );
    if (rc_t != 0) return rc_t;
    int rc_b = load_pm_file_streaming(
        box_path, prob->n_box, n_ap_file, ap_centre0, ap_centre1, ap_row_base_orig, prob->box_pm, prj_box
    );
    if (rc_b != 0) return rc_b - 100;

    // 1 aperture per batch: each HST ap has 529 rows (~400-800 active orbits vs 10,000 when batching 8 aps -> ~100x fewer dsyrk flops!)
    prob->build_pm_batches(1);
    return 0;
}

// Configure optional separable 2D velocity regridding Y' = Rx @ Y @ Ry^T per PM aperture
// (used when velocity_scaling_factor != 1.0 under reuse_orblib_across_ml, or when the
// orbit-library histogram edges differ from the observed PM grid).
// Must be called after mf_load_pm_files and before mf_finalize_precompute.
int mf_set_pm_rebin(
    void* handle,
    int64_t n_ap_file,
    const int32_t* ap_src_nv0,
    const int32_t* ap_src_nv1,
    const int32_t* ap_rebin_id,
    int64_t n_specs,
    const int32_t* spec_dst_nv0,
    const int32_t* spec_src_nv0,
    const int32_t* spec_dst_nv1,
    const int32_t* spec_src_nv1,
    const double* const* spec_rx_cm,
    const double* const* spec_ry_cm
) {
    auto* prob = static_cast<CompactProblem*>(handle);
    if (n_ap_file != prob->n_ap_file || n_specs < 0) return -1;

    prob->pm_rebin_specs.clear();
    prob->pm_rebin_specs.resize(static_cast<size_t>(n_specs));
    for (int64_t s = 0; s < n_specs; ++s) {
        int32_t d0 = spec_dst_nv0[s], s0 = spec_src_nv0[s];
        int32_t d1 = spec_dst_nv1[s], s1 = spec_src_nv1[s];
        if (d0 <= 0 || s0 <= 0 || d1 <= 0 || s1 <= 0) return -2;
        PMRebinSpec& sp = prob->pm_rebin_specs[static_cast<size_t>(s)];
        sp.d0 = d0;
        sp.s0 = s0;
        sp.d1 = d1;
        sp.s1 = s1;
        size_t nx = static_cast<size_t>(d0) * static_cast<size_t>(s0);
        size_t ny = static_cast<size_t>(d1) * static_cast<size_t>(s1);
        sp.rx_cm.assign(spec_rx_cm[s], spec_rx_cm[s] + nx);
        sp.ry_cm.assign(spec_ry_cm[s], spec_ry_cm[s] + ny);
        sp.rx_cm_f32.resize(nx);
        sp.ry_cm_f32.resize(ny);
        for (size_t i = 0; i < nx; ++i) sp.rx_cm_f32[i] = static_cast<float>(sp.rx_cm[i]);
        for (size_t i = 0; i < ny; ++i) sp.ry_cm_f32[i] = static_cast<float>(sp.ry_cm[i]);
    }

    prob->ap_src_nv0.assign(ap_src_nv0, ap_src_nv0 + n_ap_file);
    prob->ap_src_nv1.assign(ap_src_nv1, ap_src_nv1 + n_ap_file);
    prob->ap_rebin_id.assign(ap_rebin_id, ap_rebin_id + n_ap_file);
    prob->ap_src_row_base.assign(static_cast<size_t>(n_ap_file), -1);
    prob->has_pm_rebin = false;

    int64_t src_cursor = 0;
    for (int64_t a = 0; a < n_ap_file; ++a) {
        if (prob->ap_row_base[a] < 0) continue;
        int32_t rid = ap_rebin_id[a];
        if (rid >= 0) {
            if (rid >= n_specs) return -3;
            const PMRebinSpec& sp = prob->pm_rebin_specs[static_cast<size_t>(rid)];
            if (sp.d0 != prob->ap_nv0[a] || sp.d1 != prob->ap_nv1[a] ||
                sp.s0 != ap_src_nv0[a] || sp.s1 != ap_src_nv1[a]) {
                return -4;
            }
            prob->has_pm_rebin = true;
        } else {
            if (ap_src_nv0[a] != prob->ap_nv0[a] || ap_src_nv1[a] != prob->ap_nv1[a]) return -5;
        }
        prob->ap_src_row_base[a] = static_cast<int32_t>(src_cursor);
        src_cursor += static_cast<int64_t>(ap_src_nv0[a]) * static_cast<int64_t>(ap_src_nv1[a]);
    }
    prob->n_pm_src_rows = src_cursor;
    prob->ws_nthreads = 0;
    return 0;
}

// Ultra-fast C++ OpenMP 1D LOSVD scatter directly from plain orblib{,box}_losvd_hist.dat!
// Replaces 200s Python _read_losvd_hist_vectorised with ~0.3s exact C++ scatter.
// Each kinematic set `s` has output buffer `out_ptrs[s]` of shape (norb, nv_s, na_s) float64/float32
// (here float32, bit-identical to downcast after scatter).
int mf_read_losvd_file_f32(
    const char* path,
    int64_t header_bytes,
    int64_t n_orbs,
    int64_t n_ap_file,
    const int32_t* ap_set_idx,    // which 1D set (0..n_sets-1) each ap in file belongs to
    const int32_t* ap_local_idx,  // local aperture index within its set
    const int32_t* set_nv,        // nv bins per 1D set
    const int32_t* set_na,        // n_ap per 1D set
    int64_t n_sets,
    float** out_ptrs              // array of n_sets float32 pointers, each (n_orbs * nv * na), zero-initialized
) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return -2;
    }
    size_t file_bytes = static_cast<size_t>(st.st_size);
    const uint8_t* base = static_cast<const uint8_t*>(mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    if (base == MAP_FAILED) return -3;
    madvise(const_cast<uint8_t*>(base), file_bytes, MADV_SEQUENTIAL);

    std::vector<int32_t> set_centre(n_sets);
    for (int64_t s = 0; s < n_sets; ++s) set_centre[s] = (set_nv[s] - 1) / 2;

    // Pass 1: walk headers to get byte offset of each orbit and validate every bin index in bounds.
    std::vector<size_t> orb_off(static_cast<size_t>(n_orbs) + 1, 0);
    size_t pos = static_cast<size_t>(header_bytes);
    for (int64_t o = 0; o < n_orbs; ++o) {
        orb_off[o] = pos;
        for (int64_t a = 0; a < n_ap_file; ++a) {
            if (pos + 16 > file_bytes) {
                munmap(const_cast<uint8_t*>(base), file_bytes);
                return -4;
            }
            const int32_t* hdr = reinterpret_cast<const int32_t*>(base + pos);
            if (hdr[0] != 8 || hdr[3] != 8) {
                munmap(const_cast<uint8_t*>(base), file_bytes);
                return -8;
            }
            int32_t i_min = hdr[1], i_max = hdr[2];
            pos += 16;
            if (i_min <= i_max) {
                if (pos + 4 > file_bytes) {
                    munmap(const_cast<uint8_t*>(base), file_bytes);
                    return -5;
                }
                int32_t nb = *reinterpret_cast<const int32_t*>(base + pos);
                int64_t nv = nb >> 3;
                if (nb < 0 || (nb & 7) != 0 || nv != static_cast<int64_t>(i_max - i_min + 1) ||
                    pos + 8 + static_cast<size_t>(nb) > file_bytes) {
                    munmap(const_cast<uint8_t*>(base), file_bytes);
                    return -6;
                }
                int32_t s = ap_set_idx[a];
                if (s >= 0) {
                    if (s >= n_sets) {
                        munmap(const_cast<uint8_t*>(base), file_bytes);
                        return -7;
                    }
                    int64_t v0 = static_cast<int64_t>(i_min) + set_centre[s];
                    if (v0 < 0 || v0 + nv > static_cast<int64_t>(set_nv[s]) ||
                        ap_local_idx[a] < 0 || ap_local_idx[a] >= set_na[s]) {
                        munmap(const_cast<uint8_t*>(base), file_bytes);
                        return -7;
                    }
                }
                pos += 8 + static_cast<size_t>(nb);
            }
        }
    }
    orb_off[n_orbs] = pos;

    // Pass 2: 16-core OpenMP scatter directly into out_ptrs[set][o, v, a_loc]

#pragma omp parallel for schedule(dynamic, 64)
    for (int64_t o = 0; o < n_orbs; ++o) {
        size_t p = orb_off[o];
        for (int64_t a = 0; a < n_ap_file; ++a) {
            const int32_t* hdr = reinterpret_cast<const int32_t*>(base + p);
            int32_t i_min = hdr[1], i_max = hdr[2];
            p += 16;
            if (i_min <= i_max) {
                int32_t nb = *reinterpret_cast<const int32_t*>(base + p);
                int64_t nv = nb >> 3;
                const double* src = reinterpret_cast<const double*>(base + p + 4);
                p += 8 + static_cast<size_t>(nb);
                int32_t s = ap_set_idx[a];
                if (s >= 0 && out_ptrs[s] != nullptr) {
                    int64_t na = set_na[s];
                    int64_t stride_o = static_cast<int64_t>(set_nv[s]) * na;
                    int64_t v0 = i_min + set_centre[s];
                    int64_t a_loc = ap_local_idx[a];
                    float* dst_o = out_ptrs[s] + o * stride_o;
                    for (int64_t k = 0; k < nv; ++k) {
                        dst_o[(v0 + k) * na + a_loc] = static_cast<float>(src[k]);
                    }
                }
            }
        }
    }

    munmap(const_cast<uint8_t*>(base), file_bytes);
    return 0;
}

// Cache-friendly tiled parallel row-major -> CSC appender (50x faster than strided column scan!).
void mf_append_dense_block_f64(
    void* handle,
    int is_sym,
    int is_mass_block,
    const double* A_rowmajor,
    int64_t m,
    int64_t n_cols,
    const double* b_block
) {
    auto* prob = static_cast<CompactProblem*>(handle);
    CompactCSC& csc = is_sym ? prob->sym_csc : prob->asym_csc;
    const int64_t row_off = csc.n_rows;

    // 1. Parallel row scan -> CSR (100% unit-stride contiguous reads!)
    std::vector<uint64_t> r_ptr(static_cast<size_t>(m) + 1, 0);
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < m; ++r) {
        const double* row = A_rowmajor + static_cast<size_t>(r) * n_cols;
        uint64_t cnt = 0;
        for (int64_t c = 0; c < n_cols; ++c) cnt += (row[c] != 0.0);
        r_ptr[r + 1] = cnt;
    }
    for (int64_t r = 0; r < m; ++r) r_ptr[r + 1] += r_ptr[r];
    uint64_t add_nnz = r_ptr[m];

    std::vector<int32_t> csr_col(add_nnz);
    std::vector<double> csr_val(add_nnz);
    std::vector<uint64_t> add_cnt(n_cols, 0);

#pragma omp parallel
    {
        std::vector<uint64_t> loc(n_cols, 0);
#pragma omp for schedule(static)
        for (int64_t r = 0; r < m; ++r) {
            const double* row = A_rowmajor + static_cast<size_t>(r) * n_cols;
            uint64_t p = r_ptr[r];
            for (int64_t c = 0; c < n_cols; ++c) {
                double v = row[c];
                if (v != 0.0) {
                    csr_col[p] = static_cast<int32_t>(c);
                    csr_val[p] = v;
                    p++;
                    loc[c]++;
                }
            }
        }
#pragma omp critical
        {
            for (int64_t c = 0; c < n_cols; ++c) add_cnt[c] += loc[c];
        }
    }

    std::vector<uint64_t> new_ptr(n_cols + 1, 0);
    for (int64_t c = 0; c < n_cols; ++c) {
        uint64_t old_len = csc.col_ptr[c + 1] - csc.col_ptr[c];
        new_ptr[c + 1] = new_ptr[c] + old_len + add_cnt[c];
    }
    uint64_t total_nnz = new_ptr[n_cols];

    std::vector<int32_t> new_ri(total_nnz);
    std::vector<double> new_vv(total_nnz);

    // Copy old entries
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < n_cols; ++c) {
        uint64_t old0 = csc.col_ptr[c], old1 = csc.col_ptr[c + 1];
        uint64_t len = old1 - old0;
        if (len > 0) {
            std::memcpy(new_ri.data() + new_ptr[c], csc.row_idx.data() + old0, len * sizeof(int32_t));
            std::memcpy(new_vv.data() + new_ptr[c], csc.vals.data() + old0, len * sizeof(double));
        }
    }

    // Parallel column-bucket scatter CSR -> CSC (16x parallel, ascending row order -> sorted columns!)
    std::vector<uint64_t> c_pos(n_cols);
    for (int64_t c = 0; c < n_cols; ++c) {
        c_pos[c] = new_ptr[c] + (csc.col_ptr[c + 1] - csc.col_ptr[c]);
    }
#pragma omp parallel
    {
        int tid = 0, nt = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nt = omp_get_num_threads();
#endif
        int64_t c0 = (n_cols * tid) / nt;
        int64_t c1 = (n_cols * (tid + 1)) / nt;
        for (int64_t r = 0; r < m; ++r) {
            int32_t gr = static_cast<int32_t>(row_off + r);
            uint64_t p0 = r_ptr[r], p1 = r_ptr[r + 1];
            // csr_col[p0..p1) is sorted ascending! Binary-search [c0, c1) in O(log nnz_row).
            const int32_t* it0 = std::lower_bound(csr_col.data() + p0, csr_col.data() + p1, static_cast<int32_t>(c0));
            uint64_t p = static_cast<uint64_t>(it0 - csr_col.data());
            while (p < p1) {
                int32_t c = csr_col[p];
                if (c >= c1) break;
                uint64_t dst = c_pos[c]++;
                new_ri[dst] = gr;
                new_vv[dst] = csr_val[p];
                p++;
            }
        }
    }

    csc.col_ptr = std::move(new_ptr);
    csc.row_idx = std::move(new_ri);
    csc.vals = std::move(new_vv);
    csc.n_rows += m;
    csc.b.insert(csc.b.end(), b_block, b_block + m);
    csc.is_mass.insert(csc.is_mass.end(), m, is_mass_block ? 1 : 0);
}

// Zero-copy unit-stride (n_orbs_in x m) float32 -> scaled float64 CSC appender!
// Eliminates multi-GB float64 transpose buffers in Python; 16x parallel, 100% contiguous reads!
// If is_sym && mirror_fold: takes even tube orbits 0,2,...,2*n_tube-2 and box orbits 2*n_tube..end.
void mf_append_dense_orbs_x_rows_f32(
    void* handle,
    int is_sym,
    int is_mass_block,
    int mirror_fold,
    const float* A_orbs_x_rows,  // shape (n_orbs_in, m) C-contiguous float32
    int64_t n_orbs_in,
    int64_t m,
    const double* inv_e,         // length m (0 => skip row)
    const double* b_block        // length m
) {
    auto* prob = static_cast<CompactProblem*>(handle);
    CompactCSC& csc = is_sym ? prob->sym_csc : prob->asym_csc;
    const int64_t row_off = csc.n_rows;
    const int64_t n_cols = is_sym ? prob->n_unique : prob->n_orbs;

    auto src_row_of = [&](int64_t c) -> int64_t {
        if (is_sym && mirror_fold && prob->mirror) {
            return (c < prob->n_tube) ? (2 * c) : (2 * prob->n_tube + (c - prob->n_tube));
        }
        return c;
    };

    std::vector<uint64_t> add_cnt(static_cast<size_t>(n_cols), 0);
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < n_cols; ++c) {
        int64_t sr = src_row_of(c);
        const float* col = A_orbs_x_rows + static_cast<size_t>(sr) * static_cast<size_t>(m);
        uint64_t cnt = 0;
        for (int64_t r = 0; r < m; ++r) {
            if (col[r] != 0.0f && inv_e[r] != 0.0) cnt++;
        }
        add_cnt[c] = cnt;
    }

    std::vector<uint64_t> new_ptr(static_cast<size_t>(n_cols) + 1, 0);
    for (int64_t c = 0; c < n_cols; ++c) {
        uint64_t old_len = csc.col_ptr[c + 1] - csc.col_ptr[c];
        new_ptr[c + 1] = new_ptr[c] + old_len + add_cnt[c];
    }
    uint64_t total_nnz = new_ptr[n_cols];
    std::vector<int32_t> new_ri(total_nnz);
    std::vector<double> new_vv(total_nnz);

#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < n_cols; ++c) {
        uint64_t old0 = csc.col_ptr[c], old1 = csc.col_ptr[c + 1];
        uint64_t old_len = old1 - old0;
        uint64_t dst = new_ptr[c];
        if (old_len > 0) {
            std::memcpy(new_ri.data() + dst, csc.row_idx.data() + old0, old_len * sizeof(int32_t));
            std::memcpy(new_vv.data() + dst, csc.vals.data() + old0, old_len * sizeof(double));
            dst += old_len;
        }
        int64_t sr = src_row_of(c);
        const float* col = A_orbs_x_rows + static_cast<size_t>(sr) * static_cast<size_t>(m);
        for (int64_t r = 0; r < m; ++r) {
            float fv = col[r];
            double ie = inv_e[r];
            if (fv != 0.0f && ie != 0.0) {
                new_ri[dst] = static_cast<int32_t>(row_off + r);
                new_vv[dst] = static_cast<double>(fv) * ie;
                dst++;
            }
        }
    }

    csc.col_ptr = std::move(new_ptr);
    csc.row_idx = std::move(new_ri);
    csc.vals = std::move(new_vv);
    csc.n_rows += m;
    csc.b.insert(csc.b.end(), b_block, b_block + m);
    csc.is_mass.insert(csc.is_mass.end(), m, is_mass_block ? 1 : 0);
}

void mf_finalize_precompute(void* handle, double* diag_out, double* v_out, double* b_stats_out) {
    auto* prob = static_cast<CompactProblem*>(handle);
    prob->precompute_diag_and_v();
    if (diag_out) std::memcpy(diag_out, prob->diag_A.data(), static_cast<size_t>(prob->n_orbs) * sizeof(double));
    if (v_out) std::memcpy(v_out, prob->v_A.data(), static_cast<size_t>(prob->n_orbs) * sizeof(double));
    if (b_stats_out) {
        b_stats_out[0] = prob->b_sq_sum;
        b_stats_out[1] = prob->b_max;
        b_stats_out[2] = static_cast<double>(prob->tube_pm.vals.size() + prob->box_pm.vals.size());
        b_stats_out[3] = static_cast<double>(prob->sym_csc.vals.size() + prob->asym_csc.vals.size());
    }
}

void mf_matvec_AT_Aw(void* handle, const double* w, double* g_out, double* chi2_out) {
    auto* prob = static_cast<CompactProblem*>(handle);
    std::vector<double> y_pm(prob->n_pm_rows), y_sym(prob->sym_csc.n_rows), y_asym(prob->asym_csc.n_rows);
    prob->matvec_A(w, y_pm.data(), y_sym.data(), y_asym.data());
    double c_pm = 0.0, c_mass = 0.0, c_kin_misc = 0.0;
    for (int64_t i = 0; i < prob->n_pm_rows; ++i) {
        y_pm[i] -= prob->b_pm_T[i];
        c_pm += y_pm[i] * y_pm[i];
    }
    for (int64_t i = 0; i < prob->sym_csc.n_rows; ++i) {
        y_sym[i] -= prob->sym_csc.b[i];
        double r2 = y_sym[i] * y_sym[i];
        if (prob->sym_csc.is_mass[i]) c_mass += r2;
        else c_kin_misc += r2;
    }
    for (int64_t i = 0; i < prob->asym_csc.n_rows; ++i) {
        y_asym[i] -= prob->asym_csc.b[i];
        double r2 = y_asym[i] * y_asym[i];
        if (prob->asym_csc.is_mass[i]) c_mass += r2;
        else c_kin_misc += r2;
    }
    prob->matvec_AT(y_pm.data(), y_sym.data(), y_asym.data(), g_out);
    if (chi2_out) {
        chi2_out[0] = c_pm + c_mass + c_kin_misc;
        chi2_out[1] = c_mass;
        chi2_out[2] = c_pm + c_kin_misc;
    }
}

// Complete Matrix-Free Exact-KKT NNLS Solver!
//
// Solves: min_{w >= 0, sum(w) = M} 0.5 ||A w - b||^2 + 0.5 sum_j d_raw[j] * w[j]^2
//
// fo_method: 0 = SPG-BB, 1 = FISTA-restart, 2 = GPCG
// s_in: optional positive diagonal change-of-variables w = s * u (nullptr => 1/sqrt(diag_A + d_raw))
//
// stats_out[16]:
//   [0] certified (0/1)     [1] total_s          [2] fo_s             [3] polish_s
//   [4] gram_sub_s          [5] chol_sub_s       [6] spmv_polish_s    [7] fo_iters
//   [8] polish_attempts     [9] polish_rounds    [10] gap_sc          [11] max_support
//   [12] chi2_rest          [13] chi2_mass       [14] chi2_kin        [15] final_nnz
int mf_solve_nnls(
    void* handle,
    const double* d_raw,
    double total_mass,
    double polish_tol,
    int fo_method,
    const double* s_in,
    int max_fo_iters,
    int polish_first_iter,
    int polish_every,
    int polish_max_rounds,
    int polish_max_add,
    double* w_out,
    double* stats_out
) {
    double t_start = now_sec();
#ifdef USE_MKL
#ifdef _OPENMP
    mkl_set_threading_layer(MKL_THREADING_GNU);
    mkl_set_num_threads(omp_get_max_threads());
#endif
#endif
    auto* prob = static_cast<CompactProblem*>(handle);
    prob->prof_pm_big_s = 0.0;
    prob->prof_pm_small_s = 0.0;
    prob->prof_csc_s = 0.0;
    prob->prof_flops_pm = 0.0;
    prob->prof_n_big = 0;
    prob->prof_n_small = 0;
    prob->prof_max_ka = 0;
    const int64_t p = prob->n_orbs;

    // Scaling w = s * u (default: exact unit diagonal of Hessian A^T A + diag(d_raw)!)
    std::vector<double> s(p, 1.0);
    if (s_in != nullptr) {
        for (int64_t j = 0; j < p; ++j) s[j] = (s_in[j] > 0.0) ? s_in[j] : 1.0;
    } else {
        for (int64_t j = 0; j < p; ++j) {
            double hjj = prob->diag_A[j] + d_raw[j];
            s[j] = (hjj > 1e-30) ? (1.0 / std::sqrt(hjj)) : 1.0;
        }
    }

    // In u-space: sum_j s[j] * u[j] = total_mass, u >= 0
    std::vector<double> u(p, 0.0), u_new(p, 0.0), w(p, 0.0), g_w(p, 0.0), g_u(p, 0.0), tmp(p, 0.0);
    std::vector<double> y_pm(prob->n_pm_rows), y_sym(prob->sym_csc.n_rows), y_asym(prob->asym_csc.n_rows);

    // Smart feasible initialization: exact diagonal-Hessian QP optimum!
    // min_{w >= 0, sum w = M} 0.5 sum_j h_j w_j^2 - v_j w_j
    // Immediately sets col_norm=1e14 floored-cell orbits to exact 0 (avoids 1e20 start)!
    {
        std::vector<double> inv_sh(p), v_diag(p), z_diag(p);
        for (int64_t j = 0; j < p; ++j) {
            double hj = prob->diag_A[j] + d_raw[j];
            inv_sh[j] = (hj > 1e-30) ? (1.0 / std::sqrt(hj)) : 1.0;
            v_diag[j] = prob->v_A[j] * inv_sh[j];
        }
        project_weighted_simplex(v_diag.data(), inv_sh.data(), total_mass, p, z_diag.data());
        for (int64_t j = 0; j < p; ++j) {
            double wj = z_diag[j] * inv_sh[j];
            u[j] = wj / s[j];
        }
    }

    // Evaluate f(u) = 0.5 ||A(s*u) - b||^2 + 0.5 sum d_raw (s*u)^2 and gradient g_u = s * (A^T(Aw-b) + d_raw*w)
    auto eval_full_grad = [&](const std::vector<double>& uv, std::vector<double>& gu, double& chi2_rest_out, double& chi2_mass_out, double& chi2_kin_out) -> double {
        for (int64_t j = 0; j < p; ++j) w[j] = s[j] * uv[j];
        prob->matvec_A(w.data(), y_pm.data(), y_sym.data(), y_asym.data());
        double c_pm = 0.0, c_mass = 0.0, c_km = 0.0;
        for (int64_t i = 0; i < prob->n_pm_rows; ++i) {
            y_pm[i] -= prob->b_pm_T[i];
            c_pm += y_pm[i] * y_pm[i];
        }
        for (int64_t i = 0; i < prob->sym_csc.n_rows; ++i) {
            y_sym[i] -= prob->sym_csc.b[i];
            double r2 = y_sym[i] * y_sym[i];
            if (prob->sym_csc.is_mass[i]) c_mass += r2;
            else c_km += r2;
        }
        for (int64_t i = 0; i < prob->asym_csc.n_rows; ++i) {
            y_asym[i] -= prob->asym_csc.b[i];
            double r2 = y_asym[i] * y_asym[i];
            if (prob->asym_csc.is_mass[i]) c_mass += r2;
            else c_km += r2;
        }
        prob->matvec_AT(y_pm.data(), y_sym.data(), y_asym.data(), g_w.data());
        double reg = 0.0;
        for (int64_t j = 0; j < p; ++j) {
            double dwj = d_raw[j] * w[j];
            g_w[j] += dwj;
            gu[j] = s[j] * g_w[j];
            reg += w[j] * dwj;
        }
        chi2_rest_out = c_pm + c_mass + c_km;
        chi2_mass_out = c_mass;
        chi2_kin_out = c_pm + c_km;
        return 0.5 * (chi2_rest_out + reg);
    };

    // Apply H d = A^T (A d) + d_raw * d (for exact quadratic line search & BB updates)
    auto apply_H = [&](const std::vector<double>& dw, std::vector<double>& Hdw) -> double {
        prob->matvec_A(dw.data(), y_pm.data(), y_sym.data(), y_asym.data());
        double ad2 = 0.0;
        for (int64_t i = 0; i < prob->n_pm_rows; ++i) ad2 += y_pm[i] * y_pm[i];
        for (int64_t i = 0; i < prob->sym_csc.n_rows; ++i) ad2 += y_sym[i] * y_sym[i];
        for (int64_t i = 0; i < prob->asym_csc.n_rows; ++i) ad2 += y_asym[i] * y_asym[i];
        prob->matvec_AT(y_pm.data(), y_sym.data(), y_asym.data(), Hdw.data());
        double reg2 = 0.0;
        for (int64_t j = 0; j < p; ++j) {
            double d = dw[j];
            if (d != 0.0) {
                double rd = d_raw[j] * d;
                Hdw[j] += rd;
                reg2 += d * rd;
            }
        }
        return ad2 + reg2;
    };

    // Exact KKT gap in chi2 units (matches _kkt_gap_bounds identically!)
    auto kkt_gap_raw = [&](const double* gr, const double* wv) -> std::pair<double, double> {
        std::vector<double> act_g;
        act_g.reserve(static_cast<size_t>(p / 4));
        for (int64_t j = 0; j < p; ++j) {
            if (wv[j] > 0.0) act_g.push_back(gr[j]);
        }
        if (act_g.empty()) return {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
        size_t mid = act_g.size() / 2;
        std::nth_element(act_g.begin(), act_g.begin() + mid, act_g.end());
        double nu_med = act_g[mid];
        if (act_g.size() % 2 == 0) {
            double prev = *std::max_element(act_g.begin(), act_g.begin() + mid);
            nu_med = 0.5 * (nu_med + prev);
        }
        double sum_sc = 0.0;
        double wg = 0.0;
        double min_g_all = std::numeric_limits<double>::infinity();
        bool all_pos_d = true;
        for (int64_t j = 0; j < p; ++j) {
            double gj = gr[j];
            if (gj < min_g_all) min_g_all = gj;
            wg += wv[j] * gj;
            double gam = gj - nu_med;
            bool act = wv[j] > 0.0;
            double r = act ? gam : std::min(gam, 0.0);
            if (!(d_raw[j] > 0.0)) all_pos_d = false;
            else sum_sc += (r * r) / d_raw[j];
        }
        double gsc = all_pos_d ? sum_sc : std::numeric_limits<double>::infinity();
        double glin = 2.0 * std::max(0.0, wg - total_mass * min_g_all);
        return {gsc, glin};
    };

    // Persistent incremental G_SS cache across polish attempts & rounds!
    std::vector<int32_t> S_cached;
    std::vector<double> G_cached;
    std::vector<double> U_buf;

    int polish_attempts = 0, polish_rounds = 0, max_supp = 0;
    double polish_s = 0.0, gram_sub_s = 0.0, chol_sub_s = 0.0, spmv_pol_s = 0.0;
    double best_gap = std::numeric_limits<double>::infinity();
    double final_chi2_rest = 0.0, final_chi2_mass = 0.0, final_chi2_kin = 0.0;
    bool certified = false;

    auto symv_sub_upper = [&](int64_t k, const double* H, const double* xv, double* yv) {
#ifdef USE_MKL
        cblas_dsymv(CblasColMajor, CblasUpper, static_cast<MKL_INT>(k), 1.0, H, static_cast<MKL_INT>(k), xv, 1, 0.0, yv, 1);
#else
        std::memset(yv, 0, static_cast<size_t>(k) * sizeof(double));
        for (int64_t jj = 0; jj < k; ++jj) {
            const double* col = H + static_cast<size_t>(jj) * k;
            double xj = xv[jj], acc = 0.0;
            for (int64_t ii = 0; ii < jj; ++ii) { yv[ii] += col[ii] * xj; acc += col[ii] * xv[ii]; }
            yv[jj] += col[jj] * xj + acc;
        }
#endif
    };

    // Solve equality-constrained QP on support S using unit-diagonal Cholesky of (G_SS + diag(d_raw[S]))
    // plus exact matrix-free SpMV residual + 1 iterative refinement step!
    struct SubSol {
        bool ok = false;
        std::vector<double> wS;
        double nu = 0.0;
        double chi2_rest = 0.0, chi2_mass = 0.0, chi2_kin = 0.0;
    };

    // Solve on currently cached (S_cached, G_cached) in unit-diagonal normalized coordinates!
    // Keeps U_buf and inv_sd_cached valid for Schur-complement dpstrf candidate filtering!
    std::vector<double> inv_sd_cached;

    auto eval_full_at_wS = [&](const std::vector<int32_t>& S, const std::vector<double>& wS,
                               std::vector<double>& g_full_out, double& cr, double& cm, double& ck) {
        double tsp = now_sec();
        w.assign(p, 0.0);
        for (size_t i = 0; i < S.size(); ++i) w[S[i]] = wS[i];
        prob->matvec_A(w.data(), y_pm.data(), y_sym.data(), y_asym.data());
        double c_pm = 0.0, c_mass = 0.0, c_km = 0.0;
        for (int64_t i = 0; i < prob->n_pm_rows; ++i) {
            y_pm[i] -= prob->b_pm_T[i];
            c_pm += y_pm[i] * y_pm[i];
        }
        for (int64_t i = 0; i < prob->sym_csc.n_rows; ++i) {
            y_sym[i] -= prob->sym_csc.b[i];
            double r2 = y_sym[i] * y_sym[i];
            if (prob->sym_csc.is_mass[i]) c_mass += r2;
            else c_km += r2;
        }
        for (int64_t i = 0; i < prob->asym_csc.n_rows; ++i) {
            y_asym[i] -= prob->asym_csc.b[i];
            double r2 = y_asym[i] * y_asym[i];
            if (prob->asym_csc.is_mass[i]) c_mass += r2;
            else c_km += r2;
        }
        prob->matvec_AT(y_pm.data(), y_sym.data(), y_asym.data(), g_full_out.data());
        for (size_t i = 0; i < S.size(); ++i) g_full_out[S[i]] += d_raw[S[i]] * wS[i];
        cr = c_pm + c_mass + c_km;
        cm = c_mass;
        ck = c_pm + c_km;
        spmv_pol_s += now_sec() - tsp;
    };

    // Factor & solve directly on (S_cached, G_cached) WITHOUT full 45k SpMV (uses O(k^2) G_cached
    // iterative refinement during drop-only rounds, and exact matrix-free SpMV ONLY when feasible!).
    auto factor_and_solve_cached = [&]() -> SubSol {
        SubSol res;
        const int64_t k = static_cast<int64_t>(S_cached.size());
        if (k <= 0) return res;

        double tc = now_sec();
        U_buf.resize(static_cast<size_t>(k) * static_cast<size_t>(k));
        inv_sd_cached.resize(k);
        for (int64_t i = 0; i < k; ++i) {
            double diag_i = G_cached[i + static_cast<size_t>(i) * k] + d_raw[S_cached[i]];
            inv_sd_cached[i] = (diag_i > 1e-30) ? (1.0 / std::sqrt(diag_i)) : 1.0;
        }
#pragma omp parallel for schedule(dynamic, 32)
        for (int64_t jj = 0; jj < k; ++jj) {
            double sj = inv_sd_cached[jj];
            const double* G_col = G_cached.data() + static_cast<size_t>(jj) * k;
            double* U_col = U_buf.data() + static_cast<size_t>(jj) * k;
            for (int64_t ii = 0; ii < jj; ++ii) U_col[ii] = G_col[ii] * inv_sd_cached[ii] * sj;
            U_col[jj] = 1.0;
        }

        int info = 0;
#ifdef USE_MKL
        info = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k), U_buf.data(), static_cast<MKL_INT>(k));
#else
        info = fallback_dpotrf_upper(static_cast<int>(k), U_buf.data());
#endif
        chol_sub_s += now_sec() - tc;
        if (info != 0) {
            res.ok = false;
            return res;
        }

        std::vector<double> y1(k), y2(k);
        for (int64_t i = 0; i < k; ++i) {
            y1[i] = -inv_sd_cached[i] * prob->v_A[S_cached[i]];
            y2[i] = inv_sd_cached[i];
        }
#ifdef USE_MKL
        LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k), 1, U_buf.data(), static_cast<MKL_INT>(k), y1.data(), static_cast<MKL_INT>(k));
        LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k), 1, U_buf.data(), static_cast<MKL_INT>(k), y2.data(), static_cast<MKL_INT>(k));
#else
        fallback_dpotrs_upper(static_cast<int>(k), U_buf.data(), y1.data());
        fallback_dpotrs_upper(static_cast<int>(k), U_buf.data(), y2.data());
#endif
        double s_schur = 0.0, ay1 = 0.0;
        for (int64_t i = 0; i < k; ++i) {
            s_schur += inv_sd_cached[i] * y2[i];
            ay1 += inv_sd_cached[i] * y1[i];
        }
        if (!(s_schur > 0.0)) {
            res.ok = false;
            return res;
        }
        double nu = -(total_mass + ay1) / s_schur;
        res.wS.resize(k);
        for (int64_t i = 0; i < k; ++i) res.wS[i] = -inv_sd_cached[i] * (y1[i] + nu * y2[i]);

        // Fast O(k^2) multi-step iterative refinement in unit-diagonal u-space (handles kappa(H) ~ 1e13!).
        std::vector<double> uS(k), g_uS(k), rS(k);
        for (int64_t i = 0; i < k; ++i) uS[i] = -(y1[i] + nu * y2[i]);
        std::vector<double> H_S(static_cast<size_t>(k) * static_cast<size_t>(k), 0.0);
#pragma omp parallel for schedule(dynamic, 32)
        for (int64_t jj = 0; jj < k; ++jj) {
            double sj = inv_sd_cached[jj];
            const double* src = G_cached.data() + static_cast<size_t>(jj) * k;
            double* dst = H_S.data() + static_cast<size_t>(jj) * k;
            for (int64_t ii = 0; ii < jj; ++ii) dst[ii] = src[ii] * inv_sd_cached[ii] * sj;
            dst[jj] = 1.0;
        }
        for (int ir_g = 0; ir_g < 3; ++ir_g) {
            symv_sub_upper(k, H_S.data(), uS.data(), g_uS.data());
            double max_r = 0.0, sum_wS = 0.0;
            for (int64_t i = 0; i < k; ++i) {
                double ri = g_uS[i] - inv_sd_cached[i] * prob->v_A[S_cached[i]] + nu * inv_sd_cached[i];
                rS[i] = ri;
                if (std::abs(ri) > max_r) max_r = std::abs(ri);
                sum_wS += inv_sd_cached[i] * uS[i];
            }
            if (max_r <= 1e-13 && std::abs(sum_wS - total_mass) <= 1e-14 * std::max(1.0, total_mass)) break;
#ifdef USE_MKL
            LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k), 1, U_buf.data(), static_cast<MKL_INT>(k), rS.data(), static_cast<MKL_INT>(k));
#else
            fallback_dpotrs_upper(static_cast<int>(k), U_buf.data(), rS.data());
#endif
            double ar = 0.0;
            for (int64_t i = 0; i < k; ++i) ar += inv_sd_cached[i] * rS[i];
            double dnu = (sum_wS - total_mass - ar) / s_schur;
            for (int64_t i = 0; i < k; ++i) uS[i] -= (rS[i] + dnu * y2[i]);
            nu += dnu;
        }
        for (int64_t i = 0; i < k; ++i) res.wS[i] = inv_sd_cached[i] * uS[i];
        res.nu = nu;
        res.ok = true;
        return res;
    };

    // Exact matrix-free refinement on a feasible face S (fixes any G_SS condition-number squaring).
    auto refine_feasible_mf = [&](SubSol& sol, std::vector<double>& g_full_out) {
        const int64_t k = static_cast<int64_t>(S_cached.size());
        eval_full_at_wS(S_cached, sol.wS, g_full_out, sol.chi2_rest, sol.chi2_mass, sol.chi2_kin);
        std::vector<double> rS(k), y2(k);
        double max_rS = 0.0, sum_wS = 0.0;
        for (int64_t i = 0; i < k; ++i) {
            double ri = inv_sd_cached[i] * (g_full_out[S_cached[i]] + sol.nu);
            rS[i] = ri;
            y2[i] = inv_sd_cached[i];
            if (std::abs(ri) > max_rS) max_rS = std::abs(ri);
            sum_wS += sol.wS[i];
        }
        if (max_rS > 1e-11 || std::abs(sum_wS - total_mass) > 1e-12) {
#ifdef USE_MKL
            LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k), 1, U_buf.data(), static_cast<MKL_INT>(k), rS.data(), static_cast<MKL_INT>(k));
            LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k), 1, U_buf.data(), static_cast<MKL_INT>(k), y2.data(), static_cast<MKL_INT>(k));
#else
            fallback_dpotrs_upper(static_cast<int>(k), U_buf.data(), rS.data());
            fallback_dpotrs_upper(static_cast<int>(k), U_buf.data(), y2.data());
#endif
            double s_schur = 0.0, ar = 0.0;
            for (int64_t i = 0; i < k; ++i) {
                s_schur += inv_sd_cached[i] * y2[i];
                ar += inv_sd_cached[i] * rS[i];
            }
            if (s_schur > 0.0) {
                double dnu = (sum_wS - total_mass - ar) / s_schur;
                for (int64_t i = 0; i < k; ++i) sol.wS[i] -= inv_sd_cached[i] * (rS[i] + dnu * y2[i]);
                sol.nu += dnu;
                eval_full_at_wS(S_cached, sol.wS, g_full_out, sol.chi2_rest, sol.chi2_mass, sol.chi2_kin);
            }
        }
    };

    // Primal-dual active-set polish loop with:
    //   1. Round-0 dpstrf basis extraction if S0 is non-PD
    //   2. Fast Cauchy-interlacing drop-only phase (zero 45k SpMV, 5ms G_SS slice!)
    //   3. Exact feasible-face KKT check + Schur-complement dpstrf candidate filtering
    //      that REUSES the already-computed G_cross / G_diag blocks into G_cached!
    auto try_polish_mf = [&]() -> bool {
        double tp0 = now_sec();
        std::vector<std::pair<double, int32_t>> ranked;
        ranked.reserve(static_cast<size_t>(p / 4));
        for (int64_t j = 0; j < p; ++j) {
            if (u[j] > 0.0) ranked.emplace_back(s[j] * u[j], static_cast<int32_t>(j));
        }
        if (ranked.empty()) return false;
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        size_t k_init = 0;
        double cum = 0.0;
        const double target_m = 0.9999 * total_mass;
        const size_t max_init = std::min<size_t>(ranked.size(), 8000);
        while (k_init < max_init) {
            cum += ranked[k_init].first;
            k_init++;
        }
        if (k_init == 0) k_init = std::min<size_t>(ranked.size(), 500);

        polish_attempts++;
        std::vector<double> g_full(p, 0.0), lam(p, 0.0);
        std::unordered_set<uint64_t> seen;

        std::vector<int32_t> S0(k_init);
        for (size_t i = 0; i < k_init; ++i) S0[i] = ranked[i].second;
        std::sort(S0.begin(), S0.end());

        // Build initial G_SS once
        {
            double tg = now_sec();
            std::vector<double> G_new;
            prob->update_gram_incremental(S_cached, G_cached, S0, G_new);
            S_cached = std::move(S0);
            G_cached = std::move(G_new);
            gram_sub_s += now_sec() - tg;
        }

        SubSol sol = factor_and_solve_cached();
        if (!sol.ok) {
            const int64_t k0 = static_cast<int64_t>(S_cached.size());
            double tc = now_sec();
            std::vector<double> H0(static_cast<size_t>(k0) * static_cast<size_t>(k0), 0.0);
#pragma omp parallel for schedule(dynamic, 32)
            for (int64_t jj = 0; jj < k0; ++jj) {
                double sj = inv_sd_cached[jj];
                const double* G_col = G_cached.data() + static_cast<size_t>(jj) * k0;
                double* H_col = H0.data() + static_cast<size_t>(jj) * k0;
                for (int64_t ii = 0; ii < jj; ++ii) H_col[ii] = G_col[ii] * inv_sd_cached[ii] * sj;
                H_col[jj] = 1.0;
            }
            std::vector<int32_t> S_indep;
#ifdef USE_MKL
            std::vector<lapack_int> piv(k0, 0);
            lapack_int rank = 0;
            LAPACKE_dpstrf(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k0), H0.data(), static_cast<MKL_INT>(k0), piv.data(), &rank, 1e-12);
            S_indep.reserve(static_cast<size_t>(rank));
            for (int i = 0; i < static_cast<int>(rank); ++i) S_indep.push_back(S_cached[static_cast<size_t>(piv[i] - 1)]);
#else
            std::vector<int> piv(k0, 0);
            int rank = 0;
            fallback_dpstrf_upper(static_cast<int>(k0), H0.data(), piv.data(), &rank, 1e-12);
            S_indep.reserve(static_cast<size_t>(rank));
            for (int i = 0; i < rank; ++i) S_indep.push_back(S_cached[static_cast<size_t>(piv[i] - 1)]);
#endif
            chol_sub_s += now_sec() - tc;
            std::sort(S_indep.begin(), S_indep.end());
            std::fprintf(stderr, "    [MF-pol init] |S0|=%lld non-PD -> dpstrf kept %zu\n", (long long)k0, S_indep.size());
            std::fflush(stderr);
            double tg = now_sec();
            std::vector<double> G_slice;
            prob->update_gram_incremental(S_cached, G_cached, S_indep, G_slice);
            S_cached = std::move(S_indep);
            G_cached = std::move(G_slice);
            gram_sub_s += now_sec() - tg;
            sol = factor_and_solve_cached();
        }
        if (!sol.ok) {
            polish_s += now_sec() - tp0;
            return false;
        }

        int feas_checks = 0;
        bool has_best_feas = false;
        std::vector<double> w_best_feas(p, 0.0);

        for (int rd = 0; rd < polish_max_rounds; ++rd) {
            uint64_t h = hash_support(S_cached);
            if (seen.count(h)) break;
            seen.insert(h);
            polish_rounds++;
            if (static_cast<int>(S_cached.size()) > max_supp) max_supp = static_cast<int>(S_cached.size());

            int n_drop = 0;
            for (size_t i = 0; i < S_cached.size(); ++i) {
                if (!(sol.wS[i] > 0.0)) n_drop++;
            }

            // Phase 1: Fast Cauchy-interlacing drop-only (5ms slice of G_cached, ZERO full SpMV!)
            if (n_drop > 0) {
                if (rd == 0 || rd % 10 == 0) {
                    std::fprintf(
                        stderr, "    [MF-pol rd=%2d] DROP |S|=%5zu -> %5zu (drop=%4d, G=%.2fs C=%.2fs)\n",
                        rd + 1, S_cached.size(), S_cached.size() - static_cast<size_t>(n_drop), n_drop, gram_sub_s, chol_sub_s
                    );
                    std::fflush(stderr);
                }
                std::vector<int32_t> S_keep;
                S_keep.reserve(S_cached.size() - static_cast<size_t>(n_drop));
                for (size_t i = 0; i < S_cached.size(); ++i) {
                    if (sol.wS[i] > 0.0) S_keep.push_back(S_cached[i]);
                }
                if (S_keep.empty()) break;
                double tg = now_sec();
                std::vector<double> G_slice;
                prob->update_gram_incremental(S_cached, G_cached, S_keep, G_slice);
                S_cached = std::move(S_keep);
                G_cached = std::move(G_slice);
                gram_sub_s += now_sec() - tg;
                sol = factor_and_solve_cached();
                if (!sol.ok) break;
                continue;
            }

            // Phase 2: Exact feasible face minimum! Run exact matrix-free refinement + full gradient!
            refine_feasible_mf(sol, g_full);
            bool still_pos = true;
            for (size_t i = 0; i < S_cached.size(); ++i) {
                if (!(sol.wS[i] > 0.0)) { still_pos = false; break; }
            }
            if (!still_pos) {
                std::vector<int32_t> S_keep;
                for (size_t i = 0; i < S_cached.size(); ++i) {
                    if (sol.wS[i] > 0.0) S_keep.push_back(S_cached[i]);
                }
                if (S_keep.empty() || S_keep.size() == S_cached.size()) break;
                double tg = now_sec();
                std::vector<double> G_slice;
                prob->update_gram_incremental(S_cached, G_cached, S_keep, G_slice);
                S_cached = std::move(S_keep);
                G_cached = std::move(G_slice);
                gram_sub_s += now_sec() - tg;
                sol = factor_and_solve_cached();
                if (!sol.ok) break;
                continue;
            }

            feas_checks++;
            w.assign(p, 0.0);
            for (size_t i = 0; i < S_cached.size(); ++i) w[S_cached[i]] = sol.wS[i];
            for (int64_t j = 0; j < p; ++j) lam[j] = g_full[j] + sol.nu;
            for (int32_t idx : S_cached) lam[idx] = 0.0;

            auto [gsc, glin] = kkt_gap_raw(g_full.data(), w.data());
            double gap = std::min(gsc, glin);
            if (gap < best_gap) {
                best_gap = gap;
                w_best_feas = w;
                has_best_feas = true;
            }
            if (gap <= polish_tol) {
                double sw = 0.0;
                for (int32_t idx : S_cached) sw += w[idx];
                if (sw > 0.0 && std::abs(sw - total_mass) > 1e-15 * total_mass) {
                    double sc = total_mass / sw;
                    for (int32_t idx : S_cached) w[idx] *= sc;
                }
                std::memcpy(w_out, w.data(), static_cast<size_t>(p) * sizeof(double));
                final_chi2_rest = sol.chi2_rest;
                final_chi2_mass = sol.chi2_mass;
                final_chi2_kin = sol.chi2_kin;
                certified = true;
                polish_s += now_sec() - tp0;
                return true;
            }

            // Rank violating orbits by EXACT scale-invariant 1D chi2 decrease:
            //   lam[j] / sqrt(diag_A[j] + d_raw[j])  (most negative first!)
            std::vector<std::pair<double, int32_t>> neg;
            neg.reserve(4096);
            for (int64_t j = 0; j < p; ++j) {
                if (lam[j] < -1e-15) {
                    double hj = prob->diag_A[j] + d_raw[j];
                    double sc = lam[j] / std::sqrt(std::max(hj, 1e-30));
                    neg.emplace_back(sc, static_cast<int32_t>(j));
                }
            }
            if (neg.empty() || rd + 1 >= polish_max_rounds) break;
            std::sort(neg.begin(), neg.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

            const int batch_sz = (polish_max_add > 0) ? polish_max_add : 1000;
            const int64_t k_cur = static_cast<int64_t>(S_cached.size());

            // Schur-complement dpstrf candidate filter that REUSES computed G_cross & G_diag!
            std::vector<int32_t> C_batch;
            std::vector<double> G_cross, G_diag;
            std::vector<int> good_local_pos;
            size_t offset = 0;
            int batches_tried = 0;

            while (offset < neg.size() && batches_tried < 4) {
                size_t end = std::min(neg.size(), offset + static_cast<size_t>(batch_sz));
                C_batch.clear();
                C_batch.reserve(end - offset);
                for (size_t i = offset; i < end; ++i) C_batch.push_back(neg[i].second);
                const int64_t m_cand = static_cast<int64_t>(C_batch.size());

                double tg = now_sec();
                prob->compute_gram_blocks(S_cached, C_batch, G_cross, G_diag);
                gram_sub_s += now_sec() - tg;

                double tc = now_sec();
                std::vector<double> inv_sd_c(m_cand);
                for (int64_t j = 0; j < m_cand; ++j) {
                    double dj = G_diag[j + static_cast<size_t>(j) * m_cand] + d_raw[C_batch[j]];
                    inv_sd_c[j] = (dj > 1e-30) ? (1.0 / std::sqrt(dj)) : 1.0;
                }
                std::vector<double> H12(static_cast<size_t>(k_cur) * static_cast<size_t>(m_cand));
                std::vector<double> H22(static_cast<size_t>(m_cand) * static_cast<size_t>(m_cand), 0.0);
#pragma omp parallel for schedule(static)
                for (int64_t jj = 0; jj < m_cand; ++jj) {
                    double sj = inv_sd_c[jj];
                    const double* gc = G_cross.data() + static_cast<size_t>(jj) * k_cur;
                    double* h12 = H12.data() + static_cast<size_t>(jj) * k_cur;
                    for (int64_t ii = 0; ii < k_cur; ++ii) h12[ii] = gc[ii] * inv_sd_cached[ii] * sj;
                    const double* gd = G_diag.data() + static_cast<size_t>(jj) * m_cand;
                    double* h22 = H22.data() + static_cast<size_t>(jj) * m_cand;
                    for (int64_t ii = 0; ii < jj; ++ii) h22[ii] = gd[ii] * inv_sd_c[ii] * sj;
                    h22[jj] = 1.0;
                }
#ifdef USE_MKL
                cblas_dtrsm(
                    CblasColMajor, CblasLeft, CblasUpper, CblasTrans, CblasNonUnit,
                    static_cast<MKL_INT>(k_cur), static_cast<MKL_INT>(m_cand),
                    1.0, U_buf.data(), static_cast<MKL_INT>(k_cur),
                    H12.data(), static_cast<MKL_INT>(k_cur)
                );
                cblas_dsyrk(
                    CblasColMajor, CblasUpper, CblasTrans,
                    static_cast<MKL_INT>(m_cand), static_cast<MKL_INT>(k_cur),
                    -1.0, H12.data(), static_cast<MKL_INT>(k_cur),
                    1.0, H22.data(), static_cast<MKL_INT>(m_cand)
                );
                std::vector<lapack_int> piv(m_cand, 0);
                lapack_int rank = 0;
                LAPACKE_dpstrf(
                    LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(m_cand),
                    H22.data(), static_cast<MKL_INT>(m_cand), piv.data(), &rank, 1e-14
                );
                good_local_pos.clear();
                for (int i = 0; i < static_cast<int>(rank); ++i) good_local_pos.push_back(static_cast<int>(piv[i] - 1));
#else
                fallback_dtrsm_left_upper_trans(static_cast<int>(k_cur), static_cast<int>(m_cand), U_buf.data(), H12.data());
                fallback_dsyrk_upper_downdate(static_cast<int>(m_cand), static_cast<int>(k_cur), H12.data(), H22.data());
                std::vector<int> piv(m_cand, 0);
                int rank = 0;
                fallback_dpstrf_upper(static_cast<int>(m_cand), H22.data(), piv.data(), &rank, 1e-14);
                good_local_pos.clear();
                for (int i = 0; i < rank; ++i) good_local_pos.push_back(piv[i] - 1);
#endif
                chol_sub_s += now_sec() - tc;
                batches_tried++;
                if (!good_local_pos.empty()) break;
                offset = end;
            }

            std::fprintf(
                stderr, "    [MF-pol rd=%2d] FEAS#%d |S|=%5zu viol=%5zu add=%4zu gap_sc=%.2e gap_lin=%.2e (G=%.2fs C=%.2fs Sp=%.2fs)\n",
                rd + 1, feas_checks, S_cached.size(), neg.size(), good_local_pos.size(),
                gsc, glin, gram_sub_s, chol_sub_s, spmv_pol_s
            );
            std::fflush(stderr);

            if (good_local_pos.empty()) {
                // Exact Simplex/Lawson-Hanson 1-for-1 basis exchange on the top collinear violating orbit!
                const int64_t k = static_cast<int64_t>(S_cached.size());
                std::vector<double> y2(k), x_dep(k);
                for (int64_t i = 0; i < k; ++i) y2[i] = inv_sd_cached[i];
#ifdef USE_MKL
                LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k), 1, U_buf.data(), static_cast<MKL_INT>(k), y2.data(), static_cast<MKL_INT>(k));
#else
                fallback_dpotrs_upper(static_cast<int>(k), U_buf.data(), y2.data());
#endif
                double s_schur = 0.0;
                for (int64_t i = 0; i < k; ++i) s_schur += inv_sd_cached[i] * y2[i];

                bool exchanged = false;
                for (size_t try_i = 0; try_i < std::min<size_t>(neg.size(), 16); ++try_i) {
                    int32_t j_new = neg[try_i].second;
                    std::vector<int32_t> one_c = {j_new};
                    std::vector<double> gc1, gd1;
                    double tg = now_sec();
                    prob->compute_gram_blocks(S_cached, one_c, gc1, gd1);
                    gram_sub_s += now_sec() - tg;
                    for (int64_t i = 0; i < k; ++i) x_dep[i] = inv_sd_cached[i] * gc1[i];
#ifdef USE_MKL
                    LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(k), 1, U_buf.data(), static_cast<MKL_INT>(k), x_dep.data(), static_cast<MKL_INT>(k));
#else
                    fallback_dpotrs_upper(static_cast<int>(k), U_buf.data(), x_dep.data());
#endif
                    double axd = 0.0;
                    for (int64_t i = 0; i < k; ++i) axd += inv_sd_cached[i] * x_dep[i];
                    double dnu = (s_schur > 0.0) ? ((1.0 - axd) / s_schur) : 0.0;
                    int64_t leave_i = -1;
                    double min_ratio = std::numeric_limits<double>::infinity();
                    for (int64_t i = 0; i < k; ++i) {
                        double ds = -inv_sd_cached[i] * (x_dep[i] + dnu * y2[i]);
                        if (ds < -1e-14) {
                            double ratio = -sol.wS[i] / ds;
                            if (ratio < min_ratio) {
                                min_ratio = ratio;
                                leave_i = i;
                            }
                        }
                    }
                    if (leave_i < 0) continue;
                    std::vector<int32_t> S_cand = S_cached;
                    S_cand[static_cast<size_t>(leave_i)] = j_new;
                    std::sort(S_cand.begin(), S_cand.end());
                    if (!seen.count(hash_support(S_cand))) {
                        double tg2 = now_sec();
                        std::vector<double> G_new;
                        prob->update_gram_incremental(S_cached, G_cached, S_cand, G_new);
                        gram_sub_s += now_sec() - tg2;
                        auto S_bak = std::move(S_cached);
                        auto G_bak = std::move(G_cached);
                        S_cached = std::move(S_cand);
                        G_cached = std::move(G_new);
                        auto nxt = factor_and_solve_cached();
                        if (nxt.ok) {
                            sol = std::move(nxt);
                            exchanged = true;
                            break;
                        }
                        S_cached = std::move(S_bak);
                        G_cached = std::move(G_bak);
                    }
                }
                if (!exchanged) break;
                continue;
            }

            // Merge S_cached + C_batch[good_local_pos] directly into sorted (S_next, G_next)
            // REUSING G_cached, G_cross, and G_diag (ZERO matrix-free recomputation!!)!
            const int64_t m_cand = static_cast<int64_t>(C_batch.size());
            size_t k_take = good_local_pos.size();
            bool added = false;
            while (k_take >= 1) {
                struct Entry { int32_t orb; bool is_old; int32_t pos; };
                std::vector<Entry> merged;
                merged.reserve(static_cast<size_t>(k_cur) + k_take);
                for (int64_t i = 0; i < k_cur; ++i) merged.push_back({S_cached[i], true, static_cast<int32_t>(i)});
                for (size_t i = 0; i < k_take; ++i) merged.push_back({C_batch[good_local_pos[i]], false, good_local_pos[i]});
                std::sort(merged.begin(), merged.end(), [](const Entry& a, const Entry& b) { return a.orb < b.orb; });

                const int64_t kn = static_cast<int64_t>(merged.size());
                std::vector<int32_t> S_next(kn);
                for (int64_t i = 0; i < kn; ++i) S_next[i] = merged[i].orb;

                if (!seen.count(hash_support(S_next))) {
                    std::vector<double> G_next(static_cast<size_t>(kn) * static_cast<size_t>(kn), 0.0);
#pragma omp parallel for schedule(dynamic, 32)
                    for (int64_t jj = 0; jj < kn; ++jj) {
                        double* dst_col = G_next.data() + static_cast<size_t>(jj) * kn;
                        const Entry& ej = merged[jj];
                        for (int64_t ii = 0; ii <= jj; ++ii) {
                            const Entry& ei = merged[ii];
                            if (ei.is_old && ej.is_old) {
                                int64_t r = std::min(ei.pos, ej.pos), c = std::max(ei.pos, ej.pos);
                                dst_col[ii] = G_cached[r + static_cast<size_t>(c) * k_cur];
                            } else if (ei.is_old && !ej.is_old) {
                                dst_col[ii] = G_cross[ei.pos + static_cast<size_t>(ej.pos) * k_cur];
                            } else if (!ei.is_old && ej.is_old) {
                                dst_col[ii] = G_cross[ej.pos + static_cast<size_t>(ei.pos) * k_cur];
                            } else {
                                int64_t r = std::min(ei.pos, ej.pos), c = std::max(ei.pos, ej.pos);
                                dst_col[ii] = G_diag[r + static_cast<size_t>(c) * m_cand];
                            }
                        }
                    }
                    auto S_backup = std::move(S_cached);
                    auto G_backup = std::move(G_cached);
                    S_cached = std::move(S_next);
                    G_cached = std::move(G_next);
                    auto nxt = factor_and_solve_cached();
                    if (nxt.ok) {
                        sol = std::move(nxt);
                        added = true;
                        break;
                    }
                    S_cached = std::move(S_backup);
                    G_cached = std::move(G_backup);
                }
                k_take /= 2;
            }
            if (!added) break;
        }

        if (has_best_feas) {
            for (int64_t j = 0; j < p; ++j) u[j] = w_best_feas[j] / s[j];
        }
        polish_s += now_sec() - tp0;
        return false;
    };

    // Matrix-Free Working-Set Exact Subproblem QP (MF-WSEQP / MF-WSEQP-MP):
    // Strictly monotone, zero-cycling, zero-collinear-crash exact-KKT solver that NEVER forms 45k x 45k G!
    // When mp_pm=true (MF-WSEQP-MP), discovery rounds use float32 AVX-512 ssyrk/sgemm on per-aperture
    // normalized PM rows (~500+ GF/s) while CSC and every outer gradient/KKT check stay 100% exact float64;
    // upon reaching near-optimal support (viol<=60 or gap<=5.0), it flushes U_cache and performs a
    // single-shot 100% exact float64 Gram build + Cholesky certification (zero accuracy loss!).
    auto run_wseqp_mf = [&](bool mp_pm = false) -> bool {
        double tw0 = now_sec();
        polish_attempts++;
        bool pm_f32_active = mp_pm;

        // Initial working set W from scale-invariant u_j = w_j * sqrt(h_j) positive orbits
        // Cap at 1500 for cold-start MF-WSEQP/MF-WSEQP-MP, 4500 after SPG, or 20000 after Stage-1 SubSpMV!
        const size_t init_cap = (fo_method == 4 || fo_method == 7) ? 1500 : ((fo_method == 6) ? 20000 : 4500);
        std::vector<int32_t> W;
        std::vector<double> w_cur(p, 0.0);
        {
            std::vector<std::pair<double, int32_t>> pos;
            pos.reserve(static_cast<size_t>(p / 4));
            for (int64_t j = 0; j < p; ++j) {
                double wj = s[j] * u[j];
                if (wj > 0.0) {
                    double hj = prob->diag_A[j] + d_raw[j];
                    pos.emplace_back(wj * std::sqrt(std::max(hj, 1e-30)), static_cast<int32_t>(j));
                }
            }
            if (pos.empty()) return false;
            if (pos.size() > init_cap) {
                std::sort(pos.begin(), pos.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                pos.resize(init_cap);
            }
            W.resize(pos.size());
            double sw = 0.0;
            for (size_t i = 0; i < pos.size(); ++i) {
                W[i] = pos[i].second;
                sw += s[W[i]] * u[W[i]];
            }
            std::sort(W.begin(), W.end());
            double sc = (sw > 0.0) ? (total_mass / sw) : 1.0;
            for (int32_t idx : W) w_cur[idx] = s[idx] * u[idx] * sc;
        }

        // Self-Compacting Orbit-Pair Gram Cache U_cache (<= 7500 orbits = <= 450 MB):
        // Never keeps dead out=1 orbits; compacts to active support S when full instead of disabling!
        constexpr int64_t MAX_U_CACHE = 7500;
        std::vector<int32_t> U_orbs;
        std::vector<int32_t> orb_to_u(static_cast<size_t>(p), -1);
        std::vector<double> G_U;
        auto compact_u_cache_to = [&](const std::vector<int32_t>& keep_orbs) {
            if (U_orbs.empty()) return;
            const int64_t m_old = static_cast<int64_t>(U_orbs.size());
            std::vector<int32_t> old_slots;
            std::vector<int32_t> new_U;
            old_slots.reserve(keep_orbs.size());
            new_U.reserve(keep_orbs.size());
            for (int32_t orb : keep_orbs) {
                int32_t sl = orb_to_u[orb];
                if (sl >= 0) {
                    old_slots.push_back(sl);
                    new_U.push_back(orb);
                }
            }
            const int64_t m_new = static_cast<int64_t>(new_U.size());
            std::vector<double> G_new(static_cast<size_t>(m_new) * static_cast<size_t>(m_new), 0.0);
#pragma omp parallel for schedule(dynamic, 32)
            for (int64_t jj = 0; jj < m_new; ++jj) {
                int64_t uj = old_slots[jj];
                double* dst_col = G_new.data() + static_cast<size_t>(jj) * m_new;
                for (int64_t ii = 0; ii <= jj; ++ii) {
                    int64_t ui = old_slots[ii];
                    int64_t r = (ui <= uj) ? ui : uj;
                    int64_t c = (ui <= uj) ? uj : ui;
                    dst_col[ii] = G_U[r + static_cast<size_t>(c) * m_old];
                }
            }
            for (int32_t orb : U_orbs) orb_to_u[orb] = -1;
            for (int64_t i = 0; i < m_new; ++i) orb_to_u[new_U[i]] = static_cast<int32_t>(i);
            U_orbs = std::move(new_U);
            G_U = std::move(G_new);
        };

        std::vector<double> g_full(p, 0.0);
        double prev_gap = std::numeric_limits<double>::infinity();
        const int max_outer = (polish_max_rounds > 0) ? polish_max_rounds : 35;
        const bool adaptive_add = (polish_max_add < 0);
        const int base_add_cap = (polish_max_add > 0) ? polish_max_add : 1500;
        int total_inner_spg = 0;
        bool polish_snap_tried = false;
        bool force_exact_sub = false;
        std::unordered_set<uint64_t> seen_outer_f32;
        std::unordered_set<uint64_t> seen_outer_f64;

        for (int outer = 0; outer < max_outer; ++outer) {
            polish_rounds++;
            const int64_t k = static_cast<int64_t>(W.size());
            if (static_cast<int>(k) > max_supp) max_supp = static_cast<int>(k);

            // 1. Incrementally obtain exact G_WW (k x k upper-tri unregularised)
            double tg0 = now_sec();
            {
                std::vector<int32_t> brand_new;
                brand_new.reserve(static_cast<size_t>(k));
                for (int32_t orb : W) {
                    if (orb_to_u[orb] < 0) brand_new.push_back(orb);
                }
                if (static_cast<int64_t>(U_orbs.size() + brand_new.size()) > MAX_U_CACHE) {
                    // Compact U_cache down to W intersect U_orbs (retaining all live pairs, dropping dead orbits!)
                    compact_u_cache_to(W);
                }
                const int64_t m_old = static_cast<int64_t>(U_orbs.size());
                const int64_t m_add = static_cast<int64_t>(brand_new.size());
                if (m_old + m_add <= MAX_U_CACHE) {
                    if (m_old == 0) {
                        U_orbs = brand_new;
                        for (int64_t i = 0; i < m_add; ++i) orb_to_u[U_orbs[i]] = static_cast<int32_t>(i);
                        prob->build_gram_full(U_orbs, G_U, pm_f32_active);
                    } else if (m_add > 0) {
                        std::vector<double> G_cross, G_diag;
                        prob->compute_gram_blocks(U_orbs, brand_new, G_cross, G_diag, pm_f32_active);
                        const int64_t m_new = m_old + m_add;
                        std::vector<double> G_U_next(static_cast<size_t>(m_new) * static_cast<size_t>(m_new), 0.0);
#pragma omp parallel for schedule(static)
                        for (int64_t jj = 0; jj < m_old; ++jj) {
                            std::memcpy(
                                G_U_next.data() + static_cast<size_t>(jj) * m_new,
                                G_U.data() + static_cast<size_t>(jj) * m_old,
                                static_cast<size_t>(jj + 1) * sizeof(double)
                            );
                        }
#pragma omp parallel for schedule(static)
                        for (int64_t jj = 0; jj < m_add; ++jj) {
                            double* dst_col = G_U_next.data() + static_cast<size_t>(m_old + jj) * m_new;
                            std::memcpy(dst_col, G_cross.data() + static_cast<size_t>(jj) * m_old, static_cast<size_t>(m_old) * sizeof(double));
                            std::memcpy(dst_col + m_old, G_diag.data() + static_cast<size_t>(jj) * m_add, static_cast<size_t>(jj + 1) * sizeof(double));
                        }
                        for (int64_t i = 0; i < m_add; ++i) {
                            orb_to_u[brand_new[i]] = static_cast<int32_t>(m_old + i);
                            U_orbs.push_back(brand_new[i]);
                        }
                        G_U = std::move(G_U_next);
                    }
                    // Gather k x k G_cached from G_U in < 2 ms!
                    const int64_t m_cur = static_cast<int64_t>(U_orbs.size());
                    G_cached.assign(static_cast<size_t>(k) * static_cast<size_t>(k), 0.0);
                    std::vector<int32_t> w_slot(static_cast<size_t>(k));
                    for (int64_t i = 0; i < k; ++i) w_slot[i] = orb_to_u[W[i]];
#pragma omp parallel for schedule(dynamic, 32)
                    for (int64_t jj = 0; jj < k; ++jj) {
                        int64_t uj = w_slot[jj];
                        double* dst_col = G_cached.data() + static_cast<size_t>(jj) * k;
                        for (int64_t ii = 0; ii <= jj; ++ii) {
                            int64_t ui = w_slot[ii];
                            int64_t r = (ui <= uj) ? ui : uj;
                            int64_t c = (ui <= uj) ? uj : ui;
                            dst_col[ii] = G_U[r + static_cast<size_t>(c) * m_cur];
                        }
                    }
                    S_cached = W;
                } else {
                    // Single working set exceeds MAX_U_CACHE (e.g. 15k ridge): use incremental S_cached directly!
                    for (int32_t orb : U_orbs) orb_to_u[orb] = -1;
                    U_orbs.clear();
                    G_U.clear();
                    G_U.shrink_to_fit();
                    std::vector<double> G_new;
                    prob->update_gram_incremental(S_cached, G_cached, W, G_new, pm_f32_active);
                    S_cached = W;
                    G_cached = std::move(G_new);
                }
            }
            gram_sub_s += now_sec() - tg0;

            // 2. Unit-diagonal normalize H_u (k x k) for scale-invariant inner SPG-BB + Cholesky snap!
            std::vector<double> inv_sd(k), q_u(k), u_sub(k), u_new_sub(k), g_sub(k), d_sub(k), Hd_sub(k), tmp_sub(k);
            for (int64_t i = 0; i < k; ++i) {
                int32_t gi = W[i];
                double d = G_cached[i + static_cast<size_t>(i) * k] + d_raw[gi];
                inv_sd[i] = (d > 1e-30) ? (1.0 / std::sqrt(d)) : 1.0;
                q_u[i] = -prob->v_A[gi] * inv_sd[i];
                u_sub[i] = w_cur[gi] / inv_sd[i];
            }
            std::vector<double> H_u(static_cast<size_t>(k) * static_cast<size_t>(k), 0.0);
#pragma omp parallel for schedule(dynamic, 32)
            for (int64_t jj = 0; jj < k; ++jj) {
                double sj = inv_sd[jj];
                const double* src = G_cached.data() + static_cast<size_t>(jj) * k;
                double* dst = H_u.data() + static_cast<size_t>(jj) * k;
                for (int64_t ii = 0; ii < jj; ++ii) dst[ii] = src[ii] * inv_sd[ii] * sj;
                dst[jj] = 1.0;
            }

            auto eval_sub = [&](const std::vector<double>& uv, std::vector<double>& gu) -> double {
                symv_sub_upper(k, H_u.data(), uv.data(), gu.data());
                double f = 0.0;
                for (int64_t i = 0; i < k; ++i) {
                    f += 0.5 * uv[i] * gu[i] + q_u[i] * uv[i];
                    gu[i] += q_u[i];
                }
                return f;
            };

            (void)eval_sub(u_sub, g_sub);
            // Zero-cancellation relative objective df(u) = f(u) - f(u_init) = 0.5 * (g_init + g(u))^T (u - u_init).
            // Avoids float64 ULP cancellation against 0.5*||b||^2 ~ 1e7 when |df| ~ 1e-9 (high-diag_A orbits)!
            const std::vector<double> u_init_sub = u_sub;
            const std::vector<double> g_init_sub = g_sub;
            auto rel_df_from_grad = [&](const std::vector<double>& uv, const std::vector<double>& gu) -> double {
                double df = 0.0;
                for (int64_t i = 0; i < k; ++i) df += 0.5 * (g_init_sub[i] + gu[i]) * (uv[i] - u_init_sub[i]);
                return df;
            };
            double df_sub = 0.0;
            double df_best_sub = 0.0;
            std::vector<double> u_best_sub = u_sub;

            double alpha_sub = 1.0;
            {
                for (int64_t i = 0; i < k; ++i) tmp_sub[i] = u_sub[i] - 1e-3 * g_sub[i];
                project_weighted_simplex(tmp_sub.data(), inv_sd.data(), total_mass, k, u_new_sub.data());
                double ds2 = 0.0;
                for (int64_t i = 0; i < k; ++i) { d_sub[i] = u_new_sub[i] - u_sub[i]; ds2 += d_sub[i] * d_sub[i]; }
                if (ds2 > 1e-30) {
                    symv_sub_upper(k, H_u.data(), d_sub.data(), Hd_sub.data());
                    double dHd = 0.0;
                    for (int64_t i = 0; i < k; ++i) dHd += d_sub[i] * Hd_sub[i];
                    if (dHd > 1e-30) alpha_sub = ds2 / dHd;
                }
            }

            const bool tight_phase = (prev_gap < 1e2) || force_exact_sub || !pm_f32_active;
            const double inner_tol = tight_phase
                ? std::max(polish_tol * 0.05, std::min(1e-2, prev_gap * 1e-4))
                : std::max(1e-2, std::min(1e2, prev_gap * 1e-2));
            const int inner_budget = tight_phase ? 150 : 30;
            constexpr int M_HIST = 10;
            std::vector<double> df_hist(M_HIST, 0.0);

            for (int it = 1; it <= inner_budget; ++it) {
                total_inner_spg++;
                for (int64_t i = 0; i < k; ++i) tmp_sub[i] = u_sub[i] - alpha_sub * g_sub[i];
                project_weighted_simplex(tmp_sub.data(), inv_sd.data(), total_mass, k, u_new_sub.data());
                double gd = 0.0;
                for (int64_t i = 0; i < k; ++i) { d_sub[i] = u_new_sub[i] - u_sub[i]; gd += g_sub[i] * d_sub[i]; }
                if (gd >= -1e-30) break;
                symv_sub_upper(k, H_u.data(), d_sub.data(), Hd_sub.data());
                double dHd = 0.0;
                for (int64_t i = 0; i < k; ++i) dHd += d_sub[i] * Hd_sub[i];
                double df_ref = *std::max_element(df_hist.begin(), df_hist.end());
                double lam = (df_sub + gd + 0.5 * dHd > df_ref + 1e-4 * gd && dHd > 0.0)
                                 ? std::max(0.0, std::min(1.0, -gd / dHd))
                                 : 1.0;
                double ss = 0.0, sy = 0.0, yy = 0.0;
                for (int64_t i = 0; i < k; ++i) {
                    double stp = lam * d_sub[i], yi = lam * Hd_sub[i];
                    u_sub[i] += stp; g_sub[i] += yi;
                    ss += stp * stp; sy += stp * yi; yy += yi * yi;
                }
                if (lam == 1.0) for (int64_t i = 0; i < k; ++i) if (u_new_sub[i] == 0.0) u_sub[i] = 0.0;
                df_sub = df_sub + lam * gd + 0.5 * lam * lam * dHd;
                df_hist[it % M_HIST] = df_sub;
                if (df_sub < df_best_sub) { df_best_sub = df_sub; u_best_sub = u_sub; }
                alpha_sub = (sy > 1e-30) ? std::max(1e-12, std::min(1e12, (it % 2 == 1) ? (ss / sy) : (sy / std::max(yy, 1e-30)))) : 1.0;
                if (it % 20 == 0 || it == inner_budget) {
                    (void)eval_sub(u_sub, g_sub);
                    df_sub = rel_df_from_grad(u_sub, g_sub);
                    if (df_sub < df_best_sub) { df_best_sub = df_sub; u_best_sub = u_sub; }
                    double ug = 0.0, min_ga = std::numeric_limits<double>::infinity();
                    for (int64_t i = 0; i < k; ++i) {
                        ug += u_sub[i] * g_sub[i];
                        double ga = g_sub[i] / inv_sd[i];
                        if (ga < min_ga) min_ga = ga;
                    }
                    if (2.0 * std::max(0.0, ug - total_mass * min_ga) <= inner_tol) break;
                }
            }

            // 2-Phase Exact Inner Active-Set Cholesky Solver on (H_u, q_u, inv_sd):
            //   Phase 1 (Fast Block Mode): bulk-drop + bulk-add (1-5 dpotrf calls, <0.5s on 99.9% of models).
            //   Phase 2 (Exact Nocedal-Wright Algorithm 16.3 Rescue): triggers ONLY in tight_phase if Phase 1
            //            hits a block-pivoting cycle (e.g. mutually collinear high-diag_A orbits). Uses exact
            //            single-violator Rank-1 Cholesky Append (O(ka^2) dtrsv) + exact primal blocking steps
            //            with strictly positive u_feas -> mathematically guaranteed finite monotonic termination!
            bool has_last_chol = false;
            std::vector<double> last_U, last_aS, last_y2;
            double last_s_schur = 0.0, last_nu = 0.0;
            {
                double tc0 = now_sec();

                auto factor_act_u = [&](const std::vector<int32_t>& a_idx, std::vector<double>& U_out, double& min_du_out) -> int {
                    const int64_t ka = static_cast<int64_t>(a_idx.size());
                    U_out.resize(static_cast<size_t>(ka) * static_cast<size_t>(ka));
#pragma omp parallel for schedule(dynamic, 32)
                    for (int64_t jj = 0; jj < ka; ++jj) {
                        int32_t cj = a_idx[jj];
                        double* dst = U_out.data() + static_cast<size_t>(jj) * ka;
                        for (int64_t ii = 0; ii <= jj; ++ii) {
                            int32_t ci = a_idx[ii];
                            int32_t r = (ci <= cj) ? ci : cj;
                            int32_t c = (ci <= cj) ? cj : ci;
                            dst[ii] = H_u[r + static_cast<size_t>(c) * k];
                        }
                    }
                    int info = 0;
#ifdef USE_MKL
                    info = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(ka), U_out.data(), static_cast<MKL_INT>(ka));
#else
                    info = fallback_dpotrf_upper(static_cast<int>(ka), U_out.data());
#endif
                    min_du_out = std::numeric_limits<double>::infinity();
                    if (info == 0) {
                        for (int64_t i = 0; i < ka; ++i) {
                            double di = U_out[i + static_cast<size_t>(i) * ka];
                            if (di < min_du_out) min_du_out = di;
                        }
                    }
                    return info;
                };

                auto append_chol_col = [&](const std::vector<int32_t>& a_cur, int32_t j_add,
                                           const std::vector<double>& U_cur, std::vector<double>& U_new,
                                           double& min_du_io) -> bool {
                    const int64_t ka = static_cast<int64_t>(a_cur.size());
                    const int64_t kn = ka + 1;
                    std::vector<double> v(ka);
                    for (int64_t i = 0; i < ka; ++i) {
                        int32_t ci = a_cur[i];
                        int32_t r = (ci <= j_add) ? ci : j_add;
                        int32_t c = (ci <= j_add) ? j_add : ci;
                        v[i] = H_u[r + static_cast<size_t>(c) * k];
                    }
#ifdef USE_MKL
                    cblas_dtrsv(CblasColMajor, CblasUpper, CblasTrans, CblasNonUnit,
                                static_cast<MKL_INT>(ka), U_cur.data(), static_cast<MKL_INT>(ka), v.data(), 1);
#else
                    for (int64_t i = 0; i < ka; ++i) {
                        double sum = v[i];
                        const double* col = U_cur.data() + static_cast<size_t>(i) * ka;
                        for (int64_t r = 0; r < i; ++r) sum -= col[r] * v[r];
                        v[i] = sum / col[i];
                    }
#endif
                    double v2 = 0.0;
                    for (int64_t i = 0; i < ka; ++i) v2 += v[i] * v[i];
                    double diag2 = 1.0 - v2;
                    if (!(diag2 > 1e-15)) return false;
                    double d_new = std::sqrt(diag2);
                    U_new.assign(static_cast<size_t>(kn) * static_cast<size_t>(kn), 0.0);
                    for (int64_t jj = 0; jj < ka; ++jj) {
                        std::memcpy(U_new.data() + static_cast<size_t>(jj) * kn,
                                    U_cur.data() + static_cast<size_t>(jj) * ka,
                                    static_cast<size_t>(jj + 1) * sizeof(double));
                    }
                    double* last_col = U_new.data() + static_cast<size_t>(ka) * kn;
                    std::memcpy(last_col, v.data(), static_cast<size_t>(ka) * sizeof(double));
                    last_col[ka] = d_new;
                    if (d_new < min_du_io) min_du_io = d_new;
                    return true;
                };

                auto solve_eq_u = [&](const std::vector<int32_t>& a_idx, const std::vector<double>& U_cur,
                                      double min_du, std::vector<double>& aS_out, std::vector<double>& y2_out,
                                      double& s_schur_out, double& nu_out,
                                      std::vector<double>& u_snap_out, std::vector<double>& g_snap_out,
                                      double& max_r_out) -> bool {
                    const int64_t ka = static_cast<int64_t>(a_idx.size());
                    std::vector<double> y1(ka);
                    aS_out.resize(ka);
                    y2_out.resize(ka);
                    for (int64_t i = 0; i < ka; ++i) {
                        aS_out[i] = inv_sd[a_idx[i]];
                        y1[i] = q_u[a_idx[i]];
                        y2_out[i] = aS_out[i];
                    }
#ifdef USE_MKL
                    LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(ka), 1, U_cur.data(), static_cast<MKL_INT>(ka), y1.data(), static_cast<MKL_INT>(ka));
                    LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(ka), 1, U_cur.data(), static_cast<MKL_INT>(ka), y2_out.data(), static_cast<MKL_INT>(ka));
#else
                    fallback_dpotrs_upper(static_cast<int>(ka), U_cur.data(), y1.data());
                    fallback_dpotrs_upper(static_cast<int>(ka), U_cur.data(), y2_out.data());
#endif
                    s_schur_out = 0.0;
                    double ay1 = 0.0;
                    for (int64_t i = 0; i < ka; ++i) { s_schur_out += aS_out[i] * y2_out[i]; ay1 += aS_out[i] * y1[i]; }
                    if (!(s_schur_out > 0.0)) return false;
                    nu_out = -(total_mass + ay1) / s_schur_out;
                    u_snap_out.assign(k, 0.0);
                    g_snap_out.resize(k);
                    for (int64_t i = 0; i < ka; ++i) u_snap_out[a_idx[i]] = -(y1[i] + nu_out * y2_out[i]);

                    // Multi-step u-space IR BEFORE sign checks (critical when kappa(H_u) ~ 1e10-1e12!).
                    std::vector<double> rS(ka);
                    const int n_ir_gram = (min_du < 1e-3) ? 4 : 2;
                    max_r_out = 0.0;
                    for (int ir_g = 0; ir_g < n_ir_gram; ++ir_g) {
                        (void)eval_sub(u_snap_out, g_snap_out);
                        double max_r = 0.0, ax = 0.0;
                        for (int64_t i = 0; i < ka; ++i) {
                            double ri = g_snap_out[a_idx[i]] + nu_out * aS_out[i];
                            rS[i] = ri;
                            if (std::abs(ri) > max_r) max_r = std::abs(ri);
                            ax += aS_out[i] * u_snap_out[a_idx[i]];
                        }
                        max_r_out = max_r;
                        if (max_r <= 1e-13 && std::abs(ax - total_mass) <= 1e-14 * std::max(1.0, total_mass)) break;
#ifdef USE_MKL
                        LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(ka), 1, U_cur.data(), static_cast<MKL_INT>(ka), rS.data(), static_cast<MKL_INT>(ka));
#else
                        fallback_dpotrs_upper(static_cast<int>(ka), U_cur.data(), rS.data());
#endif
                        double ar = 0.0;
                        for (int64_t i = 0; i < ka; ++i) ar += aS_out[i] * rS[i];
                        double dnu = (ax - total_mass - ar) / s_schur_out;
                        for (int64_t i = 0; i < ka; ++i) u_snap_out[a_idx[i]] -= (rS[i] + dnu * y2_out[i]);
                        nu_out += dnu;
                    }
                    return true;
                };

                auto dpstrf_prune = [&](const std::vector<int32_t>& a_in, std::vector<int32_t>& a_out) -> bool {
                    const int64_t ka = static_cast<int64_t>(a_in.size());
                    std::vector<double> Htmp(static_cast<size_t>(ka) * static_cast<size_t>(ka), 0.0);
#pragma omp parallel for schedule(dynamic, 32)
                    for (int64_t jj = 0; jj < ka; ++jj) {
                        int32_t cj = a_in[jj];
                        double* dst = Htmp.data() + static_cast<size_t>(jj) * ka;
                        for (int64_t ii = 0; ii <= jj; ++ii) {
                            int32_t ci = a_in[ii];
                            int32_t r = (ci <= cj) ? ci : cj;
                            int32_t c = (ci <= cj) ? cj : ci;
                            dst[ii] = H_u[r + static_cast<size_t>(c) * k];
                        }
                    }
                    a_out.clear();
#ifdef USE_MKL
                    std::vector<lapack_int> piv(ka, 0);
                    lapack_int rank = 0;
                    LAPACKE_dpstrf(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(ka), Htmp.data(), static_cast<MKL_INT>(ka), piv.data(), &rank, 1e-14);
                    for (int i = 0; i < static_cast<int>(rank); ++i) a_out.push_back(a_in[static_cast<size_t>(piv[i] - 1)]);
#else
                    std::vector<int> piv(ka, 0);
                    int rank = 0;
                    fallback_dpstrf_upper(static_cast<int>(ka), Htmp.data(), piv.data(), &rank, 1e-14);
                    for (int i = 0; i < rank; ++i) a_out.push_back(a_in[static_cast<size_t>(piv[i] - 1)]);
#endif
                    if (a_out.empty() || a_out.size() == a_in.size()) return false;
                    std::sort(a_out.begin(), a_out.end());
                    return true;
                };

                // Phase 1: Fast Block Mode
                std::vector<int32_t> act;
                act.reserve(static_cast<size_t>(k));
                for (int64_t i = 0; i < k; ++i) if (u_best_sub[i] > 0.0) act.push_back(static_cast<int32_t>(i));

                bool phase1_certified = false;
                bool need_exact_rescue = force_exact_sub;
                bool has_feas = false;
                std::vector<int32_t> act_feas;
                std::vector<double> u_feas_best, U_feas_best;
                double min_du_feas = 1.0;

                bool used_dpstrf = false;
                int inner_adds = 0;
                std::unordered_set<uint64_t> seen_act;
                const int max_fast_rd = tight_phase ? 16 : 24;
                const int max_in_adds = tight_phase ? 4 : 2;
                if (!force_exact_sub) {
                    for (int snap_rd = 0; snap_rd < max_fast_rd && !act.empty(); ++snap_rd) {
                        uint64_t ha = hash_support(act);
                        if (seen_act.count(ha)) { need_exact_rescue = true; break; }
                        seen_act.insert(ha);

                        std::vector<double> U;
                        double min_du = 1.0;
                        int info = factor_act_u(act, U, min_du);
                        if (info != 0) {
                            if (used_dpstrf) { need_exact_rescue = true; break; }
                            used_dpstrf = true;
                            std::vector<int32_t> act_indep;
                            if (!dpstrf_prune(act, act_indep)) { need_exact_rescue = true; break; }
                            act = std::move(act_indep);
                            continue;
                        }
                        std::vector<double> aS, y2, u_snap, g_snap;
                        double s_schur = 0.0, nu = 0.0, max_r_gram = 0.0;
                        if (!solve_eq_u(act, U, min_du, aS, y2, s_schur, nu, u_snap, g_snap, max_r_gram)) {
                            need_exact_rescue = true;
                            break;
                        }
                        int n_neg = 0;
                        for (int32_t idx : act) if (!(u_snap[idx] > 0.0)) n_neg++;
                        if (n_neg == 0) {
                            (void)eval_sub(u_snap, g_snap);
                            double df_snap = rel_df_from_grad(u_snap, g_snap);
                            bool accepted_snap = (df_snap <= df_best_sub + 1e-12 * std::max(1.0, std::abs(df_best_sub)));
                            if (accepted_snap) {
                                u_best_sub = u_snap;
                                df_best_sub = df_snap;
                            }
                            if (!has_feas || accepted_snap) {
                                has_feas = true;
                                act_feas = act;
                                u_feas_best = u_snap;
                                U_feas_best = U;
                                min_du_feas = min_du;
                            }
                            std::vector<uint8_t> in_act(static_cast<size_t>(k), 0);
                            for (int32_t idx : act) in_act[idx] = 1;
                            const double dual_tol = std::max(1e-12, 10.0 * max_r_gram);
                            std::vector<std::pair<double, int32_t>> neg_in;
                            for (int64_t i = 0; i < k; ++i) {
                                if (in_act[i]) continue;
                                double li = g_snap[i] + nu * inv_sd[i];
                                if (li < -dual_tol) neg_in.emplace_back(li, static_cast<int32_t>(i));
                            }
                            if (!neg_in.empty()) {
                                if (inner_adds < max_in_adds) {
                                    std::sort(neg_in.begin(), neg_in.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
                                    size_t take = std::min<size_t>(neg_in.size(), 400);
                                    for (size_t i = 0; i < take; ++i) act.push_back(neg_in[i].second);
                                    std::sort(act.begin(), act.end());
                                    inner_adds++;
                                    continue;
                                }
                                need_exact_rescue = true;
                                break;
                            }
                            if (accepted_snap) {
                                last_U = std::move(U);
                                last_aS = std::move(aS);
                                last_y2 = std::move(y2);
                                last_s_schur = s_schur;
                                last_nu = nu;
                                has_last_chol = true;
                            }
                            phase1_certified = true;
                            break;
                        }
                        std::vector<int32_t> act_bulk;
                        act_bulk.reserve(act.size());
                        for (int32_t idx : act) if (u_snap[idx] > 0.0) act_bulk.push_back(idx);
                        if (act_bulk.empty() || seen_act.count(hash_support(act_bulk))) {
                            need_exact_rescue = true;
                            break;
                        }
                        act = std::move(act_bulk);
                    }
                    if (!phase1_certified) need_exact_rescue = true;
                }

                // Phase 2: Exact Nocedal-Wright Active-Set Rescue (Algorithm 16.3)
                // Runs ONLY in tight_phase when Phase 1 cycled or hit inner_adds cap!
                if (tight_phase && need_exact_rescue && !phase1_certified) {
                    std::vector<int32_t> ex_act;
                    std::vector<double> u_feas(k, 0.0);
                    std::vector<double> U;
                    double min_du = 1.0;
                    bool have_U = false;
                    if (has_feas && !act_feas.empty()) {
                        ex_act = act_feas;
                        u_feas = u_feas_best;
                        U = U_feas_best;
                        min_du = min_du_feas;
                        have_U = true;
                    } else {
                        u_feas = u_best_sub;
                        for (int64_t i = 0; i < k; ++i) if (u_feas[i] > 0.0) ex_act.push_back(static_cast<int32_t>(i));
                    }

                    std::vector<uint8_t> banned_in(static_cast<size_t>(k), 0);
                    int32_t last_added = -1;
                    bool has_exact_opt = false;
                    std::vector<int32_t> best_ex_act;
                    std::vector<double> best_ex_u;
                    int exact_adds = 0, exact_drops = 0;
                    constexpr int MAX_EXACT_SWAPS = 500;

                    for (int sw = 0; sw < MAX_EXACT_SWAPS && !ex_act.empty(); ++sw) {
                        if (!have_U) {
                            int info = factor_act_u(ex_act, U, min_du);
                            if (info != 0) {
                                std::vector<int32_t> act_indep;
                                if (!dpstrf_prune(ex_act, act_indep)) break;
                                ex_act = std::move(act_indep);
                                // Rescale u_feas to keep sum a_i u_i = total_mass on ex_act
                                std::vector<uint8_t> in_ex(static_cast<size_t>(k), 0);
                                for (int32_t idx : ex_act) in_ex[idx] = 1;
                                double sw_ex = 0.0;
                                for (int64_t i = 0; i < k; ++i) {
                                    if (!in_ex[i]) u_feas[i] = 0.0;
                                    else sw_ex += inv_sd[i] * u_feas[i];
                                }
                                if (sw_ex > 0.0) {
                                    double sc_ex = total_mass / sw_ex;
                                    for (int32_t idx : ex_act) u_feas[idx] *= sc_ex;
                                }
                                info = factor_act_u(ex_act, U, min_du);
                                if (info != 0) break;
                            }
                            have_U = true;
                        }

                        std::vector<double> aS, y2, u_snap, g_snap;
                        double s_schur = 0.0, nu = 0.0, max_r_gram = 0.0;
                        if (!solve_eq_u(ex_act, U, min_du, aS, y2, s_schur, nu, u_snap, g_snap, max_r_gram)) break;

                        int n_neg = 0;
                        for (int32_t idx : ex_act) if (!(u_snap[idx] > 0.0)) n_neg++;

                        if (n_neg == 0) {
                            (void)eval_sub(u_snap, g_snap);
                            u_feas = u_snap;
                            last_added = -1;
                            best_ex_act = ex_act;
                            best_ex_u = u_snap;
                            has_exact_opt = true;
                            double df_snap = rel_df_from_grad(u_snap, g_snap);
                            if (df_snap <= df_best_sub + 1e-10 * std::max(1.0, std::abs(df_best_sub))) {
                                u_best_sub = u_snap;
                                df_best_sub = df_snap;
                            }

                            std::vector<uint8_t> in_ex(static_cast<size_t>(k), 0);
                            for (int32_t idx : ex_act) in_ex[idx] = 1;
                            const double dual_tol = std::max(1e-12, 10.0 * max_r_gram);
                            int32_t j_best = -1;
                            double best_score = 0.0;
                            double best_li = 0.0;
                            for (int64_t i = 0; i < k; ++i) {
                                if (in_ex[i] || banned_in[i]) continue;
                                double li = g_snap[i] + nu * inv_sd[i];
                                if (li < -dual_tol) {
                                    // Prioritize largest raw KKT dual-gap contribution (g_w + nu)^2 / d_raw = (H_ii / d_raw) * li^2
                                    double di_raw = d_raw[W[i]];
                                    double score = (di_raw > 0.0)
                                        ? ((li * li) / (inv_sd[i] * inv_sd[i] * di_raw))
                                        : (li * li);
                                    if (j_best < 0 || score > best_score || (score == best_score && li < best_li)) {
                                        j_best = static_cast<int32_t>(i);
                                        best_score = score;
                                        best_li = li;
                                    }
                                }
                            }
                            if (j_best < 0) break;  // Exact subproblem KKT optimum certified!

                            std::vector<double> U_new;
                            double min_du_next = min_du;
                            if (!append_chol_col(ex_act, j_best, U, U_new, min_du_next)) {
                                banned_in[j_best] = 1;
                                continue;
                            }
                            ex_act.push_back(j_best);
                            u_feas[j_best] = 0.0;
                            U = std::move(U_new);
                            min_du = min_du_next;
                            have_U = true;
                            last_added = j_best;
                            exact_adds++;
                            continue;
                        }

                        // n_neg > 0: Check guard on last_added (if collinear roundoff made it <= 0, ban & pop O(1)!)
                        if (last_added >= 0 && !(u_snap[last_added] > 0.0)) {
                            banned_in[last_added] = 1;
                            ex_act.pop_back();
                            const int64_t k_old = static_cast<int64_t>(ex_act.size());
                            const int64_t k_prev = k_old + 1;
                            std::vector<double> U_shr(static_cast<size_t>(k_old) * static_cast<size_t>(k_old), 0.0);
                            for (int64_t jj = 0; jj < k_old; ++jj) {
                                std::memcpy(U_shr.data() + static_cast<size_t>(jj) * k_old,
                                            U.data() + static_cast<size_t>(jj) * k_prev,
                                            static_cast<size_t>(jj + 1) * sizeof(double));
                            }
                            U = std::move(U_shr);
                            have_U = true;
                            last_added = -1;
                            continue;
                        }

                        // Exact primal blocking step along (u_snap - u_feas): every dropping candidate has u_feas > 0!
                        double alpha_blk = 1.0;
                        int64_t pos_blk = -1;
                        double tie_neg = 0.0;
                        for (int64_t i = 0; i < static_cast<int64_t>(ex_act.size()); ++i) {
                            int32_t idx = ex_act[i];
                            double us = u_snap[idx];
                            if (!(us > 0.0)) {
                                double uf = u_feas[idx];
                                double r = (uf > 0.0) ? (uf / (uf - us)) : 0.0;
                                if (pos_blk < 0 || r < alpha_blk || (r == alpha_blk && us < tie_neg)) {
                                    alpha_blk = r;
                                    pos_blk = i;
                                    tie_neg = us;
                                }
                            }
                        }
                        if (pos_blk < 0) break;
                        for (int32_t idx : ex_act) {
                            double un = u_feas[idx] + alpha_blk * (u_snap[idx] - u_feas[idx]);
                            u_feas[idx] = std::max(0.0, un);
                        }
                        int32_t idx_drop = ex_act[pos_blk];
                        u_feas[idx_drop] = 0.0;
                        ex_act.erase(ex_act.begin() + pos_blk);
                        have_U = false;
                        last_added = -1;
                        exact_drops++;
                    }

                    if (has_exact_opt && !best_ex_act.empty()) {
                        // Rebuild ONE sorted Cholesky factor aligned 1-to-1 with sorted S for Phase A IR + Phase B PCG!
                        std::sort(best_ex_act.begin(), best_ex_act.end());
                        std::vector<double> U_s, aS_s, y2_s, u_s, g_s;
                        double min_du_s = 1.0, s_schur_s = 0.0, nu_s = 0.0, mr_s = 0.0;
                        if (factor_act_u(best_ex_act, U_s, min_du_s) == 0 &&
                            solve_eq_u(best_ex_act, U_s, min_du_s, aS_s, y2_s, s_schur_s, nu_s, u_s, g_s, mr_s)) {
                            bool all_pos_s = true;
                            for (int32_t idx : best_ex_act) if (!(u_s[idx] > 0.0)) { all_pos_s = false; break; }
                            if (all_pos_s) {
                                (void)eval_sub(u_s, g_s);
                                double df_s = rel_df_from_grad(u_s, g_s);
                                u_best_sub = std::move(u_s);
                                df_best_sub = df_s;
                                last_U = std::move(U_s);
                                last_aS = std::move(aS_s);
                                last_y2 = std::move(y2_s);
                                last_s_schur = s_schur_s;
                                last_nu = nu_s;
                                has_last_chol = true;
                            } else {
                                u_best_sub = std::move(best_ex_u);
                            }
                        } else {
                            u_best_sub = std::move(best_ex_u);
                        }
                    }
                    if (exact_adds > 0 || exact_drops > 0) {
                        std::fprintf(
                            stderr, "    [MF-WSEQP-EXACT] swaps=+%d/-%d |act|=%zu has_chol=%d (%.2fs)\n",
                            exact_adds, exact_drops, best_ex_act.size(), has_last_chol ? 1 : 0, now_sec() - tc0
                        );
                        std::fflush(stderr);
                    }
                }
                chol_sub_s += now_sec() - tc0;
            }

            // 3. Compress S <- {W[i] : w_i > 0} and do ONE exact matrix-free SpMV!
            w_cur.assign(p, 0.0);
            std::vector<int32_t> S;
            std::vector<double> wS;
            S.reserve(static_cast<size_t>(k));
            wS.reserve(static_cast<size_t>(k));
            for (int64_t i = 0; i < k; ++i) {
                double wi = u_best_sub[i] * inv_sd[i];
                if (wi > 0.0) {
                    w_cur[W[i]] = wi;
                    S.push_back(W[i]);
                    wS.push_back(wi);
                }
            }
            double cr = 0.0, cm = 0.0, ck = 0.0;
            eval_full_at_wS(S, wS, g_full, cr, cm, ck);
            double reg_term = 0.0;
            for (size_t i = 0; i < S.size(); ++i) reg_term += d_raw[S[i]] * wS[i] * wS[i];
            double f_glob = 0.5 * (cr + reg_term);

            auto [gsc, glin] = kkt_gap_raw(g_full.data(), w_cur.data());
            double gap = std::min(gsc, glin);

            // Wilkinson/Higham Exact-Float64 Matrix-Free Cholesky Iterative Refinement + Projected PCG:
            // Phase A: Fast stationary IR (1-6 steps, ~0.3 s/step) using already-factored Cholesky U against
            //          100% exact float64 SpMV. Certifies normal problems to gap ~ 1e-18 in < 1 s!
            // Phase B: If stationary IR stalls (e.g., kappa(H_S) ~ 1e12-1e13 where U^T U differs from unsquared
            //          A_S^T A_S + D_S by O(1) in the smallest eigenspace, OR a tiny weight hits boundary w=0),
            //          run Equality-Constrained Projected PCG on the EXACT UNSQUARED matrix-free operator
            //          A_S^T (A_S p) + D_S p using Z = M^{-1} - (M^{-1} a)(M^{-1} a)^T / (a^T M^{-1} a) as SPD
            //          preconditioner (~0.12 s/step, guaranteed monotonic energy reduction + exact boundary drop!).
            if (has_last_chol && gap > std::min(polish_tol * 1e-4, 1e-16) &&
                gap <= 1e5 && S.size() == last_aS.size() && last_s_schur > 0.0) {
                const int64_t ka = static_cast<int64_t>(S.size());
                const double ir_target = std::min(polish_tol * 1e-4, 1e-16);
                double nu_cur = last_nu;
                std::vector<double> rS(ka), wS_try(ka), w_try(p, 0.0), g_try(p, 0.0);
                for (int ir = 0; ir < 6 && gap > ir_target; ++ir) {
                    double sum_w = 0.0;
                    for (int64_t i = 0; i < ka; ++i) {
                        rS[i] = last_aS[i] * (g_full[S[i]] + nu_cur);
                        sum_w += wS[i];
                    }
                    double tc_ir = now_sec();
#ifdef USE_MKL
                    LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(ka), 1, last_U.data(), static_cast<MKL_INT>(ka), rS.data(), static_cast<MKL_INT>(ka));
#else
                    fallback_dpotrs_upper(static_cast<int>(ka), last_U.data(), rS.data());
#endif
                    chol_sub_s += now_sec() - tc_ir;
                    double ar = 0.0;
                    for (int64_t i = 0; i < ka; ++i) ar += last_aS[i] * rS[i];
                    double dnu = (sum_w - total_mass - ar) / last_s_schur;
                    bool all_pos = true;
                    for (int64_t i = 0; i < ka; ++i) {
                        double wi = wS[i] - last_aS[i] * (rS[i] + dnu * last_y2[i]);
                        if (!(wi > 0.0)) { all_pos = false; break; }
                        wS_try[i] = wi;
                    }
                    if (!all_pos) break;
                    double cr_t = 0.0, cm_t = 0.0, ck_t = 0.0;
                    eval_full_at_wS(S, wS_try, g_try, cr_t, cm_t, ck_t);
                    w_try.assign(p, 0.0);
                    for (int64_t i = 0; i < ka; ++i) w_try[S[i]] = wS_try[i];
                    auto [gsc_t, glin_t] = kkt_gap_raw(g_try.data(), w_try.data());
                    double gap_t = std::min(gsc_t, glin_t);
                    if (gap_t < gap) {
                        double old_gap = gap;
                        wS = wS_try;
                        w_cur = w_try;
                        g_full = g_try;
                        cr = cr_t; cm = cm_t; ck = ck_t;
                        nu_cur += dnu;
                        gsc = gsc_t; glin = glin_t; gap = gap_t;
                        reg_term = 0.0;
                        for (int64_t i = 0; i < ka; ++i) reg_term += d_raw[S[i]] * wS[i] * wS[i];
                        f_glob = 0.5 * (cr + reg_term);
                        if (gap <= ir_target || gap > 0.3 * old_gap) break;
                    } else {
                        break;
                    }
                }

                // Phase B: Equality-constrained Projected PCG on exact unsquared A_S^T A_S + D_S!
                // Runs ONLY when stationary IR did not certify (gap > polish_tol) and face S is near-optimal!
                if (gap > polish_tol) {
                    // Check active-face KKT residual vs non-active violators: only spend PCG if active face
                    // itself has significant residual (not dominated by external violators)!
                    std::vector<double> gr_a(ka);
                    for (int64_t i = 0; i < ka; ++i) gr_a[i] = g_full[S[i]];
                    size_t m_a = static_cast<size_t>(ka) / 2;
                    std::nth_element(gr_a.begin(), gr_a.begin() + m_a, gr_a.end());
                    double nu_a = gr_a[m_a];
                    double act_gap = 0.0;
                    for (int64_t i = 0; i < ka; ++i) {
                        double di = g_full[S[i]] - nu_a;
                        if (d_raw[S[i]] > 0.0) act_gap += (di * di) / d_raw[S[i]];
                    }
                    if (act_gap > 0.5 * polish_tol && act_gap >= 0.05 * gap) {
                        auto apply_Z = [&](const std::vector<double>& r_in, std::vector<double>& z_out) {
                            z_out = r_in;
                            double tc_z = now_sec();
#ifdef USE_MKL
                            LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', static_cast<MKL_INT>(ka), 1, last_U.data(), static_cast<MKL_INT>(ka), z_out.data(), static_cast<MKL_INT>(ka));
#else
                            fallback_dpotrs_upper(static_cast<int>(ka), last_U.data(), z_out.data());
#endif
                            chol_sub_s += now_sec() - tc_z;
                            double az = 0.0;
                            for (int64_t i = 0; i < ka; ++i) az += last_aS[i] * z_out[i];
                            double coef = az / last_s_schur;
                            for (int64_t i = 0; i < ka; ++i) z_out[i] -= coef * last_y2[i];
                        };
                        std::vector<double> w_tmp_p(p, 0.0), g_sub_p(ka, 0.0);
                        auto apply_H_S_u = [&](const std::vector<double>& pu, std::vector<double>& Hpu) {
                            double ts_p = now_sec();
                            for (int64_t i = 0; i < ka; ++i) w_tmp_p[S[i]] = last_aS[i] * pu[i];
                            prob->matvec_A(w_tmp_p.data(), y_pm.data(), y_sym.data(), y_asym.data());
                            prob->matvec_AT_subset(y_pm.data(), y_sym.data(), y_asym.data(), S, g_sub_p.data());
                            for (int64_t i = 0; i < ka; ++i) {
                                double wi = w_tmp_p[S[i]];
                                Hpu[i] = last_aS[i] * (g_sub_p[i] + d_raw[S[i]] * wi);
                                w_tmp_p[S[i]] = 0.0;
                            }
                            spmv_pol_s += now_sec() - ts_p;
                        };

                        std::vector<double> u_pcg(ka), r_pcg(ka), z_pcg(ka), p_pcg(ka), Hp_pcg(ka);
                        double sum_w0 = 0.0;
                        for (int64_t i = 0; i < ka; ++i) {
                            u_pcg[i] = wS[i] / last_aS[i];
                            r_pcg[i] = last_aS[i] * (g_full[S[i]] - nu_a);
                            sum_w0 += wS[i];
                        }
                        apply_Z(r_pcg, z_pcg);
                        for (int64_t i = 0; i < ka; ++i) p_pcg[i] = -z_pcg[i];
                        double rz = 0.0;
                        for (int64_t i = 0; i < ka; ++i) rz += r_pcg[i] * z_pcg[i];

                        bool hit_boundary = false;
                        for (int cg_it = 0; cg_it < 30 && rz > 1e-30; ++cg_it) {
                            apply_H_S_u(p_pcg, Hp_pcg);
                            double pHp = 0.0;
                            for (int64_t i = 0; i < ka; ++i) pHp += p_pcg[i] * Hp_pcg[i];
                            if (!(pHp > 0.0)) break;
                            double alpha = rz / pHp;
                            double alpha_max = std::numeric_limits<double>::infinity();
                            for (int64_t i = 0; i < ka; ++i) {
                                if (p_pcg[i] < 0.0) {
                                    double am = -u_pcg[i] / p_pcg[i];
                                    if (am < alpha_max) alpha_max = am;
                                }
                            }
                            if (alpha >= alpha_max) {
                                hit_boundary = true;
                                for (int64_t i = 0; i < ka; ++i) {
                                    double un = u_pcg[i] + alpha_max * p_pcg[i];
                                    u_pcg[i] = (p_pcg[i] < 0.0 && un <= 1e-15 * std::max(1.0, u_pcg[i])) ? 0.0 : std::max(0.0, un);
                                }
                                break;
                            }
                            for (int64_t i = 0; i < ka; ++i) {
                                u_pcg[i] += alpha * p_pcg[i];
                                r_pcg[i] += alpha * Hp_pcg[i];
                            }
                            apply_Z(r_pcg, z_pcg);
                            double rz_new = 0.0;
                            for (int64_t i = 0; i < ka; ++i) rz_new += r_pcg[i] * z_pcg[i];
                            if (rz_new <= 1e-26) break;
                            double beta = rz_new / rz;
                            for (int64_t i = 0; i < ka; ++i) p_pcg[i] = -z_pcg[i] + beta * p_pcg[i];
                            rz = rz_new;
                        }

                        // Evaluate exact matrix-free solution from PCG (filtering any coordinates that hit 0!)
                        std::vector<int32_t> S_pcg;
                        std::vector<double> wS_pcg;
                        S_pcg.reserve(static_cast<size_t>(ka));
                        wS_pcg.reserve(static_cast<size_t>(ka));
                        double sw_pcg = 0.0;
                        for (int64_t i = 0; i < ka; ++i) {
                            double wi = last_aS[i] * u_pcg[i];
                            if (wi > 0.0) {
                                S_pcg.push_back(S[i]);
                                wS_pcg.push_back(wi);
                                sw_pcg += wi;
                            }
                        }
                        if (!S_pcg.empty() && sw_pcg > 0.0) {
                            if (std::abs(sw_pcg - total_mass) > 1e-14 * total_mass) {
                                double sc_m = total_mass / sw_pcg;
                                for (double& wi : wS_pcg) wi *= sc_m;
                            }
                            double cr_t = 0.0, cm_t = 0.0, ck_t = 0.0;
                            eval_full_at_wS(S_pcg, wS_pcg, g_try, cr_t, cm_t, ck_t);
                            w_try.assign(p, 0.0);
                            for (size_t i = 0; i < S_pcg.size(); ++i) w_try[S_pcg[i]] = wS_pcg[i];
                            double reg_t = 0.0;
                            for (size_t i = 0; i < S_pcg.size(); ++i) reg_t += d_raw[S_pcg[i]] * wS_pcg[i] * wS_pcg[i];
                            double f_t = 0.5 * (cr_t + reg_t);
                            auto [gsc_t, glin_t] = kkt_gap_raw(g_try.data(), w_try.data());
                            double gap_t = std::min(gsc_t, glin_t);
                            if (gap_t < gap || (hit_boundary && f_t <= f_glob + 1e-12 * std::abs(f_glob))) {
                                S = std::move(S_pcg);
                                wS = std::move(wS_pcg);
                                w_cur = std::move(w_try);
                                g_full = std::move(g_try);
                                cr = cr_t; cm = cm_t; ck = ck_t;
                                f_glob = f_t;
                                gsc = gsc_t; glin = glin_t; gap = gap_t;
                            }
                        }
                    }
                }
            }

            prev_gap = gap;
            if (gap < best_gap) best_gap = gap;

            if (gap <= polish_tol) {
                double pm_s = prob->prof_pm_big_s + prob->prof_pm_small_s;
                double pm_gf = (pm_s > 1e-6) ? (prob->prof_flops_pm * 1e-9 / pm_s) : 0.0;
                std::fprintf(
                    stderr, "    [MF-WSEQP%s out=%2d] CERTIFIED! |S|=%5zu |U|=%zu f=%.8e gap_sc=%.2e gap_lin=%.2e (spg=%d, G=%.2fs[pmB=%.2f pmS=%.2f csc=%.2f %.0fGF/s] C=%.2fs Sp=%.2fs)\n",
                    mp_pm ? (pm_f32_active ? "-f32" : "-f64") : "",
                    outer + 1, S.size(), U_orbs.size(), f_glob, gsc, glin, total_inner_spg, gram_sub_s,
                    prob->prof_pm_big_s, prob->prof_pm_small_s, prob->prof_csc_s, pm_gf,
                    chol_sub_s, spmv_pol_s
                );
                std::fflush(stderr);
                std::memcpy(w_out, w_cur.data(), static_cast<size_t>(p) * sizeof(double));
                final_chi2_rest = cr; final_chi2_mass = cm; final_chi2_kin = ck;
                certified = true;
                polish_s += now_sec() - tw0;
                return true;
            }

            // Compute median active gradient nu_med
            std::vector<double> gr_act;
            gr_act.reserve(S.size());
            for (int32_t idx : S) gr_act.push_back(g_full[idx]);
            size_t mid = gr_act.size() / 2;
            std::nth_element(gr_act.begin(), gr_act.begin() + mid, gr_act.end());
            double nu_med = gr_act[mid];
            if (gr_act.size() % 2 == 0 && mid > 0) {
                double prev = *std::max_element(gr_act.begin(), gr_act.begin() + mid);
                nu_med = 0.5 * (nu_med + prev);
            }

            std::vector<uint8_t> in_S(static_cast<size_t>(p), 0);
            for (int32_t idx : S) in_S[idx] = 1;
            std::vector<std::pair<double, int32_t>> neg;
            neg.reserve(4096);
            for (int64_t j = 0; j < p; ++j) {
                if (in_S[j]) continue;
                double lj = g_full[j] - nu_med;
                if (lj < -1e-15) {
                    double hj = prob->diag_A[j] + d_raw[j];
                    neg.emplace_back(lj / std::sqrt(std::max(hj, 1e-30)), static_cast<int32_t>(j));
                }
            }
            std::sort(neg.begin(), neg.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            int cur_cap = base_add_cap;
            if (adaptive_add && S.size() > 3000 && neg.size() > 4000) {
                cur_cap = static_cast<int>(std::min<size_t>(3500, std::max<size_t>(1500, neg.size() / 4)));
            }
            const size_t n_add = std::min<size_t>(neg.size(), static_cast<size_t>(cur_cap));

            // Tight U_cache dead-orbit pruning: never waste cross-GEMM flops against dead orbits!
            // Keep U_cache == S during bulk discovery (n_add >= 200); retain small endgame buffer only for n_add < 200!
            if (!U_orbs.empty() && ((n_add >= 200 && U_orbs.size() > S.size()) || U_orbs.size() > S.size() + 800)) {
                compact_u_cache_to(S);
            }

            double pm_s = prob->prof_pm_big_s + prob->prof_pm_small_s;
            double pm_gf = (pm_s > 1e-6) ? (prob->prof_flops_pm * 1e-9 / pm_s) : 0.0;
            std::fprintf(
                stderr, "    [MF-WSEQP%s out=%2d] |W|=%5lld->|S|=%5zu |U|=%zu f=%.8e viol=%5zu add=%4zu gap_sc=%.2e (G=%.2fs[pmB=%.2f pmS=%.2f csc=%.2f %.0fGF/s] C=%.2fs Sp=%.2fs)\n",
                mp_pm ? (pm_f32_active ? "-f32" : "-f64") : "",
                outer + 1, (long long)k, S.size(), U_orbs.size(), f_glob, neg.size(), n_add, gsc,
                gram_sub_s, prob->prof_pm_big_s, prob->prof_pm_small_s, prob->prof_csc_s, pm_gf, chol_sub_s, spmv_pol_s
            );
            std::fflush(stderr);

            // Mixed-precision -> 100% Exact Float64 Gram Fallback:
            // Only needed if float32 + exact-f64 iterative refinement did not certify at n_add == 0,
            // outer f32 repeated a working set, or we are nearing max_outer!
            std::vector<int32_t> W_next = S;
            W_next.reserve(W_next.size() + n_add);
            for (size_t i = 0; i < n_add; ++i) W_next.push_back(neg[i].second);
            std::sort(W_next.begin(), W_next.end());
            uint64_t hw_next = hash_support(W_next);

            if (pm_f32_active && (n_add == 0 || seen_outer_f32.count(hw_next) || outer + 4 >= max_outer)) {
                pm_f32_active = false;
                for (int32_t orb : U_orbs) orb_to_u[orb] = -1;
                U_orbs.clear();
                G_U.clear();
                S_cached.clear();
                G_cached.clear();
                W = std::move(W_next);
                std::fprintf(
                    stderr, "    [MF-WSEQP-MP] Fallback to 100%% EXACT float64 Gram for final certification (|W|=%zu)\n",
                    W.size()
                );
                std::fflush(stderr);
                continue;
            }
            if (pm_f32_active) seen_outer_f32.insert(hw_next);

            if (n_add == 0) {
                if (!polish_snap_tried) {
                    polish_snap_tried = true;
                    for (int64_t j = 0; j < p; ++j) u[j] = w_cur[j] / s[j];
                    polish_s += now_sec() - tw0;
                    if (try_polish_mf()) return true;
                    tw0 = now_sec();
                }
                if (outer + 1 >= max_outer) break;
                W = std::move(S);
                force_exact_sub = true;
                prev_gap = 0.0;
                continue;
            }
            force_exact_sub = false;

            W = std::move(W_next);
            if (!pm_f32_active) {
                if (seen_outer_f64.count(hw_next)) {
                    force_exact_sub = true;
                } else {
                    seen_outer_f64.insert(hw_next);
                }
            }
        }

        for (int64_t j = 0; j < p; ++j) u[j] = w_cur[j] / s[j];
        polish_s += now_sec() - tw0;
        return false;
    };

    // Phase 1: Matrix-free first-order warm-start (or Direct Active-Set / MF-WSEQP / MF-SubSpMV+WSEQP!)
    int it_done = 0;
    if (fo_method == 6) {
        // Two-Stage Matrix-Free Subset-SpMV Active-Set Identification + Single-Shot Exact G_SS WSEQP!
        // Stage 1: ZERO dsyrk, ZERO G_WW, ZERO Cholesky! Uses ~45ms matvec_AT_subset on working set W!
        // Stage 2: Builds G_SS ONCE for the ~97%-exact support W -> exact float64 KKT certification!
        double t_st1 = now_sec();
        const int max_st1 = (max_fo_iters > 0) ? max_fo_iters : 8;
        const int inner_spg_st1 = (polish_first_iter > 0) ? polish_first_iter : 45;
        const bool adapt_st1 = (polish_max_add < 0);
        const int add_st1_base = (polish_max_add > 0) ? polish_max_add : 1500;

        std::vector<int32_t> W;
        std::vector<double> w_cur(p, 0.0);
        {
            std::vector<std::pair<double, int32_t>> pos;
            pos.reserve(static_cast<size_t>(p / 4));
            for (int64_t j = 0; j < p; ++j) {
                double wj = s[j] * u[j];
                if (wj > 0.0) {
                    double hj = prob->diag_A[j] + d_raw[j];
                    pos.emplace_back(wj * std::sqrt(std::max(hj, 1e-30)), static_cast<int32_t>(j));
                }
            }
            if (pos.size() > 4000) {
                std::sort(pos.begin(), pos.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                pos.resize(4000);
            }
            W.resize(pos.size());
            double sw = 0.0;
            for (size_t i = 0; i < pos.size(); ++i) {
                W[i] = pos[i].second;
                sw += s[W[i]] * u[W[i]];
            }
            std::sort(W.begin(), W.end());
            double sc = (sw > 0.0) ? (total_mass / sw) : 1.0;
            for (int32_t idx : W) w_cur[idx] = s[idx] * u[idx] * sc;
        }

        std::vector<double> dw_full(p, 0.0), g_full(p, 0.0);
        for (int st1 = 0; st1 < max_st1 && !W.empty(); ++st1) {
            const int64_t k = static_cast<int64_t>(W.size());
            // Use exact unit-diagonal scaling on W (guarantees BB step alpha ~ O(1e-2..1)!)
            std::vector<double> inv_sd(k), u_sub(k), u_new_sub(k), g_sub(k), d_sub(k), Hd_sub(k), tmp_sub(k);
            for (int64_t i = 0; i < k; ++i) {
                int32_t gi = W[i];
                double hj = prob->diag_A[gi] + d_raw[gi];
                inv_sd[i] = (hj > 1e-30) ? (1.0 / std::sqrt(hj)) : 1.0;
                u_sub[i] = w_cur[gi] / inv_sd[i];
            }

            // Evaluate exact f_sub & subset gradient g_sub via 1 matvec_A + 1 matvec_AT_subset
            auto eval_sub_mf = [&](const std::vector<double>& uv, std::vector<double>& gu) -> double {
                for (int64_t i = 0; i < k; ++i) w_cur[W[i]] = inv_sd[i] * uv[i];
                prob->matvec_A(w_cur.data(), y_pm.data(), y_sym.data(), y_asym.data());
                double c_all = 0.0;
                for (int64_t i = 0; i < prob->n_pm_rows; ++i) { y_pm[i] -= prob->b_pm_T[i]; c_all += y_pm[i] * y_pm[i]; }
                for (int64_t i = 0; i < prob->sym_csc.n_rows; ++i) { y_sym[i] -= prob->sym_csc.b[i]; c_all += y_sym[i] * y_sym[i]; }
                for (int64_t i = 0; i < prob->asym_csc.n_rows; ++i) { y_asym[i] -= prob->asym_csc.b[i]; c_all += y_asym[i] * y_asym[i]; }
                prob->matvec_AT_subset(y_pm.data(), y_sym.data(), y_asym.data(), W, gu.data());
                double reg = 0.0;
                for (int64_t i = 0; i < k; ++i) {
                    int32_t gi = W[i];
                    double wi = w_cur[gi];
                    double rgi = d_raw[gi] * wi;
                    gu[i] = inv_sd[i] * (gu[i] + rgi);
                    reg += wi * rgi;
                }
                return 0.5 * (c_all + reg);
            };

            auto apply_H_sub_mf = [&](const std::vector<double>& du, std::vector<double>& Hdu) -> double {
                for (int64_t i = 0; i < k; ++i) dw_full[W[i]] = inv_sd[i] * du[i];
                prob->matvec_A(dw_full.data(), y_pm.data(), y_sym.data(), y_asym.data());
                double ad2 = 0.0;
                for (int64_t i = 0; i < prob->n_pm_rows; ++i) ad2 += y_pm[i] * y_pm[i];
                for (int64_t i = 0; i < prob->sym_csc.n_rows; ++i) ad2 += y_sym[i] * y_sym[i];
                for (int64_t i = 0; i < prob->asym_csc.n_rows; ++i) ad2 += y_asym[i] * y_asym[i];
                prob->matvec_AT_subset(y_pm.data(), y_sym.data(), y_asym.data(), W, Hdu.data());
                double reg2 = 0.0;
                for (int64_t i = 0; i < k; ++i) {
                    int32_t gi = W[i];
                    double dwi = dw_full[gi];
                    double rdi = d_raw[gi] * dwi;
                    Hdu[i] = inv_sd[i] * (Hdu[i] + rdi);
                    reg2 += dwi * rdi;
                    dw_full[gi] = 0.0;
                }
                return ad2 + reg2;
            };

            double f_sub = eval_sub_mf(u_sub, g_sub);
            double f_best_sub = f_sub;
            std::vector<double> u_best_sub = u_sub;

            double alpha_sub = 1.0;
            {
                double gmax = 0.0;
                for (int64_t i = 0; i < k; ++i) gmax = std::max(gmax, std::abs(g_sub[i]));
                double step0 = (gmax > 1e-30) ? (1e-2 / gmax) : 1e-3;
                for (int64_t i = 0; i < k; ++i) tmp_sub[i] = u_sub[i] - step0 * g_sub[i];
                project_weighted_simplex(tmp_sub.data(), inv_sd.data(), total_mass, k, u_new_sub.data());
                double ds2 = 0.0;
                for (int64_t i = 0; i < k; ++i) { d_sub[i] = u_new_sub[i] - u_sub[i]; ds2 += d_sub[i] * d_sub[i]; }
                if (ds2 > 1e-30) {
                    double dHd = apply_H_sub_mf(d_sub, Hd_sub);
                    if (dHd > 1e-30) alpha_sub = ds2 / dHd;
                }
            }

            constexpr int M_HIST = 10;
            std::vector<double> f_hist(M_HIST, f_sub);
            for (int it = 1; it <= inner_spg_st1; ++it) {
                it_done++;
                for (int64_t i = 0; i < k; ++i) tmp_sub[i] = u_sub[i] - alpha_sub * g_sub[i];
                project_weighted_simplex(tmp_sub.data(), inv_sd.data(), total_mass, k, u_new_sub.data());
                double gd = 0.0;
                for (int64_t i = 0; i < k; ++i) { d_sub[i] = u_new_sub[i] - u_sub[i]; gd += g_sub[i] * d_sub[i]; }
                if (gd >= -1e-30) break;
                double dHd = apply_H_sub_mf(d_sub, Hd_sub);
                double f_ref = *std::max_element(f_hist.begin(), f_hist.end());
                double lam = (f_sub + gd + 0.5 * dHd > f_ref + 1e-4 * gd && dHd > 0.0)
                                 ? std::max(0.0, std::min(1.0, -gd / dHd))
                                 : 1.0;
                double ss = 0.0, sy = 0.0, yy = 0.0;
                for (int64_t i = 0; i < k; ++i) {
                    double stp = lam * d_sub[i], yi = lam * Hd_sub[i];
                    u_sub[i] += stp; g_sub[i] += yi;
                    ss += stp * stp; sy += stp * yi; yy += yi * yi;
                }
                if (lam == 1.0) for (int64_t i = 0; i < k; ++i) if (u_new_sub[i] == 0.0) u_sub[i] = 0.0;
                f_sub = f_sub + lam * gd + 0.5 * lam * lam * dHd;
                f_hist[it % M_HIST] = f_sub;
                if (f_sub < f_best_sub) { f_best_sub = f_sub; u_best_sub = u_sub; }
                alpha_sub = (sy > 1e-30) ? std::max(1e-24, std::min(1e24, (it % 2 == 1) ? (ss / sy) : (sy / std::max(yy, 1e-30)))) : 1.0;
            }

            // Compress S and do ONE exact full-45k SpMV to compute global KKT gap & top violators!
            w_cur.assign(p, 0.0);
            std::vector<int32_t> S;
            std::vector<double> wS;
            S.reserve(static_cast<size_t>(k));
            wS.reserve(static_cast<size_t>(k));
            for (int64_t i = 0; i < k; ++i) {
                double wi = u_best_sub[i] * inv_sd[i];
                if (wi > 0.0) {
                    w_cur[W[i]] = wi;
                    S.push_back(W[i]);
                    wS.push_back(wi);
                }
            }
            double cr = 0.0, cm = 0.0, ck = 0.0;
            eval_full_at_wS(S, wS, g_full, cr, cm, ck);
            double reg_term = 0.0;
            for (size_t i = 0; i < S.size(); ++i) reg_term += d_raw[S[i]] * wS[i] * wS[i];
            double f_glob = 0.5 * (cr + reg_term);
            auto [gsc, glin] = kkt_gap_raw(g_full.data(), w_cur.data());
            double gap = std::min(gsc, glin);
            if (gap < best_gap) best_gap = gap;

            if (gap <= polish_tol) {
                std::fprintf(stderr, "    [MF-SubSpMV st1=%2d] CERTIFIED ZERO-GRAM! |S|=%5zu f=%.8e gap_sc=%.2e (t=%.2fs)\n",
                             st1 + 1, S.size(), f_glob, gsc, now_sec() - t_st1);
                std::fflush(stderr);
                std::memcpy(w_out, w_cur.data(), static_cast<size_t>(p) * sizeof(double));
                final_chi2_rest = cr; final_chi2_mass = cm; final_chi2_kin = ck;
                certified = true;
                break;
            }

            // Median active gradient nu_med -> top steepest-decrease inactive orbits
            std::vector<double> gr_act;
            gr_act.reserve(S.size());
            for (int32_t idx : S) gr_act.push_back(g_full[idx]);
            size_t mid = gr_act.size() / 2;
            std::nth_element(gr_act.begin(), gr_act.begin() + mid, gr_act.end());
            double nu_med = gr_act[mid];
            if (gr_act.size() % 2 == 0 && mid > 0) {
                double prev = *std::max_element(gr_act.begin(), gr_act.begin() + mid);
                nu_med = 0.5 * (nu_med + prev);
            }
            std::vector<uint8_t> in_S(static_cast<size_t>(p), 0);
            for (int32_t idx : S) in_S[idx] = 1;
            std::vector<std::pair<double, int32_t>> neg;
            neg.reserve(4096);
            for (int64_t j = 0; j < p; ++j) {
                if (in_S[j]) continue;
                double lj = g_full[j] - nu_med;
                if (lj < -1e-15) {
                    double hj = prob->diag_A[j] + d_raw[j];
                    neg.emplace_back(lj / std::sqrt(std::max(hj, 1e-30)), static_cast<int32_t>(j));
                }
            }
            std::sort(neg.begin(), neg.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            int cur_cap = add_st1_base;
            if (adapt_st1 && S.size() > 3000 && neg.size() > 3000) {
                cur_cap = static_cast<int>(std::min<size_t>(4000, std::max<size_t>(1500, neg.size() / 3)));
            }
            const size_t n_add = std::min<size_t>(neg.size(), static_cast<size_t>(cur_cap));
            std::fprintf(
                stderr, "    [MF-SubSpMV st1=%2d] |W|=%5lld->|S|=%5zu f=%.8e viol=%5zu add=%4zu gap_sc=%.2e (t=%.2fs)\n",
                st1 + 1, (long long)k, S.size(), f_glob, neg.size(), n_add, gsc, now_sec() - t_st1
            );
            std::fflush(stderr);

            if ((neg.size() <= 500 && gap < 1e6) || gap < 1e3 || st1 + 1 >= max_st1) {
                // Hand off warm support S (plus top violators if any) directly to Stage 2 exact WSEQP!
                for (int64_t j = 0; j < p; ++j) u[j] = w_cur[j] / s[j];
                break;
            }
            W = std::move(S);
            W.reserve(W.size() + n_add);
            for (size_t i = 0; i < n_add; ++i) W.push_back(neg[i].second);
            std::sort(W.begin(), W.end());
        }
        if (!certified) run_wseqp_mf();
    } else if (fo_method == 4) {
        run_wseqp_mf(false);
    } else if (fo_method == 7) {
        run_wseqp_mf(true);
    } else if (fo_method == 5) {
        // Short SPG warm-start (polish_first_iter iters) -> MF-WSEQP!
        if (polish_first_iter > 0) {
            double f_cur = eval_full_grad(u, g_u, final_chi2_rest, final_chi2_mass, final_chi2_kin);
            double alpha = 1.0;
            {
                double gmax = 0.0;
                for (int64_t j = 0; j < p; ++j) gmax = std::max(gmax, std::abs(g_u[j]));
                double step0 = (gmax > 1e-30) ? (1e-2 / gmax) : 1e-3;
                for (int64_t j = 0; j < p; ++j) tmp[j] = u[j] - step0 * g_u[j];
                project_weighted_simplex(tmp.data(), s.data(), total_mass, p, u_new.data());
                double ds2 = 0.0;
                std::vector<double> dw0(p), Hdw0(p);
                for (int64_t j = 0; j < p; ++j) { double dj = u_new[j] - u[j]; ds2 += dj * dj; dw0[j] = s[j] * dj; }
                if (ds2 > 1e-30) { double dHd = apply_H(dw0, Hdw0); if (dHd > 1e-30) alpha = ds2 / dHd; }
            }
            constexpr int M_HIST = 10;
            std::vector<double> f_hist(M_HIST, f_cur), d_vec0(p), dw0(p), Hdw0(p);
            for (int it = 1; it <= polish_first_iter; ++it) {
                it_done = it;
                for (int64_t j = 0; j < p; ++j) tmp[j] = u[j] - alpha * g_u[j];
                project_weighted_simplex(tmp.data(), s.data(), total_mass, p, u_new.data());
                double gd = 0.0;
                for (int64_t j = 0; j < p; ++j) { double dj = u_new[j] - u[j]; d_vec0[j] = dj; gd += g_u[j] * dj; dw0[j] = s[j] * dj; }
                if (gd >= -1e-30) break;
                double dHd = apply_H(dw0, Hdw0);
                double f_ref = *std::max_element(f_hist.begin(), f_hist.end());
                double lam = (f_cur + gd + 0.5 * dHd > f_ref + 1e-4 * gd && dHd > 0.0) ? std::max(0.0, std::min(1.0, -gd / dHd)) : 1.0;
                double ss = 0.0, sy = 0.0, yy = 0.0;
                for (int64_t j = 0; j < p; ++j) {
                    double stp = lam * d_vec0[j], yi = lam * s[j] * Hdw0[j];
                    u[j] += stp; g_u[j] += yi; ss += stp * stp; sy += stp * yi; yy += yi * yi;
                }
                if (lam == 1.0) for (int64_t j = 0; j < p; ++j) if (u_new[j] == 0.0) u[j] = 0.0;
                f_cur = f_cur + lam * gd + 0.5 * lam * lam * dHd;
                f_hist[it % M_HIST] = f_cur;
                alpha = (sy > 1e-30) ? std::max(1e-24, std::min(1e24, (it % 2 == 1) ? (ss / sy) : (sy / std::max(yy, 1e-30)))) : 1.0;
            }
        }
        run_wseqp_mf();
    } else if (fo_method == 3) {
        try_polish_mf();
    } else {
    double f_cur = eval_full_grad(u, g_u, final_chi2_rest, final_chi2_mass, final_chi2_kin);
    double alpha = 1.0;
    {
        for (int64_t j = 0; j < p; ++j) tmp[j] = u[j] - 1e-3 * g_u[j];
        project_weighted_simplex(tmp.data(), s.data(), total_mass, p, u_new.data());
        double ds2 = 0.0;
        std::vector<double> dw(p), Hdw(p);
        for (int64_t j = 0; j < p; ++j) {
            double dj = u_new[j] - u[j];
            ds2 += dj * dj;
            dw[j] = s[j] * dj;
        }
        if (ds2 > 1e-30) {
            double dHd = apply_H(dw, Hdw);
            if (dHd > 1e-30) alpha = ds2 / dHd;
        }
    }

    std::vector<double> d_vec(p), dw(p), Hdw(p);

    if (fo_method == 0) {
        // SPG-BB with Dai-Fletcher non-monotone exact quadratic line search (M=10)
        constexpr int M_HIST = 10;
        std::vector<double> f_hist(M_HIST, f_cur);
        for (int it = 1; it <= max_fo_iters; ++it) {
            it_done = it;
            for (int64_t j = 0; j < p; ++j) tmp[j] = u[j] - alpha * g_u[j];
            project_weighted_simplex(tmp.data(), s.data(), total_mass, p, u_new.data());
            double gd = 0.0;
            for (int64_t j = 0; j < p; ++j) {
                double dj = u_new[j] - u[j];
                d_vec[j] = dj;
                gd += g_u[j] * dj;
                dw[j] = s[j] * dj;
            }
            if (gd >= -1e-30) {
                if (try_polish_mf()) break;
            }
            double dHd = apply_H(dw, Hdw);
            double f_ref = *std::max_element(f_hist.begin(), f_hist.end());
            double f_full = f_cur + gd + 0.5 * dHd;
            double lam = 1.0;
            if (f_full > f_ref + 1e-4 * gd && dHd > 0.0) {
                lam = std::max(0.0, std::min(1.0, -gd / dHd));
            }
            double ss = 0.0, sy = 0.0, yy = 0.0;
            for (int64_t j = 0; j < p; ++j) {
                double sj = lam * d_vec[j];
                double yj = lam * s[j] * Hdw[j];
                u[j] += sj;
                g_u[j] += yj;
                ss += sj * sj;
                sy += sj * yj;
                yy += yj * yj;
            }
            if (lam == 1.0) {
                for (int64_t j = 0; j < p; ++j) if (u_new[j] == 0.0) u[j] = 0.0;
            }
            f_cur = f_cur + lam * gd + 0.5 * lam * lam * dHd;
            f_hist[it % M_HIST] = f_cur;
            if (sy > 1e-30) {
                double a_bb = (it % 2 == 1) ? (ss / sy) : (sy / std::max(yy, 1e-30));
                alpha = std::max(1e-12, std::min(1e12, a_bb));
            } else {
                alpha = 1.0;
            }
            if (it == 1 || it == 10 || it == 20 || it % 50 == 0) {
                int64_t nnz_u = 0;
                for (int64_t j = 0; j < p; ++j) if (u[j] > 0.0) nnz_u++;
                std::fprintf(stderr, "    [MF-SPG it=%3d] nnz=%5lld f=%.6e lam=%.3f alpha=%.2e t=%.2fs\n",
                             it, (long long)nnz_u, f_cur, lam, alpha, now_sec() - t_start);
                std::fflush(stderr);
            }
            if (it >= polish_first_iter &&
                (it == polish_first_iter || (polish_every > 0 && (it - polish_first_iter) % polish_every == 0))) {
                if (try_polish_mf()) break;
                f_cur = eval_full_grad(u, g_u, final_chi2_rest, final_chi2_mass, final_chi2_kin);
            }
        }
    } else if (fo_method == 1) {
        // FISTA with adaptive Lipschitz backtracking + O'Donoghue-Candes gradient restart
        double L = (alpha > 0.0) ? (1.0 / alpha) : 1.0;
        double t_k = 1.0;
        std::vector<double> y_u = u, g_y = g_u;
        for (int it = 1; it <= max_fo_iters; ++it) {
            it_done = it;
            double f_y = eval_full_grad(y_u, g_y, final_chi2_rest, final_chi2_mass, final_chi2_kin);
            for (int bt = 0; bt < 20; ++bt) {
                double invL = 1.0 / L;
                for (int64_t j = 0; j < p; ++j) tmp[j] = y_u[j] - invL * g_y[j];
                project_weighted_simplex(tmp.data(), s.data(), total_mass, p, u_new.data());
                double d2 = 0.0;
                for (int64_t j = 0; j < p; ++j) {
                    double dj = u_new[j] - y_u[j];
                    d2 += dj * dj;
                    dw[j] = s[j] * dj;
                }
                double dHd = apply_H(dw, Hdw);
                if (dHd <= L * d2 + 1e-14 * std::abs(f_y)) break;
                L *= 2.0;
            }
            L = std::max(1e-12, L * 0.9);
            double rdot = 0.0;
            for (int64_t j = 0; j < p; ++j) rdot += (y_u[j] - u_new[j]) * (u_new[j] - u[j]);
            if (rdot > 0.0) {
                t_k = 1.0;
                u = u_new;
                y_u = u;
            } else {
                double t_next = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t_k * t_k));
                double beta = (t_k - 1.0) / t_next;
                for (int64_t j = 0; j < p; ++j) y_u[j] = u_new[j] + beta * (u_new[j] - u[j]);
                u = u_new;
                t_k = t_next;
            }
            if (it == 1 || it == 10 || it == 20 || it % 50 == 0) {
                int64_t nnz_u = 0;
                for (int64_t j = 0; j < p; ++j) if (u[j] > 0.0) nnz_u++;
                std::fprintf(stderr, "    [MF-FISTA it=%3d] nnz=%5lld f=%.6e L=%.2e t=%.2fs\n",
                             it, (long long)nnz_u, f_y, L, now_sec() - t_start);
                std::fflush(stderr);
            }
            if (it >= polish_first_iter &&
                (it == polish_first_iter || (polish_every > 0 && (it - polish_first_iter) % polish_every == 0))) {
                if (try_polish_mf()) break;
            }
        }
    }
    }  // end else (fo_method != 3)

    if (!certified && fo_method != 3 && fo_method != 4 && fo_method != 5) try_polish_mf();
    if (!certified) {
        eval_full_grad(u, g_u, final_chi2_rest, final_chi2_mass, final_chi2_kin);
        std::memcpy(w_out, w.data(), static_cast<size_t>(p) * sizeof(double));
        auto [gsc, glin] = kkt_gap_raw(g_w.data(), w.data());
        best_gap = std::min(gsc, glin);
    }

    int64_t nnz = 0;
    for (int64_t j = 0; j < p; ++j) if (w_out[j] > 0.0) nnz++;

    double total_s = now_sec() - t_start;
    stats_out[0] = certified ? 1.0 : 0.0;
    stats_out[1] = total_s;
    stats_out[2] = total_s - polish_s;
    stats_out[3] = polish_s;
    stats_out[4] = gram_sub_s;
    stats_out[5] = chol_sub_s;
    stats_out[6] = spmv_pol_s;
    stats_out[7] = static_cast<double>(it_done);
    stats_out[8] = static_cast<double>(polish_attempts);
    stats_out[9] = static_cast<double>(polish_rounds);
    stats_out[10] = best_gap;
    stats_out[11] = static_cast<double>(max_supp);
    stats_out[12] = final_chi2_rest;
    stats_out[13] = final_chi2_mass;
    stats_out[14] = final_chi2_kin;
    stats_out[15] = static_cast<double>(nnz);
    return certified ? 0 : 1;
}

}  // extern "C"
