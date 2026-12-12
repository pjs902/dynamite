#include <omp.h>
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>

/* Walk 2D proper-motion histogram records in a Fortran unformatted buffer.
 * Returns 0 on success, -1 on truncation / out-of-bounds.
 */
int walk_pm_records_c(
    const uint8_t *buf, int64_t nbytes, int64_t n_pairs,
    int64_t *start, int64_t *ivmin0, int64_t *ivmin1,
    int64_t *n0, int64_t *nv)
{
    const int32_t *mv = (const int32_t *)buf;
    int64_t n32 = nbytes / 4;
    int64_t p = 0;
    for (int64_t k = 0; k < n_pairs; k++) {
        if (p + 6 > n32) return -1;
        int32_t i_min0 = mv[p + 1];
        int32_t i_min1 = mv[p + 2];
        int32_t i_max0 = mv[p + 3];
        int32_t i_max1 = mv[p + 4];
        p += 6;
        if (i_min0 <= i_max0 && i_min1 <= i_max1) {
            if (p >= n32) return -1;
            int32_t nb = mv[p];
            if (nb < 0 || p + 2 + (int64_t)(nb >> 2) > n32) return -1;
            start[k] = p + 1;
            ivmin0[k] = i_min0;
            ivmin1[k] = i_min1;
            n0[k] = (int64_t)(i_max0 - i_min0 + 1);
            nv[k] = (int64_t)(nb >> 3);
            p += 2 + (int64_t)(nb >> 2);
        } else {
            start[k] = 0;
            ivmin0[k] = 0;
            ivmin1[k] = 0;
            n0[k] = 0;
            nv[k] = 0;
        }
    }
    return 0;
}

/* Walk 1D LOSVD histogram records starting at byte offset header_bytes. */
int walk_losvd_records_c(
    const uint8_t *buf, int64_t nbytes, int64_t header_bytes, int64_t n_pairs,
    int64_t *start, int64_t *ivmin, int64_t *nv)
{
    const int32_t *mv = (const int32_t *)buf;
    int64_t n32 = nbytes / 4;
    int64_t p = header_bytes / 4;
    for (int64_t k = 0; k < n_pairs; k++) {
        if (p + 4 > n32) return -1;
        int32_t i_min = mv[p + 1];
        int32_t i_max = mv[p + 2];
        p += 4;
        if (i_min <= i_max) {
            if (p >= n32) return -1;
            int32_t nb = mv[p];
            if (nb < 0 || p + 2 + (int64_t)(nb >> 2) > n32) return -1;
            start[k] = p + 1;
            ivmin[k] = i_min;
            nv[k] = (int64_t)(nb >> 3);
            p += 2 + (int64_t)(nb >> 2);
        } else {
            start[k] = 0;
            ivmin[k] = 0;
            nv[k] = 0;
        }
    }
    return 0;
}

/* Count Fortran unformatted records between byte offsets [start, end).
 * Returns record count >= 0, or -1 on format/truncation error.
 */
int64_t count_records_c(const uint8_t *buf, int64_t start, int64_t end)
{
    int64_t pos = start;
    int64_t n_rec = 0;
    while (pos < end) {
        if (pos + 8 > end) return -1;
        int32_t n = *(const int32_t *)(buf + pos);
        if (n < 0 || pos + 8 + (int64_t)n > end) return -1;
        int32_t trail = *(const int32_t *)(buf + pos + 4 + (int64_t)n);
        if (trail != n) return -1;
        pos += 8 + (int64_t)n;
        n_rec++;
    }
    return n_rec;
}

/* Scatter-add upper triangle of column-major (m x m) float64 matrix `sub`
 * into upper triangle of column-major (n x n) float64 matrix `G` at sorted
 * column/row indices `idx[0..m-1]`. Zero temporary allocations, OpenMP parallel.
 */
void scatter_add_upper_f64(
    double *G, int64_t n,
    const double *sub, int64_t m,
    const int64_t *idx)
{
    #pragma omp parallel for schedule(dynamic, 32)
    for (int64_t j = 0; j < m; j++) {
        int64_t gj = idx[j];
        double *G_col = G + gj * n;
        const double *S_col = sub + j * m;
        for (int64_t i = 0; i <= j; i++) {
            G_col[idx[i]] += S_col[i];
        }
    }
}

/* Same as scatter_add_upper_f64, but `sub` is float32 accumulated into float64 `G`. */
void scatter_add_upper_f32_to_f64(
    double *G, int64_t n,
    const float *sub, int64_t m,
    const int64_t *idx)
{
    #pragma omp parallel for schedule(dynamic, 32)
    for (int64_t j = 0; j < m; j++) {
        int64_t gj = idx[j];
        double *G_col = G + gj * n;
        const float *S_col = sub + j * m;
        for (int64_t i = 0; i <= j; i++) {
            G_col[idx[i]] += (double)S_col[i];
        }
    }
}

/* Fast OpenMP extraction of orbtypes and 3D density (moment 0) from an
 * uncompressed orblib_qgrid.dat buffer starting at header_bytes.
 * Every orbit consists of 3 fixed-size Fortran unformatted records:
 *   rec1: 5 int32 (20 B payload -> 28 B framed)
 *   rec2: n_dith3 int32 (orbtypes)
 *   rec3: (n_cells * size_ql) float64 (density is stride size_ql, offset 0)
 * Returns 0 on success, -1 if record framing does not match.
 */
int read_qgrid_density_c(
    const uint8_t *buf, int64_t nbytes, int64_t header_bytes,
    int64_t norb, int64_t n_dith3, int64_t n_cells, int64_t size_ql,
    int64_t *orbtypes_out, double *density_out)
{
    int64_t rec1_bytes = 28;
    int64_t rec2_payload = 4 * n_dith3;
    int64_t rec2_bytes = 8 + rec2_payload;
    int64_t rec3_payload = 8 * n_cells * size_ql;
    int64_t rec3_bytes = 8 + rec3_payload;
    int64_t stride = rec1_bytes + rec2_bytes + rec3_bytes;
    if (header_bytes + norb * stride > nbytes) return -1;

    int err = 0;
    #pragma omp parallel for schedule(static) reduction(|:err)
    for (int64_t j = 0; j < norb; j++) {
        int64_t base = header_bytes + j * stride;
        int32_t m1 = *(const int32_t *)(buf + base);
        int32_t m2 = *(const int32_t *)(buf + base + rec1_bytes);
        int32_t m3 = *(const int32_t *)(buf + base + rec1_bytes + rec2_bytes);
        if (m1 != 20 || m2 != (int32_t)rec2_payload || m3 != (int32_t)rec3_payload) {
            err = 1;
            continue;
        }
        const int32_t *ot = (const int32_t *)(buf + base + rec1_bytes + 4);
        int64_t *ot_dst = orbtypes_out + j * n_dith3;
        for (int64_t d = 0; d < n_dith3; d++) {
            ot_dst[d] = (int64_t)ot[d];
        }
        const double *ql = (const double *)(buf + base + rec1_bytes + rec2_bytes + 4);
        double *d_dst = density_out + j * n_cells;
        for (int64_t c = 0; c < n_cells; c++) {
            d_dst[c] = ql[c * size_ql];
        }
    }
    return err ? -1 : 0;
}

/* Count nonzeros per row of a column-major (m x n) float64 matrix A. */
void count_row_nnz_f64_colmajor(const double *A, int64_t m, int64_t n, int32_t *out)
{
    for (int64_t i = 0; i < m; i++) out[i] = 0;
    #pragma omp parallel
    {
        int32_t *loc = (int32_t *)calloc((size_t)m, sizeof(int32_t));
        #pragma omp for schedule(static)
        for (int64_t j = 0; j < n; j++) {
            const double *col = A + j * m;
            for (int64_t i = 0; i < m; i++) {
                loc[i] += (col[i] != 0.0);
            }
        }
        #pragma omp critical
        {
            for (int64_t i = 0; i < m; i++) out[i] += loc[i];
        }
        free(loc);
    }
}

/* Count nonzeros per row of a row-major (m x n) float64 matrix A. */
void count_row_nnz_f64_rowmajor(const double *A, int64_t m, int64_t n, int32_t *out)
{
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < m; r++) {
        const double *row = A + r * n;
        int32_t c = 0;
        for (int64_t j = 0; j < n; j++) {
            c += (row[j] != 0.0);
        }
        out[r] = c;
    }
}

/* Accumulate upper triangle of A^T @ A into column-major G (n x n) for a sparse
 * row-major float64 matrix A (m x n), using L2-resident column-parallel Gustavson
 * CSR/CSC outer-product accumulation. Zero temporary G_sub, exact float64.
 */
void dense_rowmajor_sparse_ata_upper_f64(
    const double *A, int64_t m, int64_t n, double *G)
{
    int64_t *r_cnt = (int64_t *)calloc((size_t)(m + 1), sizeof(int64_t));
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < m; r++) {
        const double *row = A + r * n;
        int64_t c = 0;
        for (int64_t j = 0; j < n; j++) {
            if (row[j] != 0.0) c++;
        }
        r_cnt[r + 1] = c;
    }
    for (int64_t r = 0; r < m; r++) r_cnt[r + 1] += r_cnt[r];
    int64_t nnz = r_cnt[m];
    if (nnz == 0) { free(r_cnt); return; }

    int32_t *csr_idx = (int32_t *)malloc((size_t)nnz * sizeof(int32_t));
    double  *csr_val = (double  *)malloc((size_t)nnz * sizeof(double));
    int64_t *c_cnt   = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));

    #pragma omp parallel
    {
        int64_t *local_c = (int64_t *)calloc((size_t)n, sizeof(int64_t));
        #pragma omp for schedule(static)
        for (int64_t r = 0; r < m; r++) {
            const double *row = A + r * n;
            int64_t pos = r_cnt[r];
            for (int64_t j = 0; j < n; j++) {
                double v = row[j];
                if (v != 0.0) {
                    csr_idx[pos] = (int32_t)j;
                    csr_val[pos] = v;
                    pos++;
                    local_c[j]++;
                }
            }
        }
        #pragma omp critical
        {
            for (int64_t j = 0; j < n; j++) c_cnt[j + 1] += local_c[j];
        }
        free(local_c);
    }
    for (int64_t j = 0; j < n; j++) c_cnt[j + 1] += c_cnt[j];

    int32_t *csc_row = (int32_t *)malloc((size_t)nnz * sizeof(int32_t));
    double  *csc_val = (double  *)malloc((size_t)nnz * sizeof(double));
    int64_t *c_pos   = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    for (int64_t j = 0; j < n; j++) c_pos[j] = c_cnt[j];
    for (int64_t r = 0; r < m; r++) {
        for (int64_t p = r_cnt[r]; p < r_cnt[r + 1]; p++) {
            int32_t j = csr_idx[p];
            int64_t dst = c_pos[j]++;
            csc_row[dst] = (int32_t)r;
            csc_val[dst] = csr_val[p];
        }
    }
    free(c_pos);

    #pragma omp parallel for schedule(dynamic, 32)
    for (int64_t j = 0; j < n; j++) {
        int64_t c0 = c_cnt[j];
        int64_t c1 = c_cnt[j + 1];
        if (c0 == c1) continue;
        double *G_col = G + j * n;
        for (int64_t p = c0; p < c1; p++) {
            int32_t r = csc_row[p];
            double vrj = csc_val[p];
            int64_t r0 = r_cnt[r];
            int64_t r1 = r_cnt[r + 1];
            for (int64_t q = r0; q < r1; q++) {
                int32_t i = csr_idx[q];
                if (i > j) break;
                G_col[i] += vrj * csr_val[q];
            }
        }
    }

    free(r_cnt); free(csr_idx); free(csr_val);
    free(c_cnt); free(csc_row); free(csc_val);
}

/* OpenMP-parallel scatter of 2D proper-motion histograms for one kinematic set
 * directly from mmap buffer into output array `out` of shape (norb, nv0, nv1, na).
 * Zero temporary arrays; bit-identical to _read_pm_hist_vectorised.
 */
void scatter_pm_hist_c(
    const uint8_t *buf,
    int64_t norb, int64_t n_ap_file,
    const int64_t *kept_slots, const int64_t *kept_local_ap, int64_t n_kept,
    const int64_t *start, const int64_t *ivmin0, const int64_t *ivmin1,
    const int64_t *n0, const int64_t *nv,
    int64_t centre0, int64_t centre1,
    double *out, int64_t nv0, int64_t nv1, int64_t na)
{
    int64_t stride_orb = nv0 * nv1 * na;
    int64_t stride_v0  = nv1 * na;
    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t o = 0; o < norb; o++) {
        int64_t base_k = o * n_ap_file;
        double *out_o = out + o * stride_orb;
        for (int64_t j = 0; j < n_kept; j++) {
            int64_t k = base_k + kept_slots[j];
            int64_t cnt = nv[k];
            if (cnt <= 0) continue;
            int64_t a_loc = kept_local_ap[j];
            const double *src = (const double *)(buf + start[k] * 4);
            int64_t r0 = ivmin0[k] + centre0;
            int64_t c0 = ivmin1[k] + centre1;
            int64_t len0 = n0[k];
            int64_t len1 = cnt / len0;
            for (int64_t i1 = 0; i1 < len1; i1++) {
                int64_t col = c0 + i1;
                const double *src_c = src + i1 * len0;
                for (int64_t i0 = 0; i0 < len0; i0++) {
                    out_o[(r0 + i0) * stride_v0 + col * na + a_loc] = src_c[i0];
                }
            }
        }
    }
}

void scatter_pm_hist_f32_c(
    const uint8_t *buf,
    int64_t norb, int64_t n_ap_file,
    const int64_t *kept_slots, const int64_t *kept_local_ap, int64_t n_kept,
    const int64_t *start, const int64_t *ivmin0, const int64_t *ivmin1,
    const int64_t *n0, const int64_t *nv,
    int64_t centre0, int64_t centre1,
    float *out, int64_t nv0, int64_t nv1, int64_t na)
{
    int64_t stride_orb = nv0 * nv1 * na;
    int64_t stride_v0  = nv1 * na;
    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t o = 0; o < norb; o++) {
        int64_t base_k = o * n_ap_file;
        float *out_o = out + o * stride_orb;
        for (int64_t j = 0; j < n_kept; j++) {
            int64_t k = base_k + kept_slots[j];
            int64_t cnt = nv[k];
            if (cnt <= 0) continue;
            int64_t a_loc = kept_local_ap[j];
            const double *src = (const double *)(buf + start[k] * 4);
            int64_t r0 = ivmin0[k] + centre0;
            int64_t c0 = ivmin1[k] + centre1;
            int64_t len0 = n0[k];
            int64_t len1 = cnt / len0;
            for (int64_t i1 = 0; i1 < len1; i1++) {
                int64_t col = c0 + i1;
                const double *src_c = src + i1 * len0;
                for (int64_t i0 = 0; i0 < len0; i0++) {
                    out_o[(r0 + i0) * stride_v0 + col * na + a_loc] = (float)src_c[i0];
                }
            }
        }
    }
}

void set_omp_threads_c(int n) {
    if (n > 0) omp_set_num_threads(n);
}
