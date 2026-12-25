#include "gemm-avx1.h"

#if defined(GGML_AVX1_GEMM)

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "ggml-impl.h"
#include "simd-mappings.h"

#include <stdlib.h>
#include <string.h>

// The weights of a block are converted to f32 once and used for all columns of src1, so src1 is not quantized.
// A panel of PANEL_ROWS x BLOCK_K weights (8 KiB) fits in L1. The BLOCK_K x BLOCK_COLS values of src1 (64 KiB) and
// the BLOCK_ROWS x BLOCK_COLS results (64 KiB) do not; they stay in L2 and the results go to dst once.
enum {
    PANEL_ROWS = 16,
    BLOCK_K    = 128,
    BLOCK_ROWS = 128,
    BLOCK_COLS = 128,
};

// values [k0, k0 + kn) of one row of weights -> f32
static void unpack_row(enum ggml_type type, const char * row, int64_t k0, int kn, float * out) {
    if (type == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) row + k0 / QK8_0;
        for (int k = 0; k < kn; k += QK8_0, b++) {
            const __m256 d = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(b->d));
            for (int j = 0; j < QK8_0; j += 8) {
                const __m128i q8  = _mm_loadl_epi64((const __m128i *) (b->qs + j));
                const __m128i q16 = _mm_cvtepi8_epi16(q8);
                const __m128i lo  = _mm_cvtepi16_epi32(q16);
                const __m128i hi  = _mm_cvtepi16_epi32(_mm_srli_si128(q16, 8));
                const __m256i q32 = _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
                _mm256_storeu_ps(out + k + j, _mm256_mul_ps(_mm256_cvtepi32_ps(q32), d));
            }
        }
    } else {
        // a bf16 value is the upper half of an f32
        const ggml_bf16_t * b    = (const ggml_bf16_t *) row + k0;
        const __m128i       zero = _mm_setzero_si128();
        for (int k = 0; k < kn; k += 8) {
            const __m128i v = _mm_loadu_si128((const __m128i *) (b + k));
            _mm_storeu_si128((__m128i *) (out + k),     _mm_unpacklo_epi16(zero, v));
            _mm_storeu_si128((__m128i *) (out + k + 4), _mm_unpackhi_epi16(zero, v));
        }
    }
}

// 8x8 transpose: 8 rows of src (stride ss) -> 8 rows of dst (stride ds)
static inline void transpose_8x8(const float * src, size_t ss, float * dst, size_t ds) {
    __m256 r[8], t[8], u[8];
    for (int i = 0; i < 8; i++) {
        r[i] = _mm256_loadu_ps(src + i * ss);
    }
    for (int i = 0; i < 4; i++) {
        t[2 * i]     = _mm256_unpacklo_ps(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm256_unpackhi_ps(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 2; i++) {
        u[4 * i]     = _mm256_shuffle_ps(t[4 * i],     t[4 * i + 2], 0x44);
        u[4 * i + 1] = _mm256_shuffle_ps(t[4 * i],     t[4 * i + 2], 0xEE);
        u[4 * i + 2] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0x44);
        u[4 * i + 3] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0xEE);
    }
    for (int i = 0; i < 4; i++) {
        _mm256_storeu_ps(dst + i * ds,       _mm256_permute2f128_ps(u[i], u[i + 4], 0x20));
        _mm256_storeu_ps(dst + (i + 4) * ds, _mm256_permute2f128_ps(u[i], u[i + 4], 0x31));
    }
}

// micro kernels: 16 rows x 4 columns and 16 rows x 1 column
// w is the panel, 16 row values for each k; x and out are per column; first: store, else add to out
#define KERNEL_DECL(j)                               \
    __m256 acc##j##_0 = _mm256_setzero_ps();         \
    __m256 acc##j##_1 = _mm256_setzero_ps();         \
    const float * GGML_RESTRICT x##j = x[j];

#define KERNEL_STEP(j)                                               \
    xk = _mm256_broadcast_ss(x##j + k);                              \
    acc##j##_0 = _mm256_add_ps(acc##j##_0, _mm256_mul_ps(w0, xk));   \
    acc##j##_1 = _mm256_add_ps(acc##j##_1, _mm256_mul_ps(w1, xk));

#define KERNEL_STORE(j)                                                                                       \
    _mm256_storeu_ps(out[j],     first ? acc##j##_0 : _mm256_add_ps(_mm256_loadu_ps(out[j]),     acc##j##_0)); \
    _mm256_storeu_ps(out[j] + 8, first ? acc##j##_1 : _mm256_add_ps(_mm256_loadu_ps(out[j] + 8), acc##j##_1));

static void kernel_16x4(int kn, const float * GGML_RESTRICT w, const float * const * x, float * const * out, bool first) {
    KERNEL_DECL(0)
    KERNEL_DECL(1)
    KERNEL_DECL(2)
    KERNEL_DECL(3)
    for (int k = 0; k < kn; k++, w += PANEL_ROWS) {
        const __m256 w0 = _mm256_load_ps(w);
        const __m256 w1 = _mm256_load_ps(w + 8);
        __m256 xk;
        KERNEL_STEP(0)
        KERNEL_STEP(1)
        KERNEL_STEP(2)
        KERNEL_STEP(3)
    }
    KERNEL_STORE(0)
    KERNEL_STORE(1)
    KERNEL_STORE(2)
    KERNEL_STORE(3)
}

static void kernel_16x1(int kn, const float * GGML_RESTRICT w, const float * const * x, float * const * out, bool first) {
    KERNEL_DECL(0)
    for (int k = 0; k < kn; k++, w += PANEL_ROWS) {
        const __m256 w0 = _mm256_load_ps(w);
        const __m256 w1 = _mm256_load_ps(w + 8);
        __m256 xk;
        KERNEL_STEP(0)
    }
    KERNEL_STORE(0)
}

#undef KERNEL_DECL
#undef KERNEL_STEP
#undef KERNEL_STORE

enum {
    WORK_FLOATS = 2 * PANEL_ROWS * BLOCK_K + BLOCK_COLS * BLOCK_K + BLOCK_ROWS * BLOCK_COLS,
};

size_t ggml_avx1_gemm_work_size(void) {
    return WORK_FLOATS * sizeof(float) + 64;
}

void ggml_avx1_gemm(enum ggml_type type, int64_t n, int64_t row0, int64_t row1, const char * src0, size_t nb0,
                    const char * src1, size_t nb1, int64_t ncol, char * dst, size_t nbd, void * work) {
    // the kernels load the panel with aligned loads
    float * rows  = (float *) (((uintptr_t) work + 63) & ~(uintptr_t) 63); // weights of a panel, by row
    float * panel = rows + PANEL_ROWS * BLOCK_K;                           // the same, by k
    float * cols  = panel + PANEL_ROWS * BLOCK_K;                          // src1 block
    float * res   = cols + BLOCK_COLS * BLOCK_K;                           // results: [panel][column][row of the panel]

    for (int64_t rb = row0; rb < row1; rb += BLOCK_ROWS) {
        const int nrows = (int) MIN(row1 - rb, BLOCK_ROWS);
        for (int64_t jb = 0; jb < ncol; jb += BLOCK_COLS) {
            const int ncols = (int) MIN(ncol - jb, BLOCK_COLS);
            for (int64_t k0 = 0; k0 < n; k0 += BLOCK_K) {
                const int kn = (int) MIN(n - k0, BLOCK_K);

                for (int j = 0; j < ncols; j++) {
                    memcpy(cols + j * BLOCK_K, (const float *) (src1 + (jb + j) * nb1) + k0, kn * sizeof(float));
                }

                for (int p = 0; p < nrows; p += PANEL_ROWS) {
                    // rows after the last one are zero
                    for (int i = 0; i < PANEL_ROWS; i++) {
                        if (p + i < nrows) {
                            unpack_row(type, src0 + (rb + p + i) * nb0, k0, kn, rows + i * BLOCK_K);
                        } else {
                            memset(rows + i * BLOCK_K, 0, BLOCK_K * sizeof(float));
                        }
                    }
                    for (int k = 0; k < kn; k += 8) {
                        transpose_8x8(rows + k,               BLOCK_K, panel + k * PANEL_ROWS,     PANEL_ROWS);
                        transpose_8x8(rows + 8 * BLOCK_K + k, BLOCK_K, panel + k * PANEL_ROWS + 8, PANEL_ROWS);
                    }

                    for (int j = 0; j < ncols; ) {
                        const int     nj = ncols - j >= 4 ? 4 : 1;
                        const float * x[4];
                        float *       out[4];
                        for (int i = 0; i < nj; i++) {
                            x[i]   = cols + (j + i) * BLOCK_K;
                            out[i] = res + p * BLOCK_COLS + (j + i) * PANEL_ROWS;
                        }
                        if (nj == 4) {
                            kernel_16x4(kn, panel, x, out, k0 == 0);
                        } else {
                            kernel_16x1(kn, panel, x, out, k0 == 0);
                        }
                        j += nj;
                    }
                }
            }

            for (int j = 0; j < ncols; j++) {
                float * out = (float *) (dst + (jb + j) * nbd) + rb;
                for (int p = 0; p < nrows; p += PANEL_ROWS) {
                    memcpy(out + p, res + p * BLOCK_COLS + j * PANEL_ROWS, MIN(nrows - p, PANEL_ROWS) * sizeof(float));
                }
            }
        }
    }
}

// 8 bf16 values -> f32
static inline __m256 load_bf16(const ggml_bf16_t * src) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i v    = _mm_loadu_si128((const __m128i *) src);
    return _mm256_castsi256_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(zero, v)), _mm_unpackhi_epi16(zero, v), 1));
}

static inline float hsum_8(__m256 v) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    return _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
}

void ggml_avx1_gemv_bf16(int64_t n, int64_t row0, int64_t row1, const char * src0, size_t nb0, const float * x, float * dst) {
    int64_t r = row0;

    // 4 rows at a time, so x is read once for 4 rows
    for (; r + 4 <= row1; r += 4) {
        const ggml_bf16_t * w0 = (const ggml_bf16_t *) (src0 + r * nb0);
        const ggml_bf16_t * w1 = (const ggml_bf16_t *) (src0 + (r + 1) * nb0);
        const ggml_bf16_t * w2 = (const ggml_bf16_t *) (src0 + (r + 2) * nb0);
        const ggml_bf16_t * w3 = (const ggml_bf16_t *) (src0 + (r + 3) * nb0);

        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        __m256 b0 = a0, b1 = a0, b2 = a0, b3 = a0;

        int64_t i = 0;
        for (; i + 16 <= n; i += 16) {
            const __m256 x0 = _mm256_loadu_ps(x + i);
            const __m256 x1 = _mm256_loadu_ps(x + i + 8);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(load_bf16(w0 + i),     x0));
            b0 = _mm256_add_ps(b0, _mm256_mul_ps(load_bf16(w0 + i + 8), x1));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(load_bf16(w1 + i),     x0));
            b1 = _mm256_add_ps(b1, _mm256_mul_ps(load_bf16(w1 + i + 8), x1));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(load_bf16(w2 + i),     x0));
            b2 = _mm256_add_ps(b2, _mm256_mul_ps(load_bf16(w2 + i + 8), x1));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(load_bf16(w3 + i),     x0));
            b3 = _mm256_add_ps(b3, _mm256_mul_ps(load_bf16(w3 + i + 8), x1));
        }

        float sum[4] = {
            hsum_8(_mm256_add_ps(a0, b0)),
            hsum_8(_mm256_add_ps(a1, b1)),
            hsum_8(_mm256_add_ps(a2, b2)),
            hsum_8(_mm256_add_ps(a3, b3)),
        };
        for (; i < n; i++) {
            sum[0] += GGML_BF16_TO_FP32(w0[i]) * x[i];
            sum[1] += GGML_BF16_TO_FP32(w1[i]) * x[i];
            sum[2] += GGML_BF16_TO_FP32(w2[i]) * x[i];
            sum[3] += GGML_BF16_TO_FP32(w3[i]) * x[i];
        }
        memcpy(dst + r, sum, sizeof(sum));
    }

    for (; r < row1; r++) {
        const ggml_bf16_t * w0 = (const ggml_bf16_t *) (src0 + r * nb0);

        __m256 a0 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps();

        int64_t i = 0;
        for (; i + 16 <= n; i += 16) {
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(load_bf16(w0 + i),     _mm256_loadu_ps(x + i)));
            b0 = _mm256_add_ps(b0, _mm256_mul_ps(load_bf16(w0 + i + 8), _mm256_loadu_ps(x + i + 8)));
        }

        float sum = hsum_8(_mm256_add_ps(a0, b0));
        for (; i < n; i++) {
            sum += GGML_BF16_TO_FP32(w0[i]) * x[i];
        }
        dst[r] = sum;
    }
}

#endif // GGML_AVX1_GEMM
