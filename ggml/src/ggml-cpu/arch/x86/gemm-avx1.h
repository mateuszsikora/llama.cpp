#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// f32 GEMM kernels for x86 with AVX but without AVX2
#if defined(__AVX__) && !defined(__AVX2__)
#define GGML_AVX1_GEMM
#endif

#ifdef __cplusplus
extern "C" {
#endif

#if defined(GGML_AVX1_GEMM)

// GGML_CPU_AVX1_GEMM: master switch, on by default

// bytes of scratch that ggml_avx1_gemm needs in each thread
size_t ggml_avx1_gemm_work_size(void);

// rows [row0, row1) of dst = src0 * src1 for ncol columns of src1
// src0: q8_0 or bf16 rows of n values with stride nb0, n is a multiple of 32
// src1: f32 columns with stride nb1; dst: f32 columns with stride nbd
// work: ggml_avx1_gemm_work_size() bytes, any alignment
void ggml_avx1_gemm(enum ggml_type type, int64_t n, int64_t row0, int64_t row1, const char * src0, size_t nb0,
                    const char * src1, size_t nb1, int64_t ncol, char * dst, size_t nbd, void * work);

// rows [row0, row1) of dst = src0 * x for one f32 column x; src0: bf16 rows of n values with stride nb0
void ggml_avx1_gemv_bf16(int64_t n, int64_t row0, int64_t row1, const char * src0, size_t nb0, const float * x, float * dst);

#endif

#ifdef __cplusplus
}
#endif
