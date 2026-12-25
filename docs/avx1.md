# x86 CPUs with AVX but without AVX2

This branch adds CPU kernels for x86 processors that have AVX but not AVX2: Intel Sandy Bridge and Ivy Bridge (Core 2xxx/3xxx, Xeon E3/E5/E7 v1 and v2), and AMD CPUs of the same class (Bulldozer, Piledriver). On these CPUs integer SIMD is limited to 128 bits, and several fast paths of the CPU backend are compiled only for AVX2 or newer.

The first three commits are used only by builds with AVX and without AVX2. The last three change loops in `ops.cpp` that are compiled for all architectures; their speed was measured on x86, and for `GATED_DELTA_NET` and `DSV4_HC` also on one Arm machine at the level of the single operation.

## What is in the branch

| Commit | Where | Used when |
|---|---|---|
| q4_K 8x4 repack kernels (gemv, gemm, quantize_mat) | `ggml/src/ggml-cpu/arch/x86/repack.cpp` | `MUL_MAT` and `MUL_MAT_ID` with Q4_K weights whose row count is a multiple of 8 |
| `MUL_MAT_ID`: rows of one expert go to gemm 4 at a time | `ggml/src/ggml-cpu/repack.cpp`, `ggml/src/ggml-cpu/arch/x86/repack.cpp` | MoE models with Q4_K experts, AVX without AVX2 |
| f32 GEMM for q8_0 and bf16 weights | `ggml/src/ggml-cpu/arch/x86/gemm-avx1.c` | `MUL_MAT` with 2D Q8_0 or BF16 weights and F32 src1: Q8_0 with 8 or more src1 rows; BF16 with 3 or more src1 rows when the row length is a multiple of 32; BF16 with 1 or 2 src1 rows uses a 4-row gemv |
| `GATED_DELTA_NET` in two passes per state row (the generic code makes four passes over the whole state) | `ggml/src/ggml-cpu/ops.cpp` | scalar gate; all architectures except SVE and RVV |
| `DSV4_HC_PRE` and `DSV4_HC_POST` with one pass per row | `ggml/src/ggml-cpu/ops.cpp` | F32 tensors with contiguous rows, all architectures; the gated `DSV4_HC_PRE` only on AVX without AVX2 |
| `FLASH_ATTN_EXT`: the query heads of one KV head are computed together when a stream has only a few queries | `ggml/src/ggml-cpu/ops.cpp` | row-list attention with fewer queries per stream than the tiled path needs, all architectures |

The first commit stands alone. The others are independent of each other, but the second one needs the first. Upstream PR #35262 (open) changes `GATED_DELTA_NET` in another way; if it is merged, the fourth commit should be dropped.

Before this branch, Q4_K weights on these CPUs went through the tiled `MUL_MAT` path (8 or more src1 rows) or through one `vec_dot` per output value. With the first commit they are repacked at load time, like on AVX2 and NEON builds.

## Build

On the machine itself the default build is enough:

```sh
cmake -B build
cmake --build build --config Release -j
```

To build on another machine, select the instruction sets by hand. For Ivy Bridge:

```sh
cmake -B build -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_F16C=ON -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_BMI2=OFF
```

For Sandy Bridge also set `-DGGML_F16C=OFF`.

The `system_info` line printed at startup must show `AVX = 1` and no `AVX2`. With `-v`, the load log shows `repack tensor ... with q4_K_8x4` for the repacked tensors.

## Switches

- `--no-repack` turns the repack off, so Q4_K weights take the same path as before the first commit.
- `GGML_CPU_AVX1_GEMM=0` turns the f32 GEMM off.
- `GGML_FA_GROUPED=0` turns the new `FLASH_ATTN_EXT` path off.

The `GATED_DELTA_NET` and `DSV4_HC` paths have no switch.

## Measured results

Machine: Xeon E5-2420 v2 (Ivy Bridge, 6 cores / 12 threads, AVX + F16C, no AVX2, no FMA), Linux, gcc 15.2. All numbers are tok/s from `llama-bench -t 10`. The builds of one block ran in turn, and the first run of a block was discarded. "upstream" is the `ggml-cpu` directory of 6db905fd7.

Qwen2.5-1.5B-Instruct Q4_K_M (dense), `-p 512 -n 128 -r 2`, one block of four rounds. Only the first commit matters for this model:

| build | pp512 | tg128 |
|---|---|---|
| upstream | 59.88, 60.00, 58.75, 59.92 | 23.63, 23.49, 24.18, 23.78 |
| first commit | 75.79, 75.86, 75.87, 75.53 | 25.91, 25.72, 25.88, 25.34 |

Qwen4-35B-A3B Q4_K_M (MoE; experts in Q4_K, other weights in Q8_0 and BF16), `-p 512 -n 32 -r 1`. Each line is one block, so compare inside a line; between blocks the generation speed of the same build moved by up to 15%:

| block | builds | pp512 | tg32 |
|---|---|---|---|
| A | upstream | 12.86, 13.22, 13.17 | 6.30, 6.65, 6.58 |
| A | first commit | 13.90, 13.99 | 6.65, 6.74 |
| B | first two commits | 15.06 | 6.82 |
| C | first five commits | 26.01, 25.94, 25.96 | 6.47, 6.47, 6.51 |

Block B has one run and no other build next to it. Block C was run with an earlier version of the branch, before the `GATED_DELTA_NET` and `DSV4_HC` commits were rewritten in their portable form and without the `FLASH_ATTN_EXT` commit; the present branch was not measured as a whole. No block has upstream and the whole branch side by side, so the step from about 13 to about 26 tok/s in prompt processing is a comparison between blocks. The share of each commit in it was not measured.

Single operations, `test-backend-ops perf`, upstream against this branch, best of several runs:

| operation | Apple M2 Pro (NEON) | i5-7200U, AVX + F16C build |
|---|---|---|
| `GATED_DELTA_NET`, scalar gate | 1.2x to 1.5x | 1.3x to 1.4x |
| `DSV4_HC_PRE`, no gate | 4.9x | 13x |
| `DSV4_HC_PRE`, gated | unchanged | 5.6x to 6.4x |
| `DSV4_HC_POST` | 7x to 18x | 29x to 47x |

The second machine was loaded by other work during these runs; cases that the branch does not change differed by 4 to 7% there. These are numbers for one operation and say little about a whole model.

Cost of the repack, first commit: the repacked tensors are held in allocated memory. For the MoE model this was 16.9 GiB more anonymous memory (peak resident size 36.9 GiB against 13.8 GiB with `--no-repack` after 64 prompt tokens), and loading took about 20 s longer. For the dense model it was 0.6 GiB and 0.7 s.

### Thread count

Do not use all hardware threads. On the machine above, with `-t 12` and one other busy process at normal priority, generation dropped from about 7 tok/s to 0.54 tok/s. The threads of the CPU backend spin while they wait for each other, so one thread that loses its core stalls all of them. With `-t 10` the same load had no such effect.

## Tests

```sh
cmake --build build --target test-tiled-mulmat test-backend-ops
build/bin/test-tiled-mulmat
build/bin/test-backend-ops -b CPU -o "MUL_MAT,MUL_MAT_ID,GATED_DELTA_NET,DSV4_HC.*,FLASH_ATTN_EXT"
```

`test-tiled-mulmat` compares `MUL_MAT` and `MUL_MAT_ID` on repacked weights with the reference path, with random data, for 1 to 8 and 33 src1 rows and with 1, 3 and 8 threads for `MUL_MAT_ID`. `test-backend-ops -b CPU` compares the CPU backend with its reference mode.

Results for this branch, gcc 15.2 on an i5-7200U (Linux); the AVX builds use `GGML_NATIVE=OFF` and the listed instruction sets. No compiler warnings in any build.

| build | `test-tiled-mulmat` | `test-backend-ops` (the five operations above) | `test-quantize-fns` |
|---|---|---|---|
| AVX + F16C | 48 cases, 0 failures | 12292/12292 | pass |
| AVX2 + FMA + F16C | 48 cases, 0 failures | 12292/12292 | pass |
| AVX (no F16C) | 48 cases, 0 failures | not run | not run |

The tested tree differs from the present branch in two comment lines.

Perplexity of Qwen2.5-1.5B-Instruct Q4_K_M on 16 chunks of the wikitext-2 test set, AVX + F16C build:

| Path | PPL |
|---|---|
| this branch | 12.4971 +/- 0.53486 |
| `--no-repack` (tiled path) | 12.4971 +/- 0.53486 |
| `--no-repack`, `GGML_CPU_TILED_MM=0` (`vec_dot`) | 12.4764 +/- 0.53331 |

These runs were made with the first version of the q4_K kernels (648b3d22b) and were not repeated. The first two rows are equal because the q4_K kernels do the same float steps in the same order as the AVX kernel of the tiled path. They are different code: with the repack, `perf` finds 56% of the samples in `ggml_gemm_q4_K_8x4_q8_K`; with `--no-repack` it finds none there. The logit files of the two runs (2 chunks, `--kl-divergence-base`) are identical. On the AVX2 build, perplexity is the same with this branch and with the base commit (12.4942 +/- 0.53420), so nothing changes there.

## Limitations

- Speed was measured on one machine and mostly with one model. Other CPUs of this class (Sandy Bridge, AMD Bulldozer family) were not tested. The build without F16C was only run on a newer CPU.
- The speed gain is for Q4_K weights. Q4_K_M files also hold Q6_K tensors, which are not repacked on these CPUs. Other quantizations get nothing from the first two commits.
- Repacked weights are converted at load time and held in allocated memory, not in the file mapping (numbers above). A model that is larger than the free memory and ran from the file mapping before may not fit; `--no-repack` gives the old behaviour.
- On builds without FMA the q4_K kernels give the same results as the tiled path, but not the same bits as the generic 8x4 code or as `vec_dot`. On AVX + FMA builds (Piledriver) gcc fuses multiply and add in different places, so they are not bit-identical to the tiled path there; the tests pass with the usual tolerance.
- The f32 GEMM, `GATED_DELTA_NET`, `FLASH_ATTN_EXT` and gated `DSV4_HC_PRE` paths do not give bit-identical results to the generic code. The f32 GEMM is more exact than the path it replaces, because it does not quantize the activations.
- NaN or Inf in the activations: the generic quantization ignores a NaN when it looks for the largest value of a block, the AVX one does not, so the two give different (and in both cases useless) output for such a block.
- The f32 GEMM and the batched `MUL_MAT_ID` path take their work from a shared chunk counter also on NUMA machines, where the stock paths use a fixed split of rows per thread. This was not measured on a machine with two sockets.
- MSVC builds were not tested.
- The code was written with AI assistance (Claude) and checked with the tests above. It was not reviewed by the llama.cpp maintainers.
