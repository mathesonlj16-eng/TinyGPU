# GTX 1650 output projection experiment

**Keep the two-warp baseline.** Four cooperating warps made the vocabulary projection slower in three of three independent trace pairs. Unprofiled generation also slowed in nine of ten pairs. The experiment provides no performance case for upstreaming the patch.

## Attribution and isolation

Phase 1's original SQLite trace contains exactly 65 launches with grid X = 248,320. Each is `mul_mat_vec_q<(ggml_type)14, 1, false, false, false>`, with grid (248320,1,1), block (32,2,1), mean 3.31075 ms. The first launch is warm-up. The original source is llama.cpp b052049276778d47eb216739c9e1537d764c5585. In its ggml.h enum, 14 denotes Q6_K. The arguments select one destination column, no fusion, normal K handling and the default iteration count. This is the CUDA MMVQ path in ggml/src/ggml-cuda/mmvq.cu.

The GGUF tensor directory contains exactly one matrix with 248,320 rows. It is token_embd.weight, Q6_K, with ggml dimensions [2048,248320]. The file has no output.weight. In src/models/qwen35.cpp, lines 44–52 resolve this case by tying the output to token_embd.weight. Lines 237–240 multiply model.output by the final hidden state and expose the result as logits. Embedding lookups gather a token row. The single-column matrix-vector operation produces all 248,320 logits. The tensor inventory, graph, symbol, grid and per-token launch count together identify the output head.

The separate backend specializes only the SM75, unfused, single-vector Q6_K shape with K=2048, 248,320 output rows and no IDs. Exactly one block covers each output row. Host block dimensions, compiled launch bounds, loop stride and shared reduction all use the same selected warp count. The rest of the binary uses the baseline objects. In the first trace pair the complete kernel inventory by base name, grid and block differed only in the 65 output-head launches. See [source diff](four-warps.patch), [tensor inventory](weights.txt), [launch inventory](launch-inventory.txt) and [build commands](reproduce.md).

## Kernel time and resources

Three fresh Nsight Systems processes per configuration ran full offload TG64. The table reports the **mean of 64 target launch durations in each process**, excluding the first warm-up launch. GPU clock rates were dynamic. Individual tokens within a trace are repeated observations in one process.

| Trace pair | Two warps (ms) | Four warps (ms) |
|---|---:|---:|
| 1 | 3.293 | 3.462 |
| 2 | 3.292 | 3.663 |
| 3 | 3.400 | 3.589 |

Median of the three process means increased from 3.293 to 3.589 ms (+9.0%). Nsight measured 52 versus 50 registers per thread and 128 versus 384 bytes of static shared memory per block. Both had zero dynamic shared memory. Doubling threads from 64 to 128 raised the nominal registers per block from 3,328 to 6,400 before hardware allocation rounding.

There are eight Q6_K blocks per row. In this source QI6_K=32 and the MMVQ dot product consumes two packed values per lane iteration. Two warps cover four weight blocks per iteration, four cover eight. The variant halves the loop trips and reduces four partial warp sums per row. Additional reduction work and block resource demand are plausible costs. Occupancy, bandwidth saturation and stall reasons were not measured. [All six traces and per-launch CSVs](profiles/20261122T024810Z/)

## Numerical and boundary checks

Eight fixed input token IDs drove eight sequential one-token decodes with identical context histories. All 1,986,560 logits were finite. Maximum absolute difference was 2.146e-6 and RMS difference was 2.363e-7. All eight argmax tokens agreed. The acceptance criteria were maximum absolute error ≤ 1e-4 and exact argmax agreement. This tests the reduction-order change on these inputs. [Logits and comparison](correctness/)

Compute Sanitizer could not initialize the WDDM debugger interface. Its log records tool initialization errors. As a fallback, two fresh CUDA processes launched the extracted SM75 experimental kernel with the actual shape and exact-size weights, activation and output buffers placed against unmapped GPU virtual memory, first at their lower boundaries and then at their upper boundaries. Both synchronized successfully, and every output sentinel was replaced by the expected zero for zero inputs. This detects boundary crossings into the adjacent guard pages on those launches. Full-runtime sanitizer coverage remains unverified. [Guard results](correctness/guard.log) and [sanitizer diagnostic](correctness/memcheck.log)

## End-to-end result

Ten alternating pairs of fresh, unprofiled llama-bench processes used the Phase 1 workload and telemetry settings. Baseline ran first in every pair. The 256-token prompt and 64-token generation workloads were separate, full offload was confirmed in every process, and all 20 exited successfully. Per-process throughput excludes model load. PP and TG share a process-level device peak sampled at 200 ms. Fixed pair order leaves a possible within-pair thermal or clock bias. The confidence interval below assumes independent pairs.

| Measure | Two warps, median [min, max] | Four warps, median [min, max] |
|---|---:|---:|
| PP256 tokens/s | 406.79 [405.72, 408.96] | 407.72 [394.48, 409.51] |
| TG64 tokens/s | 84.98 [82.66, 86.18] | 83.77 [82.18, 85.06] |
| Sampled device peak, MiB | 1,451 [1,451, 1,451] | 1,451 [1,451, 1,536] |

TG64 sample standard deviations were 1.20 and 0.98 tokens/s. The difference between group medians is −1.42%. The median within-pair difference is −0.88 tokens/s, with a distribution-free 97.85% sign interval of [−1.76, −0.20]. The four-warp peak reached 1,536 MiB once, in pair seven. Whole-device telemetry cannot attribute that transient to the kernel. The profiled kernel occupies only part of each decode step, so a larger local regression can coexist with a smaller throughput regression. The inference result is measured directly here. [All individual measurements](runs/20261122T024956Z/individual.csv) and [raw benchmark artifacts](runs/20261122T024956Z/)

## One next experiment

Test a two-row block with one warp assigned to each vocabulary row. Keep 64 threads per block and the same Q6_K weights, and compare against the original two-warps-per-row baseline. This would remove cross-warp reduction for each row while assigning each warp more serial work. The trade-off is concrete and could go either way. Reuse the numerical and boundary checks and counterbalance which build runs first across paired timing blocks. This proposed mapping has not been implemented.
