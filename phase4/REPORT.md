# Phase 4 · CPU versus CUDA greedy generation

**Keep CPU greedy as the project baseline and close the sampling investigation.** GPU selection reduced inter-token latency on both prompts. Both 160-token workloads improved in all ten independent pairs, but their median paired gains fell below the 2% practical threshold. The short workloads crossed 2% by point estimate with greater uncertainty. All four intervals include 2%.

| Prompt and generated length | CPU tok/s | GPU tok/s | Paired gain [97.85% sign interval] | GPU wins | CPU / GPU mean inter-token latency, ms |
|---|---:|---:|---:|---:|---:|
| Story, 32 | 54.65 | 55.88 | +2.43% [−0.74%, +3.60%] | 7/10 | 12.83 / 12.55 |
| Science, 32 | 71.17 | 72.74 | +2.30% [+0.69%, +3.43%] | 9/10 | 12.10 / 11.84 |
| Story, 160 | 81.24 | 82.63 | +1.96% [+0.98%, +2.26%] | 10/10 | 11.93 / 11.72 |
| Science, 160 | 81.19 | 82.67 | +1.86% [+1.18%, +3.10%] | 10/10 | 11.94 / 11.72 |

Rates are medians across ten processes per configuration. Inter-token latency is the median of process means after the first token. The rates include prompt decode, token selection and conversion to text. The story prompt contains 21 input tokens and science contains 17. The short story ran first in each fresh process, where its median first-token latency was 187 ms on CPU sampling and 184 ms on GPU sampling. Case order stayed fixed, so comparisons across prompts mix content and startup effects. Each paired CPU/GPU comparison used the same order. The four cases in a process share host conditions. The intervals are per-case, without a multiple-comparison adjustment.

## Implementation and correctness

Both paths used the shipped greedy sampler in the original two-warp CUDA build of b052049. The model and backend passed SHA-256 checks. In src/llama-sampler.cpp, the host path constructs candidates and scans for the maximum. Attaching the same chain to sequence zero invokes the backend implementation, which emits ggml_argmax. The CUDA trace confirmed argmax_f32 once per generated token. The application called llama_sampler_sample and fed the selected token back to the next decode in both paths. A pilot exposed per-token GPU debug output. Both measured paths suppressed debug messages.

All 96 case executions across normal timing, synchronized diagnostics and profiling matched the reference token IDs and output bytes. All reached their requested generation length. The reference IDs and per-case verification are archived in the campaign directory.

## What the trace and CPU diagnostic explain

The GPU path still transferred 993,280 bytes of logits per token (248,320 float32 values), and additionally transferred a four-byte token ID. In src/llama-graph.cpp the graph retains data.logits as t_sampled_logits after greedy selection. In src/llama-context.cpp the ordinary raw-logits copy is conditional on needs_raw_logits, while the backend sampler output path separately copies retained logits. The observed GPU benefit therefore comes with the full-vector transfer still present.

For the 160-token science case, the CPU sampler process recorded 160 full-vector D2H copies taking 24.20 ms total. The GPU sampler process recorded 160 full-vector copies taking 24.24 ms plus 160 token copies taking 0.28 ms. Both recorded 1,120 H2D copies totaling 2,348,416 bytes. The CPU and GPU processes spent 1,797.29 and 1,811.71 ms in summed GPU kernels, including prefill. GPU argmax accounted for 11.93 ms, about 0.075 ms/token. CUDA stream synchronization calls numbered 3,200 versus 3,040, occupying 1,654.73 versus 1,616.37 ms of host API time. These waits overlap device work. Synchronization time varied across prompts and traces, so this single profile pair does not establish a repeatable reduction in wait time.

In the separate post-synchronization science-160 diagnostic, sampling consumed 0.361 ms of calling-thread CPU time per subsequent token with CPU greedy and 0.011 ms with GPU greedy. This isolates host selection or retrieval after decode completes. The normal, unmodified loop saved about 0.22 ms per subsequent token for that case. GPU sampling raised the median sampled whole-process device peak from 1,443 to 1,565 MiB (+122 MiB). Telemetry was sampled every 200 ms and cannot attribute the difference to one allocation.

## Next major research direction

Measure how much usable context this 4 GiB card can sustain before cache placement or layer offload harms interactive latency. Hold the sampler and two-warp kernel fixed. Sweep actual prefilled context lengths, measure first-token and subsequent-token latency separately, and record memory by model weights, attention KV cache, recurrent state and compute buffers where observable. Identify the first capacity or latency limit before choosing a cache representation or placement change. This extends the work from short-context kernel timing to the project's original memory constraint.

## Artifacts

[Protocol and reproduction commands](protocol.md) · [Per-process measurements](20261122T031639Z/individual.csv) · [Correctness comparison](20261122T031639Z/correctness.csv) · [Reference token IDs](20261122T031639Z/reference-ids.json) · [Raw paired runs](20261122T031639Z/normal/) · [Nsight evidence](20261122T031639Z/profile/) · [Detailed timing statistics](results.txt) · [Trace summary](trace-summary.txt)
