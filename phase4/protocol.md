# Greedy generation protocol

The comparison uses the release libraries built from b052049276778d47eb216739c9e1537d764c5585 with the original two-warp kernel. Both configurations use the shipped one-element greedy sampler chain. The experimental condition attaches it to sequence zero before context creation. The CPU condition leaves the chain on the host. Both execute llama_sampler_sample on every generated token, detokenize the selected ID in memory, and feed it back into the next decode.

Two fixed, plain-text continuation prompts appear verbatim in generate.cpp. Each process loads the model once and runs story-32, science-32, story-160 and science-160 in that order, each with a fresh 512-token context. No sampling randomness, grammar, speculative decoding, or repeat penalty is used. The eight-thread process is pinned to logical CPUs 0,2,...,14 on AC. Batch is 256, microbatch 128, flash attention is off and all layers are requested on GPU. GPU clocks remain dynamic. Each pair compares fresh processes on the same four cases. The analysis treats each pair as one observation per case.

The primary rate divides generated tokens by wall time from the first prompt decode through the final token-to-text conversion. It includes prefill and first-token graph setup, CPU sampling or GPU sampling, device waits, and autoregressive feedback. It excludes model/context load, input tokenization and post-run file I/O. TTFT is the first step. Inter-token latency uses subsequent steps. The per-step thread CPU clock counts only the calling thread and can include driver work. A separate synchronized diagnostic measures the CPU time spent selecting or retrieving a token after decode and device work finish. The unprofiled timed loop uses the runtime's normal synchronization. GPU allocation peaks are whole-device 200 ms samples per process covering all four cases.

The acceptance threshold is a 2% paired median gain in complete-loop throughput, with identical token IDs and evidence of repeatability across both prompts and lengths. A single favorable case is insufficient to recommend switching defaults. Ten balanced pairs use five CPU-first and five GPU-first runs in a seeded shuffled schedule. The reported sign interval uses the second and ninth sorted percentage differences from ten pairs (97.85% coverage under independent pairs). One additional independent process per configuration supplies Nsight CUDA/NVTX traces, and another supplies synchronized CPU diagnostics. Diagnostics and profiling are excluded from the primary timing data.

## Reproduce in WSL

Run from the TinyGPU project root. If the Phase 1 cache is absent, first restore it with scripts/build.sh and scripts/model.sh. The build verifies the model and original CUDA library checksums. Each campaign creates a new UTC directory.

```bash
bash phase4/build.sh
python3 phase4/run.py
d=$(ls -dt phase4/20*/ | head -1)
python3 phase4/analyze.py "$d"
python3 phase4/trace.py "$d"
```

Each case stores its text, token IDs, per-step timings and result in the process directory. The Nsight report, transfer and kernel records are under profile. CUDA activities counted in activity.csv start and end inside a case's NVTX interval. Copy sizes can be recovered as bytes_total/count. CUDA API waits are host-call durations, which may overlap GPU execution. Do not add API waits to kernel time.
