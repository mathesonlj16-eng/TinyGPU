# Reproducing the warp-count comparison

Run in WSL Ubuntu from the TinyGPU root at Phase 1 commit 97e674c plus the phase2 directory. The scripts assume the Phase 1 cache path and SM75 build. For a fresh cache, first run `bash scripts/model.sh` and `bash scripts/build.sh`. Keep the machine on AC and the GPU idle before the timing runs.

```bash
s=$HOME/.cache/tinygpu/llama.cpp
e=$HOME/.cache/tinygpu/phase2
mkdir -p "$e"
sha256sum -c phase2/model.sha256
git -C "$s" rev-parse HEAD
g++ phase2/weights.cpp -I"$s/ggml/include" -L"$s/build132/bin" -Wl,-rpath,"$s/build132/bin" -lggml-base -o "$e/weights"
"$e/weights" models/*.gguf
python3 phase2/build.py
bash phase2/correctness.sh
```

The last command attempts Compute Sanitizer after writing the reference and experimental logits. The recorded system rejected debugger attachment. Read `phase2/correctness/memcheck.log` for the diagnostic. The following checks and benchmark commands run independently.

```bash
python3 phase2/compare.py
bash phase2/guard.sh
python3 phase2/measure.py --profile
python3 phase2/measure.py
python3 phase2/trace.py "$(ls -dt phase2/profiles/*/ | head -1)"
python3 phase2/summary.py "$(ls -dt phase2/runs/*/ | head -1)"
```

Timing and trace campaigns create fresh time-stamped directories. The correctness helper uses fixed output names, so copy the phase2 directory to a separate checkout before repeating it if preserving the archived logit files. The command, library resolution, stderr, GPU telemetry, stdout and exit code are stored per timing process. Profile stdout includes Nsight export messages after llama-bench output. The profiler’s process timings are excluded from the throughput analysis.

The experimental build recompiles only `mmvq.cu` in a detached source worktree with the baseline compilation command, then links the resulting object with all other original objects and libraries. `LD_LIBRARY_PATH` selects the resulting backend. Every process verifies linker resolution. The executable SHA-256 matches the Phase 1 record. The build log and patch preserve the tool invocation and exact source change.
