# Reproduction on the Phase 1 host

Start in the TinyGPU project root in WSL Ubuntu. Use a separate checkout for a repeat to preserve the supplied correctness logs. Timing campaigns always create new UTC directories. The dependency is b052049276778d47eb216739c9e1537d764c5585. Use the existing Phase 1 source, objects, executable and CUDA 13.2 toolkit. If the cache is absent, rebuild with the Phase 1 instructions first. The Phase 3 worktree and library live in ~/.cache/tinygpu/phase3.

```bash
sha256sum -c phase2/model.sha256
sha256sum -c docs/binary.sha256
python3 phase3/build.py
bash phase3/guard.sh
bash phase3/correctness.sh
```

The final command runs both logit dumps before trying Compute Sanitizer. On the recorded WDDM setup the sanitizer returns a debugger initialization error. Inspect phase3/correctness/memcheck.log. After the logit dumps, run the numerical check and timing commands below. AC power, the host performance power scheme, eight thread affinity and the Phase 1 configuration apply. Clocks and fan speed use the laptop's normal dynamic controls.

```bash
python3 phase3/compare.py
python3 phase3/measure.py --profile --pairs 4 --seed 37075
python3 phase3/measure.py --pairs 10 --seed 37075
python3 phase3/measure.py --profile --pairs 6 --seed 37076
bash phase3/resources.sh
for dir in phase3/profiles/*/; do python3 phase3/trace.py "$dir"; done
python3 phase3/summary.py "$(ls -dt phase3/runs/*/ | head -1)"
```

Each campaign shuffles a fixed multiset of equal AB and BA orders using its specified seed and saves the realized orders. Each process records the invoked command, resolved CUDA backend, raw stdout and stderr, exit status, and 200 ms whole-device telemetry. Profile stdout also contains Nsight status text. The patch modifies one CUDA translation unit. The build script reuses the original compile and link commands and all other original object files. Both variants use the original llama-bench executable.

The guard script extracts the experimental SM75 cubin before testing. The resource script inspects that cubin and independently extracts the original SM75 cubin. CUDA driver occupancy estimates use 64 threads and zero dynamic shared memory. SASS is dumped from the same cubins. Generation throughput comes exclusively from fresh unprofiled llama-bench processes. Profile statistics exclude the first warm-up launch from each trace.

After exporting both profile campaigns, run `python3 phase3/profile_pairs.py` to verify the complete launch inventories and regenerate the paired latency table.
