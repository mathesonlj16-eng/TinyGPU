# Initial static review

Reviewed Phase 2 and 3 CUDA patches, Phase 4 generation harness, Phase 1 model/build scripts and selected environment records. This is not a full code or history audit.

- Phase 3 uses two independent warps per block, row bounds check and warp-local reduction. Dispatch is gated by Turing, Q6_K, fixed dimensions, single channel/sample and no fusion or IDs. Verify input/output stride and layout invariants against pinned upstream call sites before broader use.
- Phase 2 changes launch bounds and warp count together; retain baseline as documented.
- Phase 4 uses fixed prompts and bounded generation; exception paths lack RAII cleanup, and invalid mode strings silently select defaults. These are harness robustness concerns, not evidence of incorrect archived measurements.
- Model download script did not create its ignored models directory on clean checkout; fixed on release branch. Build script hardcodes CUDA 13.2 compiler location and SM75; document as tested configuration.
- CMake cache contains eight lines matching machine-path/privacy heuristics. Review privately; do not publish raw cache without inspection. No full-history or binary trace scan has been performed.
- No license selection made. Review pinned upstream license and copyright notices before distributing patches.
- Preserve raw artifacts in private archive. Public release must not expose historical sensitive blobs; deleting files in a new commit is insufficient.

## Benchmark visualization

| Experiment | Baseline | Variant |
|---|---:|---:|
| Phase 1 TG64 (tok/s) | CPU 21.97 | Full offload 85.28 |
| Phase 2 target kernel (ms) | 3.293 | 3.589 |
| Phase 3 target kernel (ms) | 3.2515 | 3.0684 |
| Phase 3 TG64 (tok/s) | 85.68 | 87.11 |
| Phase 4 science 160 (tok/s) | 81.19 | 82.67 |

Values are reported medians, not independent reruns. Paired effect estimates differ from ratios of group medians; consult reports.
