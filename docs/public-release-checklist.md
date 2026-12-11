# Public release checklist

Status: NO-GO pending remaining gates. Preserve master and original research evidence.

- [x] Inventory tracked files and review four research reports.
- [x] Consolidate findings, provenance, reproduction links and limitations in README.
- [ ] Review source and patches against pinned upstream license; preserve copyright notices and select license for original contributions with owner approval.
- [ ] Scan all reachable commits and refs for secrets and private identifiers; inspect raw logs, CMake cache, host/environment records and binary profiling traces. Do not treat deletion from HEAD as removal from history.
- [ ] Decide whether to retain raw artifacts in a private archive and publish a sanitized source-only history. Preserve raw evidence privately and retain sanitized CSVs, hashes and methodology publicly. Current tree contains approximately 116 MB of file content; Git pack size is not measured.
- [ ] Review scripts for portable paths, dependency prerequisites and error handling.
- [ ] Reproduce clean checkout build and benchmark on compatible CUDA hardware; record exact revision and outcomes. Do not claim independent rerun until completed.
- [ ] Verify links, summary metrics and public-facing repository description.
- [ ] Obtain owner approval before changing visibility.

## Local verification suggestions

Run a history-aware secret scanner such as Gitleaks on the full local repository, inspect findings privately, and rotate any exposed credentials. Review git log author identities and all branches/tags. Binary traces need separate inspection. If sensitive history is present, prefer a new sanitized public repository or carefully coordinated history cleanup; never force-push without explicit approval.

## Research integrity

Do not alter original measurements or silently discard negative results. Keep the original two-warp kernel and CPU sampler as baselines. Report hardware-specific limits and unavailable sanitizer coverage.
