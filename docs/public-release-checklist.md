# Public release checklist

Status: NO-GO pending remaining gates. Preserve master and original research evidence.

- [x] Inventory tracked files and review four research reports.
- [x] Consolidate findings, provenance, reproduction links and limitations in README.
- [x] Add benchmark chart, method summary, tested configuration and repository layout to README.
- [ ] Review source and patches against pinned upstream license; preserve copyright notices and select license for original contributions with owner approval.
- [x] Scan all reachable commits and refs for secrets and private identifiers; inspect raw logs, CMake cache, host/environment records and binary profiling traces. Do not treat deletion from HEAD as removal from history.
  - Done 2026-12-12 on all 585 blob versions across master and release/public-preparation, with pattern checks and detect-secrets, including printable strings from Nsight traces and SQLite exports. No credentials, keys, tokens or private keys found; the only scanner hits were the pinned llama.cpp commit hash.
  - Machine identifiers remain in history: Windows and WSL user names, laptop host name and model, a GPU UUID and local folder names, in build logs, ldd output, the CMake cache, environment records and trace environment blocks. Commit metadata carries the author's personal email. Owner decides whether these are acceptable to publish or call for a sanitized history.
- [ ] Decide whether to retain raw artifacts in a private archive and publish a sanitized source-only history. Preserve raw evidence privately and retain sanitized CSVs, hashes and methodology publicly. Current tree contains approximately 116 MB of file content; Git pack size is not measured.
- [ ] Review scripts for portable paths, dependency prerequisites and error handling.
- [ ] Reproduce clean checkout build and benchmark on compatible CUDA hardware; record exact revision and outcomes. Do not claim independent rerun until completed.
- [ ] Verify links, summary metrics and public-facing repository description.
- [ ] Obtain owner approval before changing visibility.

## Local verification suggestions

Run a history-aware secret scanner such as Gitleaks on the full local repository, inspect findings privately, and rotate any exposed credentials. Review git log author identities and all branches/tags. Binary traces need separate inspection. If sensitive history is present, prefer a new sanitized public repository or carefully coordinated history cleanup; never force-push without explicit approval.

## Research integrity

Do not alter original measurements or silently discard negative results. Keep the original two-warp kernel and CPU sampler as baselines. Report hardware-specific limits and unavailable sanitizer coverage.
