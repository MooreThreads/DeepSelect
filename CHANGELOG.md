# Changelog

## Unreleased

### Added
- MUSA: add per-row inclusive `begin` (`row_starts`) offset support across the
  MUSA public API, AOT extension (`csrc/musa_api.mu`), all FP32/BF16 selection
  kernels (including unaligned per-row starts), and sort/offset epilogues.
- MUSA: add MP32 (`mp_32`, MTT S6000) generalized FP32/BF16 sample-survivor
  kernels (`k <= 2048`, ragged `[begin, end)`, MUSA Graph compatible) and
  zero-spill SMEM 10-bit radix fast path (`deepselect::topk_fp32_smem_radix10_kernel`),
  placing all MUSA TopK kernels under the named `deepselect::` namespace.
- MUSA: add single-launch FP32 persistent TopK kernel (`topk_fp32_persist_kernel`)
  for small-batch wide rows on S5000 (`mp_31`) with runtime occupancy sizing and
  fused value sorting up to `k <= 1024`.

### Fixed
- MUSA: abort with a device fault on `persist_grid_barrier` spin-limit
  timeout instead of continuing with partial histograms, and reserve SM
  headroom in `_fp32_persist_parts` for concurrent streams.
- MUSA: short-circuit zero-batch (`batch_size == 0`) `topk` calls after
  argument and alignment validation so empty batches avoid fallback host
  synchronization and remain `MUSAGraph`-safe.
- MUSA: fix unwritten BF16 compact12 top-k indices when all keys in the cutoff bucket are selected.

### Changed
- MUSA: tune BF16 TopK dispatch on S5000 (`mp_31`): use 1024-thread
  persistent single-row launches when each CTA owns at least 8192 elements,
  and route narrow BF16 rows (`width <= 32768`, `topk <= 512`) to the exact
  single-kernel path.
- MUSA: extend FP32 fused value sort to `k <= 1024` with bitonic fallback,
  widen compact12 `topk` bound to `(0, 4096]`, optimize large-batch BF16/FP32
  sample-survivor (including `rows >= 256`, `width >= 65536` with 256-thread
  tuning for `width == 65536`) and compact12 kernels, streamline Python host
  dispatch, and remove the unused TME survivor kernel and `mutlass` include
  dependency.

## 0.0.2 — 2026-11-25

### Added
- MUSA: register DeepSelect ops through the vLLM extension path (`csrc/musa_api.mu`),
  while keeping standalone MUSA builds working via an explicit adapter source flag.

### Changed
- PyPI: `deepselect-musa` 0.0.1 is now installable from PyPI; 0.0.2 continues the
  published MUSA release line (`cp310` / `manylinux_2_35_x86_64`, MUSA SDK 5.2,
  torch/torch_musa 2.11.0.post1).
- Release automation: `release-musa-auto.yml` builds/tests on a MUSA runner on
  version bumps, creates the GitHub Release, and triggers Trusted Publishing to PyPI.

## 0.0.1 — 2026-11-20

First `deepselect-musa` release line (MUSA backend packaging + short BF16 topk).
Published to PyPI as `deepselect-musa==0.0.1` (`cp310` / `manylinux_2_35_x86_64`).

### Added
- **MUSA backend**: AOT `.mu` TopK kernels for BF16/FP32, public `deep_select.topk`
  dispatch, MUSA platform detection, and prebuilt-wheel/JIT diagnostic loading.
- **Short BF16 TopK fast path** (`topk_bf16_short_kernel`): single-CTA-per-row
  shared-key 12+8-bit radix selector for small-batch contiguous short rows
  (`rows <= 8`, `width <= 2048`, `topk <= 1024`, `return_value=False`,
  no `end`/NaN-abort), falling back to the generic path otherwise.
- **Unified MUSA benchmark**: `benchmarks/musa_bench.py --suite short|wide|all`
  with warmup/iterations/profiler/output-JSON support; replaces the previous
  per-scenario benchmark scripts.
- **Packaging**: deterministic, injectable version (`DEEP_SELECT_VERSION` /
  `DEEP_SELECT_LOCAL_LABEL` / `DEEP_SELECT_DIST_NAME`), local-version wheel tag
  `musa<SDK>torch<torch>` (e.g. `musa5.2.0torch2.11.0.post1`), build metadata
  (`deep_select/_build_info.py`), runtime compatibility checks
  (`python -m deep_select.compat`), wheel build/index/publish scripts, and the
  MUSA install guide (`docs/install-musa.md`).

### Fixed
- **BF16 NaN payload detection**: the persistent BF16 path now detects every
  non-zero mantissa payload (including signaling NaN), not only quiet-NaN ranges.
- README benchmark references now match the unified benchmark CLI.

### Notes
- Prebuilt `deepselect-musa` wheels target MUSA SDK 5.2, `torch`/`torch_musa`
  2.11.0.post1, Python 3.10, and MTT S5000 (`mp_31`).
- PyPI distribution of this release line carries the source distribution only;
  binary wheels are published through the GitHub Releases wheel index because
  PEP 440 local versions are not accepted by PyPI.
