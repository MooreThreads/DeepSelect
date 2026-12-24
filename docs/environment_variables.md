# Environment Variables

DeepSelect reads runtime dispatch options from the current process
environment. Set or export variables before launching the workload or calling
`deep_select.topk`.

## MUSA Kernel Dispatch

| Variable | Default | Meaning |
| --- | --- | --- |
| `DEEP_SELECT_MUSA_FP32_TWO_STAGE` | `0` (unset) | Set to `1` to opt in to the MP31 `(3, 1)` FP32 two-stage TopK selector. Only raw `1` enables it. |
| `DEEP_SELECT_MUSA_EPILOGUE` | `fused` | Controls the MUSA `topk <= 1024` index-sort + `output_idx_offset` epilogue (`fused` uses `sort_output_fused`; any other value runs separate sort and offset kernels). |

When `DEEP_SELECT_MUSA_FP32_TWO_STAGE=1` is set on MP31 `(3, 1)`, the FP32
path dispatches to the two-stage selector for contiguous inputs without `end`,
`1` to `16` rows, widths from `262144` to `524288` divisible by `4`, and
`topk` from `128` to `2048` (`topk > 1024` uses the existing value sort when
`sorted=True`). It uses cyclic 128-element warp-tile partitioning with
deferred `compact12` fallback, and returns early after the partition scan for
NaN rows.

The SMEM bitset index sorters are verified on MP31 `(3, 1)` (S5000) only and
require the 48 KB (`49,152 B`) static shared-memory budget. They are disabled
on non-MP31 devices such as MP32 (S6000, unverified): for
`2048 < topk <= 4096`, non-MP31 uses `sort_output_kernel`; for
`4096 < topk <= 8192`, non-MP31 uses `radix_sort_large_index_output_kernel`
(indices-only) or `sort_output_large_index_kernel` (with values); for
`8192 < topk <= 16384` with `sorted_index=True`, non-MP31 falls back to the
Python `_fallback_topk` path (and is rejected by the native `musa_api.mu` op).

On MP31 `(3, 1)` there is no environment-variable toggle for the SMEM bitset
index sorters: indices-only `sorted_index=True` (`sorted_value=False`,
`return_value=False`) calls with `2048 < topk <= 16384` and `width <= 262144`
dispatch to them automatically, except single-row `rows == 1`, `width > 131072`,
and `4096 < topk <= 8192`, which falls back to
`radix_sort_large_index_output_kernel` (the 8192-word standalone bitset trails
radix sort on S5000 for single-row `256K` inputs). FP32 inputs with
`width <= 65536` use the fused `compact12` bitset kernel with `1024` threads and
`4096`-candidate buffer; wider FP32 inputs up to `262144` and BF16 inputs use
the standalone bitset epilogue so `compact12` retains its full `4096`-candidate
buffer within 48 KB SMEM. For `8192 < topk <= 16384`, `sorted_value=True` and
`sorted_index=True` with `return_value=True` or `width > 262144` also fall
back to Python `_fallback_topk` (and are rejected by native `musa_api.mu`),
while unsorted calls remain native. Calls with `topk <= 2048` are unaffected.
