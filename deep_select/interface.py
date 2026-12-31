import functools
import importlib
import os

import torch

from typing import Optional, Tuple

# Platform probe
_IS_ASCEND = os.path.exists("/dev/davinci_manager")


def _is_musa_platform() -> bool:
    if _IS_ASCEND:
        return False
    try:
        import torch_musa  # noqa: F401
    except ImportError:
        return False
    return torch.musa.is_available()


_IS_MUSA = _is_musa_platform()

def _import_backend():
    if _IS_ASCEND:
        name, target = "deep_select_npu", "ASCEND"
    elif _IS_MUSA:
        name, target = "deep_select_musa", "MUSA"
    else:
        name, target = "deep_select_cuda", "CUDA"
    try:
        backend = importlib.import_module(f".{name}", __package__)
    except ImportError as e:
        raise ImportError(
            f"DeepSelect: failed to load the backend `{__package__}.{name}`. "
            f"Build it with DEEP_SELECT_BUILD_TARGET_PLATFORM={target}."
        ) from e
    if target == "MUSA":
        # Prebuilt wheels are built against one exact MUSA/torch stack; fail
        # early with an actionable error instead of crashing in a kernel launch.
        from ._compat import check as _check_compat

        _check_compat()
    return backend

_backend = _import_backend()


@functools.lru_cache(maxsize=1)
def get_stride_requirement() -> Tuple[int, int]:
    """
    Returns the stride requirement for input / output tensors, in bytes
    """
    return _backend.get_alignment_requirement()


_OUTPUT_ALIGNMENT_BYTES = get_stride_requirement()[1]


def _empty_aligned_tensor(
    dim0: int, dim1: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Return a tensor with shape (dim0, dim1) and 32-byte aligned row stride."""
    output_stride_requirement = _OUTPUT_ALIGNMENT_BYTES // dtype.itemsize
    assert output_stride_requirement > 0
    dim1_rounded = (
        (dim1 + output_stride_requirement - 1)
        // output_stride_requirement
        * output_stride_requirement
    )
    return torch.empty((dim0, dim1_rounded), device=device, dtype=dtype)[:, :dim1]


def topk(
    input: torch.Tensor,
    topk: int,
    sorted: bool = False,
    begin: Optional[torch.Tensor] = None,
    end: Optional[torch.Tensor] = None,
    indices_type: torch.dtype = torch.int64,
    sorted_index: bool = False,
    hint: Optional[torch.Tensor] = None,
    output_idx: Optional[torch.Tensor] = None,
    output_idx_offset: Optional[torch.Tensor] = None,
    idx_oob_fill_value: int = 2147483647,
    value_oob_fill_value: float = float("-inf"),
    return_value: bool = True,
    abort_when_nan_found: bool = True,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """
    Arguments:
        input: (b, vocab_size), dtype=torch.bfloat16/torch.float. Ascend only supports torch.bfloat16. stride(0) must be a multiple of `deep_select.get_stride_requirement()[0]` bytes, and stride(1) must be 1.
        topk: int. Select topk elements for each row.
        sorted: bool. Whether to return sorted **output_val**. Only supports fp32. Ascend only supports False; CUDA and MUSA support it.
        begin(optional): (b,), dtype=int32. The left(inclusive) range for input row, default is 0. Currently supported on MUSA (not yet supported on CUDA/Ascend). The stride of this tensor must be 1.
                         For each row i, selection runs over `input[i, begin[i]:end[i]]` (clamped to `[0, vocab_size]`), and returned indices are 0-based relative to `begin[i]` (i.e. in `[0, max(0, end[i] - begin[i]))`). Pass `output_idx_offset=begin` to obtain absolute column indices.
        end(optional): (b,), dtype=int32. The right(exclusive) range for input row, default is vocab_size. The stride of this tensor must be 1.
                       Note when end[i] - begin[i] <= topk, valid elements will be gathered at the beginning of values and indices returned. The rest of `values` will be filled with `value_oob_fill_value`, while the rest of `indices` will be filled with `idx_oob_fill_value` (won't be plused by `output_idx_offset`).
                       `end` <= `vocab_size` must be held
        indices_type: torch.dtype. The output indices dtype, only support torch.int32 and torch.int64. Ascend only supports torch.int32.
        sorted_index: bool. Whether to return sorted **output_idx**.
        hint(optional): CURRENTLY NOT SUPPORTED
        output_idx(optional): (b, topk), dtype=indices_type. A contiguous tensor to store output.
        output_idx_offset(optional): (b,), dtype=int32. If provided, all output_idx (`idx_oob_fill_value` not included) will += output_idx_offset.
        idx_oob_fill_value: int. See comments above when end[i]-begin[i]<topk.
        return_value: bool. If False, only return indices without values to accelerate the kernel. The return value is still a Tuple, but the first element will be None.
        abort_when_nan_found: bool. When a NaN is found, if True, aborts the whole kernel; if False, writes 0x3F3F3F3F into the output. The NaN check itself is always enabled.
                The exact behavior differs by backend: on CUDA and MUSA only `output_idx[batch_idx][0]` is set, and rows whose length <= topk skip the check entirely;
                on Ascend the whole `output_idx[batch_idx]` row is filled with 0x3F3F3F3F, and short rows are checked as well;
                CUDA aborts with a device trap, while MUSA aborts with a device assertion.

    Return:
        output_val: (b, topk), dtype=input.dtype.
        output_idx: (b, topk), dtype=indices_type.
                    The output tensors may not be contiguous, when topk * sizeof(input.dtype or indices_dtype) is not a multiple of 32 Bytes
    """

    N = input.shape[0]
    dev = input.device
    output_val = (
        _empty_aligned_tensor(N, topk, dev, input.dtype)
        if return_value
        else None
    )
    if output_idx is None:
        output_idx = _empty_aligned_tensor(N, topk, dev, indices_type)
    else:
        assert output_idx.dtype == indices_type

    assert hint is None, "`hint` is not supported now"
    _backend.topk(
        input,
        topk,
        begin,
        end,
        sorted,
        sorted_index,
        output_val,
        output_idx,
        output_idx_offset,
        idx_oob_fill_value,
        value_oob_fill_value,
        return_value,
        abort_when_nan_found,
    )
    return output_val, output_idx
