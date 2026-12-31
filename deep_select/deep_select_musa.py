"""MUSA backend for the public DeepSelect Python interface."""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch_musa

from . import musa_cpp
from .musa_cpp import (
    KernelSortOrder,
    launch_output_idx_offset,
    launch_sort_output,
    launch_sort_output_fused,
    launch_topk_bf16,
    launch_topk_fp32,
)


_INPUT_ALIGNMENT_BYTES = 32
_OUTPUT_ALIGNMENT_BYTES = 32
_MAX_TOPK = 16384
_LARGE_SORT_MAX_TOPK = 8192
_MAX_VOCAB_SIZE = 1 << 23
_NAN_SENTINEL = 0x3F3F3F3F
_EPILOGUE = os.environ.get("DEEP_SELECT_MUSA_EPILOGUE", "fused")
_EPILOGUE_MAX_ROWS = 1 << 30


def get_alignment_requirement() -> tuple[int, int]:
    return _INPUT_ALIGNMENT_BYTES, _OUTPUT_ALIGNMENT_BYTES


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _check_tensor(
    name: str,
    tensor: Optional[torch.Tensor],
    *,
    device: torch.device,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    contiguous: bool = False,
    last_dim_contiguous: bool = False,
) -> None:
    if tensor is None:
        return
    _check(tensor.device == device, f"{name} must be on {device}")
    _check(tuple(tensor.shape) == shape, f"{name} must have shape {shape}")
    _check(tensor.dtype == dtype, f"{name} must have dtype {dtype}")
    if contiguous:
        _check(tensor.is_contiguous(), f"{name} must be contiguous")
    if last_dim_contiguous:
        _check(tensor.stride(-1) == 1, f"{name}'s last dimension must be contiguous")


def _can_use_fast_path(
    input: torch.Tensor,
    topk: int,
    end: Optional[torch.Tensor],
    sorted_value: bool,
    sorted_index: bool,
    output_index: torch.Tensor,
    output_idx_offset: Optional[torch.Tensor],
    return_value: bool,
    abort_when_nan_found: bool,
) -> bool:
    if (
        input.dtype not in (torch.bfloat16, torch.float32)
        or (sorted_value and input.dtype != torch.float32)
        or output_index.dtype not in (torch.int32, torch.int64)
        or input.stride(-1) != 1
        or output_index.stride(-1) != 1
    ):
        return False
    if topk > _LARGE_SORT_MAX_TOPK:
        return musa_cpp.topk_native_supported(
            topk,
            input.shape[1],
            return_value,
            sorted_value,
            sorted_index,
            musa_cpp._device_capability(musa_cpp._device_index(input.device))
            >= (3, 1),
            device=input.device,
        )

    return True


def _launch_fast_path(
    input: torch.Tensor,
    output_index: torch.Tensor,
    output_value: Optional[torch.Tensor],
    sorted_value: bool,
    sorted_index: bool,
    output_idx_offset: Optional[torch.Tensor],
    abort_when_nan_found: bool,
    end: Optional[torch.Tensor],
    idx_oob_fill_value: int,
    value_oob_fill_value: float,
    begin: Optional[torch.Tensor] = None,
) -> None:
    kernel_sort = KernelSortOrder.NONE
    if input.dtype == torch.bfloat16:
        launch_topk_bf16(
            input,
            output_index,
            output_value,
            end,
            idx_oob_fill_value,
            value_oob_fill_value,
            abort_when_nan_found,
            begin=begin,
        )
    else:
        kernel_sort = launch_topk_fp32(
            input,
            output_index,
            output_value,
            end,
            idx_oob_fill_value,
            value_oob_fill_value,
            abort_when_nan_found,
            sort_by_value=sorted_value,
            sort_by_index=sorted_index,
            begin=begin,
        )

    need_index_sort = sorted_index and kernel_sort != KernelSortOrder.INDEX
    need_value_sort = sorted_value and kernel_sort != KernelSortOrder.VALUE
    if (
        need_index_sort
        and not sorted_value
        and _EPILOGUE == "fused"
        and output_index.shape[0] <= _EPILOGUE_MAX_ROWS
        and output_index.shape[1] <= 1024
        and output_idx_offset is not None
    ):
        launch_sort_output_fused(
            output_index,
            output_value,
            end,
            output_idx_offset,
            input.shape[1],
            begin=begin,
        )
    else:
        if need_index_sort or need_value_sort:
            launch_sort_output(
                output_index,
                output_value,
                end,
                input.shape[1],
                sorted_value,
                begin=begin,
            )

        if output_idx_offset is not None:
            launch_output_idx_offset(
                output_index,
                end,
                output_idx_offset,
                input.shape[1],
                begin=begin,
            )


def _write_selected_rows(
    *,
    input: torch.Tensor,
    rows: torch.Tensor,
    start_col: int,
    valid_len: int,
    topk: int,
    sorted_value: bool,
    sorted_index: bool,
    output_value: Optional[torch.Tensor],
    output_index: torch.Tensor,
    output_idx_offset: Optional[torch.Tensor],
    abort_when_nan_found: bool,
) -> None:
    vocab_size = input.shape[1]
    start_col = max(0, min(start_col, vocab_size))
    valid_len = max(0, min(valid_len, vocab_size - start_col))
    if rows.numel() == 0 or valid_len == 0:
        return

    source = input.index_select(0, rows)[:, start_col : start_col + valid_len]
    if valid_len > topk:
        has_nan = torch.isnan(source).any(dim=1)
    else:
        has_nan = torch.zeros(rows.numel(), dtype=torch.bool, device=input.device)

    if abort_when_nan_found and bool(has_nan.any().item()):
        raise RuntimeError("DeepSelect MUSA: NaN found in the valid input range")

    nan_rows = rows[has_nan]
    if nan_rows.numel() > 0:
        output_index[nan_rows, 0] = _NAN_SENTINEL

    clean_rows = rows[~has_nan]
    if clean_rows.numel() == 0:
        return
    clean_source = source[~has_nan]
    selected_count = min(topk, valid_len)
    values, indices = torch.topk(
        clean_source,
        selected_count,
        dim=1,
        largest=True,
        sorted=sorted_value,
    )

    if sorted_index:
        indices, order = torch.sort(indices, dim=1)
        values = torch.gather(values, 1, order)

    if output_idx_offset is not None:
        indices = indices.to(torch.int64)
        indices = indices + output_idx_offset.index_select(0, clean_rows).to(
            torch.int64
        ).unsqueeze(1)

    output_index[clean_rows, :selected_count] = indices.to(output_index.dtype)
    if output_value is not None:
        output_value[clean_rows, :selected_count] = values


def _fallback_topk(
    *,
    input: torch.Tensor,
    topk: int,
    begin: Optional[torch.Tensor],
    end: Optional[torch.Tensor],
    sorted_value: bool,
    sorted_index: bool,
    output_value: Optional[torch.Tensor],
    output_index: torch.Tensor,
    output_idx_offset: Optional[torch.Tensor],
    idx_oob_fill_value: int,
    value_oob_fill_value: float,
    abort_when_nan_found: bool,
) -> None:
    output_index.fill_(idx_oob_fill_value)
    if output_value is not None:
        output_value.fill_(value_oob_fill_value)

    batch_size, vocab_size = input.shape
    if begin is None and end is None:
        has_nan = (
            torch.isnan(input).any(dim=1)
            if vocab_size > topk
            else torch.zeros(batch_size, dtype=torch.bool, device=input.device)
        )
        if abort_when_nan_found and bool(has_nan.any().item()):
            raise RuntimeError("DeepSelect MUSA: NaN found in the valid input range")

        selected_count = min(topk, vocab_size)
        values, indices = torch.topk(
            input,
            selected_count,
            dim=1,
            largest=True,
            sorted=sorted_value,
        )
        if sorted_index:
            indices, order = torch.sort(indices, dim=1)
            values = torch.gather(values, 1, order)
        if output_idx_offset is not None:
            indices = indices.to(torch.int64)
            indices = indices + output_idx_offset.to(torch.int64).unsqueeze(1)
        output_index[:, :selected_count] = indices.to(output_index.dtype)
        if output_value is not None:
            output_value[:, :selected_count] = values
        if not abort_when_nan_found and vocab_size > topk:
            output_index[has_nan, 0] = _NAN_SENTINEL
        return

    if begin is None:
        for valid_len in torch.unique(end).cpu().tolist():
            rows = torch.nonzero(end == valid_len, as_tuple=False).flatten().to(torch.int64)
            _write_selected_rows(
                input=input,
                rows=rows,
                start_col=0,
                valid_len=int(valid_len),
                topk=topk,
                sorted_value=sorted_value,
                sorted_index=sorted_index,
                output_value=output_value,
                output_index=output_index,
                output_idx_offset=output_idx_offset,
                abort_when_nan_found=abort_when_nan_found,
            )
        return

    b_cpu = begin.cpu().tolist()
    e_cpu = end.cpu().tolist() if end is not None else [vocab_size] * batch_size
    groups: dict[tuple[int, int], list[int]] = {}
    for row_idx, (b_val, e_val) in enumerate(zip(b_cpu, e_cpu)):
        b_clamped = max(0, min(int(b_val), vocab_size))
        e_clamped = max(b_clamped, min(int(e_val), vocab_size))
        groups.setdefault((b_clamped, e_clamped - b_clamped), []).append(row_idx)
    for (start_col, valid_len), row_list in groups.items():
        rows = torch.tensor(row_list, dtype=torch.int64, device=input.device)
        _write_selected_rows(
            input=input,
            rows=rows,
            start_col=start_col,
            valid_len=valid_len,
            topk=topk,
            sorted_value=sorted_value,
            sorted_index=sorted_index,
            output_value=output_value,
            output_index=output_index,
            output_idx_offset=output_idx_offset,
            abort_when_nan_found=abort_when_nan_found,
        )


def topk(
    input: torch.Tensor,
    topk: int,
    begin: Optional[torch.Tensor],
    end: Optional[torch.Tensor],
    sorted_value: bool,
    sorted_index: bool,
    output_value: Optional[torch.Tensor],
    output_index: torch.Tensor,
    output_idx_offset: Optional[torch.Tensor],
    idx_oob_fill_value: int,
    value_oob_fill_value: float,
    return_value: bool,
    abort_when_nan_found: bool,
) -> None:
    dev = input.device
    if dev.type != "musa":
        raise RuntimeError("input must be a MUSA tensor")
    if input.dim() != 2:
        raise RuntimeError("input must be a 2-D tensor")
    batch_size, vocab_size = input.shape
    if not (isinstance(topk, int) and topk > 0):
        raise RuntimeError("topk must > 0")
    if topk > _MAX_TOPK:
        raise RuntimeError(f"topk must be <= {_MAX_TOPK}")
    if vocab_size <= 0:
        raise RuntimeError("vocab_size must be > 0")
    if vocab_size >= _MAX_VOCAB_SIZE:
        raise RuntimeError("vocab_size must be < 2^23")
    if batch_size > 0xFFFFFFFF:
        raise RuntimeError("batch size exceeds uint32 capacity")
    if sorted_value and not return_value:
        raise RuntimeError("`return_value` must be enabled when `sorted_value` is True")
    if sorted_value and sorted_index:
        raise RuntimeError("`sorted_value` and `sorted_index` cannot be used at the same time")
    in_dtype = input.dtype
    if in_dtype not in (torch.bfloat16, torch.float32):
        raise RuntimeError("input dtype must be bfloat16 or float32")
    if sorted_value and in_dtype == torch.bfloat16:
        raise RuntimeError("`sorted_value` is only supported for float32 input")
    if input.stride(-1) != 1:
        raise RuntimeError("input's last dimension must be contiguous")
    if input.stride(0) * input.element_size() % _INPUT_ALIGNMENT_BYTES != 0:
        raise RuntimeError(
            f"input.stride(0) must be a multiple of {_INPUT_ALIGNMENT_BYTES} bytes"
        )

    if begin is not None:
        _check_tensor(
            "begin",
            begin,
            device=dev,
            shape=(batch_size,),
            dtype=torch.int32,
            contiguous=True,
        )
    if end is not None:
        _check_tensor(
            "end",
            end,
            device=dev,
            shape=(batch_size,),
            dtype=torch.int32,
            contiguous=True,
        )
    if return_value:
        if output_value is None:
            raise RuntimeError("output_value presence must match return_value")
        if output_value.device != dev:
            raise RuntimeError(f"output_value must be on {dev}")
        if output_value.dim() != 2 or output_value.shape[0] != batch_size or output_value.shape[1] != topk:
            raise RuntimeError(f"output_value must have shape {(batch_size, topk)}")
        if output_value.dtype != in_dtype:
            raise RuntimeError(f"output_value must have dtype {in_dtype}")
        if output_value.stride(-1) != 1:
            raise RuntimeError("output_value's last dimension must be contiguous")
        if output_value.stride(0) * output_value.element_size() % _OUTPUT_ALIGNMENT_BYTES != 0:
            raise RuntimeError(
                f"output_value.stride(0) must be a multiple of {_OUTPUT_ALIGNMENT_BYTES} bytes"
            )
    elif output_value is not None:
        raise RuntimeError("output_value presence must match return_value")

    idx_dtype = output_index.dtype
    if idx_dtype not in (torch.int32, torch.int64):
        raise RuntimeError("output_idx dtype must be torch.int32 or torch.int64")
    if output_index.device != dev:
        raise RuntimeError(f"output_index must be on {dev}")
    if output_index.dim() != 2 or output_index.shape[0] != batch_size or output_index.shape[1] != topk:
        raise RuntimeError(f"output_index must have shape {(batch_size, topk)}")
    if output_index.stride(-1) != 1:
        raise RuntimeError("output_index's last dimension must be contiguous")
    if output_index.stride(0) * output_index.element_size() % _OUTPUT_ALIGNMENT_BYTES != 0:
        raise RuntimeError(
            f"output_index.stride(0) must be a multiple of {_OUTPUT_ALIGNMENT_BYTES} bytes"
        )

    if output_idx_offset is not None:
        _check_tensor(
            "output_idx_offset",
            output_idx_offset,
            device=dev,
            shape=(batch_size,),
            dtype=torch.int32,
            contiguous=True,
        )

    if batch_size == 0:
        return

    if _can_use_fast_path(
        input,
        topk,
        end,
        sorted_value,
        sorted_index,
        output_index,
        output_idx_offset,
        return_value,
        abort_when_nan_found,
    ):
        _launch_fast_path(
            input,
            output_index,
            output_value,
            sorted_value,
            sorted_index,
            output_idx_offset,
            abort_when_nan_found,
            end,
            idx_oob_fill_value,
            value_oob_fill_value,
            begin=begin,
        )
        return

    _fallback_topk(
        input=input,
        topk=topk,
        begin=begin,
        end=end,
        sorted_value=sorted_value,
        sorted_index=sorted_index,
        output_value=output_value,
        output_index=output_index,
        output_idx_offset=output_idx_offset,
        idx_oob_fill_value=idx_oob_fill_value,
        value_oob_fill_value=value_oob_fill_value,
        abort_when_nan_found=abort_when_nan_found,
    )
