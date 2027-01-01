"""Focused public-API regression matrix for the MUSA backend."""

from __future__ import annotations

from contextlib import contextmanager
from functools import partial
import argparse
import ast
import importlib
import importlib.util
import os
import pathlib
import subprocess
import sys
import types
import unittest.mock

import torch
import torch_musa  # noqa: F401

import deep_select
from deep_select import deep_select_musa, musa_cpp
import kernelkit as kk

from lib import (
    NormalFloatDistribution,
    TestParam,
)
from test import run_testcase


def _case(
    batch: int,
    width: int,
    topk: int,
    dtype: torch.dtype,
    index_dtype: torch.dtype,
    *,
    sorted_value: bool = False,
    sorted_index: bool = False,
    return_value: bool = True,
    end: bool = False,
    offset: bool = False,
    input_distrib=None,
) -> TestParam:
    return TestParam(
        batch,
        width,
        topk,
        sorted_value,
        sorted_index,
        return_value,
        dtype,
        index_dtype,
        enable_end_position=end,
        enable_output_idx_offset=offset,
        input_distrib=input_distrib or NormalFloatDistribution(),
        num_runs=0,
    )


def _run_semantic_matrix() -> None:
    cases = []
    for dtype in (torch.bfloat16, torch.float32):
        for index_dtype in (torch.int32, torch.int64):
            cases.extend(
                [
                    _case(3, 1, 1, dtype, index_dtype, end=True, offset=True),
                    _case(5, 257, 511, dtype, index_dtype, return_value=False),
                    _case(
                        7,
                        32768,
                        512,
                        dtype,
                        index_dtype,
                        return_value=False,
                    ),
                    _case(
                        1,
                        16384,
                        512,
                        dtype,
                        index_dtype,
                        return_value=False,
                    ),
                    _case(
                        3,
                        1602,
                        513,
                        dtype,
                        index_dtype,
                        sorted_index=True,
                        offset=True,
                    ),
                    _case(3, 1602, 1024, dtype, index_dtype, end=True),
                    _case(
                        3,
                        4096,
                        1231,
                        dtype,
                        index_dtype,
                        sorted_index=True,
                        return_value=False,
                    ),
                    _case(2, 1602, 2048, dtype, index_dtype, end=True, offset=True),
                    _case(2, 8192, 4096, dtype, index_dtype),
                    _case(
                        1,
                        204800,
                        512,
                        dtype,
                        index_dtype,
                        return_value=False,
                    ),
                    _case(
                        1,
                        1048576,
                        1024,
                        dtype,
                        index_dtype,
                        return_value=False,
                    ),
                ]
            )
            if dtype == torch.float32:
                cases.append(
                    _case(
                        6,
                        129280,
                        512,
                        dtype,
                        index_dtype,
                        sorted_value=True,
                    )
                )
            elif index_dtype == torch.int32:
                cases.append(
                    _case(
                        512,
                        16384,
                        512,
                        dtype,
                        index_dtype,
                        return_value=False,
                    )
                )

    for case in cases:
        assert run_testcase(case, quiet=True), case


def _run_nan_cases() -> None:
    for dtype in (torch.bfloat16, torch.float32):
        input = torch.randn(3, 32768, dtype=dtype, device="musa")
        input[:, 17] = float("nan")
        _, indices = deep_select.topk(
            input,
            512,
            indices_type=torch.int32,
            return_value=False,
            abort_when_nan_found=False,
        )
        assert torch.all(indices[:, 0] == 0x3F3F3F3F).item()

        offsets = torch.tensor([3, 7, 11], dtype=torch.int32, device="musa")
        _, sorted_indices = deep_select.topk(
            input,
            512,
            sorted_index=True,
            output_idx_offset=offsets,
            indices_type=torch.int64,
            return_value=False,
            abort_when_nan_found=False,
        )
        assert torch.all(sorted_indices[:, 0] == 0x3F3F3F3F).item()

        input[:, 0] = float("nan")
        end = torch.tensor([1, 1, 1], dtype=torch.int32, device="musa")
        _, short_indices = deep_select.topk(
            input,
            512,
            end=end,
            indices_type=torch.int32,
            return_value=False,
            abort_when_nan_found=True,
        )
        assert torch.all(short_indices[:, 0] == 0).item()

    # Exercise the persistent BF16 path with a signaling NaN.  NaN detection
    # must cover every non-zero mantissa payload, not only quiet-NaN ranges.
    raw = torch.zeros((1, 131072), dtype=torch.int16)
    raw[:, 17] = 32641  # 0x7f81: BF16 signaling NaN
    persistent_input = raw.view(torch.bfloat16).to("musa")
    _, persistent_indices = deep_select.topk(
        persistent_input,
        512,
        indices_type=torch.int32,
        return_value=False,
        abort_when_nan_found=False,
    )
    assert torch.all(persistent_indices[:, 0] == 0x3F3F3F3F).item()


def _assert_indices_select_topk(
    input: torch.Tensor,
    topk: int = 512,
    index_dtype: torch.dtype = torch.int32,
) -> None:
    output_alignment = 32 // index_dtype.itemsize
    output_stride = (
        (topk + output_alignment - 1) // output_alignment * output_alignment
    )
    output = torch.empty(
        input.shape[0], output_stride, dtype=index_dtype, device="musa"
    )[:, :topk]
    deep_select.topk(
        input,
        topk,
        output_idx=output,
        indices_type=index_dtype,
        return_value=False,
        abort_when_nan_found=False,
    )
    selected = torch.gather(input, 1, output.to(torch.int64))
    expected = torch.sort(input, dim=1, descending=True).values[:, :topk]
    torch.testing.assert_close(
        torch.sort(selected, dim=1, descending=True).values,
        expected,
        rtol=0,
        atol=0,
    )
    sorted_indices = torch.sort(output, dim=1).values
    assert torch.all(sorted_indices[:, 1:] != sorted_indices[:, :-1]).item()


def _run_native_cpp_adversarial_cases() -> None:
    width = 1048576
    pattern = torch.tensor(
        [-3.0, -1.0, 0.0, 1.0], dtype=torch.bfloat16, device="musa"
    )
    low_entropy = pattern.repeat((6 * width + 3) // 4)[: 6 * width].reshape(
        6, width
    )
    _assert_indices_select_topk(low_entropy)
    _assert_indices_select_topk(
        torch.full((1, width), 2.0, dtype=torch.bfloat16, device="musa")
    )

    # Exactly k keys share the selected high 12 bits, but not their low nibble.
    k = 512
    for rows, width in ((9, 65536), (128, 1 << 20)):
        row = torch.full((width,), 2.25, dtype=torch.bfloat16, device="cpu")
        row[-k::2] = 2.5
        row[-k + 1::2] = 2.515625
        expected = row.topk(k).indices.sort().values.to(torch.int32)
        scores = row.to("musa").expand(rows, -1).contiguous()
        ends = torch.full((rows,), width, dtype=torch.int32, device="musa")
        output = torch.full((rows, k), -1, dtype=torch.int32, device="musa")
        run_topk = partial(
            deep_select.topk,
            scores,
            k,
            end=ends,
            output_idx=output,
            indices_type=torch.int32,
            return_value=False,
            abort_when_nan_found=False,
        )
        run_topk()
        actual = output.cpu()
        wrong_rows = actual.sort(dim=1).values.ne(expected).any(dim=1)
        assert not wrong_rows.any(), (
            f"BF16 top-{k}, {rows} x {width}: {wrong_rows.sum().item()} wrong rows, "
            f"{(actual == -1).sum().item()} unwritten indices"
        )
        if rows == 9:
            names = kk.bench(run_topk, num_tests=1, flush_l2=False).get_kernel_names()
            assert any("topk_bf16_compact12_kernel" in name for name in names), names

    bf16_compact_width = 131072
    bf16_low_entropy = pattern.repeat(
        (16 * bf16_compact_width + 3) // 4
    )[: 16 * bf16_compact_width].reshape(16, bf16_compact_width)
    _assert_indices_select_topk(bf16_low_entropy)
    _assert_indices_select_topk(
        torch.full(
            (16, bf16_compact_width),
            2.0,
            dtype=torch.bfloat16,
            device="musa",
        )
    )
    bf16_compact_random = torch.randn(
        16, 65536, dtype=torch.bfloat16, device="musa"
    )
    for compact_topk in (1, 513, 2048, 3072, 4096):
        _assert_indices_select_topk(
            bf16_compact_random, topk=compact_topk
        )
    fp32_compact_random = torch.randn(
        16, 65536, dtype=torch.float32, device="musa"
    )
    for compact_topk in (2048, 3072):
        for index_dtype in (torch.int32, torch.int64):
            _assert_indices_select_topk(
                fp32_compact_random,
                topk=compact_topk,
                index_dtype=index_dtype,
            )
    del bf16_compact_random, fp32_compact_random

    fp32_width = 131072
    fp32_pattern = torch.tensor(
        [-3.0, -1.0, 0.0, 1.0], dtype=torch.float32, device="musa"
    )
    fp32_low_entropy = fp32_pattern.repeat(
        (16 * fp32_width + 3) // 4
    )[: 16 * fp32_width].reshape(16, fp32_width)
    _assert_indices_select_topk(fp32_low_entropy)
    _assert_indices_select_topk(
        torch.full(
            (16, fp32_width), 2.0, dtype=torch.float32, device="musa"
        ),
        index_dtype=torch.int64,
    )

    _assert_indices_select_topk(
        torch.full(
            (2, 131072), 2.0, dtype=torch.float32, device="musa"
        )
    )

    # Deterministic warp_select / block_select_4096 target == 0 cases where
    # total == wanted with bins[0] > 0 and another bins[j] > 0.
    bf16_exact_tie = torch.full(
        (16, 65536), -1.0, dtype=torch.bfloat16, device="musa"
    )
    bf16_exact_tie[:, :193] = 4.0
    bf16_exact_tie[:, 193:485] = torch.tensor(
        0x4061, dtype=torch.int16, device="musa"
    ).view(torch.bfloat16)
    bf16_exact_tie[:, 485:512] = 3.5
    _assert_indices_select_topk(bf16_exact_tie, topk=512)

    fp32_exact_tie = torch.full(
        (16, 65536), -1.0, dtype=torch.float32, device="musa"
    )
    fp32_exact_tie[:, :200] = 4.0
    fp32_exact_tie[:, 200:400] = torch.tensor(
        0x40601000, dtype=torch.int32, device="musa"
    ).view(torch.float32)
    fp32_exact_tie[:, 400:485] = torch.tensor(
        0x40600001, dtype=torch.int32, device="musa"
    ).view(torch.float32)
    fp32_exact_tie[:, 485:512] = 3.5
    _assert_indices_select_topk(fp32_exact_tie, topk=512)

    # Regression for 64x2097152 k=512 BF16 compact12 boundary + random distribution.
    bf16_2m = torch.randn(64, 2097152, dtype=torch.bfloat16, device="musa")
    bf16_2m[46, :512] = bf16_exact_tie[0, :512]
    bf16_2m[46, 512:] = -1.0
    _assert_indices_select_topk(bf16_2m, topk=512)
    del bf16_exact_tie, fp32_exact_tie, bf16_2m

    # Verify compact12 1025..4095 topk range (k=1536, 2048).
    for dtype in (torch.bfloat16, torch.float32):
        mid_k_x = torch.randn(16, 65536, dtype=dtype, device="musa")
        for mid_k in (1536, 2048):
            _assert_indices_select_topk(mid_k_x, topk=mid_k)
        del mid_k_x


def _run_native_topk_tiers() -> None:
    input = torch.randn(4, 16384, dtype=torch.bfloat16, device="musa")
    for index_dtype in (torch.int32, torch.int64):
        for topk in (1, 511, 512, 1024, 4096):
            output_alignment = 32 // index_dtype.itemsize
            output_stride = (
                (topk + output_alignment - 1)
                // output_alignment
                * output_alignment
            )
            output = torch.empty(
                4, output_stride, dtype=index_dtype, device="musa"
            )[:, :topk]
            assert deep_select_musa._can_use_fast_path(
                input,
                topk,
                None,
                False,
                False,
                output,
                None,
                False,
                False,
            )
            _assert_indices_select_topk(input, topk, index_dtype)

    pattern = torch.tensor(
        [-3.0, -1.0, 0.0, 1.0], dtype=torch.bfloat16, device="musa"
    )
    width = 131072
    low_entropy = pattern.repeat((2 * width + 3) // 4)[: 2 * width].reshape(
        2, width
    )
    _assert_indices_select_topk(low_entropy, 4096, torch.int32)
    _assert_indices_select_topk(low_entropy, 4096, torch.int64)


def _run_native_value_cases() -> None:
    input = torch.randn(4, 131072, dtype=torch.bfloat16, device="musa")
    for index_dtype in (torch.int32, torch.int64):
        values, indices = deep_select.topk(
            input,
            512,
            indices_type=index_dtype,
            return_value=True,
            abort_when_nan_found=False,
        )
        expected = torch.topk(input, 512, dim=1, sorted=True).values
        torch.testing.assert_close(
            torch.sort(values, dim=1, descending=True).values,
            expected,
            rtol=0,
            atol=0,
        )
        selected = torch.gather(input, 1, indices.to(torch.int64))
        torch.testing.assert_close(
            torch.sort(selected, dim=1, descending=True).values,
            expected,
            rtol=0,
            atol=0,
        )


def _run_native_sort_epilogue_cases() -> None:
    bf16 = torch.randn(4, 131072, dtype=torch.bfloat16, device="musa")
    _, sorted_index = deep_select.topk(
        bf16,
        512,
        sorted_index=True,
        indices_type=torch.int64,
        return_value=False,
        abort_when_nan_found=False,
    )
    assert torch.all(sorted_index[:, 1:] >= sorted_index[:, :-1]).item()

    fp32 = torch.randn(4, 131072, dtype=torch.float32, device="musa")
    values, indices = deep_select.topk(
        fp32,
        512,
        sorted=True,
        indices_type=torch.int32,
        return_value=True,
        abort_when_nan_found=False,
    )
    expected_values, expected_indices = torch.topk(
        fp32, 512, dim=1, sorted=True
    )
    torch.testing.assert_close(values, expected_values, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.gather(fp32, 1, indices.to(torch.int64)),
        expected_values,
        rtol=0,
        atol=0,
    )

    large_batch_width = 16384
    fp32_large_batch = torch.zeros(
        4096, large_batch_width, dtype=torch.float32, device="musa"
    )
    fp32_large_batch[:, -512:] = torch.arange(
        1, 513, dtype=torch.float32, device="musa"
    )
    large_values, large_indices = deep_select.topk(
        fp32_large_batch,
        512,
        sorted=True,
        indices_type=torch.int32,
        return_value=True,
        abort_when_nan_found=False,
    )
    expected_large_values = torch.arange(
        512, 0, -1, dtype=torch.float32, device="musa"
    ).expand(4096, -1)
    expected_large_indices = torch.arange(
        large_batch_width - 1,
        large_batch_width - 513,
        -1,
        dtype=torch.int32,
        device="musa",
    ).expand(4096, -1)
    torch.testing.assert_close(
        large_values, expected_large_values, rtol=0, atol=0
    )
    torch.testing.assert_close(
        large_indices, expected_large_indices, rtol=0, atol=0
    )

    short = torch.randn(2, 1024, dtype=torch.float32, device="musa")
    short[0, 17] = float("-inf")
    end = torch.tensor([511, 700], dtype=torch.int32, device="musa")
    value_fill = 1234.0
    short_values, short_indices = deep_select.topk(
        short,
        512,
        sorted=True,
        end=end,
        indices_type=torch.int64,
        idx_oob_fill_value=123456789,
        value_oob_fill_value=value_fill,
        return_value=True,
        abort_when_nan_found=False,
    )
    for row, valid_len in enumerate(end.cpu().tolist()):
        selected_count = min(512, valid_len)
        expected = torch.topk(
            short[row, :valid_len], selected_count, sorted=True
        ).values
        torch.testing.assert_close(
            short_values[row, :selected_count], expected, rtol=0, atol=0
        )
        torch.testing.assert_close(
            torch.gather(
                short[row],
                0,
                short_indices[row, :selected_count].to(torch.int64),
            ),
            expected,
            rtol=0,
            atol=0,
        )
        assert torch.all(
            short_values[row, selected_count:] == value_fill
        ).item()

    wide_fp32 = torch.randn(4, 16384, dtype=torch.float32, device="musa")
    for topk in (1025, 2048, 2049, 4096):
        expected_vals, _ = torch.topk(wide_fp32, topk, dim=1, sorted=True)
        for indices_type in (torch.int32, torch.int64):
            vals, idxs = deep_select.topk(
                wide_fp32,
                topk,
                sorted=True,
                indices_type=indices_type,
                return_value=True,
                abort_when_nan_found=False,
            )
            torch.testing.assert_close(vals, expected_vals, rtol=0, atol=0)
            torch.testing.assert_close(
                torch.gather(wide_fp32, 1, idxs.to(torch.int64)),
                expected_vals,
                rtol=0,
                atol=0,
            )


def _check_fp32_two_stage(
    x: torch.Tensor,
    topk: int,
    *,
    sorted_value: bool,
    return_value: bool,
    indices_type: torch.dtype,
) -> None:
    vals, idxs = deep_select.topk(
        x,
        topk,
        sorted=sorted_value,
        indices_type=indices_type,
        return_value=return_value,
        abort_when_nan_found=False,
    )
    expected_vals = torch.topk(x, topk, dim=1, sorted=True).values
    ordered = torch.sort(idxs, dim=1).values
    assert torch.all(ordered[:, 1:] != ordered[:, :-1]).item()
    gathered = torch.gather(x, 1, idxs.to(torch.int64))
    if sorted_value:
        torch.testing.assert_close(vals, expected_vals, rtol=0, atol=0)
        torch.testing.assert_close(gathered, expected_vals, rtol=0, atol=0)
    else:
        torch.testing.assert_close(
            torch.sort(gathered, dim=1, descending=True).values,
            expected_vals,
            rtol=0,
            atol=0,
        )
        if return_value:
            torch.testing.assert_close(
                torch.sort(vals, dim=1, descending=True).values,
                expected_vals,
                rtol=0,
                atol=0,
            )
        else:
            assert vals is None


def _check_fp32_two_stage_modes(
    x: torch.Tensor, ks: tuple[int, ...]
) -> None:
    for k in ks:
        for sorted_value, return_value, indices_type in (
            (True, True, torch.int32),
            (False, False, torch.int64),
        ):
            _check_fp32_two_stage(
                x,
                k,
                sorted_value=sorted_value,
                return_value=return_value,
                indices_type=indices_type,
            )


@contextmanager
def _forbid_fp32_two_stage_kernel():
    real_module = musa_cpp._module()

    def _unexpected(*args, **kwargs):
        raise AssertionError("topk_fp32_two_stage should not be called")

    class _NoTwoStageModule:
        def __getattr__(self, name: str):
            if name == "topk_fp32_two_stage":
                return _unexpected
            return getattr(real_module, name)

    with unittest.mock.patch.object(
        musa_cpp, "_module", return_value=_NoTwoStageModule()
    ):
        yield


def _run_fp32_two_stage_cases() -> None:
    prior = os.environ.get("DEEP_SELECT_MUSA_FP32_TWO_STAGE")
    os.environ.pop("DEEP_SELECT_MUSA_FP32_TWO_STAGE", None)
    width = 262144
    try:
        default_off_x = torch.randn(
            6, width, dtype=torch.float32, device="musa"
        )
        with _forbid_fp32_two_stage_kernel():
            _check_fp32_two_stage_modes(default_off_x, (128, 512, 1024, 2048))
        del default_off_x

        os.environ["DEEP_SELECT_MUSA_FP32_TWO_STAGE"] = "1"
        for rows in (1, 6, 16):
            x = torch.randn(rows, width, dtype=torch.float32, device="musa")
            for k in (128, 512, 1024, 2048):
                for indices_type in (torch.int32, torch.int64):
                    for sorted_value, return_value in (
                        (False, False),
                        (False, True),
                        (True, True),
                    ):
                        _check_fp32_two_stage(
                            x,
                            k,
                            sorted_value=sorted_value,
                            return_value=return_value,
                            indices_type=indices_type,
                        )
            del x

        wide_x = torch.randn(6, 524288, dtype=torch.float32, device="musa")
        _check_fp32_two_stage_modes(wide_x, (512, 2048))
        del wide_x

        mega_x = torch.randn(6, 1048576, dtype=torch.float32, device="musa")
        _check_fp32_two_stage_modes(mega_x, (512, 2048))
        del mega_x

        all_equal = torch.full((6, width), 2.0, dtype=torch.float32, device="musa")
        _check_fp32_two_stage_modes(all_equal, (512, 1024, 2048))
        del all_equal

        ties = torch.full((6, width), -1.0, dtype=torch.float32, device="musa")
        ties[:, :200] = 5.0
        ties[:, 200:5000] = 1.0
        _check_fp32_two_stage_modes(ties, (512, 1024, 2048))
        del ties

        adversarial = torch.zeros(6, width, dtype=torch.float32, device="musa")
        adversarial[:, 1:2001:2] = torch.linspace(
            1.0, 2.0, 1000, dtype=torch.float32, device="musa"
        )
        _check_fp32_two_stage_modes(adversarial, (128, 512, 1024, 2048))
        del adversarial

        periodic = torch.zeros(6, width, dtype=torch.float32, device="musa")
        step = width // 2048
        periodic[:, 1::step] = torch.linspace(
            1.0, 2.0, width // step, dtype=torch.float32, device="musa"
        )
        periodic[:, 2::step] = torch.linspace(
            2.0, 3.0, width // step, dtype=torch.float32, device="musa"
        )
        periodic[:, 3::step] = torch.linspace(
            3.0, 4.0, width // step, dtype=torch.float32, device="musa"
        )
        _check_fp32_two_stage_modes(periodic, (128, 512, 1024, 2048))
        del periodic

        nan_x = torch.randn(6, width, dtype=torch.float32, device="musa")
        nan_x[:, 17] = float("nan")
        for k in (512, 1024, 2048):
            for sorted_value, return_value in ((False, False), (True, True)):
                for indices_type in (torch.int32, torch.int64):
                    _, nan_idxs = deep_select.topk(
                        nan_x,
                        k,
                        sorted=sorted_value,
                        indices_type=indices_type,
                        return_value=return_value,
                        abort_when_nan_found=False,
                    )
                    assert torch.all(nan_idxs[:, 0] == 0x3F3F3F3F).item()
        del nan_x

        for rows, k in ((6, 512), (16, 1024), (6, 2048)):
            gx = torch.randn(rows, width, dtype=torch.float32, device="musa")
            gout = torch.empty(rows, k, dtype=torch.int32, device="musa")
            captured: list[tuple[torch.Tensor | None, torch.Tensor]] = []

            def run_graph() -> None:
                captured.clear()
                captured.append(
                    deep_select.topk(
                        gx,
                        k,
                        sorted=True,
                        indices_type=torch.int32,
                        return_value=True,
                        abort_when_nan_found=False,
                    )
                )
                deep_select.topk(
                    gx,
                    k,
                    output_idx=gout,
                    indices_type=torch.int32,
                    return_value=False,
                    abort_when_nan_found=False,
                )

            stream = torch.musa.Stream()
            with torch.musa.stream(stream):
                run_graph()
            stream.synchronize()
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph, stream=stream):
                run_graph()
            gx.normal_()
            graph.replay()
            torch.musa.synchronize()
            gvals, gidxs = captured[0]
            expected_vals = torch.topk(gx, k, dim=1, sorted=True).values
            torch.testing.assert_close(gvals, expected_vals, rtol=0, atol=0)
            torch.testing.assert_close(
                torch.gather(gx, 1, gidxs.to(torch.int64)),
                expected_vals,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                torch.sort(
                    torch.gather(gx, 1, gout.to(torch.int64)),
                    dim=1,
                    descending=True,
                ).values,
                expected_vals,
                rtol=0,
                atol=0,
            )

        legacy_x = torch.randn(6, width, dtype=torch.float32, device="musa")
        with (
            _forbid_fp32_two_stage_kernel(),
            unittest.mock.patch.object(
                musa_cpp, "_device_capability", return_value=(2, 2)
            ),
        ):
            _check_fp32_two_stage_modes(legacy_x, (128, 512, 1024, 2048))
        del legacy_x

        mp32_calls: list[int] = []
        mp32_x = torch.randn(6, width, dtype=torch.float32, device="musa")
        orig_module = musa_cpp._module(mp32_x.device)
        orig_two_stage = orig_module.topk_fp32_two_stage

        class _RecordingModule:
            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, name):
                if name == "topk_fp32_two_stage":
                    def _wrapped(*args, **kwargs):
                        mp32_calls.append(args[-1])
                        return orig_two_stage(*args, **kwargs)
                    return _wrapped
                return getattr(self._inner, name)

        with (
            unittest.mock.patch.object(
                musa_cpp, "_device_capability", return_value=(3, 2)
            ),
            unittest.mock.patch.object(
                musa_cpp, "_device_sm_count", return_value=46
            ),
            unittest.mock.patch.object(
                musa_cpp,
                "_module",
                return_value=_RecordingModule(orig_module),
            ),
        ):
            _check_fp32_two_stage_modes(mp32_x, (128, 512, 1024, 2048))
        assert mp32_calls, "MP32 should dispatch to topk_fp32_two_stage when enabled"
        del mp32_x

        os.environ["DEEP_SELECT_MUSA_FP32_TWO_STAGE"] = "0"
        opt_out_x = torch.randn(6, width, dtype=torch.float32, device="musa")
        with _forbid_fp32_two_stage_kernel():
            _check_fp32_two_stage_modes(opt_out_x, (128, 512, 1024, 2048))
        del opt_out_x
    finally:
        if prior is None:
            os.environ.pop("DEEP_SELECT_MUSA_FP32_TWO_STAGE", None)
        else:
            os.environ["DEEP_SELECT_MUSA_FP32_TWO_STAGE"] = prior


def _run_large_sorted_value_cases() -> None:
    width = 16384
    input = torch.randn(2, width, dtype=torch.float32, device="musa")
    row_lengths = (12000, 3072)
    lengths = torch.tensor(row_lengths, dtype=torch.int32, device="musa")
    for end, valid_lengths in ((None, (width, width)), (lengths, row_lengths)):
        for topk in (2049, 4096):
            values, indices = deep_select.topk(
                input,
                topk,
                sorted=True,
                end=end,
                indices_type=torch.int64,
                abort_when_nan_found=False,
            )
            for row, valid_length in enumerate(valid_lengths):
                count = min(topk, valid_length)
                expected = input[row, :valid_length].topk(count, sorted=True).values
                selected = input[row, indices[row, :count]]
                torch.testing.assert_close(values[row, :count], expected, rtol=0, atol=0)
                torch.testing.assert_close(selected, expected, rtol=0, atol=0)
                assert torch.all(indices[row, count:] == 2147483647).item()
                assert torch.all(torch.isneginf(values[row, count:])).item()


def _run_noncontiguous_wide_bf16_case() -> None:
    width = 131080
    base = torch.randn(2, width + 8, dtype=torch.bfloat16, device="musa")
    input = base[:, :width]
    assert not input.is_contiguous()
    assert input.stride(0) * input.element_size() % 32 == 0
    _assert_indices_select_topk(input)


def _run_arch_dispatch_and_build_info_cases() -> None:
    fake_source = types.SimpleNamespace(
        is_file=lambda: True,
        read_bytes=lambda: b"topk",
        parents=[None, pathlib.Path("/tmp/deepselect")],
    )
    missing_source = types.SimpleNamespace(is_file=lambda: False)
    aot_32 = types.SimpleNamespace(compiled_architectures="31_32")
    aot_31 = types.SimpleNamespace(compiled_architectures="31")
    jit_mod = types.SimpleNamespace(kind="jit")

    try:
        musa_cpp._module_for_arch.cache_clear()
        with unittest.mock.patch.object(
            musa_cpp.importlib, "import_module", return_value=aot_32
        ):
            assert musa_cpp._module_for_arch("32") is aot_32

        musa_cpp._module_for_arch.cache_clear()
        with unittest.mock.patch.object(
            musa_cpp.importlib, "import_module", return_value=aot_31
        ):
            with unittest.mock.patch.object(musa_cpp, "_SOURCE", fake_source):
                with unittest.mock.patch(
                    "torch_musa.utils.musa_extension.load",
                    return_value=jit_mod,
                ) as mock_load:
                    assert musa_cpp._module_for_arch("32") is jit_mod
                    mock_load.assert_called_once()
                    kwargs = mock_load.call_args.kwargs
                    assert kwargs["name"].startswith(
                        "deep_select_musa_topk_mp_32_"
                    )
                    assert "--offload-arch=mp_32" in kwargs["extra_musa_cflags"]

        musa_cpp._module_for_arch.cache_clear()
        with unittest.mock.patch.object(
            musa_cpp.importlib,
            "import_module",
            side_effect=ImportError("no aot"),
        ):
            with unittest.mock.patch.object(
                musa_cpp, "_SOURCE", missing_source
            ):
                try:
                    musa_cpp._module_for_arch("32")
                except ImportError:
                    pass
                else:
                    raise AssertionError(
                        "expected ImportError when AOT and source missing"
                    )
    finally:
        musa_cpp._module_for_arch.cache_clear()

    gen_path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "scripts"
        / "ci"
        / "musa"
        / "gen_build_info.py"
    )
    spec = importlib.util.spec_from_file_location("gen_build_info", gen_path)
    assert spec is not None and spec.loader is not None
    gen_build_info = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen_build_info)

    assert gen_build_info._format_arch_list("") == ""
    assert gen_build_info._format_arch_list("unknown") == ""
    assert gen_build_info._format_arch_list("Unknown;foo;mp_bad") == ""
    assert gen_build_info._format_arch_list("31;3.2") == "mp_31,mp_32"
    assert (
        gen_build_info._format_arch_list("mp_32,unknown,31") == "mp_32,mp_31"
    )

    with unittest.mock.patch.dict(
        os.environ, {"TORCH_MUSA_ARCH_LIST": "31"}, clear=False
    ):
        assert (
            gen_build_info._resolve_build_arch("mp_32", {"build_arch": "31"})
            == "mp_32"
        )
        assert (
            gen_build_info._resolve_build_arch(
                "unknown", {"build_arch": "31;3.2"}
            )
            == "mp_31,mp_32"
        )
        assert (
            gen_build_info._resolve_build_arch(
                "unknown", {"build_arch": "unknown"}
            )
            == "mp_31"
        )
    with unittest.mock.patch.dict(
        os.environ, {"TORCH_MUSA_ARCH_LIST": "unknown"}, clear=False
    ):
        assert (
            gen_build_info._resolve_build_arch(
                "unknown", {"build_arch": "unknown"}
            )
            == "unknown"
        )
        assert gen_build_info._resolve_build_arch(None, {}) == "unknown"

    setup_path = pathlib.Path(__file__).resolve().parents[1] / "setup.py"
    setup_tree = ast.parse(
        setup_path.read_text(encoding="utf-8"), filename=str(setup_path)
    )
    build_fn_node = next(
        node
        for node in setup_tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "build_on_musa_platform"
    )
    setup_ns = {
        "__file__": str(setup_path),
        "os": os,
        "Path": pathlib.Path,
    }
    exec(
        compile(
            ast.Module(body=[build_fn_node], type_ignores=[]),
            str(setup_path),
            "exec",
        ),
        setup_ns,
    )
    build_on_musa_platform = setup_ns["build_on_musa_platform"]

    def _fake_musa_extension(extra_arch_flags: list[str]):
        def _factory(
            name, sources, include_dirs=None, extra_compile_args=None, **kwargs
        ):
            compile_args = {
                k: list(v) for k, v in (extra_compile_args or {}).items()
            }
            compile_args.setdefault("mcc", []).extend(extra_arch_flags)
            return types.SimpleNamespace(
                name=name,
                sources=sources,
                include_dirs=include_dirs,
                extra_compile_args=compile_args,
                define_macros=[],
            )

        return _factory

    with unittest.mock.patch(
        "torch_musa.utils.musa_extension.MUSAExtension",
        side_effect=_fake_musa_extension([]),
    ):
        exts, _ = build_on_musa_platform()
        assert "--offload-arch=mp_31" in exts[0].extra_compile_args["mcc"]
        assert ("DEEP_SELECT_MUSA_ARCHS", "31") in exts[0].define_macros

    with unittest.mock.patch(
        "torch_musa.utils.musa_extension.MUSAExtension",
        side_effect=_fake_musa_extension(["--offload-arch=mp_32"]),
    ):
        exts, _ = build_on_musa_platform()
        mcc_flags = exts[0].extra_compile_args["mcc"]
        assert "--offload-arch=mp_32" in mcc_flags
        assert "--offload-arch=mp_31" not in mcc_flags
        assert ("DEEP_SELECT_MUSA_ARCHS", "32") in exts[0].define_macros


def _run_native_sample_survivor_cases() -> None:
    batch = 4096
    width = 129280
    topk = 512
    all_equal = torch.full(
        (batch, width), 2.0, dtype=torch.float32, device="musa"
    )
    equal_values, equal_indices = deep_select.topk(
        all_equal,
        topk,
        sorted=True,
        indices_type=torch.int64,
        return_value=True,
        abort_when_nan_found=False,
    )
    assert torch.all(equal_values == 2.0).item()
    torch.testing.assert_close(
        torch.gather(all_equal, 1, equal_indices),
        equal_values,
        rtol=0,
        atol=0,
    )
    ordered = torch.sort(equal_indices, dim=1).values
    assert torch.all(ordered[:, 1:] != ordered[:, :-1]).item()
    del all_equal, equal_values, equal_indices, ordered

    shifted = torch.zeros(
        batch, width, dtype=torch.float32, device="musa"
    )
    shifted[:, :16384] = -100.0
    shifted[:, -topk:] = torch.arange(
        1, topk + 1, dtype=torch.float32, device="musa"
    )
    shifted_values, shifted_indices = deep_select.topk(
        shifted,
        topk,
        sorted=True,
        indices_type=torch.int64,
        return_value=True,
        abort_when_nan_found=False,
    )
    expected_values = torch.arange(
        topk, 0, -1, dtype=torch.float32, device="musa"
    ).expand(batch, -1)
    expected_indices = torch.arange(
        width - 1,
        width - topk - 1,
        -1,
        dtype=torch.int64,
        device="musa",
    ).expand(batch, -1)
    torch.testing.assert_close(
        shifted_values, expected_values, rtol=0, atol=0
    )
    torch.testing.assert_close(
        shifted_indices, expected_indices, rtol=0, atol=0
    )

    shifted[:, 0] = float("nan")
    _, nan_indices = deep_select.topk(
        shifted,
        topk,
        sorted=True,
        indices_type=torch.int64,
        return_value=True,
        abort_when_nan_found=False,
    )
    assert torch.all(nan_indices[:, 0] == 0x3F3F3F3F).item()

    shifted[:, 0] = -100.0
    graph_output = torch.empty(
        batch, topk, dtype=torch.int64, device="musa"
    )

    def run_sample_graph() -> None:
        deep_select.topk(
            shifted,
            topk,
            output_idx=graph_output,
            indices_type=torch.int64,
            return_value=False,
            abort_when_nan_found=False,
        )

    capture_stream = torch.musa.Stream()
    with torch.musa.stream(capture_stream):
        run_sample_graph()
    capture_stream.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph, stream=capture_stream):
        run_sample_graph()
    graph.replay()
    torch.musa.synchronize()
    selected = torch.gather(shifted, 1, graph_output)
    torch.testing.assert_close(
        torch.sort(selected, dim=1, descending=True).values,
        expected_values,
        rtol=0,
        atol=0,
    )
    del shifted, graph_output, selected

    mid_x = torch.randn(256, 65536, dtype=torch.float32, device="musa")
    for indices_type in (torch.int32, torch.int64):
        for sorted_value, return_value in (
            (False, False),
            (False, True),
            (True, True),
        ):
            _check_fp32_two_stage(
                mid_x,
                512,
                sorted_value=sorted_value,
                return_value=return_value,
                indices_type=indices_type,
            )
    mid_x[:, 17] = float("nan")
    _, mid_nan = deep_select.topk(
        mid_x,
        512,
        sorted=True,
        indices_type=torch.int32,
        return_value=True,
        abort_when_nan_found=False,
    )
    assert torch.all(mid_nan[:, 0] == 0x3F3F3F3F).item()
    del mid_x, mid_nan


def _run_native_bf16_sample_survivor_cases() -> None:
    batch = 4096
    width = 1048576
    topk = 512
    period = torch.linspace(
        -10.0, -1.0, 16384, dtype=torch.float32, device="musa"
    ).to(torch.bfloat16)
    base = period.repeat(width // period.numel())
    input = base.expand(batch, -1).clone()
    expected = torch.topk(base, topk, sorted=True).values.expand(batch, -1)

    values, indices = deep_select.topk(
        input,
        topk,
        indices_type=torch.int64,
        return_value=True,
        abort_when_nan_found=False,
    )
    selected = torch.gather(input, 1, indices)
    torch.testing.assert_close(
        torch.sort(values, dim=1, descending=True).values,
        expected,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        torch.sort(selected, dim=1, descending=True).values,
        expected,
        rtol=0,
        atol=0,
    )
    ordered = torch.sort(indices, dim=1).values
    assert torch.all(ordered[:, 1:] != ordered[:, :-1]).item()
    del values, indices, selected, ordered

    input.fill_(2.0)
    _, equal_indices = deep_select.topk(
        input,
        topk,
        indices_type=torch.int32,
        return_value=False,
        abort_when_nan_found=False,
    )
    assert torch.all(equal_indices >= 0).item()
    assert torch.all(equal_indices < width).item()
    ordered = torch.sort(equal_indices, dim=1).values
    assert torch.all(ordered[:, 1:] != ordered[:, :-1]).item()
    assert torch.all(
        torch.gather(input, 1, equal_indices.to(torch.int64)) == 2.0
    ).item()

    row_offsets = (
        torch.arange(batch, dtype=torch.int64, device="musa") * width
    )
    flat_input = input.view(-1)
    for nan_position in (0, width // 2):
        nan_offsets = row_offsets + nan_position
        flat_input.index_fill_(0, nan_offsets, float("nan"))
        _, nan_indices = deep_select.topk(
            input,
            topk,
            indices_type=torch.int32,
            return_value=False,
            abort_when_nan_found=False,
        )
        assert torch.all(nan_indices[:, 0] == 0x3F3F3F3F).item()
        flat_input.index_fill_(0, nan_offsets, 2.0)

    input.copy_(base)
    graph_output = torch.empty(
        batch, topk, dtype=torch.int32, device="musa"
    )

    def run_bf16_sample_graph() -> None:
        deep_select.topk(
            input,
            topk,
            output_idx=graph_output,
            indices_type=torch.int32,
            return_value=False,
            abort_when_nan_found=False,
        )

    capture_stream = torch.musa.Stream()
    with torch.musa.stream(capture_stream):
        run_bf16_sample_graph()
    capture_stream.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph, stream=capture_stream):
        run_bf16_sample_graph()
    graph.replay()
    torch.musa.synchronize()
    selected = torch.gather(input, 1, graph_output.to(torch.int64))
    torch.testing.assert_close(
        torch.sort(selected, dim=1, descending=True).values,
        expected,
        rtol=0,
        atol=0,
    )


def _run_native_offset_nan_cases() -> None:
    input = torch.randn(4, 131072, dtype=torch.bfloat16, device="musa")
    offsets = torch.tensor([3, 7, 11, 13], dtype=torch.int32, device="musa")
    _, indices = deep_select.topk(
        input,
        512,
        indices_type=torch.int32,
        output_idx_offset=offsets,
        return_value=False,
        abort_when_nan_found=False,
    )
    unshifted = indices.to(torch.int64) - offsets.to(torch.int64)[:, None]
    selected = torch.gather(input, 1, unshifted)
    expected = torch.topk(input, 512, dim=1, sorted=True).values
    torch.testing.assert_close(
        torch.sort(selected, dim=1, descending=True).values,
        expected,
        rtol=0,
        atol=0,
    )

def _run_native_end_cases() -> None:
    batch, width, topk = 4, 131072, 512
    end = torch.tensor([0, 511, 512, 1000], dtype=torch.int32, device="musa")
    offsets = torch.tensor([3, 7, 11, 13], dtype=torch.int32, device="musa")
    idx_fill = 123456789
    value_fill = -123.0
    for dtype in (torch.bfloat16, torch.float32):
        input = torch.randn(
            batch, width + 16, dtype=dtype, device="musa"
        )[:, :width]
        for indices_type in (torch.int32, torch.int64):
            values, indices = deep_select.topk(
                input,
                topk,
                end=end,
                indices_type=indices_type,
                sorted_index=True,
                output_idx_offset=offsets,
                idx_oob_fill_value=idx_fill,
                value_oob_fill_value=value_fill,
                return_value=True,
                abort_when_nan_found=False,
            )
            for row, valid_len in enumerate(end.cpu().tolist()):
                selected_count = min(topk, valid_len)
                if selected_count:
                    unshifted = (
                        indices[row, :selected_count].to(torch.int64)
                        - offsets[row].to(torch.int64)
                    )
                    expected = torch.topk(
                        input[row, :valid_len], selected_count, sorted=True
                    ).values
                    actual = torch.sort(
                        torch.gather(input[row], 0, unshifted),
                        descending=True,
                    ).values
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(
                        values[row, :selected_count],
                        torch.gather(input[row], 0, unshifted),
                        rtol=0,
                        atol=0,
                    )
                    assert torch.all(
                        indices[row, 1:selected_count]
                        >= indices[row, : selected_count - 1]
                    ).item()
                assert torch.all(
                    indices[row, selected_count:] == idx_fill
                ).item()
                assert torch.all(
                    values[row, selected_count:] == value_fill
                ).item()


def _run_native_shortcut_cases() -> None:
    batch, width, topk = 3, 257, 511
    offsets = torch.tensor([3, 7, 11], dtype=torch.int32, device="musa")
    idx_fill = 123456789
    value_fill = -123.0
    for dtype in (torch.bfloat16, torch.float32):
        input = torch.randn(
            batch, 272, dtype=dtype, device="musa"
        )[:, :width]
        for indices_type in (torch.int32, torch.int64):
            values, indices = deep_select.topk(
                input,
                topk,
                indices_type=indices_type,
                output_idx_offset=offsets,
                idx_oob_fill_value=idx_fill,
                value_oob_fill_value=value_fill,
                return_value=True,
                abort_when_nan_found=True,
            )
            assert deep_select_musa._can_use_fast_path(
                input,
                topk,
                None,
                False,
                False,
                indices,
                offsets,
                True,
                True,
            )
            expected_indices = torch.arange(
                width, dtype=torch.int64, device="musa"
            ).unsqueeze(0) + offsets.to(torch.int64).unsqueeze(1)
            torch.testing.assert_close(
                indices[:, :width].to(torch.int64),
                expected_indices,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                values[:, :width], input, rtol=0, atol=0
            )
            assert torch.all(indices[:, width:] == idx_fill).item()
            assert torch.all(values[:, width:] == value_fill).item()


def _run_native_trap_subprocesses() -> None:
    probe = """
import sys
import torch
import torch_musa
import deep_select
from deep_select import deep_select_musa

dtype = getattr(torch, sys.argv[1])
batch = int(sys.argv[2])
width = int(sys.argv[3])
topk = int(sys.argv[4])
sorted_index = sys.argv[5] == "1"
x = torch.randn(batch, width, dtype=dtype, device="musa")
x[0, 17] = float("nan")
output = torch.empty(batch, topk, dtype=torch.int32, device="musa")
assert deep_select_musa._can_use_fast_path(
    x, topk, None, False, sorted_index, output, None, False, True
)
print("FAST_PATH=1", flush=True)
deep_select.topk(
    x,
    topk,
    indices_type=torch.int32,
    sorted_index=sorted_index,
    return_value=False,
    abort_when_nan_found=True,
)
torch.musa.synchronize()
print("NO_DEVICE_TRAP", flush=True)
"""
    cases = [
        ("bf16-single", "bfloat16", 4, 32768, 512, False, {}),
        ("bf16-multi", "bfloat16", 1, 131072, 512, False, {}),
        ("fp32-single", "float32", 4, 32768, 512, False, {}),
        (
            "fp32-two-stage",
            "float32",
            2,
            262144,
            512,
            False,
            {"DEEP_SELECT_MUSA_FP32_TWO_STAGE": "1"},
        ),
        (
            "fp32-fused-bitset",
            "float32",
            2,
            65536,
            4096,
            True,
            {},
        ),
    ]
    if torch.musa.get_device_capability() >= (3, 1):
        cases.append(
            (
                "fp32-bitset-gt8k",
                "float32",
                2,
                65536,
                12288,
                True,
                {},
            )
        )
    for name, dtype, batch, width, topk, sorted_index, extra_env in cases:
        env = os.environ.copy()
        env.update(extra_env)
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                probe,
                dtype,
                str(batch),
                str(width),
                str(topk),
                "1" if sorted_index else "0",
            ],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30,
            check=False,
        )
        assert "FAST_PATH=1" in completed.stdout, (name, completed.stdout)
        assert "NO_DEVICE_TRAP" not in completed.stdout, (name, completed.stdout)
        assert completed.returncode != 0, (name, completed.stdout)
        print(
            f"native NaN trap passed: {name}, returncode={completed.returncode}"
        )


def _run_output_and_dispatch_cases() -> None:
    input = torch.randn(4, 32768, dtype=torch.bfloat16, device="musa")
    output = torch.empty(4, 512, dtype=torch.int32, device="musa")
    values, indices = deep_select.topk(
        input,
        512,
        output_idx=output,
        indices_type=torch.int32,
        return_value=False,
        abort_when_nan_found=False,
    )
    assert values is None
    assert indices.data_ptr() == output.data_ptr()
    selected = torch.gather(input, 1, indices.to(torch.int64))
    expected = torch.topk(input, 512, dim=1, sorted=True).values
    torch.testing.assert_close(
        torch.sort(selected, dim=1, descending=True).values,
        expected,
        rtol=0,
        atol=0,
    )
    assert deep_select_musa._can_use_fast_path(
        input,
        512,
        None,
        False,
        False,
        output,
        None,
        False,
        False,
    )

    wide = torch.randn(1, 204800, dtype=torch.float32, device="musa")
    wide_output = torch.empty(1, 512, dtype=torch.int32, device="musa")
    assert deep_select_musa._can_use_fast_path(
        wide,
        512,
        None,
        False,
        False,
        wide_output,
        None,
        False,
        False,
    )


def _run_boundary_shapes() -> None:
    cases = [
        _case(
            4096,
            4096,
            512,
            torch.bfloat16,
            torch.int32,
            return_value=False,
        ),
        _case(
            1,
            (1 << 23) - 1,
            512,
            torch.bfloat16,
            torch.int32,
            return_value=False,
        ),
        _case(
            1,
            (1 << 23) - 1,
            512,
            torch.float32,
            torch.int32,
            return_value=False,
        ),
    ]
    for case in cases:
        assert run_testcase(case, quiet=True), case


def _run_graph_shape(batch: int, width: int) -> None:
    input = torch.randn(batch, width, dtype=torch.bfloat16, device="musa")
    output = torch.empty(batch, 512, dtype=torch.int32, device="musa")
    torch.musa.synchronize()

    def run() -> None:
        deep_select.topk(
            input,
            512,
            output_idx=output,
            indices_type=torch.int32,
            return_value=False,
            abort_when_nan_found=False,
        )

    capture_stream = torch.musa.Stream()
    with torch.musa.stream(capture_stream):
        run()
    capture_stream.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph, stream=capture_stream):
        run()
    graph.replay()
    torch.musa.synchronize()

    selected = torch.gather(input, 1, output.to(torch.int64))
    expected = torch.topk(input, 512, dim=1, sorted=True).values
    torch.testing.assert_close(
        torch.sort(selected, dim=1, descending=True).values,
        expected,
        rtol=0,
        atol=0,
    )


def _run_graph_case() -> None:
    _run_graph_shape(8, 32768)
    _run_graph_shape(6, 1048576)

    fp32 = torch.randn(6, 262144, dtype=torch.float32, device="musa")
    fp32_output = torch.empty(6, 512, dtype=torch.int64, device="musa")

    def run_fp32() -> None:
        deep_select.topk(
            fp32,
            512,
            output_idx=fp32_output,
            indices_type=torch.int64,
            return_value=False,
            abort_when_nan_found=False,
        )

    fp32_capture_stream = torch.musa.Stream()
    with torch.musa.stream(fp32_capture_stream):
        run_fp32()
    fp32_capture_stream.synchronize()
    fp32_graph = torch.musa.MUSAGraph()
    with torch.musa.graph(fp32_graph, stream=fp32_capture_stream):
        run_fp32()
    fp32_graph.replay()
    torch.musa.synchronize()
    fp32_selected = torch.gather(fp32, 1, fp32_output)
    fp32_expected = torch.topk(fp32, 512, dim=1, sorted=True).values
    torch.testing.assert_close(
        torch.sort(fp32_selected, dim=1, descending=True).values,
        fp32_expected,
        rtol=0,
        atol=0,
    )

    batch, width, topk = 8, 32768, 512
    input = torch.randn(batch, width, dtype=torch.bfloat16, device="musa")
    output = torch.empty(batch, topk, dtype=torch.int64, device="musa")
    end = torch.tensor(
        [0, 1, 511, 512, 513, 1000, 16384, width],
        dtype=torch.int32,
        device="musa",
    )
    offsets = torch.tensor(
        [3, 5, 7, 11, 13, 17, 19, 23],
        dtype=torch.int32,
        device="musa",
    )
    idx_fill = 123456789

    def run_end_offset() -> None:
        deep_select.topk(
            input,
            topk,
            end=end,
            indices_type=torch.int64,
            sorted_index=True,
            output_idx=output,
            output_idx_offset=offsets,
            idx_oob_fill_value=idx_fill,
            return_value=False,
            abort_when_nan_found=False,
        )

    capture_stream = torch.musa.Stream()
    with torch.musa.stream(capture_stream):
        run_end_offset()
    capture_stream.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph, stream=capture_stream):
        run_end_offset()
    graph.replay()
    torch.musa.synchronize()

    for row, valid_len in enumerate(end.cpu().tolist()):
        selected_count = min(topk, valid_len)
        if selected_count:
            unshifted = (
                output[row, :selected_count] - offsets[row].to(torch.int64)
            )
            actual = torch.sort(
                torch.gather(input[row], 0, unshifted), descending=True
            ).values
            expected = torch.topk(
                input[row, :valid_len], selected_count, sorted=True
            ).values
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert torch.all(
                output[row, 1:selected_count]
                >= output[row, : selected_count - 1]
            ).item()
        assert torch.all(output[row, selected_count:] == idx_fill).item()


def _run_multi_cta_graph_case() -> None:
    batch, width, topk = 2, 262144, 512
    inputs = [
        torch.randn(batch, width, dtype=torch.bfloat16, device="musa")
        for _ in range(2)
    ]
    outputs = [
        torch.empty(batch, topk, dtype=torch.int32, device="musa")
        for _ in range(2)
    ]
    stream = torch.musa.Stream()

    def capture(input: torch.Tensor, output: torch.Tensor) -> torch.musa.MUSAGraph:
        def run() -> None:
            deep_select.topk(
                input,
                topk,
                output_idx=output,
                indices_type=torch.int32,
                return_value=False,
                abort_when_nan_found=False,
            )

        with torch.musa.stream(stream):
            run()
        stream.synchronize()
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph, stream=stream):
            run()
        return graph

    graphs = [capture(input, output) for input, output in zip(inputs, outputs)]
    updated_inputs = [
        torch.randn(batch, width, dtype=torch.bfloat16, device="musa")
        for _ in range(2)
    ]
    with torch.musa.stream(stream):
        for input, updated in zip(inputs, updated_inputs):
            input.copy_(updated)
        for graph in graphs:
            graph.replay()
    stream.synchronize()

    for input, output in zip(updated_inputs, outputs):
        expected = torch.topk(input, topk, dim=1, sorted=True).values
        selected = torch.gather(input, 1, output.to(torch.int64))
        torch.testing.assert_close(
            torch.sort(selected, dim=1, descending=True).values,
            expected,
            rtol=0,
            atol=0,
        )


def _run_multi_stream_case() -> None:
    width = 262144
    inputs = [
        torch.randn(2, width, dtype=torch.bfloat16, device="musa")
        for _ in range(2)
    ]
    outputs = [
        torch.empty(2, 512, dtype=torch.int32, device="musa") for _ in range(2)
    ]
    streams = [torch.musa.Stream(), torch.musa.Stream()]

    for _ in range(5):
        for input, output, stream in zip(inputs, outputs, streams):
            with torch.musa.stream(stream):
                deep_select.topk(
                    input,
                    512,
                    output_idx=output,
                    indices_type=torch.int32,
                    return_value=False,
                    abort_when_nan_found=False,
                )
    for stream in streams:
        stream.synchronize()
    for input, output in zip(inputs, outputs):
        selected = torch.gather(input, 1, output.to(torch.int64))
        expected = torch.topk(input, 512, dim=1, sorted=True).values
        torch.testing.assert_close(
            torch.sort(selected, dim=1, descending=True).values,
            expected,
            rtol=0,
            atol=0,
        )

    fp32_inputs = [
        torch.randn(2, width, dtype=torch.float32, device="musa")
        for _ in range(2)
    ]
    fp32_outputs = [
        torch.empty(2, 512, dtype=torch.int64, device="musa")
        for _ in range(2)
    ]
    fp32_streams = [torch.musa.Stream(), torch.musa.Stream()]
    for _ in range(5):
        for input, output, stream in zip(
            fp32_inputs, fp32_outputs, fp32_streams
        ):
            with torch.musa.stream(stream):
                deep_select.topk(
                    input,
                    512,
                    output_idx=output,
                    indices_type=torch.int64,
                    return_value=False,
                    abort_when_nan_found=False,
                )
    for stream in fp32_streams:
        stream.synchronize()
    for input, output in zip(fp32_inputs, fp32_outputs):
        selected = torch.gather(input, 1, output)
        expected = torch.topk(input, 512, dim=1, sorted=True).values
        torch.testing.assert_close(
            torch.sort(selected, dim=1, descending=True).values,
            expected,
            rtol=0,
            atol=0,
        )


def _run_kernelkit_profile_case() -> None:
    input = torch.randn(4, 32768, dtype=torch.bfloat16, device="musa")
    output = torch.empty(4, 512, dtype=torch.int32, device="musa")

    def run() -> None:
        deep_select.topk(
            input,
            512,
            output_idx=output,
            indices_type=torch.int32,
            return_value=False,
            abort_when_nan_found=False,
        )

    result = kk.bench(run, num_tests=3, flush_l2=False)
    kernel_names = result.get_kernel_names()
    assert any(
        "topk_bf16_kernel" in name
        or "topk_bf16_compact12_kernel" in name
        or "topk_bf16_persist_kernel" in name
        for name in kernel_names
    ), kernel_names

    bf16_large_batch = torch.randn(
        32, 131072, dtype=torch.bfloat16, device="musa"
    )
    bf16_large_output = torch.empty(
        32, 512, dtype=torch.int32, device="musa"
    )

    def run_bf16_large_batch() -> None:
        deep_select.topk(
            bf16_large_batch,
            512,
            output_idx=bf16_large_output,
            indices_type=torch.int32,
            return_value=False,
            abort_when_nan_found=False,
        )

    bf16_large_result = kk.bench(
        run_bf16_large_batch, num_tests=3, flush_l2=False
    )
    bf16_large_kernel_names = bf16_large_result.get_kernel_names()
    assert any(
        "topk_bf16_compact12_kernel" in name
        for name in bf16_large_kernel_names
    ), bf16_large_kernel_names

    fp32 = torch.randn(6, 262144, dtype=torch.float32, device="musa")
    fp32_output = torch.empty(6, 512, dtype=torch.int64, device="musa")

    def run_fp32() -> None:
        deep_select.topk(
            fp32,
            512,
            output_idx=fp32_output,
            indices_type=torch.int64,
            return_value=False,
            abort_when_nan_found=False,
        )

    fp32_result = kk.bench(run_fp32, num_tests=3, flush_l2=False)
    fp32_kernel_names = fp32_result.get_kernel_names()
    assert any(
        "partial_fp32_histogram_kernel" in name
        or "topk_fp32_compact12_kernel" in name
        or "topk_fp32_scan_partitions" in name
        or "topk_fp32_persist_kernel" in name
        for name in fp32_kernel_names
    ), fp32_kernel_names
    assert any(
        "finish_fp32_multi_kernel" in name
        or "topk_fp32_compact12_kernel" in name
        or "topk_fp32_finish_partitions" in name
        or "topk_fp32_persist_kernel" in name
        for name in fp32_kernel_names
    ), fp32_kernel_names

    fp32_large_batch = torch.randn(
        32, 131072, dtype=torch.float32, device="musa"
    )
    fp32_large_output = torch.empty(
        32, 512, dtype=torch.int64, device="musa"
    )

    def run_fp32_large_batch() -> None:
        deep_select.topk(
            fp32_large_batch,
            512,
            output_idx=fp32_large_output,
            indices_type=torch.int64,
            return_value=False,
            abort_when_nan_found=False,
        )

    fp32_large_result = kk.bench(
        run_fp32_large_batch, num_tests=3, flush_l2=False
    )
    fp32_large_kernel_names = fp32_large_result.get_kernel_names()
    assert any(
        "topk_fp32_compact12_kernel" in name
        for name in fp32_large_kernel_names
    ), fp32_large_kernel_names


def _run_fp32_persist_cases() -> None:
    prior = os.environ.get("DEEP_SELECT_MUSA_FP32_TWO_STAGE")
    os.environ.pop("DEEP_SELECT_MUSA_FP32_TWO_STAGE", None)
    try:
        for rows, width in ((1, 131072), (2, 262144), (6, 262144), (8, 524288)):
            x = torch.randn(rows, width, dtype=torch.float32, device="musa")
            for k in (512, 1024, 2048):
                for indices_type in (torch.int32, torch.int64):
                    for sorted_value, return_value in (
                        (False, False),
                        (False, True),
                        (True, True),
                    ):
                        _check_fp32_two_stage(
                            x,
                            k,
                            sorted_value=sorted_value,
                            return_value=return_value,
                            indices_type=indices_type,
                        )
            del x

        # Exercise exact bucket cutoff, candidate buffer, and overflow tie paths.
        exact = torch.full((2, 262144), -1.0, dtype=torch.float32, device="musa")
        exact[:, :512] = 4.0
        _check_fp32_two_stage_modes(exact, (512, 1024))
        del exact

        overflow = torch.full(
            (2, 262144), -1.0, dtype=torch.float32, device="musa"
        )
        overflow[:, :200] = 5.0
        overflow[:, 200:32768] = 1.0
        _check_fp32_two_stage_modes(overflow, (512, 1024, 2048))
        del overflow

        all_equal = torch.full(
            (4, 262144), 2.0, dtype=torch.float32, device="musa"
        )
        _check_fp32_two_stage_modes(all_equal, (512, 1024))
        del all_equal

        nan_x = torch.randn(4, 262144, dtype=torch.float32, device="musa")
        nan_x[:, 17] = float("nan")
        for k in (512, 1024, 2048):
            for sorted_value, return_value in ((False, False), (True, True)):
                _, nan_idxs = deep_select.topk(
                    nan_x,
                    k,
                    sorted=sorted_value,
                    indices_type=torch.int32,
                    return_value=return_value,
                    abort_when_nan_found=False,
                )
                assert torch.all(nan_idxs[:, 0] == 0x3F3F3F3F).item()
        del nan_x

        for rows, k in ((1, 1024), (6, 512)):
            gx = torch.randn(rows, 262144, dtype=torch.float32, device="musa")
            gout = torch.empty(rows, k, dtype=torch.int32, device="musa")
            captured: list[tuple[torch.Tensor | None, torch.Tensor]] = []

            def run_graph() -> None:
                captured.clear()
                captured.append(
                    deep_select.topk(
                        gx,
                        k,
                        sorted=True,
                        indices_type=torch.int32,
                        return_value=True,
                        abort_when_nan_found=False,
                    )
                )
                deep_select.topk(
                    gx,
                    k,
                    output_idx=gout,
                    indices_type=torch.int32,
                    return_value=False,
                    abort_when_nan_found=False,
                )

            stream = torch.musa.Stream()
            with torch.musa.stream(stream):
                run_graph()
            stream.synchronize()
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph, stream=stream):
                run_graph()
            for _ in range(2):
                gx.normal_()
                graph.replay()
                torch.musa.synchronize()
                gvals, gidxs = captured[0]
                expected_vals = torch.topk(gx, k, dim=1, sorted=True).values
                torch.testing.assert_close(gvals, expected_vals, rtol=0, atol=0)
                torch.testing.assert_close(
                    torch.gather(gx, 1, gidxs.to(torch.int64)),
                    expected_vals,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    torch.sort(
                        torch.gather(gx, 1, gout.to(torch.int64)),
                        dim=1,
                        descending=True,
                    ).values,
                    expected_vals,
                    rtol=0,
                    atol=0,
                )

        if torch.musa.get_device_capability() >= (3, 1):
            px = torch.randn(1, 262144, dtype=torch.float32, device="musa")
            pout = torch.empty(1, 1024, dtype=torch.int32, device="musa")
            names = kk.bench(
                lambda: deep_select.topk(
                    px,
                    1024,
                    output_idx=pout,
                    indices_type=torch.int32,
                    return_value=False,
                    abort_when_nan_found=False,
                ),
                num_tests=2,
                flush_l2=False,
            ).get_kernel_names()
            assert any("topk_fp32_persist_kernel" in n for n in names), names
    finally:
        if prior is None:
            os.environ.pop("DEEP_SELECT_MUSA_FP32_TWO_STAGE", None)
        else:
            os.environ["DEEP_SELECT_MUSA_FP32_TWO_STAGE"] = prior


def _run_fp32_persist_concurrency_cases() -> None:
    for num_sms in (16, 32, 56, 64):
        for rows in (1, 2, 4, 6, 8):
            parts = musa_cpp._fp32_persist_parts(
                rows, 262144, num_sms * 2, num_sms
            )
            if parts is not None:
                assert rows * parts < num_sms, (num_sms, rows, parts)

    for rows in (1, 2, 3, 4, 6, 8):
        parts = musa_cpp._fp32_persist_parts(rows, 262144, 112, 56)
        assert parts is not None and rows * parts == 48, (rows, parts)
    assert musa_cpp._fp32_persist_parts(4, 262144, 24, 56) == 6

    prior = os.environ.get("DEEP_SELECT_MUSA_FP32_TWO_STAGE")
    os.environ.pop("DEEP_SELECT_MUSA_FP32_TWO_STAGE", None)
    try:
        main_stream = torch.musa.Stream()
        aux_stream = torch.musa.Stream()
        run_aux, aux_expected = _make_persist_aux_op()

        for rows, k, sorted_value, return_value in (
            (1, 1024, True, True),
            (8, 512, False, False),
        ):
            x = torch.randn(rows, 262144, dtype=torch.float32, device="musa")
            expected_vals = torch.topk(x, k, dim=1, sorted=True).values
            out_idx = torch.empty(rows, k, dtype=torch.int32, device="musa")
            torch.musa.synchronize()

            last_vals = None
            aux_out = None
            for _ in range(6):
                with torch.musa.stream(aux_stream):
                    aux_out = run_aux()
                with torch.musa.stream(main_stream):
                    last_vals, _ = deep_select.topk(
                        x,
                        k,
                        sorted=sorted_value,
                        indices_type=torch.int32,
                        output_idx=out_idx,
                        return_value=return_value,
                        abort_when_nan_found=False,
                    )

            aux_stream.synchronize()
            main_stream.synchronize()

            torch.testing.assert_close(
                aux_out, aux_expected, rtol=1e-4, atol=1e-4
            )
            ordered = torch.sort(out_idx, dim=1).values
            assert torch.all(ordered[:, 1:] != ordered[:, :-1]).item()
            gathered = torch.gather(x, 1, out_idx.to(torch.int64))
            if sorted_value:
                assert last_vals is not None
                torch.testing.assert_close(
                    last_vals, expected_vals, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    gathered, expected_vals, rtol=0, atol=0
                )
            else:
                assert last_vals is None
                torch.testing.assert_close(
                    torch.sort(gathered, dim=1, descending=True).values,
                    expected_vals,
                    rtol=0,
                    atol=0,
                )
    finally:
        if prior is None:
            os.environ.pop("DEEP_SELECT_MUSA_FP32_TWO_STAGE", None)
        else:
            os.environ["DEEP_SELECT_MUSA_FP32_TWO_STAGE"] = prior


@contextmanager
def _record_bf16_persist_calls():
    real_module = musa_cpp._module()
    calls: list[tuple[int, int, int, int]] = []
    orig_persist = getattr(real_module, "topk_bf16_persist", None)

    class _RecordingModule:
        def __getattr__(self, name: str):
            if name == "topk_bf16_persist" and orig_persist is not None:
                def _wrapped(input_t, *args, **kwargs):
                    calls.append(
                        (
                            input_t.shape[0],
                            input_t.shape[1],
                            args[3],
                            args[4],
                        )
                    )
                    return orig_persist(input_t, *args, **kwargs)

                return _wrapped
            return getattr(real_module, name)

    with unittest.mock.patch.object(
        musa_cpp, "_module", return_value=_RecordingModule()
    ):
        yield calls


def _make_persist_aux_op():
    if torch.musa.get_device_capability() >= (3, 2):
        # MP32 torch.mm fails concurrently across streams even without deep_select.
        a = torch.randn(2048, 2048, dtype=torch.float32, device="musa")
        b = torch.randn(2048, 2048, dtype=torch.float32, device="musa")
        return (lambda: a * 1.5 + b), a * 1.5 + b
    a = torch.randn(1024, 1024, dtype=torch.float32, device="musa")
    b = torch.randn(1024, 1024, dtype=torch.float32, device="musa")
    return (lambda: torch.mm(a, b)), torch.mm(a, b)


def _run_bf16_persist_concurrency_cases() -> None:
    main_stream = torch.musa.Stream()
    aux_stream = torch.musa.Stream()
    run_aux, aux_expected = _make_persist_aux_op()
    cap = torch.musa.get_device_capability()

    for rows, width, k, return_value in (
        (1, 131072, 512, True),
        (2, 524288, 512, False),
        (4, 524288, 512, False),
        (6, 524288, 512, True),
    ):
        x = torch.randn(rows, width, dtype=torch.bfloat16, device="musa")
        expected_vals = torch.topk(x, k, dim=1, sorted=True).values
        out_idx = torch.empty(rows, k, dtype=torch.int32, device="musa")
        torch.musa.synchronize()

        last_vals = None
        aux_out = None
        with _record_bf16_persist_calls() as calls:
            for _ in range(6):
                with torch.musa.stream(aux_stream):
                    aux_out = run_aux()
                with torch.musa.stream(main_stream):
                    last_vals, _ = deep_select.topk(
                        x,
                        k,
                        indices_type=torch.int32,
                        output_idx=out_idx,
                        return_value=return_value,
                        abort_when_nan_found=False,
                    )

        aux_stream.synchronize()
        main_stream.synchronize()
        if cap >= (3, 1):
            assert len(calls) == 6, (rows, width, calls)

        torch.testing.assert_close(
            aux_out, aux_expected, rtol=1e-4, atol=1e-4
        )
        ordered = torch.sort(out_idx, dim=1).values
        assert torch.all(ordered[:, 1:] != ordered[:, :-1]).item()
        gathered = torch.gather(x, 1, out_idx.to(torch.int64))
        torch.testing.assert_close(
            torch.sort(gathered, dim=1, descending=True).values,
            expected_vals,
            rtol=0,
            atol=0,
        )
        if return_value:
            assert last_vals is not None
            torch.testing.assert_close(
                torch.sort(last_vals, dim=1, descending=True).values,
                expected_vals,
                rtol=0,
                atol=0,
            )
        else:
            assert last_vals is None


def _run_bf16_persist_graph_cases() -> None:
    cap = torch.musa.get_device_capability()
    for rows, width, topk in ((1, 131072, 512), (2, 524288, 512)):
        gx = torch.randn(rows, width, dtype=torch.bfloat16, device="musa")
        gout = torch.empty(rows, topk, dtype=torch.int32, device="musa")
        captured: list[tuple[torch.Tensor | None, torch.Tensor]] = []

        def run_graph() -> None:
            captured.clear()
            captured.append(
                deep_select.topk(
                    gx,
                    topk,
                    indices_type=torch.int32,
                    return_value=True,
                    abort_when_nan_found=False,
                )
            )
            deep_select.topk(
                gx,
                topk,
                output_idx=gout,
                indices_type=torch.int32,
                return_value=False,
                abort_when_nan_found=False,
            )

        stream = torch.musa.Stream()
        with _record_bf16_persist_calls() as calls:
            with torch.musa.stream(stream):
                run_graph()
            stream.synchronize()
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph, stream=stream):
                run_graph()
        if cap >= (3, 1):
            assert len(calls) >= 2, (rows, width, calls)
        for _ in range(2):
            gx.normal_()
            graph.replay()
            torch.musa.synchronize()
            expected_vals = torch.topk(gx, topk, dim=1, sorted=True).values
            gvals, gidxs = captured[0]
            assert gvals is not None
            torch.testing.assert_close(
                torch.sort(gvals, dim=1, descending=True).values,
                expected_vals,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                torch.sort(
                    torch.gather(gx, 1, gidxs.to(torch.int64)),
                    dim=1,
                    descending=True,
                ).values,
                expected_vals,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                torch.sort(
                    torch.gather(gx, 1, gout.to(torch.int64)),
                    dim=1,
                    descending=True,
                ).values,
                expected_vals,
                rtol=0,
                atol=0,
            )


def _assert_bf16_persist_case(
    x: torch.Tensor,
    topk: int,
    indices_type: torch.dtype,
    return_value: bool,
) -> None:
    vals, idxs = deep_select.topk(
        x,
        topk,
        indices_type=indices_type,
        return_value=return_value,
        abort_when_nan_found=False,
    )
    expected = torch.topk(x, topk, dim=1, sorted=True).values
    ordered = torch.sort(idxs, dim=1).values
    assert torch.all(ordered[:, 1:] != ordered[:, :-1]).item()
    assert torch.all(ordered[:, 0] >= 0).item()
    assert torch.all(ordered[:, -1] < x.shape[1]).item()
    selected = torch.gather(x, 1, idxs.to(torch.int64))
    torch.testing.assert_close(
        torch.sort(selected, dim=1, descending=True).values,
        expected,
        rtol=0,
        atol=0,
    )
    if return_value:
        assert vals is not None
        torch.testing.assert_close(
            torch.sort(vals, dim=1, descending=True).values,
            expected,
            rtol=0,
            atol=0,
        )
    else:
        assert vals is None


def _run_bf16_persist_edge_cases() -> None:
    cap = torch.musa.get_device_capability()
    hi_low5 = torch.tensor(0x4005, dtype=torch.int16, device="musa").view(
        torch.bfloat16
    )
    tie_low5 = torch.tensor(0x4001, dtype=torch.int16, device="musa").view(
        torch.bfloat16
    )
    width = 131072
    with _record_bf16_persist_calls() as calls:
        for topk in (512, 2048):
            for cnt_eq in (1000, 20000):
                exact = torch.full(
                    (1, width), 1.0, dtype=torch.bfloat16, device="musa"
                )
                exact[:, :cnt_eq] = 2.0
                exact[:, -topk:] = 4.0
                for indices_type in (torch.int32, torch.int64):
                    for return_value in (False, True):
                        _assert_bf16_persist_case(
                            exact, topk, indices_type, return_value
                        )

            all_equal = torch.full(
                (1, width), 2.0, dtype=torch.bfloat16, device="musa"
            )
            heavy_tie = torch.full(
                (1, width), 1.0, dtype=torch.bfloat16, device="musa"
            )
            heavy_tie[:, :100] = 4.0
            heavy_tie[:, 100:300] = hi_low5
            heavy_tie[:, 300:20300] = tie_low5
            for tensor in (all_equal, heavy_tie):
                for indices_type in (torch.int32, torch.int64):
                    for return_value in (False, True):
                        _assert_bf16_persist_case(
                            tensor, topk, indices_type, return_value
                        )

        mixed = torch.randn(4, 524288, dtype=torch.bfloat16, device="musa")
        mixed[0, 17] = float("nan")
        mixed[2].fill_(1.0)
        mixed[2, :20000] = 2.0
        mixed[2, -512:] = 4.0
        mixed[3].fill_(1.0)
        mixed[3, :100] = 4.0
        mixed[3, 100:300] = hi_low5
        mixed[3, 300:20300] = tie_low5
        _, mixed_idxs = deep_select.topk(
            mixed,
            512,
            indices_type=torch.int64,
            return_value=False,
            abort_when_nan_found=False,
        )
        assert int(mixed_idxs[0, 0].item()) == 0x3F3F3F3F
        ordered_clean = torch.sort(mixed_idxs[1:], dim=1).values
        assert torch.all(ordered_clean[:, 1:] != ordered_clean[:, :-1]).item()
        expected_clean = torch.topk(
            mixed[1:], 512, dim=1, sorted=True
        ).values
        selected_clean = torch.gather(mixed[1:], 1, mixed_idxs[1:])
        torch.testing.assert_close(
            torch.sort(selected_clean, dim=1, descending=True).values,
            expected_clean,
            rtol=0,
            atol=0,
        )
        mixed.normal_()
        _assert_bf16_persist_case(mixed, 512, torch.int64, True)

    if cap >= (3, 1):
        assert len(calls) == 34, calls


def _run_sort_output_fused_cases() -> None:
    offsets = torch.tensor([3, 7, 11, 13], dtype=torch.int32, device="musa")
    for dtype in (torch.bfloat16, torch.float32):
        x = torch.randn(4, 32768, dtype=dtype, device="musa")
        for topk in (512, 1024):
            expected = torch.topk(x, topk, dim=1, sorted=True).values
            for indices_type in (torch.int32, torch.int64):
                for return_value in (False, True):
                    vals, idxs = deep_select.topk(
                        x,
                        topk,
                        sorted_index=True,
                        output_idx_offset=offsets,
                        indices_type=indices_type,
                        return_value=return_value,
                        abort_when_nan_found=False,
                    )
                    assert torch.all(idxs[:, 1:] > idxs[:, :-1]).item()
                    unshifted = idxs.to(torch.int64) - offsets.to(
                        torch.int64
                    ).unsqueeze(1)
                    gathered = torch.gather(x, 1, unshifted)
                    torch.testing.assert_close(
                        torch.sort(gathered, dim=1, descending=True).values,
                        expected,
                        rtol=0,
                        atol=0,
                    )
                    if return_value:
                        torch.testing.assert_close(
                            vals, gathered, rtol=0, atol=0
                        )
                    else:
                        assert vals is None
        if dtype == torch.bfloat16:
            out = torch.empty(4, 512, dtype=torch.int32, device="musa")
            names = kk.bench(
                lambda: deep_select.topk(
                    x,
                    512,
                    sorted_index=True,
                    output_idx=out,
                    output_idx_offset=offsets,
                    indices_type=torch.int32,
                    return_value=False,
                    abort_when_nan_found=False,
                ),
                num_tests=2,
                flush_l2=False,
            ).get_kernel_names()
            assert any("sort_output_offset_kernel" in n for n in names), names

    # Regression test: sort_output_offset_kernel valid_count == 1 must only add offset on tid == 0.
    buf1 = torch.randn(2, 16, dtype=torch.float32, device="musa")
    x1 = buf1[:, :1]
    end1 = torch.tensor([5, 1], dtype=torch.int32, device="musa")
    offsets1 = torch.tensor([17, 23], dtype=torch.int32, device="musa")
    expected_head = offsets1.cpu()
    for _ in range(20):
        _, out1 = deep_select.topk(
            x1,
            512,
            end=end1,
            sorted_index=True,
            output_idx_offset=offsets1,
            idx_oob_fill_value=-1,
            indices_type=torch.int32,
            return_value=False,
            abort_when_nan_found=False,
        )
        out1_cpu = out1.cpu()
        assert torch.equal(out1_cpu[:, 0], expected_head), out1_cpu[:, :4]
        assert torch.all(out1_cpu[:, 1:] == -1).item(), out1_cpu[:, :4]


def _assert_raises_runtime_error(fn) -> None:
    try:
        fn()
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")


def _run_zero_batch_cases() -> None:
    empty_end = torch.empty(0, dtype=torch.int32, device="musa")
    empty_offset = torch.empty(0, dtype=torch.int32, device="musa")

    for dtype in (torch.bfloat16, torch.float32):
        modes = [
            (False, False, False, True),
            (False, True, True, False),
        ]
        if dtype == torch.float32:
            modes.append((True, False, True, True))

        for width in (32768, 131072):
            x = torch.empty(0, width, dtype=dtype, device="musa")
            for topk in (512, 2048, 8192, 16384):
                case_modes = (
                    [(False, False, False, True), (False, True, False, False)]
                    if topk > 8192
                    else modes
                )
                for indices_type in (torch.int32, torch.int64):
                    for end in (None, empty_end):
                        for offset in (None, empty_offset):
                            for (
                                sorted_value,
                                sorted_index,
                                return_value,
                                abort_nan,
                            ) in case_modes:
                                vals, idxs = deep_select.topk(
                                    x,
                                    topk,
                                    sorted=sorted_value,
                                    end=end,
                                    indices_type=indices_type,
                                    sorted_index=sorted_index,
                                    output_idx_offset=offset,
                                    return_value=return_value,
                                    abort_when_nan_found=abort_nan,
                                )
                                if return_value:
                                    assert vals is not None
                                    assert vals.shape == (0, topk)
                                    assert vals.dtype == dtype
                                    assert vals.device == x.device
                                else:
                                    assert vals is None
                                assert idxs.shape == (0, topk)
                                assert idxs.dtype == indices_type
                                assert idxs.device == x.device

                prealloc = torch.empty(0, topk, dtype=torch.int32, device="musa")
                vals, idxs = deep_select.topk(
                    x,
                    topk,
                    end=empty_end,
                    indices_type=torch.int32,
                    sorted_index=True,
                    output_idx=prealloc,
                    output_idx_offset=empty_offset,
                    return_value=False,
                    abort_when_nan_found=True,
                )
                assert vals is None
                assert idxs is prealloc

            # Verify graph capture/replay performs no host sync on batch_size == 0.
            gout = torch.empty(0, 512, dtype=torch.int32, device="musa")
            captured: list[tuple[torch.Tensor | None, torch.Tensor]] = []

            def run_zero_graph() -> None:
                captured.clear()
                deep_select.topk(
                    x,
                    512,
                    output_idx=gout,
                    indices_type=torch.int32,
                    return_value=False,
                    abort_when_nan_found=True,
                )
                captured.append(
                    deep_select.topk(
                        x,
                        2048,
                        end=empty_end,
                        indices_type=torch.int64,
                        sorted_index=True,
                        output_idx_offset=empty_offset,
                        return_value=True,
                        abort_when_nan_found=True,
                    )
                )
                if dtype == torch.float32:
                    captured.append(
                        deep_select.topk(
                            x,
                            512,
                            sorted=True,
                            end=empty_end,
                            indices_type=torch.int32,
                            output_idx_offset=empty_offset,
                            return_value=True,
                            abort_when_nan_found=True,
                        )
                    )

            capture_stream = torch.musa.Stream()
            with torch.musa.stream(capture_stream):
                run_zero_graph()
            capture_stream.synchronize()
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph, stream=capture_stream):
                run_zero_graph()
            for _ in range(2):
                graph.replay()
            torch.musa.synchronize()
            vals_2048, idxs_2048 = captured[0]
            assert vals_2048 is not None and vals_2048.shape == (0, 2048)
            assert idxs_2048.shape == (0, 2048) and idxs_2048.dtype == torch.int64
            if dtype == torch.float32:
                vals_512, idxs_512 = captured[1]
                assert vals_512 is not None and vals_512.shape == (0, 512)
                assert idxs_512.shape == (0, 512) and idxs_512.dtype == torch.int32

        # Input validation and 32B alignment checks still apply at batch_size == 0.
        bad_input = torch.empty(0, 32769, dtype=dtype, device="musa")
        _assert_raises_runtime_error(
            lambda: deep_select.topk(bad_input, 512, return_value=False)
        )
        valid_input = torch.empty(0, 32768, dtype=dtype, device="musa")
        bad_out = torch.empty(0, 513, dtype=torch.int32, device="musa")
        _assert_raises_runtime_error(
            lambda: deep_select.topk(
                valid_input,
                513,
                output_idx=bad_out,
                indices_type=torch.int32,
                return_value=False,
            )
        )
        bad_vec = torch.empty(1, dtype=torch.int32, device="musa")
        _assert_raises_runtime_error(
            lambda: deep_select.topk(
                valid_input, 512, end=bad_vec, return_value=False
            )
        )
        _assert_raises_runtime_error(
            lambda: deep_select.topk(
                valid_input, 512, output_idx_offset=bad_vec, return_value=False
            )
        )

    bf16_empty = torch.empty(0, 32768, dtype=torch.bfloat16, device="musa")
    _assert_raises_runtime_error(
        lambda: deep_select.topk(bf16_empty, 512, sorted=True, return_value=True)
    )
    fp32_empty = torch.empty(0, 32768, dtype=torch.float32, device="musa")
    _assert_raises_runtime_error(
        lambda: deep_select.topk(fp32_empty, 512, sorted=True, return_value=False)
    )


def _verify_exact_large_topk(
    x: torch.Tensor,
    topk: int,
    *,
    indices_type: torch.dtype,
    sorted_index: bool,
    sorted_value: bool,
    return_value: bool,
    end: torch.Tensor | None = None,
    output_idx_offset: torch.Tensor | None = None,
) -> None:
    vals, idxs = deep_select.topk(
        x,
        topk,
        sorted=sorted_value,
        end=end,
        indices_type=indices_type,
        sorted_index=sorted_index,
        output_idx_offset=output_idx_offset,
        idx_oob_fill_value=-1,
        value_oob_fill_value=float("-inf"),
        return_value=return_value,
        abort_when_nan_found=False,
    )
    x_cpu = x.detach().cpu().float()
    idx_cpu = idxs.detach().cpu().to(torch.int64)
    val_cpu = vals.detach().cpu().float() if return_value else None
    end_list = (
        end.detach().cpu().tolist()
        if end is not None
        else [x.shape[1]] * x.shape[0]
    )
    off_list = (
        output_idx_offset.detach().cpu().tolist()
        if output_idx_offset is not None
        else [0] * x.shape[0]
    )
    for row_i, raw_valid_len in enumerate(end_list):
        valid_len = max(0, min(raw_valid_len, x.shape[1]))
        sel_n = min(valid_len, topk)
        got_idx = idx_cpu[row_i, :sel_n] - off_list[row_i]
        if sel_n < topk:
            assert torch.all(idx_cpu[row_i, sel_n:] == -1).item()
            if val_cpu is not None:
                assert torch.all(
                    val_cpu[row_i, sel_n:] == float("-inf")
                ).item()
        if sel_n == 0:
            continue
        assert torch.all((got_idx >= 0) & (got_idx < valid_len)).item()
        assert torch.unique(got_idx).numel() == sel_n
        if sorted_index and sel_n > 1:
            assert torch.all(got_idx[1:] > got_idx[:-1]).item()
        got_vals = x_cpu[row_i, got_idx]
        ref_vals = torch.topk(
            x_cpu[row_i, :valid_len], sel_n, largest=True, sorted=True
        ).values
        torch.testing.assert_close(
            torch.sort(got_vals, descending=True).values,
            ref_vals,
            rtol=0,
            atol=0,
        )
        if sorted_value and sel_n > 1:
            assert torch.all(got_vals[:-1] >= got_vals[1:]).item()
        if val_cpu is not None:
            torch.testing.assert_close(
                val_cpu[row_i, :sel_n], got_vals, rtol=0, atol=0
            )


def _verify_large_kernel_attrs() -> None:
    attrs = musa_cpp._module().sort_large_kernel_attrs()
    expected = (
        [
            f"idx_{idx}_{val}"
            for idx in ("i32", "i64")
            for val in ("none", "bf16", "fp32")
        ]
        + [f"val_{idx}_fp32" for idx in ("i32", "i64")]
        + [
            f"bitset_{w}_{idx}"
            for w in ("32k", "64k", "128k", "256k")
            for idx in ("i32", "i64")
        ]
        + [
            f"fused_bitset_{w}_{idx}"
            for w in ("32k", "64k")
            for idx in ("i32", "i64")
        ]
    )
    assert len(expected) == 20
    assert len(attrs) == 20, f"expected 20 kernel attrs entries, got {len(attrs)}"
    for key in expected:
        assert key in attrs, f"missing kernel attrs entry: {key}"
    for name, info in attrs.items():
        assert info["numRegs"] > 0, f"{name} reported invalid numRegs={info['numRegs']}"
        assert info["localBytes"] == 0, f"{name} spilled {info['localBytes']} B"
        assert info["sharedBytes"] <= 49152, (
            f"{name} SMEM {info['sharedBytes']} B exceeds 48 KB budget"
        )


def _verify_large_bitset_dispatch_contract() -> None:
    x_64k = torch.randn(2, 65536, dtype=torch.float32, device="musa")
    x_128k = torch.randn(2, 131072, dtype=torch.float32, device="musa")

    def _probe(
        x: torch.Tensor,
        topk: int,
        *,
        sort_by_value: bool = False,
        sort_by_index: bool = True,
    ):
        out = torch.empty(2, topk, dtype=torch.int64, device="musa")
        val = (
            torch.empty(2, topk, dtype=torch.float32, device="musa")
            if sort_by_value
            else None
        )
        return musa_cpp.launch_topk_fp32(
            x,
            out,
            val,
            abort_when_nan_found=False,
            sort_by_value=sort_by_value,
            sort_by_index=sort_by_index,
        )

    assert _probe(x_64k, 512) == musa_cpp.KernelSortOrder.NONE
    assert _probe(x_64k, 2048) == musa_cpp.KernelSortOrder.NONE
    if torch.musa.get_device_capability() >= (3, 1):
        # Always ON on MP31+ for 2048 < topk <= 16384.
        assert _probe(x_64k, 2176) == musa_cpp.KernelSortOrder.INDEX
        assert _probe(x_64k, 8192) == musa_cpp.KernelSortOrder.INDEX
        assert _probe(x_64k, 16384) == musa_cpp.KernelSortOrder.INDEX
        # 128K uses standalone bitset epilogue so compact12 retains its 4096-candidate buffer.
        assert _probe(x_128k, 2176) == musa_cpp.KernelSortOrder.NONE
        assert _probe(x_128k, 8192) == musa_cpp.KernelSortOrder.NONE
        assert _probe(x_128k, 16384) == musa_cpp.KernelSortOrder.NONE
    assert _probe(x_64k, 512, sort_by_value=True, sort_by_index=False) == (
        musa_cpp.KernelSortOrder.VALUE
    )

    # Guard: index-sorted selector skips launch_sort_output_fused and only applies offset.
    x_small = torch.randn(2, 4096, dtype=torch.float32, device="musa")
    out_idx = torch.empty(2, 512, dtype=torch.int32, device="musa")
    offset = torch.tensor([10, 20], dtype=torch.int32, device="musa")
    with (
        unittest.mock.patch.object(
            deep_select_musa,
            "launch_topk_fp32",
            return_value=musa_cpp.KernelSortOrder.INDEX,
        ),
        unittest.mock.patch.object(
            deep_select_musa,
            "launch_sort_output_fused",
            side_effect=AssertionError("redundant sort_output_fused launch"),
        ),
        unittest.mock.patch.object(
            deep_select_musa, "launch_output_idx_offset"
        ) as offset_mock,
    ):
        deep_select_musa._launch_fast_path(
            x_small,
            out_idx,
            None,
            False,
            True,
            offset,
            False,
            None,
            -1,
            float("-inf"),
        )
        assert offset_mock.call_count == 1


def _verify_large_topk_edge_cases() -> None:
    for dtype in (torch.bfloat16, torch.float32):
        for indices_type in (torch.int32, torch.int64):
            for width in (32768, 65536, 131072, 262144):
                x = torch.randn(2, width, dtype=dtype, device="musa")
                offset = torch.tensor([7, 19], dtype=torch.int32, device="musa")
                for topk in (2048, 2176, 4096, 8192, 16384):
                    _verify_exact_large_topk(
                        x,
                        topk,
                        indices_type=indices_type,
                        sorted_index=True,
                        sorted_value=False,
                        return_value=False,
                        output_idx_offset=offset,
                    )

    # Candidate overflow ties, non-16-aligned width, unaligned row ptr, and NaN + offset.
    ties_64k = torch.randint(0, 4, (2, 65536), device="musa").to(torch.float32)
    for edge_k in (8192, 16384):
        _verify_exact_large_topk(
            ties_64k,
            edge_k,
            indices_type=torch.int64,
            sorted_index=True,
            sorted_value=False,
            return_value=False,
        )
    buf = torch.randn(2, 32768 + 8, dtype=torch.float32, device="musa")
    _verify_exact_large_topk(
        buf[:, :32773],
        8192,
        indices_type=torch.int32,
        sorted_index=True,
        sorted_value=False,
        return_value=False,
    )
    _verify_exact_large_topk(
        buf[:, 1:32769],
        8192,
        indices_type=torch.int64,
        sorted_index=True,
        sorted_value=False,
        return_value=False,
    )
    nan_x = torch.randn(2, 65536, dtype=torch.float32, device="musa")
    nan_x[1, 12345] = float("nan")
    offset = torch.tensor([11, 23], dtype=torch.int32, device="musa")
    for edge_k in (8192, 16384):
        _, nan_idx = deep_select.topk(
            nan_x,
            edge_k,
            indices_type=torch.int64,
            sorted_index=True,
            output_idx_offset=offset,
            return_value=False,
            abort_when_nan_found=False,
        )
        assert int(nan_idx[1, 0].item()) == 0x3F3F3F3F
        row0 = nan_idx[0].cpu() - 11
        assert torch.all(row0[1:] > row0[:-1]).item()


def _verify_large_topk_musagraph_case(width: int, topk: int) -> None:
    aligned_stride = (width + 15) & ~15
    g_buf = torch.randn(2, aligned_stride, dtype=torch.float32, device="musa")
    g_in = g_buf[:, :width]
    g_end = torch.tensor(
        [width // 2, width - 128], dtype=torch.int32, device="musa"
    )
    g_out = torch.empty(2, topk, dtype=torch.int32, device="musa")

    def _run_graph() -> None:
        deep_select.topk(
            g_in,
            topk,
            end=g_end,
            indices_type=torch.int32,
            sorted_index=True,
            output_idx=g_out,
            idx_oob_fill_value=-1,
            return_value=False,
            abort_when_nan_found=False,
        )

    capture_stream = torch.musa.Stream()
    with torch.musa.stream(capture_stream):
        _run_graph()
    capture_stream.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph, stream=capture_stream):
        _run_graph()

    g_in.copy_(torch.randn(2, width, dtype=torch.float32, device="musa"))
    g_end.copy_(
        torch.tensor([5000, width - 1024], dtype=torch.int32, device="musa")
    )
    graph.replay()
    torch.musa.synchronize()
    graph_out = g_out.clone()
    _, eager_out = deep_select.topk(
        g_in,
        topk,
        end=g_end,
        indices_type=torch.int32,
        sorted_index=True,
        idx_oob_fill_value=-1,
        return_value=False,
        abort_when_nan_found=False,
    )
    assert torch.equal(graph_out, eager_out)


def _verify_topk_native_supported_table() -> None:
    expected = (
        # (topk, width, return_value, sorted_value, sorted_index, supports_bitset, want)
        (0, 65536, False, False, False, True, False),
        (-1, 65536, False, False, False, True, False),
        (16385, 65536, False, False, False, True, False),
        (1, 65536, True, True, False, False, True),
        (4096, 524288, True, False, True, False, True),
        (8192, 524288, True, False, True, False, True),
        (8192, 524288, True, True, False, True, True),
        (8193, 262145, True, False, False, False, True),
        (12288, 262144, False, False, False, False, True),
        (16384, 262145, True, False, False, True, True),
        (8193, 65536, True, True, False, True, False),
        (16384, 65536, True, True, False, False, False),
        (8193, 262144, False, False, True, True, True),
        (12288, 262144, False, False, True, True, True),
        (16384, 262144, False, False, True, True, True),
        (8193, 262144, False, False, True, False, False),
        (12288, 262144, False, False, True, False, False),
        (16384, 262144, False, False, True, False, False),
        (12288, 262145, False, False, True, True, False),
        (16384, 262145, False, False, True, True, False),
        (12288, 65536, True, False, True, True, False),
        (16384, 65536, True, False, True, True, False),
    )
    for case in expected:
        topk, width, rv, sv, si, supports_bitset, want = case
        got = musa_cpp.topk_native_supported(
            topk, width, rv, sv, si, supports_bitset
        )
        assert got is want, f"topk_native_supported{case[:-1]}={got}, want {want}"


def _run_topk_large_extension_cases() -> None:
    _verify_large_kernel_attrs()
    _verify_large_bitset_dispatch_contract()
    _verify_topk_native_supported_table()

    probe = torch.randn(1, 16384, dtype=torch.float32, device="musa")
    _assert_raises_runtime_error(
        lambda: deep_select.topk(probe, 16385, return_value=False)
    )

    for dtype in (torch.bfloat16, torch.float32):
        for indices_type in (torch.int32, torch.int64):
            # width < 32K with variable end (covers bitset_32k and regular sort paths).
            for width in (8192, 16384):
                x_lt32k = torch.randn(4, width, dtype=dtype, device="musa")
                var_end = torch.tensor(
                    [0, 1024, 6000, width], dtype=torch.int32, device="musa"
                )
                for topk in (2048, 2176, 4096, 8192):
                    for return_value in (False, True):
                        _verify_exact_large_topk(
                            x_lt32k,
                            topk,
                            indices_type=indices_type,
                            sorted_index=True,
                            sorted_value=False,
                            return_value=return_value,
                            end=var_end,
                        )
                    if dtype == torch.float32 and width == 16384:
                        _verify_exact_large_topk(
                            x_lt32k,
                            topk,
                            indices_type=indices_type,
                            sorted_index=False,
                            sorted_value=True,
                            return_value=True,
                            end=var_end,
                        )

            ties = torch.randint(0, 4, (2, 32768), device="musa").to(dtype)
            _verify_exact_large_topk(
                ties,
                8192,
                indices_type=indices_type,
                sorted_index=True,
                sorted_value=False,
                return_value=True,
            )
            if dtype == torch.float32:
                _verify_exact_large_topk(
                    ties,
                    8192,
                    indices_type=indices_type,
                    sorted_index=False,
                    sorted_value=True,
                    return_value=True,
                )

            short_row = torch.randn(2, 4096, dtype=dtype, device="musa")
            _verify_exact_large_topk(
                short_row,
                8192,
                indices_type=indices_type,
                sorted_index=True,
                sorted_value=False,
                return_value=True,
            )

    # k=16384 unsorted native + Python fallback paths.
    x_32k = torch.randn(2, 32768, dtype=torch.float32, device="musa")
    for return_value in (False, True):
        _verify_exact_large_topk(
            x_32k,
            16384,
            indices_type=torch.int64,
            sorted_index=False,
            sorted_value=False,
            return_value=return_value,
        )
    _verify_exact_large_topk(
        x_32k,
        16384,
        indices_type=torch.int64,
        sorted_index=False,
        sorted_value=True,
        return_value=True,
    )
    _verify_exact_large_topk(
        x_32k,
        16384,
        indices_type=torch.int64,
        sorted_index=True,
        sorted_value=False,
        return_value=True,
    )
    x_over_256k = torch.randn(1, 262176, dtype=torch.float32, device="musa")
    _verify_exact_large_topk(
        x_over_256k,
        16384,
        indices_type=torch.int64,
        sorted_index=True,
        sorted_value=False,
        return_value=False,
    )

    _verify_large_topk_edge_cases()

    # Ties plateau and localized adversarial burst at 32K/128K/256K (incl. r=1 256K radix fallback).
    for dtype in (torch.bfloat16, torch.float32):
        for rows, width, topk in (
            (4, 32768, 8192),
            (4, 131072, 2049),
            (4, 262144, 8192),
            (1, 262144, 8192),
        ):
            ties = torch.randn(rows, width, dtype=dtype, device="musa")
            ties[:, : min(width, topk + 2000)] = 4.0
            for indices_type in (torch.int32, torch.int64):
                _verify_exact_large_topk(
                    ties,
                    topk,
                    indices_type=indices_type,
                    sorted_index=True,
                    sorted_value=False,
                    return_value=False,
                )
            adv = torch.randn(rows, width, dtype=dtype, device="musa")
            burst = min(width, topk + 1000)
            adv[:, :burst] = (
                5.0
                + 0.01 * torch.randn(rows, burst, dtype=torch.float32, device="musa")
            ).to(dtype)
            _verify_exact_large_topk(
                adv,
                topk,
                indices_type=torch.int32,
                sorted_index=True,
                sorted_value=False,
                return_value=False,
            )

    # Variable end on width=262144 (r=1 hits radix fallback; r=2 hits standalone bitset).
    for dtype in (torch.bfloat16, torch.float32):
        for rows, var_end in (
            (1, torch.tensor([6000], dtype=torch.int32, device="musa")),
            (2, torch.tensor([6000, 200000], dtype=torch.int32, device="musa")),
        ):
            x_256k = torch.randn(rows, 262144, dtype=dtype, device="musa")
            for indices_type in (torch.int32, torch.int64):
                _verify_exact_large_topk(
                    x_256k,
                    8192,
                    indices_type=indices_type,
                    sorted_index=True,
                    sorted_value=False,
                    return_value=False,
                    end=var_end,
                )

    # Non-bitset large-sort coverage on MP31 via width=262148 (> kBitsetMaxWidth):
    # exercises sort_output_kernel (2048 < k <= 4096) and radix_sort_large_index_output_kernel (4096 < k <= 8192).
    non_bitset_width = 262148
    non_bitset_stride = (non_bitset_width + 15) & ~15
    end_262148_var = torch.tensor([5000, non_bitset_width], dtype=torch.int32, device="musa")
    end_262148_over = torch.tensor([300000, 262152], dtype=torch.int32, device="musa")
    for dtype in (torch.bfloat16, torch.float32):
        buf_non_bitset = torch.randn(2, non_bitset_stride, dtype=dtype, device="musa")
        x_non_bitset = buf_non_bitset[:, :non_bitset_width]
        for indices_type in (torch.int32, torch.int64):
            for topk in (4096, 8192):
                for end_t in (None, end_262148_var, end_262148_over):
                    _verify_exact_large_topk(
                        x_non_bitset,
                        topk,
                        indices_type=indices_type,
                        sorted_index=True,
                        sorted_value=False,
                        return_value=False,
                        end=end_t,
                    )

    # end > width (including full_length < topk) must clamp before sorting/offsetting.
    end_over = torch.tensor([5000], dtype=torch.int32, device="musa")
    end_neg = torch.tensor([-5], dtype=torch.int32, device="musa")
    offset_over = torch.tensor([17], dtype=torch.int32, device="musa")
    for dtype in (torch.bfloat16, torch.float32):
        x_short = torch.randn(1, 4096, dtype=dtype, device="musa")
        buf_1000 = torch.randn(1, 1008, dtype=dtype, device="musa")
        x_1000 = buf_1000[:, :1000]
        x_2048 = torch.randn(1, 2048, dtype=dtype, device="musa")
        x_256 = torch.randn(1, 256, dtype=dtype, device="musa")
        for indices_type in (torch.int32, torch.int64):
            for return_value in (False, True):
                _verify_exact_large_topk(
                    x_short,
                    8192,
                    indices_type=indices_type,
                    sorted_index=True,
                    sorted_value=False,
                    return_value=return_value,
                    end=end_over,
                )
            # Legacy sort_output_kernel (topk <= 4096, return_value=True).
            _verify_exact_large_topk(
                x_1000,
                2048,
                indices_type=indices_type,
                sorted_index=True,
                sorted_value=False,
                return_value=True,
                end=end_over,
            )
            # Legacy fused offset (sort_output_offset_kernel) and output_idx_offset_kernel.
            # OOB fill positions [width..topk-1] must remain exact -1 (not -1 + offset).
            for x_off, k_off in ((x_256, 512), (x_short, 8192), (x_short, 16384)):
                _verify_exact_large_topk(
                    x_off,
                    k_off,
                    indices_type=indices_type,
                    sorted_index=True,
                    sorted_value=False,
                    return_value=False,
                    end=end_over,
                    output_idx_offset=offset_over,
                )
            if dtype == torch.float32:
                # sort_value_output_bucket_kernel (topk=1024), radix_sort_packed_value_output_kernel
                # (topk=2048/4096), and sort_output_large_value_kernel (topk=8192).
                for x_val, k_val in (
                    (x_1000, 1024),
                    (x_1000, 2048),
                    (x_2048, 4096),
                    (x_short, 8192),
                ):
                    _verify_exact_large_topk(
                        x_val,
                        k_val,
                        indices_type=indices_type,
                        sorted_index=False,
                        sorted_value=True,
                        return_value=True,
                        end=end_over,
                    )
        # Python _fallback_topk (topk=12288 > 8192 with return_value=True and sorted_index/sorted_value):
        # clamp end > width and end < 0.
        fb_modes = (
            ((False, True), (True, False))
            if dtype == torch.float32
            else ((False, True),)
        )
        with unittest.mock.patch.object(
            deep_select_musa,
            "_fallback_topk",
            wraps=deep_select_musa._fallback_topk,
        ) as fb_mock:
            for end_fb in (end_over, end_neg):
                for sorted_value, sorted_index in fb_modes:
                    _verify_exact_large_topk(
                        x_short,
                        12288,
                        indices_type=torch.int32,
                        sorted_index=sorted_index,
                        sorted_value=sorted_value,
                        return_value=True,
                        end=end_fb,
                    )
            assert fb_mock.call_count == 2 * len(fb_modes)

    # Mocked pre-MP31 (2, 2) capability isolation: topk > 8192 sorted_index falls back to
    # Python _fallback_topk. Note: C++ is_mp31_or_newer_device() is unchanged by the Python mock,
    # so the k in (4096, 8192) calls below only verify Python dispatch; non-bitset large-sort
    # kernels are covered on MP31+ above via width=262148.
    orig_module = musa_cpp._module(torch.device("musa"))
    with (
        unittest.mock.patch.object(
            musa_cpp, "_device_capability", return_value=(2, 2)
        ),
        unittest.mock.patch.object(
            musa_cpp, "_module", return_value=orig_module
        ),
    ):
        for dtype in (torch.bfloat16, torch.float32):
            x_legacy = torch.randn(2, 65536, dtype=dtype, device="musa")
            out_12k = torch.empty(2, 12288, dtype=torch.int32, device="musa")
            assert not deep_select_musa._can_use_fast_path(
                x_legacy, 12288, None, False, True, out_12k, None, False, False
            )
            with unittest.mock.patch.object(
                deep_select_musa,
                "_fallback_topk",
                wraps=deep_select_musa._fallback_topk,
            ) as fb_mock:
                _verify_exact_large_topk(
                    x_legacy,
                    12288,
                    indices_type=torch.int32,
                    sorted_index=True,
                    sorted_value=False,
                    return_value=False,
                )
                assert fb_mock.call_count == 1
            for k in (4096, 8192):
                _verify_exact_large_topk(
                    x_legacy,
                    k,
                    indices_type=torch.int32,
                    sorted_index=True,
                    sorted_value=False,
                    return_value=False,
                )

    # Mocked MP32 (3, 2) capability: topk=12288 indices-only sorted_index stays on fast path.
    with (
        unittest.mock.patch.object(
            musa_cpp, "_device_capability", return_value=(3, 2)
        ),
        unittest.mock.patch.object(
            musa_cpp, "_module", return_value=orig_module
        ),
    ):
        for dtype in (torch.bfloat16, torch.float32):
            x_mp32 = torch.randn(2, 65536, dtype=dtype, device="musa")
            out_12k = torch.empty(2, 12288, dtype=torch.int32, device="musa")
            assert deep_select_musa._can_use_fast_path(
                x_mp32, 12288, None, False, True, out_12k, None, False, False
            )
            if torch.musa.get_device_capability() >= (3, 1):
                with unittest.mock.patch.object(
                    deep_select_musa,
                    "_fallback_topk",
                    wraps=deep_select_musa._fallback_topk,
                ) as fb_mock:
                    _verify_exact_large_topk(
                        x_mp32,
                        12288,
                        indices_type=torch.int32,
                        sorted_index=True,
                        sorted_value=False,
                        return_value=False,
                    )
                    assert fb_mock.call_count == 0

    # Boundary shapes: topk=2049, widths around 128K/256K, BF16 unsorted 16384.
    for dtype in (torch.bfloat16, torch.float32):
        x_64k = torch.randn(2, 65536, dtype=dtype, device="musa")
        for indices_type in (torch.int32, torch.int64):
            _verify_exact_large_topk(
                x_64k,
                2049,
                indices_type=indices_type,
                sorted_index=True,
                sorted_value=False,
                return_value=False,
            )
        for width in (131073, 262144, 262145):
            aligned_stride = (width + 15) & ~15
            buf = torch.randn(2, aligned_stride, dtype=dtype, device="musa")
            x_w = buf[:, :width]
            for topk in (8192, 16384):
                _verify_exact_large_topk(
                    x_w,
                    topk,
                    indices_type=torch.int32,
                    sorted_index=True,
                    sorted_value=False,
                    return_value=False,
                )
    bf16_32k = torch.randn(2, 32768, dtype=torch.bfloat16, device="musa")
    for indices_type in (torch.int32, torch.int64):
        for return_value in (False, True):
            _verify_exact_large_topk(
                bf16_32k,
                16384,
                indices_type=indices_type,
                sorted_index=False,
                sorted_value=False,
                return_value=return_value,
            )

    _verify_large_topk_musagraph_case(32768, 8192)
    _verify_large_topk_musagraph_case(262148, 4096)
    _verify_large_topk_musagraph_case(262148, 8192)
    if torch.musa.get_device_capability() >= (3, 1):
        _verify_large_topk_musagraph_case(65536, 16384)
        _verify_large_topk_musagraph_case(200000, 16384)


def _verify_aot_op_case(
    name: str,
    x: torch.Tensor,
    topk: int,
    *,
    indices_type: torch.dtype = torch.int32,
    sorted_index: bool = False,
    sorted_value: bool = False,
    return_value: bool = False,
    end: torch.Tensor | None = None,
    output_idx_offset: torch.Tensor | None = None,
    idx_oob_fill_value: int = -1,
    value_oob_fill_value: float = float("-inf"),
    expect_error: bool = False,
) -> None:
    rows, width = x.shape
    out_align = 32 // indices_type.itemsize
    out_stride = (topk + out_align - 1) // out_align * out_align
    out_idx = torch.full(
        (rows, out_stride), -777, dtype=indices_type, device=x.device
    )[:, :topk]
    out_val = None
    if return_value:
        val_align = 32 // x.element_size()
        val_stride = (topk + val_align - 1) // val_align * val_align
        out_val = torch.full(
            (rows, val_stride), -999.0, dtype=x.dtype, device=x.device
        )[:, :topk]

    def call() -> None:
        torch.ops.deep_select.topk(
            x,
            topk,
            None,
            end,
            sorted_value,
            sorted_index,
            out_val,
            out_idx,
            output_idx_offset,
            idx_oob_fill_value,
            value_oob_fill_value,
            return_value,
            False,
        )

    if expect_error:
        _assert_raises_runtime_error(call)
        return
    call()
    if rows == 0:
        return

    x_cpu = x.float().cpu()
    idx_cpu = out_idx.cpu()
    val_cpu = out_val.float().cpu() if out_val is not None else None
    ends_cpu = (
        end.cpu().tolist() if end is not None else [width] * rows
    )
    offsets_cpu = (
        output_idx_offset.cpu().tolist()
        if output_idx_offset is not None
        else [0] * rows
    )
    for r in range(rows):
        valid_len = max(0, min(int(ends_cpu[r]), width))
        sel = min(valid_len, topk)
        got_idx = idx_cpu[r, :sel].to(torch.int64)
        oob_idx = idx_cpu[r, sel:]
        if oob_idx.numel() > 0:
            assert torch.all(oob_idx == idx_oob_fill_value).item(), (
                f"{name} row {r}: OOB index fill mismatch"
            )
        if sel == 0:
            continue
        raw_idx = got_idx - offsets_cpu[r]
        assert int(raw_idx.min().item()) >= 0 and int(raw_idx.max().item()) < valid_len, (
            f"{name} row {r}: index out of [0, {valid_len})"
        )
        sorted_raw = torch.sort(raw_idx).values
        assert torch.all(sorted_raw[1:] > sorted_raw[:-1]).item(), (
            f"{name} row {r}: duplicate indices"
        )
        if sorted_index:
            assert torch.all(raw_idx[1:] > raw_idx[:-1]).item(), (
                f"{name} row {r}: indices not strictly ascending"
            )
        ref_vals = torch.topk(x_cpu[r, :valid_len], sel, sorted=True).values
        got_from_x = torch.sort(x_cpu[r, raw_idx], descending=True).values
        torch.testing.assert_close(got_from_x, ref_vals, rtol=0, atol=0)
        if val_cpu is not None:
            got_vals = torch.sort(val_cpu[r, :sel], descending=True).values
            torch.testing.assert_close(got_vals, ref_vals, rtol=0, atol=0)
            oob_val = val_cpu[r, sel:]
            if oob_val.numel() > 0:
                assert torch.all(oob_val == value_oob_fill_value).item(), (
                    f"{name} row {r}: OOB value fill mismatch"
                )


def _run_aot_op_smoke_cases(*, require_op: bool = False) -> None:
    try:
        # Load the AOT extension explicitly without triggering JIT fallback so
        # TORCH_LIBRARY registration runs under --aot-only.
        importlib.import_module("deep_select.deep_select_musa_cpp")
    except ImportError:
        pass
    if not (
        hasattr(torch.ops, "deep_select")
        and hasattr(torch.ops.deep_select, "topk")
    ):
        if require_op:
            raise RuntimeError(
                "torch.ops.deep_select.topk is not registered; build with "
                "DEEP_SELECT_INCLUDE_MUSA_API=1"
            )
        print("Skipping AOT op smoke (torch.ops.deep_select.topk not loaded)")
        return

    supports_bitset = torch.musa.get_device_capability() >= (3, 1)
    torch.manual_seed(2026)

    # 1-3: end > width (i32, i64, return_value=True)
    x_ew = torch.randn(2, 4096, dtype=torch.float32, device="musa")
    end_ew = torch.tensor([5120, 1024], dtype=torch.int32, device="musa")
    _verify_aot_op_case(
        "end_gt_width_i32", x_ew, 4096,
        indices_type=torch.int32, sorted_index=True, end=end_ew,
    )
    _verify_aot_op_case(
        "end_gt_width_i64", x_ew, 4096,
        indices_type=torch.int64, sorted_index=True, end=end_ew,
    )
    _verify_aot_op_case(
        "end_gt_width_ret_val", x_ew, 4096,
        indices_type=torch.int32, sorted_index=True, return_value=True,
        end=end_ew,
    )

    # 4: fp32_fused_4096
    x_64k_f = torch.randn(2, 65536, dtype=torch.float32, device="musa")
    _verify_aot_op_case("fp32_fused_4096", x_64k_f, 4096, sorted_index=True)

    # 5: fp32_standalone_128k
    x_128k_f = torch.randn(2, 131072, dtype=torch.float32, device="musa")
    _verify_aot_op_case(
        "fp32_standalone_128k", x_128k_f, 8192, sorted_index=True
    )

    # 6-7: fp32/bf16 auto_12288
    _verify_aot_op_case(
        "fp32_auto_12288", x_64k_f, 12288,
        sorted_index=True, expect_error=not supports_bitset,
    )
    x_64k_b = torch.randn(2, 65536, dtype=torch.bfloat16, device="musa")
    _verify_aot_op_case(
        "bf16_auto_12288", x_64k_b, 12288,
        sorted_index=True, expect_error=not supports_bitset,
    )

    # 8: bf16_unsorted_16384
    x_32k_b = torch.randn(2, 32768, dtype=torch.bfloat16, device="musa")
    _verify_aot_op_case(
        "bf16_unsorted_16384", x_32k_b, 16384, sorted_index=False
    )

    # 9: t0_16384 (T=0 empty batch at topk=16384)
    x_t0 = torch.empty(0, 32768, dtype=torch.float32, device="musa")
    _verify_aot_op_case(
        "t0_16384", x_t0, 16384,
        sorted_index=True, expect_error=not supports_bitset,
    )

    # 10: reject_w262145
    x_262k_buf = torch.randn(1, 262152, dtype=torch.float32, device="musa")
    x_262145 = x_262k_buf[:, :262145]
    _verify_aot_op_case(
        "reject_w262145", x_262145, 12288,
        sorted_index=True, expect_error=True,
    )

    # 11: reject_ret_val_gt8k
    _verify_aot_op_case(
        "reject_ret_val_gt8k", x_64k_f, 12288,
        sorted_index=True, return_value=True, expect_error=True,
    )

    # 12: end > width + output_idx_offset preserving -1 OOB fills & end=0
    x_off = torch.randn(3, 4096, dtype=torch.float32, device="musa")
    end_off = torch.tensor([0, 2000, 5000], dtype=torch.int32, device="musa")
    idx_off = torch.tensor([10, 20, 30], dtype=torch.int32, device="musa")
    _verify_aot_op_case(
        "end_gt_width_offset_oob_and_end0", x_off, 8192,
        indices_type=torch.int32, sorted_index=True,
        end=end_off, output_idx_offset=idx_off, idx_oob_fill_value=-1,
    )

    # 13: AOT per-row begin + end + output_idx_offset (FP32 & BF16)
    for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        x_b = torch.randn(4, 16384, dtype=dt, device="musa")
        beg_b = torch.tensor([0, 3, 17, 4099], dtype=torch.int32, device="musa")
        end_b = torch.tensor([500, 4099, 10000, 16384], dtype=torch.int32, device="musa")
        out_b = torch.empty((4, 512), dtype=torch.int32, device="musa")
        torch.ops.deep_select.topk(
            x_b, 512, beg_b, end_b, False, True, None, out_b, beg_b,
            -1, float("-inf"), False, False,
        )
        torch.musa.synchronize()
        xc, oc = x_b.cpu(), out_b.cpu()
        for r in range(4):
            b_i, e_i = int(beg_b[r].item()), int(end_b[r].item())
            valid = min(512, max(0, e_i - b_i))
            assert (oc[r, valid:] == -1).all(), f"aot_begin_{dt_name} row {r}: pad mismatch"
            got_idx = oc[r, :valid]
            assert torch.equal(got_idx, got_idx.sort().values), f"aot_begin_{dt_name} row {r}: unsorted"
            got_v = xc[r, got_idx.long()].sort(descending=True).values
            ref_v = torch.topk(xc[r, b_i:e_i], valid, sorted=True).values
            torch.testing.assert_close(got_v, ref_v, rtol=0, atol=0)
    print("AOT op smoke passed (13/13)")


def _run_capability_dispatch_cases() -> None:
    for sm_count in (36, 40, 46, 48, 56):
        for rows, width in (
            (1, 16384),
            (1, 131072),
            (1, 1048576),
            (2, 65536),
            (2, 262144),
            (4, 262144),
            (6, 131072),
            (6, 262144),
            (8, 262144),
        ):
            parts = musa_cpp._persist_parts(
                rows, width, sm_count, sm_count, (3, 1)
            )
            assert parts is not None and parts >= 2, (sm_count, rows, width, parts)
            assert rows * parts <= sm_count, (sm_count, rows, width, parts)
        for rows, width in ((1, 8192), (2, 8192), (6, 16384), (6, 32768)):
            assert (
                musa_cpp._persist_parts(
                    rows, width, sm_count, sm_count, (3, 1)
                )
                is None
            )

        sm_budget = musa_cpp._persist_sm_budget(sm_count)
        for rows, width in (
            (1, 131072),
            (1, 1048576),
            (2, 524288),
            (4, 524288),
            (6, 524288),
        ):
            for max_res in (sm_count, 2 * sm_count):
                parts = musa_cpp._persist_parts(
                    rows, width, max_res, sm_count, (3, 2)
                )
                assert parts is not None and parts >= 2, (
                    sm_count,
                    max_res,
                    rows,
                    width,
                    parts,
                )
                assert rows * parts < max_res, (
                    sm_count,
                    max_res,
                    rows,
                    width,
                    parts,
                )
                assert rows * parts <= sm_budget, (
                    sm_count,
                    max_res,
                    rows,
                    width,
                    parts,
                )
        for rows, width in (
            (1, 16384),
            (2, 65536),
            (2, 262144),
            (6, 16384),
            (6, 131072),
            (6, 262144),
        ):
            assert (
                musa_cpp._persist_parts(
                    rows, width, sm_count, sm_count, (3, 2)
                )
                is None
            )
        for max_res in (sm_count, 2 * sm_count):
            if sm_budget // 6 < 8:
                assert (
                    musa_cpp._persist_parts(
                        6, 1048576, max_res, sm_count, (3, 2)
                    )
                    is None
                )
            if sm_budget // 8 <= 4:
                assert (
                    musa_cpp._persist_parts(
                        8, 524288, max_res, sm_count, (3, 2)
                    )
                    is None
                )

        capped = musa_cpp._persist_parts(6, 262144, 24, sm_count, (3, 1))
        assert capped == 4 and 6 * capped <= 24, (sm_count, capped)

        for rows in (1, 2, 6, 8, 16):
            for topk in (128, 512, 1024, 2048):
                ts_parts = musa_cpp._two_stage_parts(rows, topk, sm_count)
                assert 1 <= ts_parts <= 16, (sm_count, rows, topk, ts_parts)
                if rows > 8 and 512 < topk <= 1024:
                    assert ts_parts <= 8, (sm_count, rows, topk, ts_parts)

        for width in (262144, 1048576):
            for rows in (1, 2, 6, 8):
                mc_parts = musa_cpp._multi_cta_parts(width, sm_count, rows)
                assert 2 <= mc_parts <= 64, (sm_count, width, rows, mc_parts)

    assert musa_cpp._multi_cta_parts(1048576, 1) == 1
    assert musa_cpp._persist_parts(6, 524288, 46, 46, (3, 2)) == 6
    assert musa_cpp._persist_parts(6, 524288, 92, 46, (3, 2)) == 6
    assert musa_cpp._persist_parts(8, 524288, 38, 38, (3, 2)) is None
    assert musa_cpp._persist_parts(6, 1048576, 38, 38, (3, 2)) is None
    assert musa_cpp._persist_parts(8, 524288, 76, 38, (3, 2)) is None
    assert musa_cpp._persist_parts(6, 1048576, 76, 38, (3, 2)) is None
    assert musa_cpp._persist_parts(4, 524288, 76, 38, (3, 2)) == 8
    assert musa_cpp._persist_parts(6, 262144, 48, 48, (3, 1)) == 8
    assert musa_cpp._persist_parts(6, 262144, 36, 36, (3, 1)) == 6
    assert musa_cpp._persist_parts(2, 65536, 56, 56, (3, 1)) == 16
    assert musa_cpp._persist_parts(1, 1048576, 56, 56, (3, 1)) == 32
    assert musa_cpp._persist_parts(2, 524288, 36, 36, (3, 2)) == 15
    assert musa_cpp._persist_parts(1, 131072, 76, 38, (3, 2)) == 33
    assert musa_cpp._persist_parts(2, 524288, 76, 38, (3, 2)) == 16
    assert musa_cpp._multi_cta_parts(1048576, 46, 1) == 64
    assert musa_cpp._multi_cta_parts(1048576, 38, 1) == 64
    assert musa_cpp._multi_cta_parts(1048576, 38, 2) == 64
    assert musa_cpp._multi_cta_parts(1048576, 38, 8) == 38
    assert musa_cpp._multi_cta_parts(262144, 38, 6) == 32
    assert musa_cpp._multi_cta_parts(1048576, 56, 6) == 48
    assert musa_cpp._multi_cta_parts(1048576, 56, 1, (3, 1)) == 48
    assert musa_cpp._multi_cta_parts(262144, 56, 1, (3, 1)) == 32
    assert musa_cpp._two_stage_parts(16, 512, 48, (3, 1)) == 16
    assert musa_cpp._two_stage_parts(16, 1024, 48, (3, 1)) == 8

    for rows, width, topk in (
        (1, 131072, 512),
        (2, 65536, 512),
        (2, 524288, 512),
        (6, 524288, 512),
    ):
        x = torch.randn(rows, width, dtype=torch.bfloat16, device="musa")
        out = torch.empty(rows, topk, dtype=torch.int32, device="musa")
        for _ in range(3):
            x.normal_()
            ret_v, ret_i = deep_select.topk(
                x,
                topk,
                output_idx=out,
                indices_type=torch.int32,
                return_value=True,
                abort_when_nan_found=False,
            )
            torch.musa.synchronize()
            expected = torch.topk(x, topk, dim=1, sorted=True).values
            selected = torch.gather(x, 1, ret_i.to(torch.int64))
            torch.testing.assert_close(
                torch.sort(selected, dim=1, descending=True).values,
                expected,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                torch.sort(ret_v, dim=1, descending=True).values,
                expected,
                rtol=0,
                atol=0,
            )

        # Inject a NaN row, verify sentinel, then verify clean subsequent call.
        x[0, 13] = float("nan")
        _, nan_i = deep_select.topk(
            x,
            topk,
            output_idx=out,
            indices_type=torch.int32,
            return_value=False,
            abort_when_nan_found=False,
        )
        torch.musa.synchronize()
        assert int(nan_i[0, 0].item()) == 0x3F3F3F3F
        x.normal_()
        _, clean_i = deep_select.topk(
            x,
            topk,
            output_idx=out,
            indices_type=torch.int32,
            return_value=False,
            abort_when_nan_found=False,
        )
        torch.musa.synchronize()
        expected = torch.topk(x, topk, dim=1, sorted=True).values
        selected = torch.gather(x, 1, clean_i.to(torch.int64))
        torch.testing.assert_close(
            torch.sort(selected, dim=1, descending=True).values,
            expected,
            rtol=0,
            atol=0,
        )
        del x, out


def _run_mp32_generalized_sample_survivor_cases() -> None:
    attrs = musa_cpp._module().fp32_kernel_attrs()
    for prefix, max_smem in (
        ("sg256_k512", 32768),
        ("sg512_k512", 65536),
        ("sg1024_k512", 131072),
        ("sg512_k2048", 65536),
        ("sg1024_k2048", 131072),
        ("bsg256_k512", 32768),
        ("bsg512_k512", 65536),
        ("bsg1024_k512", 131072),
        ("bsg512_k2048", 65536),
        ("bsg1024_k2048", 131072),
        ("r10_128_1k", 32768),
        ("r10_256_4k", 65536),
        ("r10_256_l2", 32768),
        ("r10_1024_1k", 32768),
        ("r10_1024_2k", 32768),
        ("r10_1024_4k", 65536),
        ("r10_1024_8k", 65536),
    ):
        assert attrs[f"{prefix}_localBytes"] == 0, (prefix, attrs)
        assert attrs[f"{prefix}_sharedBytes"] <= max_smem, (prefix, attrs)

    if torch.musa.get_device_capability() < (3, 2):
        print("skip: MP32 sample-survivor gen kernels not dispatched")
        return

    # Confirm the generalized MP32 sample-survivor kernels actually execute.
    for dtype, expected_kernel in (
        (torch.float32, "deepselect::topk_fp32_sample_survivor_gen_kernel"),
        (torch.bfloat16, "deepselect::topk_bf16_sample_survivor_gen_kernel"),
    ):
        probe_x = torch.randn((16, 65536), dtype=dtype, device="musa")
        probe_end = torch.full((16,), 65536, dtype=torch.int32, device="musa")
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.MUSA]
        ) as prof:
            deep_select.topk(
                probe_x,
                2048,
                end=probe_end,
                indices_type=torch.int32,
                return_value=False,
                abort_when_nan_found=False,
            )
            torch.musa.synchronize()
        kernel_names = [e.key for e in prof.key_averages() if e.device_time_total > 0]
        assert any(expected_kernel in name for name in kernel_names), (
            expected_kernel,
            kernel_names,
        )

    # Confirm the MP32 SMEM radix10 tiers execute and match reference across
    # rows > 2*SM (<128,2,1024>, <256,4,4096>, <256,4,1,false>) & small-batch
    # (<1024,4,1024/2048/4096/8192>), including row_width <= topk int4 fill.
    r10_rows = max(300, 2 * torch.musa.get_device_properties(0).multi_processor_count + 32)
    for rows_n, width_n, k_n in (
        (r10_rows, 1024, 512),
        (r10_rows, 4096, 512),
        (r10_rows, 8192, 512),
        (8, 1024, 512),
        (8, 2048, 512),
        (8, 4096, 512),
        (8, 8192, 512),
    ):
        rx = torch.randn((rows_n, width_n), dtype=torch.float32, device="musa")
        rbeg = torch.zeros((rows_n,), dtype=torch.int32, device="musa")
        rend = torch.full((rows_n,), width_n, dtype=torch.int32, device="musa")
        rbeg[0], rend[0] = 0, 0
        rbeg[1], rend[1] = 3, min(width_n, 3 + k_n // 2)
        rbeg[2], rend[2] = 17, min(width_n, 17 + k_n)
        rbeg[3], rend[3] = 5, width_n
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.MUSA]
        ) as prof:
            _, idx_only = deep_select.topk(
                rx,
                k_n,
                begin=rbeg,
                end=rend,
                indices_type=torch.int32,
                sorted_index=True,
                idx_oob_fill_value=-1,
                return_value=False,
                abort_when_nan_found=False,
            )
            torch.musa.synchronize()
        r10_names = [e.key for e in prof.key_averages() if e.device_time_total > 0]
        assert any("deepselect::topk_fp32_smem_radix10_kernel" in n for n in r10_names), (
            (rows_n, width_n, k_n),
            r10_names,
        )
        vals, idx_val = deep_select.topk(
            rx,
            k_n,
            sorted=True,
            begin=rbeg,
            end=rend,
            indices_type=torch.int32,
            idx_oob_fill_value=-1,
            return_value=True,
            abort_when_nan_found=False,
        )
        torch.musa.synchronize()
        rxc, ic, vc, ivc = rx.cpu(), idx_only.cpu(), vals.cpu(), idx_val.cpu()
        rbc, rec = rbeg.cpu(), rend.cpu()
        for r in (0, 1, 2, 3, rows_n // 2, rows_n - 1):
            bi, ei = int(rbc[r].item()), int(rec[r].item())
            valid = min(k_n, max(0, ei - bi))
            assert (ic[r, valid:] == -1).all(), (rows_n, width_n, r)
            assert (ivc[r, valid:] == -1).all(), (rows_n, width_n, r)
            if valid > 0:
                gi = ic[r, :valid]
                assert torch.equal(gi, gi.sort().values)
                ref_v = torch.topk(rxc[r, bi:ei], valid, sorted=True).values
                got_v = rxc[r, (gi + bi).long()].sort(descending=True).values
                torch.testing.assert_close(got_v, ref_v, rtol=0, atol=0)
                torch.testing.assert_close(vc[r, :valid], ref_v, rtol=0, atol=0)
        del rx, rbeg, rend, idx_only, vals, idx_val

    def _pad_rows(x: torch.Tensor) -> torch.Tensor:
        align = 32 // x.element_size()
        r, w = x.shape
        pw = ((w + align - 1) // align) * align
        if pw == w:
            return x
        buf = torch.empty((r, pw), dtype=x.dtype, device=x.device)
        buf[:, :w].copy_(x)
        return buf[:, :w]

    def _check(
        x: torch.Tensor,
        topk: int,
        *,
        end: torch.Tensor | None = None,
        index_dtype: torch.dtype = torch.int32,
        return_value: bool = False,
        sorted_value: bool = False,
        sorted_index: bool = False,
        offset: torch.Tensor | None = None,
    ) -> None:
        x = _pad_rows(x)
        vals, idx = deep_select.topk(
            x,
            topk,
            end=end,
            indices_type=index_dtype,
            return_value=return_value,
            sorted=sorted_value,
            sorted_index=sorted_index,
            output_idx_offset=offset,
            idx_oob_fill_value=-1,
            abort_when_nan_found=False,
        )
        rows, width = x.shape
        for r in range(rows):
            rw = int(end[r].item()) if end is not None else width
            rw = max(0, min(rw, width))
            off = int(offset[r].item()) if offset is not None else 0
            got_idx = idx[r].cpu().to(torch.int64)
            valid = min(rw, topk)
            if valid < topk:
                assert torch.all(got_idx[valid:] == -1).item()
            if valid == 0:
                continue
            raw_idx = got_idx[:valid] - off
            assert torch.all((raw_idx >= 0) & (raw_idx < rw)).item()
            assert torch.unique(raw_idx).numel() == valid
            x_row = x[r, :rw].cpu()
            got_v = x_row[raw_idx]
            ref_v = torch.topk(x_row, valid, sorted=True).values
            assert torch.equal(got_v.sort(descending=True).values, ref_v)
            if return_value:
                assert torch.equal(vals[r, :valid].cpu(), got_v)
            if sorted_value:
                assert torch.equal(got_v, ref_v)
            if sorted_index:
                assert torch.all(raw_idx[1:] > raw_idx[:-1]).item()

    for dtype in (torch.float32, torch.bfloat16):
        # Unaligned logical widths across compact12 + sample_survivor_gen tiers.
        for width in (3600, 16385, 32769, 65537, 100000):
            _check(torch.randn((2, width), dtype=dtype, device="musa"), 2048)
            _check(torch.randn((2, width), dtype=dtype, device="musa"), 512)
        # Adversarial distributions (exercises fallback & tie-refinement paths).
        w = 32768
        _check(torch.full((4, w), 1.5, dtype=dtype, device="musa"), 2048)
        _check(torch.randn((4, w), dtype=dtype, device="musa") - 10.0, 2048)
        bi = (
            torch.where(torch.arange(w, device="musa") % 7 == 0, 3.0, -3.0)
            .to(dtype)
            .unsqueeze(0)
            .expand(4, -1)
            .contiguous()
        )
        _check(bi, 2048)
        asc = (
            torch.linspace(-5.0, 5.0, w, dtype=dtype, device="musa")
            .unsqueeze(0)
            .expand(4, -1)
            .contiguous()
        )
        _check(asc, 2048)
        _check(asc.flip(-1).contiguous(), 2048)
        # Mixed short/long ragged end + offset + int32/int64 + sorted flags.
        x = torch.randn((8, 65536), dtype=dtype, device="musa")
        end = torch.tensor(
            [0, 1, 511, 512, 2047, 2048, 2049, 65536],
            dtype=torch.int32,
            device="musa",
        )
        off = torch.tensor(
            [0, 10, 20, 30, 40, 50, 60, 70], dtype=torch.int32, device="musa"
        )
        for index_dtype in (torch.int32, torch.int64):
            _check(
                x,
                2048,
                end=end,
                index_dtype=index_dtype,
                return_value=True,
                offset=off,
            )
            _check(
                x, 512, end=end, index_dtype=index_dtype, sorted_index=True
            )
            if dtype == torch.float32:
                _check(
                    x,
                    2048,
                    end=end,
                    index_dtype=index_dtype,
                    return_value=True,
                    sorted_value=True,
                )
        # Wave-occupancy tiers (1024 / 512 / 256 threads) at k=2048.
        for rows in (64, 128, 256):
            _check(torch.randn((rows, 65536), dtype=dtype, device="musa"), 2048)
        # NaN sentinel on sample_survivor_gen.
        xn = torch.randn((4, 65536), dtype=dtype, device="musa")
        xn[2, 54321] = float("nan")
        _, idxn = deep_select.topk(
            xn,
            2048,
            indices_type=torch.int32,
            return_value=False,
            abort_when_nan_found=False,
        )
        assert int(idxn[2, 0].item()) == 0x3F3F3F3F
        assert int(idxn[0, 0].item()) != 0x3F3F3F3F
        # MUSA Graph capture & replay with dynamic ragged end.
        x_buf = torch.randn((16, 65536), dtype=dtype, device="musa")
        end_buf = torch.full((16,), 65536, dtype=torch.int32, device="musa")
        out_buf = torch.empty((16, 2048), dtype=torch.int32, device="musa")
        for _ in range(3):
            deep_select.topk(
                x_buf,
                2048,
                end=end_buf,
                output_idx=out_buf,
                indices_type=torch.int32,
                return_value=False,
                abort_when_nan_found=False,
            )
        torch.musa.synchronize()
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            deep_select.topk(
                x_buf,
                2048,
                end=end_buf,
                output_idx=out_buf,
                indices_type=torch.int32,
                return_value=False,
                abort_when_nan_found=False,
            )
        x_buf.copy_(torch.randn((16, 65536), dtype=dtype, device="musa"))
        end_buf.copy_(
            torch.tensor(
                [100, 2048, 4096, 16384, 32768, 50000, 65536, 0] * 2,
                dtype=torch.int32,
                device="musa",
            )
        )
        graph.replay()
        torch.musa.synchronize()
        for r in range(16):
            rw = int(end_buf[r].item())
            valid = min(rw, 2048)
            if valid == 0:
                continue
            got_v = (
                x_buf[r, out_buf[r, :valid].long()]
                .cpu()
                .sort(descending=True)
                .values
            )
            ref_v = torch.topk(x_buf[r, :rw].cpu(), valid, sorted=True).values
            assert torch.equal(got_v, ref_v)


def _run_native_begin_cases() -> None:
    torch.manual_seed(2026)

    def _verify(
        x: torch.Tensor,
        k: int,
        begin: torch.Tensor | None,
        end: torch.Tensor | None = None,
        *,
        index_dtype: torch.dtype = torch.int32,
        return_value: bool = False,
        sorted_value: bool = False,
        sorted_index: bool = False,
        offset: torch.Tensor | None = None,
        idx_oob: int = -1,
        val_oob: float = float("-inf"),
    ) -> None:
        vals, idxs = deep_select.topk(
            x,
            k,
            sorted=sorted_value,
            begin=begin,
            end=end,
            indices_type=index_dtype,
            sorted_index=sorted_index,
            output_idx_offset=offset,
            idx_oob_fill_value=idx_oob,
            value_oob_fill_value=val_oob,
            return_value=return_value,
            abort_when_nan_found=False,
        )
        rows, width = x.shape
        x_cpu = x.cpu()
        idxs_cpu = idxs.cpu()
        vals_cpu = vals.cpu() if vals is not None else None
        b_cpu = begin.cpu().tolist() if begin is not None else [0] * rows
        e_cpu = end.cpu().tolist() if end is not None else [width] * rows
        o_cpu = offset.cpu().tolist() if offset is not None else [0] * rows
        for r in range(rows):
            b = max(0, min(int(b_cpu[r]), width))
            e = max(b, min(int(e_cpu[r]), width))
            row_len = e - b
            valid = min(k, row_len)
            row_idx = idxs_cpu[r]
            if valid < k:
                assert torch.all(row_idx[valid:] == idx_oob).item(), (
                    f"row {r} OOB idx mismatch: {row_idx[valid:]}"
                )
                if vals_cpu is not None:
                    if val_oob != val_oob:
                        assert torch.all(torch.isnan(vals_cpu[r, valid:])).item()
                    else:
                        assert torch.all(vals_cpu[r, valid:] == val_oob).item()
            if valid == 0:
                continue
            rel_idx = row_idx[:valid].to(torch.int64) - int(o_cpu[r])
            assert int(rel_idx.min().item()) >= 0 and int(rel_idx.max().item()) < row_len, (
                f"row {r} out of [0, {row_len}): min={rel_idx.min().item()} max={rel_idx.max().item()}"
            )
            assert rel_idx.unique().numel() == valid, f"row {r} duplicate indices"
            if sorted_index:
                assert torch.all(rel_idx[:-1] < rel_idx[1:]).item(), f"row {r} not index-sorted"
            got_vals = x_cpu[r, b + rel_idx]
            ref_vals = torch.topk(x_cpu[r, b:e], valid, sorted=True).values
            if sorted_value:
                assert torch.equal(got_vals, ref_vals), f"row {r} value order mismatch"
            else:
                assert torch.equal(
                    got_vals.sort(descending=True).values, ref_vals
                ), f"row {r} topk value set mismatch"
            if vals_cpu is not None:
                assert torch.equal(vals_cpu[r, :valid], got_vals), (
                    f"row {r} returned values mismatch"
                )

    # 1. All kernel tiers & unaligned begin offsets across FP32 and BF16.
    for dtype in (torch.float32, torch.bfloat16):
        # Small width (topk_*_kernel), medium (compact12), wide (sample_survivor_gen / compact12).
        for width, k in ((1024, 128), (12288, 512), (65536, 512), (65536, 2048)):
            rows = 16
            x = torch.randn((rows, width), dtype=dtype, device="musa")
            raw_begins = [
                0, 1, 2, 3, 4, 5, 6, 7,
                13, 137, -5, width - 3, width + 10,
                width // 4 + 1, width // 3 + 3, width // 2 + 7,
            ]
            raw_ends = [
                width, width - 1, width - 2, width - 3,
                100, 5, 6 + k, 7 + k + 1,
                13 + k + 500, 137 + k * 4 + 17, width + 20, width, width + 50,
                width // 4 + 1, width - 5, width - 9,
            ]
            begin = torch.tensor(raw_begins, dtype=torch.int32, device="musa")
            end = torch.tensor(raw_ends, dtype=torch.int32, device="musa")
            for idx_dtype in (torch.int32, torch.int64):
                _verify(x, k, begin, end, index_dtype=idx_dtype, return_value=False)
                _verify(x, k, begin, end, index_dtype=idx_dtype, return_value=True)
                _verify(x, k, begin, None, index_dtype=idx_dtype, return_value=True)
                _verify(
                    x, k, begin, end,
                    index_dtype=idx_dtype, return_value=False, offset=begin,
                )
                _verify(
                    x, k, begin, end,
                    index_dtype=idx_dtype, return_value=False, sorted_index=True,
                )
                _verify(
                    x, k, begin, end,
                    index_dtype=idx_dtype, return_value=True,
                    sorted_index=True, offset=begin,
                )
                if dtype == torch.float32:
                    _verify(
                        x, k, begin, end,
                        index_dtype=idx_dtype, return_value=True, sorted_value=True,
                    )

        # 2. Packed Prefill realistic causal ragged layout (unaligned seq boundaries).
        M, W = 64, 32768
        xp = torch.randn((M, W), dtype=dtype, device="musa")
        seq_starts = [0, 313, 4711, 14987]
        seq_lens = [313, 4398, 10276, 17781]
        b_list, e_list = [], []
        for r in range(M):
            s = r % len(seq_starts)
            sb = seq_starts[s]
            sl = seq_lens[s]
            pos = ((r // len(seq_starts)) + 1) * max(1, sl // 16)
            b_list.append(sb)
            e_list.append(min(sb + pos, sb + sl))
        b_p = torch.tensor(b_list, dtype=torch.int32, device="musa")
        e_p = torch.tensor(e_list, dtype=torch.int32, device="musa")
        _verify(xp, 2048, b_p, e_p, index_dtype=torch.int32, return_value=False)
        _verify(xp, 2048, b_p, e_p, index_dtype=torch.int32, return_value=True, offset=b_p)

        # 3. NaN isolation: NaN outside [begin, end) must NOT trigger NaN guard/sentinel;
        # NaN inside [begin, end) (including unaligned prologue/tail) MUST trigger sentinel.
        xn = torch.randn((6, 32768), dtype=dtype, device="musa")
        bn = torch.tensor([13, 17, 19, 23, 29, 31], dtype=torch.int32, device="musa")
        en = torch.tensor([20001, 20003, 20005, 20007, 20009, 20011], dtype=torch.int32, device="musa")
        # Outside range: before begin and at/after end -> must succeed with abort_when_nan_found=True.
        for r in range(6):
            xn[r, int(bn[r].item()) - 1] = float("nan")
            xn[r, int(en[r].item())] = float("nan")
        vals_ok, idxs_ok = deep_select.topk(
            xn, 2048, begin=bn, end=en,
            indices_type=torch.int32, return_value=False, abort_when_nan_found=True,
        )
        torch.musa.synchronize()
        assert vals_ok is None
        assert torch.all(idxs_ok[:, 0] != 0x3F3F3F3F).item()
        # Inside range: row 1 in prologue (begin), row 2 in aligned body, row 3 in tail (end-1).
        xn[1, 17] = float("nan")
        xn[2, 10000] = float("nan")
        xn[3, 20006] = float("nan")
        _, idxs_nan = deep_select.topk(
            xn, 2048, begin=bn, end=en,
            indices_type=torch.int32, return_value=False, abort_when_nan_found=False,
        )
        assert int(idxs_nan[0, 0].item()) != 0x3F3F3F3F
        assert int(idxs_nan[1, 0].item()) == 0x3F3F3F3F
        assert int(idxs_nan[2, 0].item()) == 0x3F3F3F3F
        assert int(idxs_nan[3, 0].item()) == 0x3F3F3F3F
        assert int(idxs_nan[4, 0].item()) != 0x3F3F3F3F

        # 4. MUSA Graph capture & replay with dynamic begin + end.
        gx = torch.randn((16, 65536), dtype=dtype, device="musa")
        gb = torch.zeros((16,), dtype=torch.int32, device="musa")
        ge = torch.full((16,), 65536, dtype=torch.int32, device="musa")
        gout = torch.empty((16, 2048), dtype=torch.int32, device="musa")
        for _ in range(3):
            deep_select.topk(
                gx, 2048, begin=gb, end=ge, output_idx=gout,
                indices_type=torch.int32, return_value=False,
                abort_when_nan_found=False,
            )
        torch.musa.synchronize()
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            deep_select.topk(
                gx, 2048, begin=gb, end=ge, output_idx=gout,
                indices_type=torch.int32, return_value=False,
                abort_when_nan_found=False,
            )
        gx.normal_()
        gb.copy_(
            torch.tensor(
                [0, 1, 3, 7, 13, 1025, 4099, 65536] * 2,
                dtype=torch.int32, device="musa",
            )
        )
        ge.copy_(
            torch.tensor(
                [100, 2049, 4100, 16391, 32781, 50003, 65535, 65536] * 2,
                dtype=torch.int32, device="musa",
            )
        )
        graph.replay()
        torch.musa.synchronize()
        for r in range(16):
            b = int(gb[r].item())
            e = int(ge[r].item())
            row_len = max(0, e - b)
            valid = min(2048, row_len)
            if valid == 0:
                continue
            got_v = gx[r, b + gout[r, :valid].long()].cpu().sort(descending=True).values
            ref_v = torch.topk(gx[r, b:e].cpu(), valid, sorted=True).values
            assert torch.equal(got_v, ref_v)

    # 5. Large topk (4096 / 8192) & AOT torch.ops.deep_select.topk with begin.
    xl = torch.randn((4, 32768), dtype=torch.float32, device="musa")
    bl = torch.tensor([0, 3, 17, 4099], dtype=torch.int32, device="musa")
    el = torch.tensor([32768, 25003, 12000, 6000], dtype=torch.int32, device="musa")
    for k in (4096, 8192):
        _verify(xl, k, bl, el, index_dtype=torch.int32, return_value=False, sorted_index=True)
        _verify(xl, k, bl, el, index_dtype=torch.int32, return_value=True, sorted_value=True)
    if hasattr(torch.ops, "deep_select") and hasattr(torch.ops.deep_select, "topk"):
        aot_out = torch.empty((4, 2048), dtype=torch.int32, device="musa")
        torch.ops.deep_select.topk(
            xl, 2048, bl, el, False, False, None, aot_out, None,
            2147483647, float("-inf"), False, False,
        )
        torch.musa.synchronize()
        for r in range(4):
            b, e = int(bl[r].item()), int(el[r].item())
            valid = min(2048, e - b)
            got_v = xl[r, b + aot_out[r, :valid].long()].cpu().sort(descending=True).values
            ref_v = torch.topk(xl[r, b:e].cpu(), valid, sorted=True).values
            assert torch.equal(got_v, ref_v)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--aot-only",
        action="store_true",
        help="Run only the AOT torch.ops.deep_select.topk smoke cases.",
    )
    args = parser.parse_args()
    torch.set_default_device("musa")
    if args.aot_only:
        _run_aot_op_smoke_cases(require_op=True)
        return
    assert deep_select.get_stride_requirement() == (32, 32)
    _run_semantic_matrix()
    _run_zero_batch_cases()
    _run_nan_cases()
    _run_native_cpp_adversarial_cases()
    _run_native_topk_tiers()
    _run_native_value_cases()
    _run_native_sort_epilogue_cases()
    _run_sort_output_fused_cases()
    _run_fp32_two_stage_cases()
    _run_large_sorted_value_cases()
    _run_noncontiguous_wide_bf16_case()
    _run_arch_dispatch_and_build_info_cases()
    _run_fp32_persist_cases()
    _run_fp32_persist_concurrency_cases()
    _run_bf16_persist_concurrency_cases()
    _run_bf16_persist_graph_cases()
    _run_bf16_persist_edge_cases()
    _run_capability_dispatch_cases()
    _run_native_sample_survivor_cases()
    _run_native_bf16_sample_survivor_cases()
    _run_mp32_generalized_sample_survivor_cases()
    _run_native_begin_cases()
    _run_native_offset_nan_cases()
    _run_native_end_cases()
    _run_native_shortcut_cases()
    _run_output_and_dispatch_cases()
    _run_boundary_shapes()
    _run_topk_large_extension_cases()
    _run_aot_op_smoke_cases(require_op=False)
    _run_graph_case()
    _run_multi_cta_graph_case()
    _run_multi_stream_case()
    _run_kernelkit_profile_case()
    _run_native_trap_subprocesses()
    print("MUSA backend public API matrix passed")


if __name__ == "__main__":
    main()
