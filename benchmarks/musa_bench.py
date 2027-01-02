#!/usr/bin/env python3
"""One-file MUSA benchmark for DeepSelect."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch_musa

import deep_select


LARGE_SHAPES = (
    (256, 65536, 2176),
    (256, 65536, 4096),
    (256, 32768, 8192),
    (256, 65536, 8192),
    (256, 131072, 8192),
    (16, 262144, 8192),
    (1, 262144, 8192),
    (16, 65536, 12288),
    (16, 200000, 16384),
)

QSA_SHAPES = (
    tuple(
        ("decode_k2048", torch.float32, b, w, 2048)
        for b in (1, 4, 8, 16, 32, 64, 128)
        for w in (3600, 8192, 20000, 32768, 65536, 100000, 131072)
    )
    + tuple(
        ("prefill_k2048", torch.float32, 1024, w, 2048)
        for w in (3600, 8192, 20000, 32768, 65536, 100000, 131072)
    )
    + tuple(
        ("prefill_k2048", torch.float32, 3300, w, 2048)
        for w in (3600, 8192, 20000, 32768, 65536)
    )
    + tuple(
        ("prefill_k2048", torch.float32, 8192, w, 2048)
        for w in (8192, 20000, 32768)
    )
    + tuple(
        ("decode_k512", torch.float32, b, w, 512)
        for b in (1, 4, 8, 16, 32, 64, 128)
        for w in (900, 2048, 5000, 8192, 16384, 25000, 32768, 65536)
    )
    + tuple(
        ("prefill_k512", torch.float32, m, w, 512)
        for m in (1024, 3300, 8192)
        for w in (2048, 8192, 16384, 32768)
    )
    + tuple(
        ("bf16_k2048", torch.bfloat16, b, w, 2048)
        for b in (1, 8, 32, 128, 1024)
        for w in (8192, 32768, 65536, 131072)
    )
    + tuple(
        ("bf16_k512", torch.bfloat16, b, w, 512)
        for b in (1, 8, 32, 128, 1024)
        for w in (8192, 32768, 65536, 131072)
    )
)

CASES = {
    "short": ((1, 1024, 128), (1, 2048, 256), (1, 4096, 512),
              (2, 4096, 512), (6, 4096, 512)),
    "wide": ((1, 16384, 512), (1, 131072, 512), (2, 65536, 512),
             (6, 131072, 512), (1, 1048576, 1024)),
    "large": tuple(
        (dtype, *shape)
        for dtype in (torch.float32, torch.bfloat16)
        for shape in LARGE_SHAPES
    ),
}


def _make_ragged_bounds(
    rows: int, width: int, topk: int, *, use_begin: bool, use_end: bool,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not use_begin and not use_end:
        return None, None
    if use_begin:
        max_begin = min(137, max(1, width - topk)) if width > topk else 1
        begin_tensor = (
            (torch.arange(rows, dtype=torch.int32, device=device) * 17 + 3) % max_begin
            if max_begin > 1
            else torch.zeros((rows,), dtype=torch.int32, device=device)
        ).contiguous()
        if not use_end:
            return begin_tensor, None
        min_len = max(1, min(topk // 2, width - max_begin))
        max_len = max(min_len, width - max_begin)
        lens = (
            torch.linspace(min_len, max_len, rows, device=device).to(torch.int32)
            if rows > 1
            else torch.tensor([max_len], dtype=torch.int32, device=device)
        )
        end_tensor = (begin_tensor + lens).clamp(max=width).contiguous()
        return begin_tensor, end_tensor
    if rows == 1:
        end_tensor = torch.tensor([width], dtype=torch.int32, device=device)
    else:
        min_end = max(1, min(width, max(topk // 2, width // 2)))
        end_tensor = (
            torch.linspace(min_end, width, rows, device=device)
            .to(torch.int32)
            .clamp(min=1, max=width)
            .contiguous()
        )
    return None, end_tensor


def _verify_ragged_topk(
    musa_input: torch.Tensor,
    indices: torch.Tensor,
    topk: int,
    begin_tensor: torch.Tensor | None,
    end_tensor: torch.Tensor | None,
    idx_fill: int,
) -> float:
    rows, width = musa_input.shape
    dev = musa_input.device
    b = (
        begin_tensor.clamp(0, width)
        if begin_tensor is not None
        else torch.zeros((rows,), dtype=torch.int32, device=dev)
    )
    e = (
        end_tensor.clamp(max=width).maximum(b)
        if end_tensor is not None
        else torch.full((rows,), width, dtype=torch.int32, device=dev)
    )
    valid_lens = (e - b).clamp(min=0)
    k_valid = valid_lens.clamp(max=topk)
    pos = torch.arange(topk, dtype=torch.int32, device=dev).unsqueeze(0)
    valid_mask = pos < k_valid.unsqueeze(1)
    if bool((~valid_mask).any().item()):
        if not bool((indices[~valid_mask] == idx_fill).all().item()):
            raise AssertionError("OOB fill mismatch in ragged verification")
    if not bool(valid_mask.any().item()):
        return 0.0
    if bool(((indices < 0) | (indices >= valid_lens.unsqueeze(1)))[valid_mask].any().item()):
        raise AssertionError("valid index out of [0, end - begin) range")
    abs_idx = torch.where(
        valid_mask, indices.long() + b.long().unsqueeze(1), torch.zeros_like(indices, dtype=torch.int64)
    )
    fill_val = float(musa_input.float().min().item()) - 1.0
    selected = torch.where(
        valid_mask,
        torch.gather(musa_input, 1, abs_idx).float(),
        torch.full((rows, topk), fill_val, dtype=torch.float32, device=dev),
    )
    cols = torch.arange(width, dtype=torch.int32, device=dev).unsqueeze(0)
    in_range = (cols >= b.unsqueeze(1)) & (cols < e.unsqueeze(1))
    masked = musa_input.float().masked_fill(~in_range, fill_val)
    ref_sorted = torch.sort(masked, dim=1, descending=True).values[:, : min(topk, width)]
    if ref_sorted.shape[1] < topk:
        pad = torch.full(
            (rows, topk - ref_sorted.shape[1]),
            fill_val,
            dtype=torch.float32,
            device=dev,
        )
        ref_sorted = torch.cat([ref_sorted, pad], dim=1)
    sel_sorted = torch.sort(selected, dim=1, descending=True).values
    return float((sel_sorted[valid_mask] - ref_sorted[valid_mask]).abs().max().item())


def run_case(rows: int, width: int, topk: int, warmup: int, iters: int,
             profile: bool = False, *, dtype: torch.dtype = torch.bfloat16,
             sorted_index: bool = False, check_large: bool = False,
             use_begin: bool = False, use_end: bool = False,
             flush_buf: torch.Tensor | None = None,
             pad_stride: bool = False) -> dict:
    torch.manual_seed(9000 + rows + width + topk)
    if pad_stride:
        align = 32 // torch.empty((), dtype=dtype).element_size()
        padded = ((width + align - 1) // align) * align
        musa_input = torch.randn((rows, padded), dtype=dtype, device="musa")[:, :width]
        cpu_input = None
    else:
        cpu_input = torch.randn((rows, width), dtype=dtype)
        musa_input = cpu_input.to("musa")
    begin_tensor, end_tensor = _make_ragged_bounds(
        rows, width, topk, use_begin=use_begin, use_end=use_end,
        device=musa_input.device,
    )
    idx_fill = -1

    def invoke():
        return deep_select.topk(
            musa_input, topk, begin=begin_tensor, end=end_tensor,
            sorted_index=sorted_index, indices_type=torch.int32,
            idx_oob_fill_value=idx_fill, return_value=False,
            abort_when_nan_found=False,
        )

    for _ in range(warmup):
        _, indices = invoke()
    torch.musa.synchronize()

    profiler = None
    if profile:
        profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.MUSA],
            record_shapes=False,
        )
        profiler.__enter__()

    start = torch.musa.Event(enable_timing=True)
    end = torch.musa.Event(enable_timing=True)
    event_times = []
    wall_start = time.perf_counter()
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        start.record()
        _, indices = invoke()
        end.record()
        end.synchronize()
        event_times.append(start.elapsed_time(end))
    torch.musa.synchronize()
    wall_ms = (time.perf_counter() - wall_start) * 1000.0 / iters
    if profiler is not None:
        profiler.__exit__(None, None, None)

    event_times.sort()
    if begin_tensor is not None or end_tensor is not None:
        value_diff = _verify_ragged_topk(
            musa_input, indices, topk, begin_tensor, end_tensor, idx_fill
        )
        if float(value_diff) != 0.0:
            raise AssertionError(
                f"ragged case {dtype} {(rows, width, topk)} failed: "
                f"max_sorted_value_diff={value_diff}"
            )
        indices_cpu = indices.cpu() if check_large else None
    elif pad_stride:
        selected = torch.gather(musa_input, 1, indices.long())
        reference = torch.topk(
            musa_input, topk, dim=1, largest=True, sorted=False
        ).values
        value_diff = (
            torch.sort(selected, dim=1).values.float()
            - torch.sort(reference, dim=1).values.float()
        ).abs().max().item()
        if float(value_diff) != 0.0:
            raise AssertionError(
                f"qsa case {dtype} {(rows, width, topk)} failed: "
                f"max_sorted_value_diff={value_diff}"
            )
        indices_cpu = None
    else:
        indices_cpu = indices.cpu()
        selected = cpu_input.gather(1, indices_cpu.long())
        if check_large:
            reference = torch.topk(
                cpu_input.float(), topk, dim=1, largest=True, sorted=False
            ).values
        else:
            reference = torch.topk(
                cpu_input, topk, dim=1, largest=True, sorted=False
            ).values
        value_diff = torch.sort(selected.float().flatten()).values.sub(
            torch.sort(reference.float().flatten()).values
        ).abs().max().item()
    result = {
        "case": [rows, width, topk],
        "event_median_ms": event_times[len(event_times) // 2],
        "event_p10_ms": event_times[len(event_times) // 10],
        "event_p90_ms": event_times[(len(event_times) * 9) // 10],
        "wall_avg_ms": wall_ms,
        "max_sorted_value_diff": float(value_diff),
        "index_sum": int(indices.to(torch.int64).sum().item()),
    }
    if check_large:
        strict_asc = bool(
            torch.all(indices_cpu[:, 1:] > indices_cpu[:, :-1]).item()
        )
        result["dtype"] = str(dtype).removeprefix("torch.")
        result["strict_asc"] = strict_asc
        if float(value_diff) != 0.0 or not strict_asc:
            raise AssertionError(
                f"large case {result['dtype']} {(rows, width, topk)} failed: "
                f"max_sorted_value_diff={value_diff}, strict_asc={strict_asc}"
            )
    if profiler is not None:
        result["musa_table"] = profiler.key_averages().table(
            sort_by="self_device_time_total", row_limit=20
        )
    return result


def _summarize_compare(base_path: Path, head_report: dict) -> dict:
    base_report = json.loads(base_path.read_text())
    for field in ("use_begin", "use_end", "flush_mb"):
        if base_report.get(field) != head_report.get(field):
            raise ValueError(
                f"compare baseline {base_path} mismatch on {field}: "
                f"base={base_report.get(field)!r} vs head={head_report.get(field)!r}"
            )
    key_fn = lambda r: (r.get("suite"), r.get("tag"), r.get("dtype"), tuple(r["case"]))
    base_map = {key_fn(r): r for r in base_report["results"]}
    ratios = []
    missing = []
    by_tag: dict[str, list[float]] = {}
    for r in head_report["results"]:
        k = key_fn(r)
        if k not in base_map:
            missing.append(k)
            continue
        sp = base_map[k]["event_median_ms"] / r["event_median_ms"]
        ratios.append(sp)
        tag = r.get("tag") or r.get("suite") or "all"
        by_tag.setdefault(tag, []).append(sp)
    if not head_report["results"] or missing:
        raise ValueError(
            f"compare baseline {base_path} matched {len(ratios)}/"
            f"{len(head_report['results'])} cases (first missing: {missing[:3]})"
        )
    gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs))
    return {
        "baseline": str(base_path),
        "matched_cases": len(ratios),
        "geomean_speedup": round(gm(ratios), 4),
        "min_speedup": round(min(ratios), 4),
        "max_speedup": round(max(ratios), 4),
        "by_group": {
            t: {
                "cases": len(xs),
                "geomean": round(gm(xs), 4),
                "min": round(min(xs), 4),
                "max": round(max(xs), 4),
            }
            for t, xs in by_tag.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("short", "wide", "all", "large", "qsa"),
        default="short",
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--begin", action="store_true")
    parser.add_argument("--end", action="store_true")
    parser.add_argument("--flush-mb", type=int, default=0)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()

    flush_buf = (
        torch.empty(args.flush_mb * 1024 * 1024, dtype=torch.int8, device="musa")
        if args.flush_mb > 0
        else None
    )
    suites = ("short", "wide", "large") if args.suite == "all" else (args.suite,)
    report = {
        "device": torch.musa.get_device_name(0),
        "torch": torch.__version__,
        "torch_musa": torch_musa.__version__,
        "warmup": args.warmup,
        "iters": args.iters,
        "use_begin": args.begin,
        "use_end": args.end,
        "flush_mb": args.flush_mb,
        "results": [],
    }
    for suite in suites:
        if suite == "qsa":
            for tag, dtype, rows, width, topk in QSA_SHAPES:
                result = run_case(
                    rows, width, topk, args.warmup, args.iters, args.profile,
                    dtype=dtype, use_begin=args.begin, use_end=args.end,
                    flush_buf=flush_buf, pad_stride=True,
                )
                result["suite"] = suite
                result["tag"] = tag
                result["dtype"] = str(dtype).removeprefix("torch.")
                report["results"].append(result)
            continue
        for case in CASES[suite]:
            if suite == "large":
                dtype, rows, width, topk = case
                result = run_case(
                    rows, width, topk, args.warmup, args.iters, args.profile,
                    dtype=dtype, sorted_index=True, check_large=True,
                    use_begin=args.begin, use_end=args.end,
                    flush_buf=flush_buf,
                )
            else:
                result = run_case(
                    *case, args.warmup, args.iters, args.profile,
                    use_begin=args.begin, use_end=args.end,
                    flush_buf=flush_buf,
                )
            result["suite"] = suite
            report["results"].append(result)
    if args.compare:
        report["comparison"] = _summarize_compare(args.compare, report)
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
