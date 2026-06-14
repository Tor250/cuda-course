#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
import time

import torch

from kernel import matmul_int8, quantize_int8_perrow

HIDDEN = 2048
INTER = 11008
BS = 32
PREFILL_LEN = 512
TP = 1
INT8_MAX = 127.0

ITERS_MATMUL = int(os.environ.get("HSE_PERF_ITERS_MATMUL", "512"))

THR_MATMUL = 1.1


def quantize_int8_pytorch(
    weight: torch.Tensor,
    axis: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale = weight.abs().amax(dim=axis, keepdim=True) / INT8_MAX
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    weight_int8 = (weight / scale).to(torch.int8)
    if axis == 0:
        weight_int8 = weight_int8.t().contiguous().t()
        scale = scale.squeeze(axis)
    elif axis == 1:
        scale = scale.squeeze(axis)
    else:
        raise ValueError(f"unsupported axis={axis}")
    return weight_int8.contiguous(), scale.to(weight.dtype)


def perf_matmul_int8(
    M: int,
    K: int,
    N: int,
    iters: int = ITERS_MATMUL,
    thr: float = THR_MATMUL,
) -> tuple[float, float]:
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16).contiguous()
    int_b, scale_b = quantize_int8_pytorch(b, axis=0)

    for _ in range(10):
        int_a, a_scale = quantize_int8_perrow(a)
        matmul_int8(int_a, a_scale, int_b, scale_b)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(iters):
        int_a, a_scale = quantize_int8_perrow(a)
        matmul_int8(int_a, a_scale, int_b, scale_b)
    torch.cuda.synchronize()
    t1 = time.time()

    triton_time = t1 - t0

    for _ in range(10):
        torch.matmul(a, b)
    torch.cuda.synchronize()

    t2 = time.time()
    for _ in range(iters):
        torch.matmul(a, b)
    torch.cuda.synchronize()
    t3 = time.time()
    torch_time = t3 - t2

    speedup = torch_time / triton_time
    if speedup <= thr:
        raise AssertionError(
            f"quantize+matmul M={M} K={K} N={N}: need {thr}x speedup, got {speedup:.3f}x "
            f"(torch={torch_time / iters:.6f}s triton={triton_time / iters:.6f}s)"
        )
    print(f"  quantize+matmul M={M} K={K} N={N}: {speedup:.2f}x (thr {thr})")
    return triton_time, torch_time



def run_all() -> None:
    print("benchmark: quantize+matmul (QKV shape)")
    perf_matmul_int8(BS * PREFILL_LEN, HIDDEN, HIDDEN * 3 // TP)

def main():
    run_all()


if __name__ == "__main__":
    sys.exit(main())
