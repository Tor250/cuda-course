import torch
import triton
import triton.language as tl

from autotune_config import get_autotune_config

INT8_MAX = 127.0


@triton.autotune(
    configs=[
        triton.Config({}, num_stages=2, num_warps=8),
        triton.Config({}, num_stages=2, num_warps=4),
        triton.Config({}, num_stages=2, num_warps=2),
    ],
    key=["K"],
)
@triton.jit
def quantize_int8_perrow_kernel(
    fpa_ptr,
    a_ptr,
    as_ptr,
    M,
    K,
    stride_fpam,
    stride_fpak,
    stride_am,
    stride_ak,
    stride_asm,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    row_idx = tl.program_id(axis=0)
    rk = tl.arange(0, BLOCK_SIZE_K)
    mask = rk < K
    fpa = tl.load(fpa_ptr + row_idx * stride_fpam + rk * stride_fpak, mask, 0.0)
    maxx = tl.max(tl.abs(fpa), axis=0)
    scale = maxx / 127
    fpa /= scale
    fpa = tl.extra.cuda.libdevice.round(fpa)
    q_vals = fpa.to(tl.int8)
    tl.store(as_ptr + row_idx * stride_asm, scale)
    tl.store(a_ptr + row_idx * stride_am + rk * stride_ak, q_vals, mask)


def quantize_int8_perrow(fpa: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fpa = fpa.contiguous()
    M, K = fpa.shape
    a = torch.empty((M, K), device=fpa.device, dtype=torch.int8)
    a_scale = torch.empty((M,), device=fpa.device, dtype=torch.float16)
    block_size_k = 1
    while block_size_k < K:
        block_size_k *= 2
    grid = (M,)
    quantize_int8_perrow_kernel[grid] (
        fpa,
        a,
        a_scale,
        M,
        K,
        fpa.stride(0),
        fpa.stride(1),
        a.stride(0),
        a.stride(1),
        a_scale.stride(0),
        BLOCK_SIZE_M=1,
        BLOCK_SIZE_K=block_size_k
    )
    return a, a_scale


def quantize_int8(weight: torch.Tensor, axis: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    weight = weight.contiguous()
    maxx = torch.max(torch.abs(weight), dim=axis).values
    scale = maxx / 127.0
    weight_int8 = torch.round(weight / scale).to(torch.int8)
    return weight_int8, scale


@triton.autotune(
    configs=get_autotune_config(),
    key=["M", "N", "K"],
    reset_to_zero=["c_ptr"],
)
@triton.jit
def perrow_w8a8_matmul_kernel(
    a_ptr,
    as_ptr,
    b_ptr,
    bs_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_asm,
    stride_bk,
    stride_bn,
    stride_bsn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid_m // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    real_pid_m = first_pid_m + ((pid_m % num_pid_in_group) % group_size_m)
    real_pid_n = (pid_m % num_pid_in_group) // group_size_m
    rm = real_pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    rn = real_pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    rk = tl.arange(0, BLOCK_SIZE_K)
    k_start = pid_n * BLOCK_SIZE_K
    k_step = BLOCK_SIZE_K * SPLIT_K
    a_ptrs = a_ptr + rm[:, None] * stride_am + (k_start + rk[None, :]) * stride_ak
    b_ptrs = b_ptr + (k_start + rk[:, None]) * stride_bk + rn[None, :] * stride_bn
    a_stride_step = k_step * stride_ak
    b_stride_step = k_step * stride_bk
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.int32)
    for k in range(0, K - k_start, k_step):
        a_mask = (rm[:, None] < M) & ((k_start + k + rk[None, :]) < K)
        b_mask = ((k_start + k + rk[:, None]) < K) & (rn[None, :] < N)
        a_block = tl.load(a_ptrs, mask=a_mask, other=0).to(tl.int8)
        b_block = tl.load(b_ptrs, mask=b_mask, other=0).to(tl.int8)
        acc = tl.dot(a_block, b_block, acc)
        a_ptrs += a_stride_step
        b_ptrs += b_stride_step
    a_scale = tl.load(as_ptr + rm * stride_asm, rm < M, 1.0)[:, None]
    b_scale = tl.load(bs_ptr + rn * stride_bsn, rn < N, 1.0)[None, :]
    c_block = (acc.to(tl.float32) * a_scale * b_scale).to(tl.float16)
    c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    c_mask = (rm[:, None] < M) & (rn[None, :] < N)
    if SPLIT_K == 1:
        tl.store(c_ptrs, c_block, c_mask)
    else:
        tl.atomic_add(c_ptrs, c_block, c_mask)


def matmul_int8(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
) -> torch.Tensor:
    a = a.contiguous()
    b = b.contiguous()
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    grid = lambda d: (triton.cdiv(M, d['BLOCK_SIZE_M']) * triton.cdiv(N, d['BLOCK_SIZE_N']), d['SPLIT_K'])
    perrow_w8a8_matmul_kernel[grid](
        a, a_scale, b, b_scale, c,
        M, N, K,
        a.stride(0), a.stride(1),
        a_scale.stride(0),
        b.stride(0), b.stride(1),
        b_scale.stride(0),
        c.stride(0), c.stride(1)
    )
    return c


def matmul_quantize_int8(
    fpa: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
) -> torch.Tensor:
    a, a_scale = quantize_int8_perrow(fpa)
    c = matmul_int8(a, a_scale, b, b_scale)
    return c
