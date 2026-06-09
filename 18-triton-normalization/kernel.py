import triton
import triton.language as tl
import torch


@triton.jit
def layernorm_relu_fp16_kernel(
    X_ptr,
    Gamma_ptr,
    Beta_ptr,
    Z_ptr,
    stride_x,
    stride_z,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    idx = tl.program_id(axis=0)
    res = tl.arange(0, BLOCK_SIZE)
    ptr = X_ptr + idx * stride_x
    mask = res < N
    x_matrix = tl.load(ptr + res, mask, 0.0)
    mean = tl.sum(x_matrix, axis=0) / N
    var = x_matrix - mean
    var = var * var
    var = tl.where(mask, var, 0.0)
    var = tl.sum(var, axis=0)
    var /= N
    gamma = tl.load(Gamma_ptr + res, mask, 0.0)
    beta = tl.load(Beta_ptr + res, mask, 0.0)
    y_matrix = gamma * (x_matrix - mean) / tl.math.sqrt(var + eps) + beta
    z_val = tl.maximum(y_matrix, 0.0)
    tl.store(Z_ptr + idx * stride_z + res, z_val, mask)



def layernorm_relu_fp16(X, gamma, beta, eps=1e-5):
    assert X.dtype == torch.float16
    assert gamma.dtype == torch.float16
    assert beta.dtype == torch.float16
    assert X.is_cuda
    B, N = X.shape
    block_size = 1
    while block_size < N:
        block_size *= 2
    ans = torch.empty_like(X)
    grid = (B,)
    layernorm_relu_fp16_kernel[grid](
        X, gamma, beta, ans, X.stride(0), ans.stride(0), N, eps, block_size
    )
    return ans
