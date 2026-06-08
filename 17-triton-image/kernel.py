import triton
import triton.language as tl
import torch

@triton.jit
def rgb_to_gray_kernel(
    img_ptr,
    out_ptr,
    height,
    width,
    stride_h,
    stride_w,
    BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    pixel_ptr = img_ptr + row * stride_h + col * stride_w
    out_pixel_ptr = out_ptr + row * stride_h + col * stride_w
    r = tl.load(pixel_ptr)
    g = tl.load(pixel_ptr + 1)
    b = tl.load(pixel_ptr + 2)
    gray = 0.2 * r + 0.5 * g + 0.3 * b
    tl.store(out_pixel_ptr, gray)
    tl.store(out_pixel_ptr + 1, gray)
    tl.store(out_pixel_ptr + 2, gray)

def rgb2grey(img):
    H, W, C = img.shape
    out = torch.empty_like(img)
    
    grid = (H, W)
    rgb_to_gray_kernel[grid](
        img, out,
        H, W,
        img.stride(0), img.stride(1),
        BLOCK_SIZE=1
    )
    return out
