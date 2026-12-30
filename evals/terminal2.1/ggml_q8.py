"""Simulate ggml CUDA Q8_1 activation rounding on inputs to dequantized weights."""

import ctypes
from functools import cache
import os

import torch


@cache
def kernel():
    fn = ctypes.CDLL(os.environ["ODP_Q8_LIB"]).simulate_q8_1
    ptr = ctypes.c_void_p
    fn.argtypes = [ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ctypes.c_bool, ptr]
    fn.restype = ctypes.c_int
    return fn


def simulate(x):
    cols = x.shape[-1]
    rows = x.numel() // cols
    if not x.is_cuda or cols % 32 or rows > 65535 or x.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"unsupported Q8_1 input {x.device} {x.shape} {x.dtype}")
    x = x.contiguous()
    out = torch.empty_like(x)
    packed = x.new_empty((rows, cols // 32, 36), dtype=torch.uint8)
    if rows:
        with torch.cuda.device(x.device):
            err = kernel()(
                x.data_ptr(),
                packed.data_ptr(),
                out.data_ptr(),
                rows,
                cols,
                x.dtype == torch.bfloat16,
                torch.cuda.current_stream().cuda_stream,
            )
        if err:
            raise RuntimeError(f"ggml Q8_1 CUDA launch failed with error {err}")
    return out, packed


def q8_1(x):
    return simulate(x)[0]


if __name__ == "__main__":
    torch.manual_seed(20261024)
    for dtype in (torch.float32, torch.bfloat16):
        for width in (32, 5120, 6144, 17408):
            x = torch.randn(13, width + 32, dtype=dtype, device="cuda")[:, :width]
            x[0].zero_()
            x[1, :32] = 0
            x[1, :5] = torch.tensor([127, 0.5, -0.5, 1.5, -1.5], device=x.device)
            out, blocks = simulate(x)
            codes = blocks[:, :, 4:].view(torch.int8)
            scales = blocks[:, :, :2].view(torch.float16).float()
            torch.testing.assert_close(out, (codes * scales).flatten(1).to(dtype), rtol=0, atol=0)
            assert not codes[0].any()
            assert codes[1, 0, :5].tolist() == [127, 1, -1, 2, -2]
            expected = x.float().unflatten(-1, (-1, 32)).abs().amax(dim=-1, keepdim=True) / 127
            torch.testing.assert_close(scales, expected, rtol=0.0005, atol=3e-8)
            ratios = x.float().unflatten(-1, (-1, 32)) / torch.where(expected > 0, expected, 1)
            assert (ratios - codes).abs().max() < 0.5001
        print(dtype, "passed")
