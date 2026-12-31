"""
Standalone profiling script: compares peak GPU memory + forward/backward
wall-clock time for the three "Bot"-level bottleneck operators, all at the
exact same (dim, spatial size, batch) the real UMambaBot/UMambaBotSS3D/
UIgloBot networks use at their bottleneck slot for Dataset701_AbdomenCT's
3d_fullres plan: dim=320, img_size=(5, 7, 6), batch_size=2.

Not a full network forward (no encoder/decoder) -- isolates just the
operator itself, so results aren't confounded by decoder memory (which is
what actually OOM'd during UIgloBot's earlier end-to-end test, not the
operator). Run via srun/sbatch, not on the login node.
"""
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, '/home/denis93/seq-mods-vid-obj-detection/models/yolov9')
sys.path.insert(0, '/home/denis93/seq-mods-vid-obj-detection/models/umamba/umamba')

from models.hyena_model import IGLOLayer3D
from nnunetv2.nets.UMambaBot_3d import MambaLayer
from nnunetv2.nets.UMambaBotSS3D_3d import MambaLayerSS3D

DIM = 320
IMG_SIZE = (5, 7, 6)
BATCH = 2
N_WARMUP = 5
N_ITERS = 20
DEVICE = torch.device('cuda')


class IGLOLayer3DWithGLUFFN(nn.Module):
    """
    IGLOLayer3D + the 2D best-config's glu_ffn/channel_mix_ffn re-enabled on
    top, for profiling only -- not wired into any real network. Mirrors the
    2D HyenaBlock's own forward pattern exactly (hyena_model.py ~line 1352):
    prenorm -> fc1 (produces 2*hidden) -> split (a, v) -> SiLU(a)*v -> fc2 ->
    residual add. hidden = round(2*(4*dim)/3), the SwiGLU param-compensation
    ratio (Shazeer 2020) -- same formula as the 2D code, Conv3d instead of
    Conv2d (kernel_size=1, so identical param count either way).
    """
    def __init__(self, dim, img_size):
        super().__init__()
        self.iglo = IGLOLayer3D(dim=dim, img_size=img_size)
        self.channel_mix_norm = nn.LayerNorm(dim)
        hidden = round(2 * (4 * dim) / 3)
        self.ffn_fc1 = nn.Conv3d(dim, 2 * hidden, kernel_size=1)
        self.ffn_fc2 = nn.Conv3d(hidden, dim, kernel_size=1)

    def forward(self, x):
        y = self.iglo(x)
        ffn_input = IGLOLayer3D._ln(y, self.channel_mix_norm)
        a, v = self.ffn_fc1(ffn_input).chunk(2, dim=1)
        gated = torch.nn.functional.silu(a) * v
        ffn_out = self.ffn_fc2(gated)
        return y + ffn_out


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def profile(name, module):
    module = module.to(DEVICE)
    x = torch.randn(BATCH, DIM, *IMG_SIZE, device=DEVICE, requires_grad=True)

    # warmup (also lets cuDNN/cuFFT pick algorithms, builds autograd graph once)
    for _ in range(N_WARMUP):
        module.zero_grad(set_to_none=True)
        y = module(x)
        y.sum().backward()
    torch.cuda.synchronize()

    # forward-only timing
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(N_ITERS):
        with torch.no_grad():
            y = module(x)
    torch.cuda.synchronize()
    fwd_ms = (time.perf_counter() - t0) / N_ITERS * 1000

    # forward+backward timing
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(N_ITERS):
        module.zero_grad(set_to_none=True)
        y = module(x)
        y.sum().backward()
    torch.cuda.synchronize()
    fwdbwd_ms = (time.perf_counter() - t0) / N_ITERS * 1000

    # peak memory for one forward+backward, measured in isolation
    torch.cuda.reset_peak_memory_stats()
    module.zero_grad(set_to_none=True)
    y = module(x)
    y.sum().backward()
    torch.cuda.synchronize()
    peak_mb = torch.cuda.max_memory_allocated() / 1024**2

    print(f"{name:20s} params={count_params(module):>9,d}  "
          f"fwd={fwd_ms:7.2f} ms  fwd+bwd={fwdbwd_ms:7.2f} ms  "
          f"peak_mem={peak_mb:8.1f} MB")

    del module, x, y
    torch.cuda.empty_cache()


if __name__ == '__main__':
    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"dim={DIM}, img_size={IMG_SIZE}, batch={BATCH}, n_tokens={IMG_SIZE[0]*IMG_SIZE[1]*IMG_SIZE[2]}")
    print()

    profile("MambaLayer", MambaLayer(dim=DIM))
    profile("MambaLayerSS3D(eff)", MambaLayerSS3D(dim=DIM, scan='efficient'))
    profile("MambaLayerSS3D(exh)", MambaLayerSS3D(dim=DIM, scan='exhaustive'))
    profile("IGLOLayer3D", IGLOLayer3D(dim=DIM, img_size=IMG_SIZE))
    profile("IGLOLayer3D+GLUFFN", IGLOLayer3DWithGLUFFN(dim=DIM, img_size=IMG_SIZE))
