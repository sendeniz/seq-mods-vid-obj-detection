"""
Render fft_convolution_derivation.py's equations via matplotlib mathtext -- same
pattern as export_ssm_unroll_derivation_eqs.py (Manim's own MathTex needs dvisvgm,
not available in this conda env; pre-rendered PNGs sidestep that, matplotlib's
mathtext parser needs no system LaTeX and gives real, properly-offset
subscripts/superscripts).

This slide's own final_eq (the SSM-unroll result it opens by recapping) is NOT
regenerated here -- it reuses ../manim/assets/derivations/ssm_unroll_derivation/
final_eq.png directly, same file, for visual continuity with the slide before it.

Usage (seq-obj env, matplotlib available, from models/yolov9/scripts/ -- three
levels up to reach the repo root's manim/ dir):
    conda activate seq-obj
    python export_fft_convolution_eqs.py --out-dir ../../../manim/assets/derivations/fft_convolution
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WHITE_ = "#EEEEEE"
GREY_B = "#BBBBBB"
GREY_C = "#888888"
BLUE_ = "#3C8CFF"
YELLOW_ = "#E9B333"

EQS = {
    # (tex, color, bold)
    # bridges the previous slide's infinite/causal recap (final_eq.png, reused
    # directly) to a finite length-L sequence, which is what DFT/FFT actually
    # operate on -- same h_k/u_{t-k} notation as that slide, just truncated.
    "finite_trunc": (r"$y_t = \sum_{k=0}^{L-1} h_k u_{t-k}$", WHITE_, False),
    # explicit capitalization convention: capital = FFT of the lowercase
    # time-domain signal. Stated once, in the open, rather than implied.
    # "FFT" throughout, not "DFT" -- matches the pipeline diagram's own box
    # labels (FFT / Inverse FFT), one term for the whole slide, not two.
    "dft_def": (r"$Y = \mathrm{FFT}(y), \quad H = \mathrm{FFT}(h), \quad U = \mathrm{FFT}(u)$", GREY_B, False),
    "conv_theorem_eq": (r"$Y = H \odot U$", YELLOW_, True),
    "complexity_direct": (r"$O(L^2)$", WHITE_, True),
    "complexity_fft": (r"$O(L\log L)$", YELLOW_, True),
}


def render(name, tex, color, bold, out_dir, fontsize=28):
    weight = "bold" if bold else "normal"
    fig = plt.figure(figsize=(0.1, 0.1))
    t = fig.text(0, 0, tex, fontsize=fontsize, color=color, fontweight=weight)
    fig.canvas.draw()
    bbox = t.get_window_extent()
    pad = 4
    w = (bbox.width + 2 * pad) / fig.dpi
    h = (bbox.height + 2 * pad) / fig.dpi
    plt.close(fig)

    fig = plt.figure(figsize=(w, h))
    fig.text(0.5, 0.5, tex, fontsize=fontsize, color=color, fontweight=weight,
              ha="center", va="center")
    out_path = out_dir / f"{name}.png"
    fig.savefig(out_path, dpi=300, transparent=True)
    plt.close(fig)
    print(f"saved {out_path}  ({w:.2f}x{h:.2f} in)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (tex, color, bold) in EQS.items():
        render(name, tex, color, bold, out_dir)


if __name__ == "__main__":
    main()
