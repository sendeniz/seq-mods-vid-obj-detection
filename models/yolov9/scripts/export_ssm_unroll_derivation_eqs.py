"""
Render ssm_unroll_derivation.py's equations via matplotlib mathtext -- same
pattern as export_ssm_convolution_criterion_eqs.py (Manim's own MathTex needs
dvisvgm, not available in this conda env; Pango markup's rise/size attributes
were tried as a live-Text workaround and broke layout -- subscripts fell onto a
separate line instead of staying inline). Pre-rendered PNGs sidestep both
problems: matplotlib's mathtext parser needs no system LaTeX and gives real,
properly-offset subscripts/superscripts.

Usage (seq-obj env, matplotlib available, from models/yolov9/scripts/ -- three
levels up to reach the repo root's manim/ dir):
    conda activate seq-obj
    python export_ssm_unroll_derivation_eqs.py --out-dir ../../../manim/assets/derivations/ssm_unroll_derivation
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
    "conv_eq": (r"$y_t = h_0u_t + h_1u_{t-1} + h_2u_{t-2}$", WHITE_, False),
    # standalone inline symbols for the bottom caption's prose -- caption
    # previously wrote "h_k" as plain text, which doesn't subscript at all
    # outside the mathtext pipeline. GREY_C matches that caption's Text color.
    # h_formula_caption is the SAME formula/size as h_formula below (same
    # EQ_SCALE in the scene, not a separate shrunk copy) -- only the color
    # differs, since the derivation's own white h_formula stays white there.
    "hk_symbol": (r"$h_k$", GREY_C, False),
    "h_formula_caption": (r"$h_k = CA^kB$", GREY_C, False),
    # inline math for the side-notes next to the derivation steps -- same
    # reasoning as hk_symbol/h_formula_caption above, same GREY_C/italic tone
    "note1_eq": (r"$x_t = Ax_{t-1} + Bu_t$", GREY_C, False),
    "note3_eq": (r"$x_{t-1} = Ax_{t-2} + Bu_{t-1}$", GREY_C, False),
    "state_eq": (r"$x_t = Ax_{t-1} + Bu_t, \quad y_t = Cx_t$", BLUE_, False),
    "l1": (r"$y_t = C(Ax_{t-1} + Bu_t)$", WHITE_, False),
    "l2": (r"$= CAx_{t-1} + CBu_t$", WHITE_, False),
    "l3": (r"$= CA(Ax_{t-2} + Bu_{t-1}) + CBu_t$", BLUE_, False),
    "l4": (r"$= CA^2x_{t-2} + CABu_{t-1} + CBu_t$", WHITE_, False),
    "l5": (r"$= CA^kx_{t-k} + \cdots + CABu_{t-1} + CBu_t$", GREY_B, False),
    "final_eq": (r"$y_t = \sum_{k=0}^{\infty} h_k u_{t-k}$", YELLOW_, True),
    "h_formula": (r"$h_k = CA^kB$", WHITE_, False),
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
