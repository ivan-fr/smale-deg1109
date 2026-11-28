#!/usr/bin/env python3
"""
Generate publication-quality figure (PDF + PNG) of the certified Smale counterexample:
  Panel (a): Critical-point geometry in C showing the ellip85 Pac-Man contour, anchor a,
             and the exact high-multiplicity upper-jaw cusp c_tip, with a clean non-overlapping
             zoom inset placed in the hollow interior of the contour.
  Panel (b): Equioscillating Smale ratio excess (|R_j| - 1) * 1e6 across all critical points,
             demonstrating strict global positivity above the Smale threshold |R| = 1.
"""
import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from newton_mult import load_state, eval_ratios_and_jac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--out-pdf", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    u, s, m = load_state(args.state)
    deg = int(np.sum(m)) + 1
    _, ar, _ = eval_ratios_and_jac(u, s, m, h_sub=0.005, need_jac=False)

    cusp_mask = m > 1
    simple_s = s[~cusp_mask]
    cusp_s = s[cusp_mask]
    cusp_m = m[cusp_mask]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.1), gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.24})

    # Panel (a): Complex plane geometry
    ax1.scatter(simple_s.real, simple_s.imag, s=5, c="#1f5aa6", alpha=0.90,
                label=f"Simple critical points ({len(simple_s):,})", zorder=3)
    if len(cusp_s) > 0:
        ax1.scatter(cusp_s.real, cusp_s.imag, s=110, c="#d62728", marker="*",
                    edgecolors="black", linewidths=0.6,
                    label=f"Exact cusp ($m = {int(cusp_m[0])}$)", zorder=5)
    ax1.scatter([u.real], [u.imag], s=75, c="#2ca02c", marker="D",
                edgecolors="black", linewidths=0.6, label=r"Anchor $a \in \mathbb{Q}(i)$", zorder=5)

    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlim(-0.92, 0.86)
    ax1.set_ylim(-1.05, 1.05)
    ax1.set_xlabel(r"$\operatorname{Re}(z)$", fontsize=11)
    ax1.set_ylabel(r"$\operatorname{Im}(z)$", fontsize=11)
    ax1.set_title(f"(a) Degree-{deg:,} Critical-Point Geometry", fontsize=12, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.35)
    # Place legend cleanly in lower-left corner outside the curve (or bottom-center-left)
    ax1.legend(loc="lower left", fontsize=8.3, framealpha=0.95, edgecolor="#cccccc")

    # Clean non-overlapping zoom inset inside the hollow center-left interior of the Pac-Man!
    if len(cusp_s) > 0:
        axins = ax1.inset_axes([0.21, 0.34, 0.38, 0.38])
        axins.scatter(simple_s.real, simple_s.imag, s=14, c="#1f5aa6", zorder=3)
        axins.scatter(cusp_s.real, cusp_s.imag, s=120, c="#d62728", marker="*",
                      edgecolors="black", linewidths=0.6, zorder=5)
        axins.scatter([u.real], [u.imag], s=60, c="#2ca02c", marker="D",
                      edgecolors="black", linewidths=0.6, zorder=5)
        axins.set_xlim(0.41, 0.72)
        axins.set_ylim(-0.44, 0.26)
        axins.set_aspect("equal")
        axins.tick_params(labelsize=7.2)
        axins.grid(True, ls=":", alpha=0.45)
        axins.set_title("Mouth & Cusp Zoom", fontsize=8.5, fontweight="bold", pad=3)
        for spine in axins.spines.values():
            spine.set_edgecolor("#444444")
            spine.set_linewidth(0.9)

    # Panel (b): Smale ratio excess (|R_j| - 1) * 1e6
    idx = np.arange(len(ar))
    excess_ppm = (ar - 1.0) * 1e6
    ax2.plot(idx[~cusp_mask], excess_ppm[~cusp_mask], lw=1.3, color="#1f5aa6",
             label=f"Simple critical points ({len(simple_s):,})")
    if len(cusp_s) > 0:
        ax2.scatter(idx[cusp_mask], excess_ppm[cusp_mask], s=115, c="#d62728", marker="*",
                    edgecolors="black", linewidths=0.6, zorder=5,
                    label=f"Exact cusp ($m = {int(cusp_m[0])}$)")
    ax2.axhline(0.0, color="black", ls="--", lw=1.0, label="Smale threshold ($|R| = 1$)")
    ax2.axhline(excess_ppm.min(), color="#2ca02c", ls=":", lw=1.3,
                label=rf"Global min: $1 + {excess_ppm.min():.3f} \times 10^{{-6}}$")
    ax2.set_xlabel("Critical-point index $j$", fontsize=11)
    ax2.set_ylabel(r"Smale ratio excess $(|R_j| - 1) \times 10^6$ (ppm)", fontsize=11)
    ax2.set_title(f"(b) Equioscillating Critical-Value Spectrum ($N = {deg:,}$)", fontsize=12, fontweight="bold")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.95, edgecolor="#cccccc")
    hi_y = max(excess_ppm.max() * 1.45, excess_ppm.min() * 1.6 + 2.0)
    ax2.set_ylim(-max(0.6, 0.25 * hi_y), hi_y)

    fig.savefig(args.out_pdf, bbox_inches="tight")
    fig.savefig(args.out_png, dpi=240, bbox_inches="tight")
    print(f"[FIGURE] Saved {args.out_pdf} and {args.out_png}")


if __name__ == "__main__":
    main()
