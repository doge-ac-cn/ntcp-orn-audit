#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig1_design.py - Figure 1 of the manuscript: study-design schematic (cohort and models -> three experiments -> judging designs and readings). Illustrative only, no result numbers;
counts shown in the figure (patients, events, models, repeats) match the Methods section.
Layout: text is measured in inches to size each box (auto layout), three columns joined by merging connectors; if the total width exceeds the page, font size shrinks proportionally.
Output: figures/fig1_design.png / .pdf (repo figures directory by default).
Usage: python3 fig1_design.py [--outdir DIR]
"""
import argparse
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

NAVY, RED, ORANGE, GREY = "#1f4e79", "#c0504d", "#8a5a0a", "#5a5a5a"
BODY, TITLE = 6.6, 7.6          # starting font sizes (pt); shrunk as a whole if too wide
PAD, GAP, COL_GAP, VGAP = 0.085, 0.045, 0.42, 0.20     # inches
WIDTH, DPI = 7.2, 400

COLS = [
    [("Cohort", NAVY, ["1,129 patients with head-and-neck cancer",
                       "198 events of osteoradionecrosis (ORN)",
                       "362 deaths; 295 before ORN, the competing events",
                       "Horizons: 24 and 60 months"]),
     ("Models", NAVY, ["Reference model: Cox with lasso penalty,",
                       "63 covariates, penalty by inner cross-validation",
                       "8 defect variants (4 fixed-window logistic),",
                       "2 control models,",
                       "1 model with subgroup interaction terms"])],
    [("Experiment 1  Defect variants", RED, ["Full cohort; repeated 10-fold cross-validation",
                                             "with 100 fold assignments;",
                                             "paired differences between models",
                                             "Judged by design 1"]),
     ("Experiment 2  Cohort size", RED, ["Event-stratified subcohorts of 150 to 1,129",
                                         "patients; 100 per size (40 at 150 and 200)",
                                         "Judged by design 1"]),
     ("Experiment 3  Repair", RED, ["300 splits into 70% training and 30% held out;",
                                    "affine and spline recalibration judged by",
                                    "designs 1, 2, 3 and 5; stepwise recalibration",
                                    "and model update judged by design 2"])],
    [("Ways of judging predictions", ORANGE, ["1  Cross-fitted pooled: all out-of-fold",
                                              "     predictions",
                                              "2  Single hold-out: each held-out part",
                                              "     (about 50 events)",
                                              "3  Single-draw pooled: one held-out",
                                              "     prediction per patient (168 events)",
                                              "4  Ensemble pooled: per-patient mean",
                                              "     over repeats (descriptive only)",
                                              "5  Judging on 30% subsets: same pooled",
                                              "     predictions, fewer events"]),
     ("Metrics and intervals", GREY, ["Discrimination, calibration, net benefit",
                                      "Acceptance criterion: bootstrap slope interval",
                                      "     within 0.6 to 1.5 and mean integrated",
                                      "     calibration index (ICI) \u2264 0.05",
                                      "Patient-level bootstrap of fixed predictions"])],
]


def measure(body, title):
    """Measure the width, height and title height each box needs, in inches, on a throwaway canvas."""
    fig = plt.figure(figsize=(8, 5), dpi=DPI)       # measuring resolution must equal the output: at low dpi small-font glyph widths round to whole pixels and measure too small
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    fig.canvas.draw()
    inv = fig.dpi_scale_trans.inverted()

    def ext(t):
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        return x1 - x0, y1 - y0

    rects = []
    for ci, col in enumerate(COLS):
        for name, color, lines in col:
            tt = ax.text(0, 0, name, fontsize=title, fontweight="bold", color=color)
            bt = ax.text(0, 0, "\n".join(lines), fontsize=body, linespacing=1.38)
            tw, th = ext(tt)
            bw, bh = ext(bt)
            tt.remove()
            bt.remove()
            rects.append({"col": ci, "title": name, "color": color, "lines": lines,
                          "w": max(tw, bw) + 2 * PAD, "h": th + GAP + bh + 2 * PAD, "th": th})
    plt.close(fig)
    return rects


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=GREY, shrinkA=0, shrinkB=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[1] / "figures"))
    a = ap.parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    body, title = BODY, TITLE
    rects = measure(body, title)
    margin = 0.12                                  # combined left/right margins
    for _ in range(6):                             # shrink font proportionally and re-measure until it fits
        col_w = [max(r["w"] for r in rects if r["col"] == ci) for ci in range(3)]
        avail = WIDTH - margin - 2 * COL_GAP
        if sum(col_w) <= avail:
            break
        f = max(avail / sum(col_w), 0.9)
        body, title = body * f, title * f
        rects = measure(body, title)
    col_w = [max(r["w"] for r in rects if r["col"] == ci) for ci in range(3)]
    col_h = [sum(r["h"] for r in rects if r["col"] == ci) + VGAP * (sum(1 for r in rects if r["col"] == ci) - 1)
             for ci in range(3)]
    height = max(col_h) + 0.16
    x0 = (WIDTH - sum(col_w) - 2 * COL_GAP) / 2
    col_x = [x0, x0 + col_w[0] + COL_GAP, x0 + col_w[0] + col_w[1] + 2 * COL_GAP]
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, height)
    ax.axis("off")
    for ci in range(3):
        y = height / 2 + col_h[ci] / 2
        for r in [q for q in rects if q["col"] == ci]:
            r["x"], r["y"] = col_x[ci], y - r["h"]
            r["w"] = col_w[ci]                    # every box spans its full column: aligned left and right edges
            ax.add_patch(FancyBboxPatch((r["x"], r["y"]), r["w"], r["h"], boxstyle=f"round,pad=0,rounding_size={0.07}",
                                        fc="white", ec=r["color"], lw=0.9))
            ax.text(r["x"] + PAD, r["y"] + r["h"] - PAD, r["title"], fontsize=title, fontweight="bold",
                    color=r["color"], va="top", ha="left")
            ax.text(r["x"] + PAD, r["y"] + r["h"] - PAD - r["th"] - GAP, "\n".join(r["lines"]), fontsize=body,
                    color="#1a1a1a", va="top", ha="left", linespacing=1.38)
            r["mid"] = r["y"] + r["h"] / 2
            y = r["y"] - VGAP

    def bracket(col_from, col_to, x_from, x_to):
        src = [r for r in rects if r["col"] == col_from]
        dst = [r for r in rects if r["col"] == col_to]
        xm = (x_from + x_to) / 2
        ax.plot([xm, xm], [dst[-1]["mid"], dst[0]["mid"]], color=GREY, lw=0.9)
        for r in dst:
            arrow(ax, (xm, r["mid"]), (x_to, r["mid"]))
        for r in src:
            arrow(ax, (x_from, r["mid"]), (xm, r["mid"]))

    bracket(0, 1, col_x[0] + col_w[0] + 0.01, col_x[1] - 0.01)

    # experiment -> judging routing: one vertical trunk between the columns, three horizontal stubs in,
    # a single arrowhead into the judging box (each experiment states which designs it is judged by)
    jbox = [r for r in rects if r["title"].startswith("Ways of judging")][0]
    ebox = {k: [r for r in rects if r["title"].startswith(f"Experiment {k}")][0] for k in (1, 2, 3)}
    x_out = col_x[1] + col_w[1] - 0.01
    xj = jbox["x"] - 0.01
    xm = (x_out + xj) / 2
    ys = [ebox[k]["mid"] for k in (1, 2, 3)]
    ax.plot([xm, xm], [min(ys), max(ys)], color=GREY, lw=0.9)
    for k in (1, 2, 3):
        arrow(ax, (x_out, ebox[k]["mid"]), (xm, ebox[k]["mid"]))
    arrow(ax, (xm, jbox["mid"]), (xj, jbox["mid"]))

    r3 = [r for r in rects if r["col"] == 2]
    arrow(ax, (col_x[2] + col_w[2] / 2, r3[0]["y"] - 0.005), (col_x[2] + col_w[2] / 2, r3[1]["y"] + r3[1]["h"] + 0.005))

    fig.savefig(outdir / "fig1_design.png", dpi=400, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(outdir / "fig1_design.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"-> {outdir / 'fig1_design.png'} (body {body:.1f} pt, height {height:.2f} in)")


if __name__ == "__main__":
    main()
