"""Week 2 experiments (README §7). Run from this folder:

    python3 experiments.py

Writes results/week2_results.csv and plots/*.png. Uses the closed-form
run_gemm(), which is validated against the cycle-accurate path by the tests
and by check_models() below.
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from array_2d import SystolicArray

HERE = os.path.dirname(os.path.abspath(__file__))
PLOTS = os.path.join(HERE, "plots")
RESULTS = os.path.join(HERE, "results")

# Chart styling: one recessive grid, thin marks, text in text inks.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150,
})


def gemm(rows, cols, m, k, n, db=False):
    _, st = SystolicArray(rows, cols, double_buffer_weights=db).run_gemm(
        m, k, n, compute_result=False)
    return st


def row(exp, rows, cols, m, k, n, db, st):
    d = {"experiment": exp, "rows": rows, "cols": cols, "m": m, "k": k, "n": n,
         "double_buffer": db}
    d.update(st.as_dict())
    d.update({f"loss_{k}": round(v, 6) for k, v in st.loss_breakdown().items()})
    return d


def check_models():
    """Cycle-accurate vs closed form on a few small ragged GEMMs."""
    rng = np.random.default_rng(0)
    for R, C, m, k, n in [(4, 4, 6, 10, 7), (3, 5, 9, 7, 12), (8, 8, 5, 20, 9)]:
        for db in (False, True):
            a = rng.integers(-4, 5, (m, k))
            b = rng.integers(-4, 5, (k, n))
            res, cyc = SystolicArray(R, C, db).run_gemm_accurate(a, b)
            st = gemm(R, C, m, k, n, db)
            assert np.array_equal(res, a @ b) and cyc == st.total_cycles


def pct_axis(ax):
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))


def main():
    os.makedirs(PLOTS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    check_models()
    rows = []

    # 1. Square GEMMs on 32x32
    sizes = [32, 64, 128, 256, 512, 1024]
    sq = [gemm(32, 32, s, s, s) for s in sizes]
    rows += [row("square", 32, 32, s, s, s, False, st) for s, st in zip(sizes, sq)]

    # 2. Edge effects: K sweep, M = N = 256 on 32x32
    ks = [32, 33, 64, 65, 96, 100, 128]
    edge = [gemm(32, 32, 256, k, 256) for k in ks]
    rows += [row("edge", 32, 32, 256, k, 256, False, st) for k, st in zip(ks, edge)]
    k_dense = list(range(1, 161))
    u_dense = [gemm(32, 32, 256, k, 256).utilization for k in k_dense]

    # 3. Skinny GEMMs
    skinny_k = [8, 16, 32]
    skinny = [gemm(32, 32, 1024, k, 1024) for k in skinny_k]
    rows += [row("skinny", 32, 32, 1024, k, 1024, False, st)
             for k, st in zip(skinny_k, skinny)]

    # 4. Array size on a fixed 256^3 GEMM
    arrays = [8, 16, 32, 64]
    arr = [gemm(a, a, 256, 256, 256) for a in arrays]
    rows += [row("array_size", a, a, 256, 256, 256, False, st)
             for a, st in zip(arrays, arr)]

    # 5. Weight load: naive vs double-buffered, K = N = 512 on 32x32 (256 tiles)
    ms = [8, 16, 32, 64, 128, 256, 512, 1024]
    wl_naive = [gemm(32, 32, m, 512, 512, False) for m in ms]
    wl_db = [gemm(32, 32, m, 512, 512, True) for m in ms]
    rows += [row("weight_load", 32, 32, m, 512, 512, False, st) for m, st in zip(ms, wl_naive)]
    rows += [row("weight_load", 32, 32, m, 512, 512, True, st) for m, st in zip(ms, wl_db)]

    with open(os.path.join(RESULTS, "week2_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- Plot 1: utilization vs square size, with the loss breakdown ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.plot(sizes, [s.utilization for s in sq], color=BLUE, lw=2, marker="o", ms=6)
    for s, st in zip(sizes, sq):
        ax1.annotate(f"{st.utilization:.0%}", (s, st.utilization),
                     textcoords="offset points", xytext=(0, 8), ha="center",
                     color=TEXT, fontsize=9)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(sizes, [str(s) for s in sizes])
    ax1.grid(axis="x", visible=False)
    pct_axis(ax1)
    ax1.set_xlabel("M = K = N")
    ax1.set_ylabel("Utilization")
    ax1.set_title("Square GEMMs on 32×32: fill/drain amortises",
                  loc="left", color=TEXT, fontsize=10)

    parts = [("useful", "Useful", BLUE), ("fill_drain", "Fill/drain", ORANGE),
             ("weight_load", "Weight load", AQUA)]   # partial-tile loss is 0: all multiples of 32
    x = np.arange(len(sizes))
    bottom = np.zeros(len(sizes))
    for key, label, col in parts:
        vals = np.array([s.loss_breakdown()[key] for s in sq])
        ax2.bar(x, vals, bottom=bottom, color=col, label=label, width=0.6,
                edgecolor="white", linewidth=1.5)
        bottom += vals
    ax2.set_xticks(x, [str(s) for s in sizes])
    ax2.grid(axis="x", visible=False)
    pct_axis(ax2)
    ax2.set_xlabel("M = K = N")
    ax2.set_ylabel("Share of PE-cycles")
    ax2.set_title("Where the PE-cycles go", loc="left", color=TEXT, fontsize=10)
    ax2.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "square_utilization.png"))
    plt.close(fig)

    # ---- Plot 2: the sawtooth ----
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(k_dense, u_dense, color=BLUE, lw=2)
    ax.plot(ks, [s.utilization for s in edge], "o", color=BLUE, ms=7,
            markeredgecolor="white", markeredgewidth=1.5)
    for k_, st in zip(ks, edge):
        ax.annotate(f"K={k_}\n{st.utilization:.0%}", (k_, st.utilization),
                    textcoords="offset points",
                    xytext=(0, 10) if k_ % 32 == 0 else ((14, -30) if k_ == 100 else (0, -26)),
                    ha="center", color=TEXT, fontsize=8)
    for b in (32, 64, 96, 128, 160):
        ax.axvline(b, color=GRID, lw=1, zorder=0)
    pct_axis(ax)
    ax.set_xlim(0, 162)
    ax.set_xticks([0, 32, 64, 96, 128, 160])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("K (reduction dimension), M = N = 256")
    ax.set_ylabel("Utilization")
    ax.set_title("Edge effects on a 32×32 array: one row past a multiple of 32 costs a whole tile",
                 loc="left", color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "edge_sawtooth.png"))
    plt.close(fig)

    # ---- Plot 3: array size, two panels (no dual axis) ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    labels = [f"{a}×{a}" for a in arrays]
    ax1.bar(labels, [s.total_cycles for s in arr], color=BLUE, width=0.6)
    for i, st in enumerate(arr):
        ax1.annotate(f"{st.total_cycles:,}", (i, st.total_cycles), textcoords="offset points",
                     xytext=(0, 4), ha="center", color=TEXT, fontsize=8)
    ax1.set_ylabel("Total cycles")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax1.grid(axis="x", visible=False)
    ax1.set_title("256³ GEMM: cycles", loc="left", color=TEXT, fontsize=10)
    ax2.bar(labels, [s.utilization for s in arr], color=BLUE, width=0.6)
    for i, st in enumerate(arr):
        ax2.annotate(f"{st.utilization:.0%}", (i, st.utilization), textcoords="offset points",
                     xytext=(0, 4), ha="center", color=TEXT, fontsize=8)
    pct_axis(ax2)
    ax2.grid(axis="x", visible=False)
    ax2.set_ylabel("Utilization")
    ax2.set_title("256³ GEMM: utilization", loc="left", color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "array_size.png"))
    plt.close(fig)

    # ---- Plot 4: weight load, naive vs double-buffered ----
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(ms, [s.utilization for s in wl_db], color=ORANGE, lw=2, marker="o", ms=6)
    ax.plot(ms, [s.utilization for s in wl_naive], color=BLUE, lw=2, marker="o", ms=6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms, [str(m) for m in ms])
    ax.grid(axis="x", visible=False)
    pct_axis(ax)
    ax.set_xlabel("M (rows of A streamed per tile), K = N = 512, 256 tiles")
    ax.set_ylabel("Utilization")
    ax.legend(["Double-buffered", "Naive"], frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Weight double-buffering matters most when M is small",
                 loc="left", color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "weight_load.png"))
    plt.close(fig)

    return rows


if __name__ == "__main__":
    rows = main()
    for r in rows:
        print(r["experiment"], r["rows"], r["cols"], r["m"], r["k"], r["n"],
              r["double_buffer"], r["tiles"], r["total_cycles"],
              f'{r["utilization"]:.4f}',
              r["loss_useful"], r["loss_fill_drain"], r["loss_weight_load"],
              r["loss_partial_tile"], r["total_bytes"])
