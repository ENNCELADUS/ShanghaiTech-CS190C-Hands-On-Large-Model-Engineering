from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Academic figure style — NeurIPS single-column (5.5 in text width)
# ---------------------------------------------------------------------------

mpl.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.titlesize": 10,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.4,
        "ytick.major.width": 0.4,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "lines.linewidth": 1.2,
        "lines.markersize": 3,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)

# Refined academic palette — muted, print-safe, no clashing saturation
C_LINE = "#2C5F8A"  # steel blue — val loss curve
C_BEST = "#A03030"  # muted red — best-point annotation
C_DDP = "#5B7FA5"  # slate blue
C_DS = "#E8973A"  # warm amber
C_FSDP = "#6AAB73"  # sage green

COL_W = 5.5  # NeurIPS \textwidth

REPO_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = REPO_ROOT / "figures"

DDP_LOG = REPO_ROOT / "slurm_bonus_cs190c-hw2-bonus_895014.out"
DEEPSPEED_LOG = REPO_ROOT / "slurm_bonus_cs190c-hw2-bonus_894969.out"
FSDP_LOG = REPO_ROOT / "slurm_bonus_cs190c-hw2-bonus_895012.out"


STEP_RE = re.compile(
    r"^\[step\s+(?P<step>\d+)\]\s+val_loss=(?P<loss>[0-9.]+)\s+\|\s+val_perplexity=(?P<ppl>[0-9.]+)$"
)
BENCHMARK_RE = re.compile(
    r"^\[benchmark\]\s+cuda_max_memory_allocated_gib=(?P<allocated>[0-9.]+).*?"
    r"train_tokens_per_second=(?P<tps>[0-9.]+)$"
)


def parse_val_curve(path: Path) -> tuple[list[int], list[float]]:
    steps: list[int] = []
    losses: list[float] = []
    for line in path.read_text().splitlines():
        match = STEP_RE.match(line.strip())
        if match:
            steps.append(int(match.group("step")))
            losses.append(float(match.group("loss")))
    if not steps:
        raise ValueError(f"No validation steps found in {path}")
    return steps, losses


def parse_backend_metrics(path: Path) -> tuple[float, float]:
    for line in path.read_text().splitlines():
        match = BENCHMARK_RE.match(line.strip())
        if match:
            allocated = float(match.group("allocated"))
            tps = float(match.group("tps"))
            return allocated, tps
    raise ValueError(f"No benchmark line found in {path}")


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    ax.tick_params(colors="#444444")


def make_figure_1() -> None:
    """Validation loss curve — clean line, minimal annotation."""
    steps, losses = parse_val_curve(DDP_LOG)

    fig, ax = plt.subplots(figsize=(COL_W, 2.8))
    ax.plot(
        steps,
        losses,
        color=C_LINE,
        linewidth=1.2,
        marker="o",
        markersize=2.2,
        markeredgewidth=0,
        zorder=2,
    )
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation loss")
    ax.set_xticks(steps[::2])
    ax.set_xlim(min(steps), max(steps))
    style_axes(ax)

    best_idx = min(range(len(losses)), key=losses.__getitem__)
    ax.scatter(
        [steps[best_idx]],
        [losses[best_idx]],
        color=C_BEST,
        s=22,
        zorder=3,
        edgecolors="white",
        linewidths=0.4,
    )
    ax.annotate(
        f"best $= {losses[best_idx]:.4f}$",
        xy=(steps[best_idx], losses[best_idx]),
        xytext=(-58, 12),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": C_BEST, "lw": 0.7, "shrinkB": 2},
        fontsize=7.5,
        color=C_BEST,
    )

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "final_ddp_val_loss_curve.pdf")
    fig.savefig(FIGURES_DIR / "final_ddp_val_loss_curve.png")
    plt.close(fig)


def make_backend_comparison() -> None:
    """Side-by-side bar charts: memory + throughput in one figure."""
    ddp_alloc, ddp_tps = parse_backend_metrics(DDP_LOG)
    ds_alloc, ds_tps = parse_backend_metrics(DEEPSPEED_LOG)
    fsdp_alloc, fsdp_tps = parse_backend_metrics(FSDP_LOG)

    labels = ["DDP", "DeepSpeed", "FSDP"]
    colors = [C_DDP, C_DS, C_FSDP]
    allocs = [ddp_alloc, ds_alloc, fsdp_alloc]
    tputs = [ddp_tps, ds_tps, fsdp_tps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL_W, 2.6))

    # --- Left: memory ---
    bars1 = ax1.bar(
        labels, allocs, color=colors, width=0.58, edgecolor="white", linewidth=0.5
    )
    ax1.set_ylabel("Alloc.\ memory / GPU (GiB)")
    style_axes(ax1)
    lo = min(allocs) * 0.88
    hi = max(allocs) * 1.08
    ax1.set_ylim(lo, hi)
    for bar, v in zip(bars1, allocs):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (hi - lo) * 0.02,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#333333",
        )

    # --- Right: throughput ---
    bars2 = ax2.bar(
        labels, tputs, color=colors, width=0.58, edgecolor="white", linewidth=0.5
    )
    ax2.set_ylabel("Tokens per second")
    style_axes(ax2)
    lo2 = 0
    hi2 = max(tputs) * 1.12
    ax2.set_ylim(lo2, hi2)
    for bar, v in zip(bars2, tputs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + hi2 * 0.012,
            f"{v:,.0f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#333333",
        )

    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIGURES_DIR / "backend_comparison.pdf")
    fig.savefig(FIGURES_DIR / "backend_comparison.png")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    make_figure_1()
    make_backend_comparison()


if __name__ == "__main__":
    main()
