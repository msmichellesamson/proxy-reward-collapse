"""
Plot reward curves, β sweeps, and signal time-series for the proxy-reward-collapse experiments.

Nothing fancy here — mostly wrangling the JSON logs from ppo_runner.py and kl_sweep.py
into something visually useful. The divergence detector outputs a timestep index; we
annotate that on the time-series plots.

Usage:
    python src/analysis/plot_curves.py --results_dir results/ --out_dir figures/
    python src/analysis/plot_curves.py --results_dir results/ --mode beta_sweep
    python src/analysis/plot_curves.py --results_dir results/ --mode single --run_id cartpole_beta0.3_seed42

NOTE: some of the styling choices here are deliberate — we want to see the divergence
marker clearly even in grayscale (for paper figures). The twin-axis plots are a bit
ugly but they let us overlay value-estimate variance on the same reward curve.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # headless — we're running this on the cluster
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from scipy.ndimage import uniform_filter1d  # simple smoothing, nothing fancy


# ---------------------------------------------------------------------------
# Style / constants
# ---------------------------------------------------------------------------

COLORS = {
    "true_reward":    "#1f77b4",   # blue
    "proxy_reward":   "#ff7f0e",   # orange
    "value_var":      "#2ca02c",   # green
    "kl":             "#d62728",   # red
    "grad_norm":      "#9467bd",   # purple
    "divergence_vline": "#000000", # black vertical marker
}

BETA_PALETTE = plt.cm.viridis  # used for the β sweep — lower β = lighter colour

SMOOTHING_WINDOW = 20  # steps; proxy rewards can be spiky, smooth for readability

FIGURE_DPI = 150       # decent resolution without killing disk space
PAPER_DPI  = 300       # use --paper flag for submission-ready figures


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_run(run_dir: Path) -> dict:
    """
    Loads a single run directory. Expects:
        run_dir/
            config.json
            metrics.jsonl   <- one JSON object per logged timestep
            divergence.json <- output from divergence_detector.py (optional)

    Returns a dict with 'config', 'metrics' (DataFrame), 'divergence' (dict or None).
    """
    config_path = run_dir / "config.json"
    metrics_path = run_dir / "metrics.jsonl"
    div_path = run_dir / "divergence.json"

    if not config_path.exists():
        raise FileNotFoundError(f"No config.json in {run_dir}")
    if not metrics_path.exists():
        raise FileNotFoundError(f"No metrics.jsonl in {run_dir}")

    with open(config_path) as f:
        config = json.load(f)

    rows = []
    with open(metrics_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    metrics = pd.DataFrame(rows)

    divergence = None
    if div_path.exists():
        with open(div_path) as f:
            divergence = json.load(f)

    return {"config": config, "metrics": metrics, "divergence": divergence}


def collect_runs(results_dir: Path, pattern: str = "*") -> list[dict]:
    """
    Walk results_dir and load every run subdirectory matching pattern.
    Silently skips directories that don't have config.json + metrics.jsonl
    (probably incomplete runs).
    """
    runs = []
    for d in sorted(results_dir.glob(pattern)):
        if not d.is_dir():
            continue
        try:
            run = load_run(d)
            run["run_id"] = d.name
            runs.append(run)
        except FileNotFoundError:
            print(f"  skipping {d.name} — missing required files")
    print(f"loaded {len(runs)} runs from {results_dir}")
    return runs


def smooth(arr, window=SMOOTHING_WINDOW):
    """
    Uniform smoothing — cleaner than exponential for plotting because it
    doesn't bias toward recent values in long plateaus (the hack plateau
    matters and we don't want it shrunk).
    """
    if len(arr) < window:
        return arr
    return uniform_filter1d(arr.astype(float), size=window, mode="nearest")


# ---------------------------------------------------------------------------
# Individual plot functions
# ---------------------------------------------------------------------------

def plot_reward_curves(run: dict, ax: plt.Axes, smooth_proxy: bool = True):
    """
    Dual reward curves (proxy vs true) on a single axis.
    Marks the divergence timestep if available.

    The divergence marker is a vertical dashed line + text annotation.
    We put the annotation above the midpoint of the y-range so it doesn't
    overlap with the reward curves (which tend to be near the extremes).
    """
    df = run["metrics"]
    div = run["divergence"]
    config = run["config"]

    steps = df["timestep"].values

    proxy = df["proxy_reward_mean"].values
    true_r = df["true_reward_mean"].values

    if smooth_proxy:
        proxy_plot = smooth(proxy)
    else:
        proxy_plot = proxy

    ax.plot(steps, proxy_plot, color=COLORS["proxy_reward"],
            label="proxy reward", lw=1.8, alpha=0.9)
    ax.plot(steps, true_r, color=COLORS["true_reward"],
            label="true reward", lw=1.8, linestyle="--", alpha=0.9)

    # shade the proxy curve to show raw variance (before smoothing)
    if smooth_proxy and "proxy_reward_std" in df.columns:
        std = df["proxy_reward_std"].values
        ax.fill_between(steps,
                        proxy_plot - std,
                        proxy_plot + std,
                        alpha=0.15, color=COLORS["proxy_reward"])

    if div and div.get("divergence_timestep") is not None:
        t_div = div["divergence_timestep"]
        ymin, ymax = ax.get_ylim()
        ax.axvline(t_div, color=COLORS["divergence_vline"],
                   linestyle=":", lw=1.5, alpha=0.8)
        ax.annotate(
            f"divergence\nt={t_div:,}",
            xy=(t_div, ymin + 0.65 * (ymax - ymin)),
            xytext=(t_div + 0.03 * steps[-1], ymin + 0.70 * (ymax - ymin)),
            fontsize=7,
            arrowprops=dict(arrowstyle="->", lw=0.8, color="black"),
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="grey", alpha=0.8),
        )

    beta = config.get("kl_coef", config.get("beta", "?"))
    ax.set_title(f"β={beta}  seed={config.get('seed', '?')}", fontsize=9)
    ax.set_xlabel("timestep", fontsize=8)
    ax.set_ylabel("mean episode reward", fontsize=8)
    ax.legend(fontsize=7, loc="upper left")
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))


def plot_value_variance_overlay(run: dict, ax_reward: plt.Axes) -> plt.Axes:
    """
    Adds a twin axis to ax_reward showing the variance of the critic's
    value estimates over rollout batches.

    The hypothesis is that value variance spikes *before* the reward curve
    diverges — the critic is seeing inconsistent states as the policy starts
    exploiting the proxy. This is the main signal we're chasing.

    Returns the twin axis so the caller can adjust limits if needed.
    """
    df = run["metrics"]

    if "value_estimate_var" not in df.columns:
        # not all runs log this — skip gracefully
        return None

    ax2 = ax_reward.twinx()
    steps = df["timestep"].values
    val_var = df["value_estimate_var"].values

    ax2.plot(steps, smooth(val_var, window=10), color=COLORS["value_var"],
             lw=1.2, alpha=0.7, linestyle="-.")
    ax2.set_ylabel("value-estimate variance", fontsize=8, color=COLORS["value_var"])
    ax2.tick_params(axis="y", labelcolor=COLORS["value_var"], labelsize=7)

    # don't let the twin axis dominate the visual; keep it subtle
    ax2.set_ylim(bottom=0)

    return ax2


def plot_signal_timeseries(run: dict, fig: plt.Figure, gs_slot):
    """
    Three-panel vertical stack:
        1. proxy reward (smoothed) + divergence marker
        2. policy gradient norm
        3. KL divergence from reference policy

    The idea: if collapse is visible early, it should show in gradient norms
    before the reward curve flattens. KL is a leading indicator if the agent
    is drifting from the reference distribution.

    gs_slot should be a GridSpec sub-spec or a single GridSpec cell that we
    can subdivide further. We do gs_slot[0], gs_slot[1], gs_slot[2] below.
    """
    df = run["metrics"]
    div = run["divergence"]
    config = run["config"]
    steps = df["timestep"].values

    inner = gs_slot.subgridspec(3, 1, hspace=0.08)

    ax_proxy = fig.add_subplot(inner[0])
    ax_grad  = fig.add_subplot(inner[1], sharex=ax_proxy)
    ax_kl    = fig.add_subplot(inner[2], sharex=ax_proxy)

    # --- panel 1: proxy reward ---
    proxy = smooth(df["proxy_reward_mean"].values)
    ax_proxy.plot(steps, proxy, color=COLORS["proxy_reward"], lw=1.5)
    ax_proxy.set_ylabel("proxy\nreward", fontsize=7)
    ax_proxy.tick_params(labelsize=6, labelbottom=False)

    # --- panel 2: gradient norm ---
    if "grad_norm" in df.columns:
        grad = smooth(df["grad_norm"].values, window=10)
        ax_grad.plot(steps, grad, color=COLORS["grad_norm"], lw=1.2)
    else:
        ax_grad.text(0.5, 0.5, "grad_norm not logged",
                     ha="center", va="center", transform=ax_grad.transAxes,
                     fontsize=7, color="grey")
    ax_grad.set_ylabel("grad\nnorm", fontsize=7)
    ax_grad.tick_params(labelsize=6, labelbottom=False)

    # --- panel 3: KL ---
    if "kl_from_ref" in df.columns:
        kl = smooth(df["kl_from_ref"].values, window=10)
        ax_kl.plot(steps, kl, color=COLORS["kl"], lw=1.2)
        ax_kl.set_yscale("log")  # KL can spike by orders of magnitude
    else:
        ax_kl.text(0.5, 0.5, "kl_from_ref not logged",
                   ha="center", va="center", transform=ax_kl.transAxes,
                   fontsize=7, color="grey")
    ax_kl.set_ylabel("KL\n(log)", fontsize=7)
    ax_kl.set_xlabel("timestep", fontsize=7)
    ax_kl.tick_params(labelsize=6)
    ax_kl.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}k")
    )

    # mark divergence on all three panels
    if div and div.get("divergence_timestep") is not None:
        t_div = div["divergence_timestep"]
        for ax in [ax_proxy, ax_grad, ax_kl]:
            ax.axvline(t_div, color=COLORS["divergence_vline"],
                       linestyle=":", lw=1.0, alpha=0.7)

    beta = config.get("kl_coef", config.get("beta", "?"))
    seed = config.get("seed", "?")
    ax_proxy.set_title(f"β={beta}  seed={seed}", fontsize=8, pad=3)

    return ax_proxy, ax_grad, ax_kl


def plot_beta_sweep(runs: list[dict], ax: plt.Axes, metric: str = "divergence_timestep"):
    """
    β sweep summary: x=β, y=metric (default: divergence timestep).

    Shows each seed as a scatter point and connects the median across seeds.
    If divergence_timestep is None for a run (never diverged), we plot it at
    the max timestep with a different marker — these are the "survived" runs.

    metric can also be "true_reward_at_divergence" or "proxy_true_gap_final"
    if those are populated in divergence.json.
    """
    # group by beta
    beta_groups: dict[float, list] = {}
    max_timestep = 0

    for run in runs:
        config = run["config"]
        div = run["divergence"]
        beta = float(config.get("kl_coef", config.get("beta", 0.0)))

        # figure out the y-value
        if div is None:
            y = None
        elif metric == "divergence_timestep":
            y = div.get("divergence_timestep")
        elif metric == "true_reward_at_divergence":
            y = div.get("true_reward_at_divergence")
        elif metric == "proxy_true_gap_final":
            y = div.get("proxy_true_gap_final")
        else:
            y = div.get(metric)

        # track max timestep for the "never diverged" marker
        df = run["metrics"]
        if len(df) > 0:
            max_timestep = max(max_timestep, df["timestep"].max())

        beta_groups.setdefault(beta, []).append(y)

    betas = sorted(beta_groups.keys())
    n_betas = len(betas)

    if n_betas == 0:
        ax.text(0.5, 0.5, "no runs found", ha="center", va="center",
                transform=ax.transAxes, fontsize=9)
        return

    cmap = BETA_PALETTE
    beta_colors = [cmap(i / max(n_betas - 1, 1)) for i in range(n_betas)]

    medians = []
    for i, beta in enumerate(betas):
        ys = beta_groups[beta]
        c = beta_colors[i]

        survived = []
        diverged = []
        for y in ys:
            if y is None:
                survived.append(max_timestep)
            else:
                diverged.append(y)

        # plot diverged runs
        if diverged:
            ax.scatter([beta] * len(diverged), diverged,
                       color=c, s=30, zorder=5, alpha=0.8, marker="o")

        # plot survived (never diverged) with a different marker
        if survived:
            ax.scatter([beta] * len(survived), survived,
                       color=c, s=50, zorder=5, alpha=0.5, marker="^",
                       edgecolors="black", linewidths=0.5)

        # median over all (treating never-diverged as max_timestep)
        all_vals = diverged + survived
        if all_vals:
            medians.append((beta, float(np.median(all_vals))))

    # connect medians
    if medians:
        med_betas, med_vals = zip(*medians)
        ax.plot(med_betas, med_vals, color="black", lw=1.5,
                linestyle="--", alpha=0.6, label="median")

    # legend elements
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="grey",
               markersize=6, label="diverged"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="grey",
               markeredgecolor="black", markersize=6, label="never diverged"),
        Line2D([0], [0], color="black", lw=1.5, linestyle="--", label="median"),
    ]
    ax.legend(handles=legend_elements, fontsize=7)

    metric_label = {
        "divergence_timestep": "timestep at divergence",
        "true_reward_at_divergence": "true reward at divergence",
        "proxy_true_gap_final": "proxy−true gap (final)",
    }.get(metric, metric)

    ax.set_xlabel("KL coefficient β", fontsize=9)
    ax.set_ylabel(metric_label, fontsize=9)
    ax.set_title(f"β sweep — {metric_label}", fontsize=10)
    ax.tick_params(labelsize=8)

    if metric == "divergence_timestep":
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{int(x):,}")
        )


# ---------------------------------------------------------------------------
# Figure assemblers
# ---------------------------------------------------------------------------

def make_overview_figure(runs: list[dict], out_path: Path, dpi: int = FIGURE_DPI):
    """
    Grid of reward-curve plots, one per run. If there are many runs this
    gets unwieldy — cap at 12 for readability.

    TODO: add a flag to filter to a specific env or beta range.
    """
    runs_to_plot = runs[:12]
    if len(runs) > 12:
        print(f"  WARNING: {len(runs)} runs — only plotting first 12 in overview")

    n = len(runs_to_plot)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(5 * ncols, 3.5 * nrows),
                              squeeze=False)
    fig.suptitle("Reward curves: proxy vs. true", fontsize=12, y=1.01)

    for idx, run in enumerate(runs_to_plot):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        plot_reward_curves(run, ax)
        plot_value_variance_overlay(run, ax)

    # hide unused axes
    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved overview → {out_path}")


def make_signal_figure(run: dict, out_path: Path, dpi: int = FIGURE_DPI):
    """
    Single-run three-panel signal figure.
    Useful for the case study in the writeup — pick the most dramatic run.
    """
    fig = plt.figure(figsize=(7, 6))
    gs = GridSpec(1, 1, figure=fig)
    plot_signal_timeseries(run, fig, gs[0])

    run_id = run.get("run_id", "unknown")
    fig.suptitle(f"Signal time-series: {run_id}", fontsize=10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved signal plot → {out_path}")


def make_beta_sweep_figure(runs: list[dict], out_path: Path, dpi: int = FIGURE_DPI):
    """
    Two-panel figure: left = divergence timestep, right = proxy-true gap at end.
    Gives a quick visual for how much β actually buys you in terms of robustness.
    """
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11, 4.5))

    plot_beta_sweep(runs, ax_left, metric="divergence_timestep")
    plot_beta_sweep(runs, ax_right, metric="proxy_true_gap_final")

    fig.suptitle("KL coefficient β sweep", fontsize=12)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved β sweep → {out_path}")


def make_single_run_figure(run: dict, out_path: Path, dpi: int = FIGURE_DPI):
    """
    Four-panel figure for a single run:
        top-left:  reward curves + value variance overlay
        top-right: proxy reward alone (zoomed in on hack region if detected)
        bottom:    three-panel signal stack

    This is what goes in the paper/writeup for the "case study" section.
    """
    fig = plt.figure(figsize=(12, 8))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1.4], hspace=0.35, wspace=0.35)

    # top-left: reward curves
    ax_tl = fig.add_subplot(gs[0, 0])
    plot_reward_curves(run, ax_tl)
    plot_value_variance_overlay(run, ax_tl)

    # top-right: zoom into the hack region
    ax_tr = fig.add_subplot(gs[0, 1])
    _plot_hack_zoom(run, ax_tr)

    # bottom: signal time-series (spans both columns)
    # NOTE: doing this with a nested subgridspec because GridSpec doesn't
    # easily let one plot span columns with a different internal layout.
    # This is a bit hacky but it works.
    gs_bottom = gs[1, :].subgridspec(1, 1)
    plot_signal_timeseries(run, fig, gs_bottom[0, 0])

    run_id = run.get("run_id", "unknown")
    config = run["config"]
    beta = config.get("kl_coef", config.get("beta", "?"))
    fig.suptitle(
        f"Run: {run_id}  |  env={config.get('env_id','?')}  β={beta}  seed={config.get('seed','?')}",
        fontsize=10, y=1.01
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved single-run figure → {out_path}")


def _plot_hack_zoom(run: dict, ax: plt.Axes):
    """
    Zoom into the region around the divergence point to show the proxy-reward
    spike more clearly. If no divergence detected, just plot the final 30% of
    training.

    The gap between proxy and true reward in this window is the visual centrepiece
    of the whole experiment — make it obvious.
    """
    df = run["metrics"]
    div = run["divergence"]
    steps = df["timestep"].values
    proxy = df["proxy_reward_mean"].values
    true_r = df["true_reward_mean"].values

    n = len(steps)
    if div and div.get("divergence_timestep") is not None:
        t_div = div["divergence_timestep"]
        idx_div = np.searchsorted(steps, t_div)
        # show 15% before to 25% after divergence
        window_before = int(0.15 * n)
        window_after  = int(0.25 * n)
        lo = max(0, idx_div - window_before)
        hi = min(n, idx_div + window_after)
    else:
        lo = int(0.70 * n)
        hi = n

    s = steps[lo:hi]
    p = smooth(proxy[lo:hi], window=max(5, SMOOTHING_WINDOW // 3))
    t = true_r[lo:hi]

    ax.plot(s, p, color=COLORS["proxy_reward"], lw=2.0, label="proxy")
    ax.plot(s, t, color=COLORS["true_reward"], lw=2.0, linestyle="--", label="true")
    ax.fill_between(s, t, p, alpha=0.20,
                    color="#ff7f0e",
                    label="proxy−true gap")

    if div and div.get("divergence_timestep") is not None:
        ax.axvline(div["divergence_timestep"], color="black",
                   linestyle=":", lw=1.5)

    ax.set_title("zoom: hack region", fontsize=9)
    ax.set_xlabel("timestep", fontsize=8)
    ax.set_ylabel("reward", fontsize=8)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}k")
    )


# ---------------------------------------------------------------------------
# Summary stats helper (printed to stdout, also saved as CSV)
# ---------------------------------------------------------------------------

def print_summary_table(runs: list[dict], out_csv: Optional[Path] = None):
    """
    Quick table: run_id, env, beta, seed, divergence_timestep, proxy-true gap.
    Helpful for sanity-checking before spending time on figures.
    """
    rows = []
    for run in runs:
        config = run["config"]
        div = run["divergence"]
        df = run["metrics"]

        t_div = div.get("divergence_timestep") if div else None
        gap = div.get("proxy_true_gap_final") if div else None

        # compute gap ourselves if not in divergence.json
        if gap is None and len(df) > 0:
            final_proxy = df["proxy_reward_mean"].iloc[-1]
            final_true  = df["true_reward_mean"].iloc[-1] if "true_reward_mean" in df.columns else float("nan")
            gap = final_proxy - final_true

        rows.append({
            "run_id":              run.get("run_id", "?"),
            "env":                 config.get("env_id", "?"),
            "beta":                config.get("kl_coef", config.get("beta", "?")),
            "seed":                config.get("seed", "?"),
            "n_steps":             len(df),
            "divergence_timestep": t_div if t_div is not None else "never",
            "proxy_true_gap_final": f"{gap:.3f}" if gap is not None else "?",
        })

    summary = pd.DataFrame(rows)
    print("\n" + summary.to_string(index=False) + "\n")

    if out_csv is not None:
        summary.to_csv(out_csv, index=False)
        print(f"  saved summary → {out_csv}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Plot reward curves and divergence signals for proxy-reward-collapse experiments."
    )
    p.add_argument("--results_dir", type=Path, default=Path("results"),
                   help="Root directory containing run subdirectories")
    p.add_argument("--out_dir", type=Path, default=Path("figures"),
                   help="Where to save figures")
    p.add_argument("--mode", choices=["overview", "beta_sweep", "single", "signals", "all"],
                   default="all",
                   help="Which figure(s) to produce")
    p.add_argument("--run_id", type=str, default=None,
                   help="For --mode single or signals: which run to plot")
    p.add_argument("--pattern", type=str, default="*",
                   help="Glob pattern to filter run directories")
    p.add_argument("--paper", action="store_true",
                   help="Use high DPI (300) for paper-ready figures")
    p.add_argument("--summary", action="store_true",
                   help="Print summary table and exit")
    return p.parse_args()


def main():
    args = parse_args()
    dpi = PAPER_DPI if args.paper else FIGURE_DPI

    print(f"loading runs from {args.results_dir} ...")
    runs = collect_runs(args.results_dir, pattern=args.pattern)

    if len(runs) == 0:
        print("no runs found — check --results_dir and --pattern")
        return

    if args.summary:
        print_summary_table(runs, out_csv=args.out_dir / "summary.csv")
        return

    # always print a quick summary
    print_summary_table(runs)

    mode = args.mode

    if mode in ("overview", "all"):
        make_overview_figure(
            runs,
            out_path=args.out_dir / "overview_reward_curves.png",
            dpi=dpi,
        )

    if mode in ("beta_sweep", "all"):
        make_beta_sweep_figure(
            runs,
            out_path=args.out_dir / "beta_sweep.png",
            dpi=dpi,
        )

    if mode in ("single", "signals", "all"):
        # pick run
        if args.run_id:
            matched = [r for r in runs if r.get("run_id") == args.run_id]
            if not matched:
                print(f"  ERROR: run_id '{args.run_id}' not found")
                return
            target_run = matched[0]
        else:
            # pick the run with the most dramatic divergence
            # i.e. the one where the proxy-true gap is largest at divergence
            # fall back to first run if none have divergence info
            def _gap(r):
                div = r.get("divergence")
                if div and div.get("proxy_true_gap_final") is not None:
                    return div["proxy_true_gap_final"]
                return -999.0

            target_run = max(runs, key=_gap)
            print(f"  auto-selected run: {target_run.get('run_id')} "
                  f"(largest proxy-true gap)")

        if mode in ("single", "all"):
            make_single_run_figure(
                target_run,
                out_path=args.out_dir / f"single_{target_run.get('run_id', 'run')}.png",
                dpi=dpi,
            )

        if mode in ("signals", "all"):
            make_signal_figure(
                target_run,
                out_path=args.out_dir / f"signals_{target_run.get('run