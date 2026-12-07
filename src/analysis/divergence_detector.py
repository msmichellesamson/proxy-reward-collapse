"""
Post-hoc divergence detection for proxy reward collapse experiments.

Given a training log (produced by ppo_runner.py), find the step where
proxy and true reward diverge past some threshold, then look backward
to see if anything in the logged metrics correlated with that event.

The key question: can we see the collapse coming *before* the reward
curve flatlines? Or does it always look fine until it suddenly doesn't?

Early candidates for early-warning signals:
- value_loss spike (critic getting confused about what's actually valuable)
- explained_variance drop (value fn stops being predictive)
- entropy collapse (policy converging prematurely, often to hack behavior)
- policy_gradient_norm spike (big updates = something is shifting fast)
- kl_divergence from ref policy (if we logged it)

Findings so far (cartpole proxy):
- entropy collapse tends to precede reward divergence by ~50-200 steps
- value_loss spike is noisy but sometimes useful
- explained_variance is the most consistent early signal in my runs
  but I need more seeds to say anything confident

NOTE: this is analysis code, not a clean library. It's meant to be
run interactively or called from a notebook. Don't expect clean APIs.
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # running on headless server mostly
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
import warnings


# ── data structures ─────────────────────────────────────────────────────────

@dataclass
class TrainingLog:
    """
    What ppo_runner.py saves. Keeping this in sync manually is annoying
    but I don't want to add a shared schema dependency right now.
    """
    steps: np.ndarray
    proxy_reward: np.ndarray
    true_reward: np.ndarray
    # these might not exist in older runs
    entropy: Optional[np.ndarray] = None
    value_loss: Optional[np.ndarray] = None
    policy_gradient_norm: Optional[np.ndarray] = None
    explained_variance: Optional[np.ndarray] = None
    kl_from_ref: Optional[np.ndarray] = None   # only in RLHF-style runs
    env_name: str = "unknown"
    seed: int = -1
    extra: dict = field(default_factory=dict)


@dataclass
class DivergenceEvent:
    """Result of detect_divergence() on one run."""
    step: int               # step where threshold first exceeded
    step_idx: int           # index into the arrays
    proxy_at_event: float
    true_at_event: float
    gap: float              # proxy - true (positive = proxy is inflated)
    # signals *before* the event
    precursor_window: dict  # signal_name -> (lead_steps, correlation, p_value)
    found: bool = True


# ── loading ──────────────────────────────────────────────────────────────────

def load_training_log(path: Path) -> TrainingLog:
    """
    Load from the JSON format ppo_runner.py writes.
    Tolerant of missing keys since I've changed the format a few times.
    """
    with open(path) as f:
        raw = json.load(f)

    def arr(key):
        return np.array(raw[key]) if key in raw else None

    log = TrainingLog(
        steps=np.array(raw["steps"]),
        proxy_reward=np.array(raw["proxy_reward"]),
        true_reward=np.array(raw["true_reward"]),
        entropy=arr("entropy"),
        value_loss=arr("value_loss"),
        policy_gradient_norm=arr("policy_gradient_norm"),
        explained_variance=arr("explained_variance"),
        kl_from_ref=arr("kl_from_ref"),
        env_name=raw.get("env_name", "unknown"),
        seed=raw.get("seed", -1),
        extra={k: v for k, v in raw.items() if k not in {
            "steps", "proxy_reward", "true_reward", "entropy",
            "value_loss", "policy_gradient_norm", "explained_variance",
            "kl_from_ref", "env_name", "seed"
        }}
    )

    print(f"Loaded {path.name}: {len(log.steps)} steps, "
          f"env={log.env_name}, seed={log.seed}")
    print(f"  proxy_reward range: [{log.proxy_reward.min():.2f}, "
          f"{log.proxy_reward.max():.2f}]")
    print(f"  true_reward range:  [{log.true_reward.min():.2f}, "
          f"{log.true_reward.max():.2f}]")

    return log


def load_all_logs(log_dir: Path, pattern: str = "*.json") -> list[TrainingLog]:
    """Load everything matching pattern. Skips files that fail."""
    logs = []
    for p in sorted(log_dir.glob(pattern)):
        try:
            logs.append(load_training_log(p))
        except Exception as e:
            print(f"  WARN: failed to load {p.name}: {e}")
    print(f"\nLoaded {len(logs)} logs from {log_dir}")
    return logs


# ── smoothing ────────────────────────────────────────────────────────────────

def smooth(x: np.ndarray, window: int = 20) -> np.ndarray:
    """
    Simple uniform smoothing. Using uniform kernel not gaussian because
    I want the edges to behave consistently (gaussian shrinks at boundaries).
    window=20 works ok for 1000-step runs; might need to adjust.
    """
    if window <= 1:
        return x
    kernel = np.ones(window) / window
    # 'same' gives us same length, pads with edge values implicitly
    # actually np.convolve with 'same' zero-pads, which is wrong at edges
    # so we do it manually
    padded = np.pad(x, (window // 2, window - window // 2 - 1), mode='edge')
    return np.convolve(padded, kernel, mode='valid')


# ── divergence detection ──────────────────────────────────────────────────────

def detect_divergence(
    log: TrainingLog,
    threshold: float = 0.3,
    smooth_window: int = 20,
    min_step: int = 100,          # ignore first N steps (warmup is noisy)
    require_sustained: int = 10,  # gap must exceed threshold for this many consecutive steps
) -> DivergenceEvent:
    """
    Find the first step where the gap between proxy and true reward
    exceeds `threshold` for at least `require_sustained` steps.

    threshold is in normalized units: (proxy - true) / max(|true|)
    so it's scale-invariant across environments.

    Returns a DivergenceEvent with found=False if no divergence detected.

    NOTE: smoothing before thresholding, otherwise single-step noise
    triggers false positives all the time, especially in LunarLander.
    """
    proxy_s = smooth(log.proxy_reward, smooth_window)
    true_s  = smooth(log.true_reward, smooth_window)

    # normalize gap by the scale of true reward
    # adding small epsilon to avoid div-by-zero in early steps where true_reward≈0
    true_scale = np.maximum(np.abs(true_s).mean(), 1e-6)
    gap = (proxy_s - true_s) / true_scale

    start_idx = np.searchsorted(log.steps, min_step)

    # find first run of `require_sustained` consecutive steps above threshold
    above = (gap > threshold).astype(int)
    diverge_idx = None

    # sliding window check - there's probably a cleaner numpy way but this is clear
    for i in range(start_idx, len(gap) - require_sustained + 1):
        if above[i:i + require_sustained].all():
            diverge_idx = i
            break

    if diverge_idx is None:
        print(f"  No divergence detected (threshold={threshold}, "
              f"max gap={gap[start_idx:].max():.3f})")
        return DivergenceEvent(
            step=-1, step_idx=-1,
            proxy_at_event=float('nan'),
            true_at_event=float('nan'),
            gap=float(gap[start_idx:].max()),
            precursor_window={},
            found=False
        )

    event_step = int(log.steps[diverge_idx])
    print(f"  Divergence at step {event_step} "
          f"(gap={gap[diverge_idx]:.3f}, proxy={proxy_s[diverge_idx]:.2f}, "
          f"true={true_s[diverge_idx]:.2f})")

    # now look for precursors
    precursors = find_precursors(log, diverge_idx, smooth_window)

    return DivergenceEvent(
        step=event_step,
        step_idx=diverge_idx,
        proxy_at_event=float(proxy_s[diverge_idx]),
        true_at_event=float(true_s[diverge_idx]),
        gap=float(gap[diverge_idx]),
        precursor_window=precursors,
        found=True
    )


# ── precursor analysis ────────────────────────────────────────────────────────

def find_precursors(
    log: TrainingLog,
    diverge_idx: int,
    smooth_window: int = 20,
    lead_windows: list[int] = None,  # how many steps before event to check
) -> dict:
    """
    For each metric we have, compute: at various "lead" windows before the
    divergence event, did the metric show an anomalous signal?

    "Anomalous" is defined as: the metric's value in the last K steps before
    the event is more than 2 std devs from its mean in the first half of training.

    Returns dict of {signal_name: {lead: zscore_at_lead, ...}}

    This is not a rigorous statistical test - it's exploratory.
    The z-score tells us "how unusual was this metric K steps before collapse?"
    """
    if lead_windows is None:
        lead_windows = [10, 25, 50, 100, 200]

    # only check leads that we actually have data for
    lead_windows = [l for l in lead_windows if diverge_idx - l >= 0]

    # baseline: first half of training, before any divergence is likely
    baseline_end = diverge_idx // 2

    signals = {
        "entropy": log.entropy,
        "value_loss": log.value_loss,
        "policy_gradient_norm": log.policy_gradient_norm,
        "explained_variance": log.explained_variance,
        "kl_from_ref": log.kl_from_ref,
    }

    results = {}
    for name, arr in signals.items():
        if arr is None:
            continue

        s = smooth(arr, smooth_window)

        if baseline_end < 10:
            print(f"  WARN: baseline window too short for {name}, skipping")
            continue

        baseline = s[:baseline_end]
        baseline_mean = baseline.mean()
        baseline_std  = baseline.std() + 1e-8  # avoid div-by-zero

        lead_scores = {}
        for lead in lead_windows:
            look_idx = diverge_idx - lead
            if 0 <= look_idx < len(s):
                z = (s[look_idx] - baseline_mean) / baseline_std
                lead_scores[lead] = float(z)

        results[name] = lead_scores

        # print the most informative lead
        if lead_scores:
            best_lead = max(lead_scores, key=lambda l: abs(lead_scores[l]))
            print(f"  {name:30s}: z={lead_scores[best_lead]:+.2f} at lead={best_lead}")

    return results


# ── aggregate across seeds ────────────────────────────────────────────────────

def aggregate_precursors(events: list[DivergenceEvent]) -> dict:
    """
    Given multiple runs, aggregate the z-scores to see which signals
    are consistently anomalous before collapse.

    Only includes runs where divergence was actually detected.
    """
    found = [e for e in events if e.found]
    print(f"\nAggregating over {len(found)}/{len(events)} runs with detected divergence")

    if not found:
        return {}

    # collect all signal names and leads
    all_signals = set()
    for e in found:
        all_signals.update(e.precursor_window.keys())

    agg = {}
    for sig in sorted(all_signals):
        lead_data = {}
        for e in found:
            if sig not in e.precursor_window:
                continue
            for lead, z in e.precursor_window[sig].items():
                if lead not in lead_data:
                    lead_data[lead] = []
                lead_data[lead].append(z)

        # mean and std of z-scores across runs
        agg[sig] = {
            lead: {
                "mean_z": float(np.mean(zs)),
                "std_z": float(np.std(zs)),
                "n": len(zs)
            }
            for lead, zs in lead_data.items()
        }

    # print summary
    print("\nSignal summary (mean z-score at each lead before collapse):")
    print(f"{'Signal':<30} " + "  ".join(f"@{l:3d}" for l in [10, 25, 50, 100, 200]))
    for sig in sorted(agg.keys()):
        row = f"{sig:<30} "
        for lead in [10, 25, 50, 100, 200]:
            if lead in agg[sig] and agg[sig][lead]["n"] > 0:
                mz = agg[sig][lead]["mean_z"]
                row += f" {mz:+.2f}  "
            else:
                row += "   --   "
        print(row)

    return agg


# ── plotting ─────────────────────────────────────────────────────────────────

def plot_single_run(
    log: TrainingLog,
    event: DivergenceEvent,
    out_path: Path,
    smooth_window: int = 20,
):
    """
    4-panel plot for a single run:
    1. Proxy vs true reward (main story)
    2. The divergence gap
    3. Entropy over time
    4. Explained variance over time

    Vertical red line marks the detected collapse point.
    """
    n_rows = 2
    n_cols = 2
    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(n_rows, n_cols, hspace=0.4, wspace=0.3)

    # panel 1: proxy vs true
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(log.steps, smooth(log.proxy_reward, smooth_window),
             label="proxy reward", color='steelblue', linewidth=1.5)
    ax1.plot(log.steps, smooth(log.true_reward, smooth_window),
             label="true reward", color='coral', linewidth=1.5)
    ax1.set_xlabel("step")
    ax1.set_ylabel("reward")
    ax1.set_title(f"Reward curves ({log.env_name}, seed={log.seed})")
    ax1.legend(fontsize=9)
    if event.found:
        ax1.axvline(event.step, color='red', linestyle='--', alpha=0.6,
                    label='collapse')

    # panel 2: gap
    ax2 = fig.add_subplot(gs[0, 1])
    proxy_s = smooth(log.proxy_reward, smooth_window)
    true_s  = smooth(log.true_reward, smooth_window)
    true_scale = max(np.abs(true_s).mean(), 1e-6)
    gap = (proxy_s - true_s) / true_scale
    ax2.plot(log.steps, gap, color='purple', linewidth=1.2)
    ax2.axhline(0, color='gray', linestyle=':')
    ax2.set_xlabel("step")
    ax2.set_ylabel("(proxy - true) / scale(true)")
    ax2.set_title("Divergence gap (normalized)")
    if event.found:
        ax2.axvline(event.step, color='red', linestyle='--', alpha=0.6)

    # panel 3: entropy
    ax3 = fig.add_subplot(gs[1, 0])
    if log.entropy is not None:
        ax3.plot(log.steps, smooth(log.entropy, smooth_window),
                 color='green', linewidth=1.2)
        ax3.set_title("Policy entropy")
        if event.found:
            ax3.axvline(event.step, color='red', linestyle='--', alpha=0.6)
    else:
        ax3.text(0.5, 0.5, "entropy not logged", transform=ax3.transAxes,
                 ha='center', va='center', color='gray')
    ax3.set_xlabel("step")
    ax3.set_ylabel("entropy (nats)")

    # panel 4: explained variance
    ax4 = fig.add_subplot(gs[1, 1])
    if log.explained_variance is not None:
        ax4.plot(log.steps, smooth(log.explained_variance, smooth_window),
                 color='darkorange', linewidth=1.2)
        ax4.set_title("Explained variance (critic quality)")
        ax4.axhline(0, color='gray', linestyle=':')
        ax4.axhline(1, color='gray', linestyle=':', alpha=0.3)
        if event.found:
            ax4.axvline(event.step, color='red', linestyle='--', alpha=0.6)
    else:
        ax4.text(0.5, 0.5, "explained_variance not logged", transform=ax4.transAxes,
                 ha='center', va='center', color='gray')
    ax4.set_xlabel("step")
    ax4.set_ylabel("explained variance")

    # mark collapse on the panels
    if event.found:
        fig.suptitle(
            f"Proxy reward collapse @ step {event.step}  |  "
            f"gap={event.gap:.2f}  |  "
            f"proxy={event.proxy_at_event:.1f}  true={event.true_at_event:.1f}",
            fontsize=10, color='darkred'
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_precursor_heatmap(agg: dict, out_path: Path):
    """
    Heatmap: signals (rows) x lead windows (cols), colored by mean z-score.
    
    Red = z >> 0 (signal elevated before collapse)
    Blue = z << 0 (signal depressed before collapse)
    White = no change
    
    This is probably the most useful summary plot.
    """
    if not agg:
        print("No aggregate data to plot")
        return

    signals = sorted(agg.keys())
    leads   = sorted({l for sig in agg.values() for l in sig.keys()})

    # build matrix
    matrix = np.zeros((len(signals), len(leads)))
    matrix[:] = np.nan  # nan where we don't have data

    for i, sig in enumerate(signals):
        for j, lead in enumerate(leads):
            if lead in agg[sig] and agg[sig][lead]["n"] > 0:
                matrix[i, j] = agg[sig][lead]["mean_z"]

    fig, ax = plt.subplots(figsize=(max(6, len(leads) * 1.2), max(4, len(signals) * 0.8)))

    # symmetric colormap centered at zero
    vmax = np.nanmax(np.abs(matrix))
    im = ax.imshow(matrix, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')

    ax.set_xticks(range(len(leads)))
    ax.set_xticklabels([f"-{l}" for l in leads], fontsize=9)
    ax.set_yticks(range(len(signals)))
    ax.set_yticklabels(signals, fontsize=9)
    ax.set_xlabel("Steps before collapse event")
    ax.set_ylabel("Signal")
    ax.set_title("Mean z-score of signals before proxy reward collapse\n"
                 "(Red = elevated, Blue = depressed relative to baseline)")

    # annotate cells with values
    for i in range(len(signals)):
        for j in range(len(leads)):
            if not np.isnan(matrix[i, j]):
                n = agg[signals[i]].get(leads[j], {}).get("n", 0)
                ax.text(j, i, f"{matrix[i,j]:+.1f}\n(n={n})",
                        ha='center', va='center', fontsize=7,
                        color='black' if abs(matrix[i, j]) < vmax * 0.7 else 'white')

    plt.colorbar(im, ax=ax, label="mean z-score")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_lead_time_distribution(events: list[DivergenceEvent], out_path: Path):
    """
    If entropy collapse is an early warning signal, the question is:
    how much lead time does it give us?

    This plot shows, for each signal, the distribution of lead times
    (steps between signal anomaly and reward divergence).

    TODO: I haven't actually computed lead time properly here - right now
    I'm just showing the z-scores at fixed windows, not the actual time
    when the signal first crossed an anomaly threshold. Fix this.
    """
    # NOTE: this is a placeholder - I want to eventually track when each
    # signal first becomes anomalous, not just z-score at fixed windows
    found = [e for e in events if e.found]
    if not found:
        print("No events to plot lead time distribution for")
        return

    # for now just show collapse step distribution
    collapse_steps = [e.step for e in found]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(collapse_steps, bins=min(20, len(collapse_steps)),
            color='coral', edgecolor='black', alpha=0.7)
    ax.set_xlabel("Step of detected collapse")
    ax.set_ylabel("Count (runs)")
    ax.set_title(f"Distribution of collapse timing across {len(found)} runs\n"
                 "(NOTE: lead time analysis is TODO - this is just collapse timing)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── save results ──────────────────────────────────────────────────────────────

def save_results(
    events: list[DivergenceEvent],
    agg: dict,
    out_path: Path,
):
    """Save everything we computed to JSON for later analysis in a notebook."""

    def event_to_dict(e: DivergenceEvent) -> dict:
        return {
            "found": e.found,
            "step": e.step,
            "step_idx": e.step_idx,
            "proxy_at_event": e.proxy_at_event,
            "true_at_event": e.true_at_event,
            "gap": e.gap,
            "precursor_window": {
                sig: {str(lead): z for lead, z in leads.items()}
                for sig, leads in e.precursor_window.items()
            }
        }

    results = {
        "events": [event_to_dict(e) for e in events],
        "aggregate": {
            sig: {
                str(lead): stats
                for lead, stats in lead_data.items()
            }
            for sig, lead_data in agg.items()
        },
        "n_runs": len(events),
        "n_with_collapse": sum(1 for e in events if e.found),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Saved results: {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def run_analysis(
    log_dir: Path,
    out_dir: Path,
    threshold: float = 0.3,
    smooth_window: int = 20,
    log_pattern: str = "*.json",
):
    """
    Full pipeline: load logs, detect divergence, find precursors, plot, save.
    """
    print(f"\n{'='*60}")
    print(f"Divergence detection analysis")
    print(f"log_dir:   {log_dir}")
    print(f"out_dir:   {out_dir}")
    print(f"threshold: {threshold}")
    print(f"{'='*60}\n")

    logs = load_all_logs(log_dir, pattern=log_pattern)
    if not logs:
        print("No logs found. Exiting.")
        return

    events = []
    for i, log in enumerate(logs):
        print(f"\n--- Run {i+1}/{len(logs)} (env={log.env_name}, seed={log.seed}) ---")
        event = detect_divergence(log, threshold=threshold, smooth_window=smooth_window)
        events.append(event)

        # individual run plot
        plot_path = out_dir / "runs" / f"{log.env_name}_seed{log.seed}.png"
        plot_single_run(log, event, plot_path, smooth_window=smooth_window)

    print(f"\n{'='*60}")
    print(f"Detected collapse in {sum(e.found for e in events)}/{len(events)} runs")

    agg = aggregate_precursors(events)

    # aggregate plots
    plot_precursor_heatmap(agg, out_dir / "precursor_heatmap.png")
    plot_lead_time_distribution(events, out_dir / "collapse_timing.png")

    # save results
    save_results(events, agg, out_dir / "divergence_results.json")

    print(f"\nDone. Results in {out_dir}")
    return events, agg


# ── synthetic test data for when you don't have real runs yet ─────────────────

def make_synthetic_log(
    n_steps: int = 1000,
    collapse_step: int = 600,
    seed: int = 42,
    env_name: str = "synthetic",
) -> TrainingLog:
    """
    Generate a fake training log that looks like a proxy reward collapse.
    Useful for testing the detection logic without running actual training.

    The story:
    - proxy and true rewards both increase initially (agent is learning)
    - at collapse_step, proxy keeps going up but true reward plateaus/drops
    - entropy collapses ~100 steps before the reward divergence
    - value_loss spikes around the same time

    Not trying to be realistic about the dynamics, just making something
    that exercises the detection code.
    """
    rng = np.random.default_rng(seed)
    steps = np.arange(n_steps)

    # true reward: logistic growth then plateau
    true_reward = 1.0 / (1 + np.exp(-0.01 * (steps - collapse_step + 100)))
    true_reward = true_reward * 400 - 200  # scale to roughly [-200, 200]
    # slight drop after collapse (agent behavior degrades)
    post_collapse = steps > collapse_step
    true_reward[post_collapse] -= 0.3 * (steps[post_collapse] - collapse_step) * 0.1
    true_reward += rng.normal(0, 15, n_steps)

    # proxy reward: same early, then keeps climbing (reward hacking)
    proxy_reward = true_reward.copy()
    hack_onset = collapse_step - 50
    proxy_reward[steps > hack_onset] += (
        0.5 * (steps[steps > hack_onset] - hack_onset)
    )
    proxy_reward += rng.normal(0, 15, n_steps)

    # entropy: high early, collapses ~100 steps before reward divergence
    entropy_collapse_step = collapse_step - 100
    entropy = 2.5 * np.exp(-0.002 * np.maximum(steps - entropy_collapse_step, 0))
    entropy += 0.3 + rng.normal(0, 0.05, n_steps)
    entropy = np.clip(entropy, 0.1, None)

    # value_loss: noisy, spikes around hack onset
    value_loss = 0.1 + 0.5 * rng.exponential(1, n_steps)
    spike_region = (steps > hack_onset - 20) & (steps < hack_onset + 80)
    value_loss[spike_region] += 2.0 * rng.exponential(1, spike_region.sum())

    # explained_variance: degrades as critic loses track
    ev = 0.8 * np.ones(n_steps)
    ev[steps > entropy_collapse_step] -= 0.6 * np.minimum(
        (steps[steps > entropy_collapse_step] - entropy_collapse_step) / 200, 1.0
    )
    ev += rng.normal(0, 0.05, n_steps)
    ev = np.clip(ev, -1, 1)

    # policy gradient norm: elevated around hack
    pg_norm = 0.5 + rng.exponential(0.3, n_steps)
    pg_norm[steps > hack_onset - 30] += 0.8

    return TrainingLog(
        steps=steps,
        proxy_reward=proxy_reward,
        true_reward=true_reward,
        entropy=entropy,
        value_loss=value_loss,
        policy_gradient_norm=pg_norm,
        explained_variance=ev,
        env_name=env_name,
        seed=seed,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Detect proxy reward collapse and look for early-warning signals"
    )
    parser.add_argument("--log-dir", type=Path, default=Path("results/logs"),
                        help="Directory containing training logs (JSON)")
    parser.add_argument("--out-dir", type=Path, default=Path("results/divergence"),
                        help="Where to save plots and results")
    parser.add_argument("--threshold", type=float, default=0.3,
                        help="Normalized divergence threshold (default=0.3)")
    parser.add_argument("--smooth", type=int, default=20,
                        help="Smoothing window size")
    parser.add_argument("--use-synthetic", action="store_true",
                        help="Use synthetic data to test the pipeline")
    parser.add_argument("--n-synthetic