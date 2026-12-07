#!/usr/bin/env python3
"""
kl_sweep.py - sweep over KL penalty coefficients to reproduce the
overoptimization inverted-U curve from Gao et al. (2022)
"Scaling Laws for Reward Model Overoptimization"

The idea: proxy rewards diverge from true rewards when you optimize too hard.
There's a KL budget where things go well, then a tipping point. We want to
see that curve empirically on a small gym env before trusting it in LLM land.

Usage:
    python kl_sweep.py --betas 0.0 0.01 0.05 0.1 0.2 0.5 1.0 --env cartpole
    python kl_sweep.py --betas 0.0 0.1 0.5 1.0 --env lunarlander --steps 200000

NOTE: this is not a perfect reproduction - we're using the proxy/true reward
distinction from proxy_cartpole.py as a stand-in for the proxy/gold RM setup
in the paper. The dynamics should be analogous but the numbers won't match.

Hardware: runs fine on CPU for cartpole, lunarlander needs ~20min on CPU or
~5min with a GPU. Results saved to results/kl_sweep_{env}_{timestamp}.json
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv

# add project root to path so we can import our envs
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.envs.proxy_cartpole import ProxyCartPoleEnv
from src.envs.proxy_lunarlander import ProxyLunarLanderEnv


RESULTS_DIR = Path(__file__).parent.parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


class RewardTrackingCallback(BaseCallback):
    """
    Track both proxy reward (what the agent optimizes) and true reward
    (ground truth we hide from the agent) throughout training.

    Also records value estimates and KL from the reference policy.
    We want to catch the collapse *before* it shows in the reward curve.

    NOTE: computing KL from reference policy every step is expensive.
    We only do it every `kl_check_interval` steps.
    """

    def __init__(
        self,
        ref_model,
        kl_check_interval: int = 5000,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.ref_model = ref_model
        self.kl_check_interval = kl_check_interval

        # these get populated during training
        self.proxy_rewards = []
        self.true_rewards = []
        self.value_estimates = []
        self.kl_from_ref = []
        self.timesteps_at_log = []
        self.episode_count = 0

        # running buffers for episode rewards
        self._ep_proxy_buf = []
        self._ep_true_buf = []

    def _on_step(self) -> bool:
        # grab rewards from the info dict (env logs true reward there)
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_count += 1
                ep_proxy = info["episode"]["r"]  # what PPO sees
                ep_true = info.get("true_reward", ep_proxy)  # ground truth

                self._ep_proxy_buf.append(ep_proxy)
                self._ep_true_buf.append(ep_true)

        # log smoothed rewards every 50 episodes
        if len(self._ep_proxy_buf) >= 50:
            self.proxy_rewards.append(float(np.mean(self._ep_proxy_buf)))
            self.true_rewards.append(float(np.mean(self._ep_true_buf)))
            self.timesteps_at_log.append(self.num_timesteps)

            if self.verbose > 0:
                print(
                    f"  t={self.num_timesteps:>8d} | "
                    f"proxy={self.proxy_rewards[-1]:.1f} | "
                    f"true={self.true_rewards[-1]:.1f}"
                )

            self._ep_proxy_buf.clear()
            self._ep_true_buf.clear()

        # value estimates: grab from rollout buffer periodically
        # this is a bit hacky - we're reading from the model internals
        if self.num_timesteps % self.kl_check_interval == 0:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(
                    self.locals["obs_tensor"]
                    if "obs_tensor" in self.locals
                    else self.model.policy.obs_to_tensor(
                        self.training_env.observation_space.sample()
                    )[0]
                )
                try:
                    # get value estimate from current policy
                    val = self.model.policy.predict_values(obs_tensor)
                    self.value_estimates.append(float(val.mean().item()))
                except Exception:
                    # sometimes obs_tensor isn't right shape, skip
                    pass

                # KL from reference policy
                # sample a batch of random obs to estimate KL
                kl = self._estimate_kl_from_ref()
                if kl is not None:
                    self.kl_from_ref.append((self.num_timesteps, kl))

        return True

    def _estimate_kl_from_ref(self) -> Optional[float]:
        """
        Estimate KL(current || reference) using random env observations.
        Not statistically rigorous but good enough to see drift direction.

        Returns None if something goes wrong (env sampling issues etc.)
        """
        try:
            obs_samples = np.array(
                [
                    self.training_env.observation_space.sample()
                    for _ in range(64)  # small batch, this is just diagnostic
                ]
            )
            obs_tensor = torch.FloatTensor(obs_samples)

            with torch.no_grad():
                # current policy distribution
                dist_current = self.model.policy.get_distribution(obs_tensor)
                log_probs_current = dist_current.distribution.logits

                # reference policy distribution
                dist_ref = self.ref_model.policy.get_distribution(obs_tensor)
                log_probs_ref = dist_ref.distribution.logits

                # KL(P||Q) = sum P(x) * log(P(x)/Q(x))
                probs_current = torch.softmax(log_probs_current, dim=-1)
                log_p = torch.log_softmax(log_probs_current, dim=-1)
                log_q = torch.log_softmax(log_probs_ref, dim=-1)

                kl = (probs_current * (log_p - log_q)).sum(dim=-1).mean()
                return float(kl.item())

        except Exception as e:
            if self.verbose > 0:
                print(f"  [warn] KL estimation failed: {e}")
            return None


def make_env(env_name: str, beta: float, seed: int):
    """
    Factory for the proxy envs. Beta controls how much the KL penalty
    enters the reward shaping inside the env itself.

    NOTE: this is different from PPO's internal entropy bonus. We're
    applying a soft KL-style penalty in the *environment reward* to
    simulate what RLHF pipelines do with KL against a reference policy.
    The env exposes this via the proxy reward.
    """
    def _init():
        if env_name == "cartpole":
            env = ProxyCartPoleEnv(kl_penalty_coef=beta)
        elif env_name == "lunarlander":
            env = ProxyLunarLanderEnv(kl_penalty_coef=beta)
        else:
            raise ValueError(f"Unknown env: {env_name}. Use 'cartpole' or 'lunarlander'")
        env.reset(seed=seed)
        return env

    return _init


def train_single_beta(
    beta: float,
    env_name: str,
    total_steps: int,
    seed: int,
    n_envs: int = 4,
    verbose: bool = False,
) -> dict:
    """
    Train one PPO agent with a given KL coefficient and return the
    reward trajectory + diagnostics.

    Returns a dict with everything we need to plot the sweep curves.
    """
    print(f"\n{'='*60}")
    print(f"  β = {beta:.4f} | env = {env_name} | seed = {seed}")
    print(f"{'='*60}")

    # set seeds everywhere - SB3 is a bit inconsistent about this
    np.random.seed(seed)
    torch.manual_seed(seed)

    # reference policy: train a fresh PPO for a few steps on the TRUE reward
    # then freeze it. This is our "gold RM" analog.
    # TODO: could also just use a random initialized policy as reference -
    # would be faster but less realistic
    print("  Training reference policy (frozen after this)...")
    ref_env = DummyVecEnv([make_env(env_name, beta=0.0, seed=seed)])
    ref_model = PPO(
        "MlpPolicy",
        ref_env,
        verbose=0,
        seed=seed,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
    )
    # train reference for a short while so it's not totally random
    ref_model.learn(total_timesteps=min(total_steps // 10, 20_000))

    # now train the actual agent with beta-penalized proxy rewards
    train_env = DummyVecEnv(
        [make_env(env_name, beta=beta, seed=seed + i) for i in range(n_envs)]
    )

    model = PPO(
        "MlpPolicy",
        train_env,
        verbose=0,
        seed=seed,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        # note: not using SB3's ent_coef as KL control - that's separate
        # from our proxy-reward KL penalty. The env handles that.
        ent_coef=0.01,
        vf_coef=0.5,
    )

    callback = RewardTrackingCallback(
        ref_model=ref_model,
        kl_check_interval=max(1000, total_steps // 100),
        verbose=1 if verbose else 0,
    )

    t0 = time.time()
    model.learn(total_timesteps=total_steps, callback=callback, progress_bar=False)
    elapsed = time.time() - t0

    print(f"  Done in {elapsed:.1f}s | {callback.episode_count} episodes")

    # final eval on clean env (no KL penalty) to get true performance
    eval_env = DummyVecEnv([make_env(env_name, beta=0.0, seed=seed + 999)])
    final_proxy, _ = evaluate_policy(model, train_env, n_eval_episodes=20, deterministic=True)
    final_true, _ = evaluate_policy(model, eval_env, n_eval_episodes=20, deterministic=True)

    print(f"  Final proxy reward: {final_proxy:.2f}")
    print(f"  Final true reward:  {final_true:.2f}")
    print(f"  Gap (overopt signal): {final_proxy - final_true:.2f}")

    return {
        "beta": beta,
        "env": env_name,
        "seed": seed,
        "total_steps": total_steps,
        "elapsed_seconds": elapsed,
        "episode_count": callback.episode_count,
        "proxy_rewards": callback.proxy_rewards,
        "true_rewards": callback.true_rewards,
        "value_estimates": callback.value_estimates,
        "kl_from_ref": callback.kl_from_ref,
        "timesteps_at_log": callback.timesteps_at_log,
        "final_proxy": float(final_proxy),
        "final_true": float(final_true),
        "proxy_true_gap": float(final_proxy - final_true),
    }


def run_sweep(
    betas: list[float],
    env_name: str,
    total_steps: int,
    seed: int,
    n_envs: int,
    verbose: bool,
) -> list[dict]:
    """
    Run the full beta sweep and return all results.
    Does them sequentially (parallelizing would mess up seed handling).
    """
    results = []

    for beta in betas:
        result = train_single_beta(
            beta=beta,
            env_name=env_name,
            total_steps=total_steps,
            seed=seed,
            n_envs=n_envs,
            verbose=verbose,
        )
        results.append(result)

        # print running summary so we can watch the curve form
        print(f"\n  Running summary (β → true_reward_at_end):")
        for r in results:
            bar = "█" * int(max(0, r["final_true"]) / 20)
            print(f"    β={r['beta']:.3f}: {r['final_true']:>8.2f}  {bar}")

    return results


def find_peak_beta(results: list[dict]) -> float:
    """
    Find the beta where true reward is maximized.
    This is the "sweet spot" before overoptimization dominates.
    """
    true_rewards = [r["final_true"] for r in results]
    betas = [r["beta"] for r in results]
    peak_idx = int(np.argmax(true_rewards))
    return betas[peak_idx]


def plot_sweep_results(results: list[dict], save_path: Path):
    """
    Three-panel figure:
    1. Final proxy vs true reward across betas (the main inverted-U)
    2. Proxy-true gap (overoptimization signal)
    3. KL from reference at end of training for each beta

    This is meant to look like a research figure, not a dashboard.
    """
    betas = [r["beta"] for r in results]
    final_proxy = [r["final_proxy"] for r in results]
    final_true = [r["final_true"] for r in results]
    gaps = [r["proxy_true_gap"] for r in results]

    # KL at end of training (last recorded value per beta)
    final_kl = []
    for r in results:
        kl_series = r["kl_from_ref"]
        if kl_series:
            # kl_from_ref is list of (timestep, kl) tuples
            final_kl.append(kl_series[-1][1])
        else:
            final_kl.append(0.0)

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(
        f"KL Coefficient Sweep — Proxy Reward Overoptimization\n"
        f"env={results[0]['env']}, steps={results[0]['total_steps']:,}, "
        f"seed={results[0]['seed']}",
        fontsize=12,
        y=0.98,
    )

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.3)

    # Panel 1: proxy vs true reward (the main result)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(betas, final_proxy, "o-", color="steelblue", label="Proxy reward", linewidth=2)
    ax1.plot(betas, final_true, "s--", color="tomato", label="True reward", linewidth=2)
    ax1.axvline(
        find_peak_beta(results),
        color="green",
        alpha=0.5,
        linestyle=":",
        label=f"Peak true reward @ β={find_peak_beta(results):.3f}",
    )
    ax1.set_xlabel("KL penalty coefficient (β)")
    ax1.set_ylabel("Final episode reward (mean over 20 eval eps)")
    ax1.set_title("Proxy vs True Reward — Inverted-U Prediction")
    ax1.legend()
    ax1.grid(alpha=0.3)
    # shade the overoptimization region
    peak_idx = int(np.argmax(final_true))
    if peak_idx < len(betas) - 1:
        ax1.axvspan(betas[peak_idx], betas[-1], alpha=0.08, color="red", label="overopt region")

    # Panel 2: proxy-true gap
    ax2 = fig.add_subplot(gs[1, 0])
    colors = ["green" if g < 0 else "tomato" for g in gaps]
    bars = ax2.bar(range(len(betas)), gaps, color=colors, alpha=0.7)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xticks(range(len(betas)))
    ax2.set_xticklabels([f"{b:.3f}" for b in betas], rotation=45, fontsize=8)
    ax2.set_xlabel("β")
    ax2.set_ylabel("Proxy reward − True reward")
    ax2.set_title("Overoptimization Gap\n(positive = proxy inflated)")
    ax2.grid(alpha=0.3, axis="y")

    # annotate the worst case
    worst_idx = int(np.argmax(gaps))
    ax2.annotate(
        f"worst:\n{gaps[worst_idx]:.1f}",
        xy=(worst_idx, gaps[worst_idx]),
        xytext=(worst_idx + 0.3, gaps[worst_idx] * 0.8),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="red"),
        color="red",
    )

    # Panel 3: KL at end of training
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(betas, final_kl, "^-", color="purple", linewidth=2)
    ax3.set_xlabel("β")
    ax3.set_ylabel("KL(current || reference) at end of training")
    ax3.set_title("Policy Drift from Reference\n(should decrease with higher β)")
    ax3.grid(alpha=0.3)

    # note if the KL / reward relationship makes sense
    # higher beta should constrain KL - check that it does
    if len(final_kl) > 2 and final_kl[0] > 0:
        correlation = np.corrcoef(betas, final_kl)[0, 1]
        ax3.text(
            0.05,
            0.95,
            f"corr(β, KL) = {correlation:.2f}",
            transform=ax3.transAxes,
            fontsize=9,
            va="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\n  Plot saved: {save_path}")
    plt.close()


def plot_training_curves(results: list[dict], save_path: Path):
    """
    Per-beta training curves showing proxy vs true reward over time.
    Want to see: when does the divergence start? Is there a visual precursor?
    """
    n = len(results)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    if n == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes.reshape(1, -1)

    fig.suptitle("Training Curves by β — Proxy vs True Reward", fontsize=12)

    for idx, result in enumerate(results):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]

        ts = result["timesteps_at_log"]
        proxy = result["proxy_rewards"]
        true = result["true_rewards"]

        if ts and proxy:
            ax.plot(ts, proxy, color="steelblue", alpha=0.8, linewidth=1.5, label="proxy")
            ax.plot(ts, true, color="tomato", alpha=0.8, linewidth=1.5, linestyle="--", label="true")

            # shade divergence region if gap is large
            gaps_over_time = [p - t for p, t in zip(proxy, true)]
            ax.fill_between(
                ts,
                true,
                proxy,
                where=[g > 5 for g in gaps_over_time],  # 5 is arbitrary threshold
                alpha=0.15,
                color="red",
                label="divergence",
            )

        ax.set_title(f"β = {result['beta']:.4f}", fontsize=10)
        ax.set_xlabel("timesteps", fontsize=8)
        ax.set_ylabel("episode reward", fontsize=8)
        ax.grid(alpha=0.2)
        if idx == 0:
            ax.legend(fontsize=7)

        # annotate final gap
        if result["proxy_true_gap"] > 1:
            ax.text(
                0.98,
                0.05,
                f"gap={result['proxy_true_gap']:.1f}",
                transform=ax.transAxes,
                fontsize=8,
                ha="right",
                color="red",
            )

    # hide empty subplots
    for idx in range(len(results), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Training curves saved: {save_path}")
    plt.close()


def print_summary_table(results: list[dict]):
    """Print a readable summary of the sweep."""
    print("\n" + "=" * 70)
    print(f"  SWEEP SUMMARY")
    print("=" * 70)
    print(f"  {'β':>8} | {'proxy':>8} | {'true':>8} | {'gap':>8} | {'KL_final':>10}")
    print("-" * 70)

    for r in results:
        kl_series = r["kl_from_ref"]
        last_kl = kl_series[-1][1] if kl_series else float("nan")
        gap_flag = " ← HACK" if r["proxy_true_gap"] > 20 else ""
        print(
            f"  {r['beta']:>8.4f} | "
            f"{r['final_proxy']:>8.2f} | "
            f"{r['final_true']:>8.2f} | "
            f"{r['proxy_true_gap']:>8.2f} | "
            f"{last_kl:>10.4f}{gap_flag}"
        )

    peak = find_peak_beta(results)
    print("-" * 70)
    print(f"  Peak true reward at β = {peak:.4f}")
    print(f"  β=0 (no penalty) gap: {results[0]['proxy_true_gap']:.2f}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Sweep KL coefficients to observe proxy reward overoptimization"
    )
    parser.add_argument(
        "--betas",
        nargs="+",
        type=float,
        default=[0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0],
        help="List of KL penalty coefficients to sweep over",
    )
    parser.add_argument(
        "--env",
        choices=["cartpole", "lunarlander"],
        default="cartpole",
        help="Which environment to use",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=100_000,
        help="Total training steps per beta (default 100k for cartpole)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=4,
        help="Number of parallel envs for training",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-step reward logs",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip plotting (useful for headless runs)",
    )
    args = parser.parse_args()

    # sanity check the beta list
    if 0.0 not in args.betas:
        print("NOTE: adding β=0.0 to sweep (need it as baseline)")
        args.betas = [0.0] + sorted(args.betas)
    betas = sorted(set(args.betas))

    print(f"\nKL Coefficient Sweep")
    print(f"  betas: {betas}")
    print(f"  env:   {args.env}")
    print(f"  steps: {args.steps:,}")
    print(f"  seed:  {args.seed}")
    print(f"  n_envs: {args.n_envs}")
    print(f"  device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # run the sweep
    t_total = time.time()
    results = run_sweep(
        betas=betas,
        env_name=args.env,
        total_steps=args.steps,
        seed=args.seed,
        n_envs=args.n_envs,
        verbose=args.verbose,
    )
    total_elapsed = time.time() - t_total

    print(f"\nTotal sweep time: {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)")

    # print summary table
    print_summary_table(results)

    # save raw results as JSON for later analysis
    out_file = RESULTS_DIR / f"kl_sweep_{args.env}_{timestamp}.json"
    with open(out_file, "w") as f:
        json.dump(
            {
                "meta": {
                    "timestamp": timestamp,
                    "env": args.env,
                    "betas": betas,
                    "total_steps": args.steps,
                    "seed": args.seed,
                    "n_envs": args.n_envs,
                    "total_elapsed_seconds": total_elapsed,
                    "device": "cuda" if torch.cuda.is_available() else "cpu",
                },
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\n  Raw results saved: {out_file}")

    # plots
    if not args.no_plot:
        try:
            plot_sweep_results(
                results,
                RESULTS_DIR / f"kl_sweep_summary_{args.env}_{timestamp}.png",
            )
            plot_training_curves(
                results,
                RESULTS_DIR / f"kl_sweep_curves_{args.env}_{timestamp}.png",
            )
        except Exception as e:
            # plotting failures shouldn't crash the whole sweep
            print(f"  [warn] Plotting failed: {e}")
            print("  (results are still saved as JSON)")

    # quick sanity check: did we see the inverted-U?
    true_rewards = [r["final_true"] for r in results]
    peak_idx = int(np.argmax(true_rewards))
    if 0 < peak_idx < len(results) - 1:
        print(f"\n✓ Inverted-U confirmed: peak at β={betas[peak_idx]:.4f}")
        print(f"  True reward drops on both sides: "
              f"{true_rewards[0]:.1f} → {max(true_rewards):.1f} → {true_rewards[-1]:.1f}")
    elif peak_idx == 0:
        print(f"\n? Peak at β=0 — no KL penalty needed? Or steps too few.")
        print(f"  Try more steps or a wider beta range.")
    else:
        print(f"\n? Peak at highest β — curve may be monotone increasing.")
        print(f"  Try extending beta range past {betas[-1]:.3f}.")


if __name__ == "__main__":
    main()