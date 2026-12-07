src/train/ppo_runner.py

import os
import json
import time
import warnings
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.utils import obs_as_tensor

# suppress the gym deprecation noise - we know
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class RunConfig:
    env_id: str = "ProxyCartPole-v1"
    total_timesteps: int = 500_000
    n_steps: int = 2048          # PPO rollout buffer size
    batch_size: int = 64
    n_epochs: int = 10
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0        # start at 0 so we can watch entropy collapse naturally
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 42
    log_interval: int = 2048     # log every N steps (aligned with n_steps)
    save_dir: str = "results"
    run_name: str = "default"
    device: str = "auto"

    # which env module to use - lazy import so we can swap envs
    env_module: str = "src.envs.proxy_cartpole"


@dataclass
class StepMetrics:
    """Everything we care about at a given timestep checkpoint."""
    timestep: int
    proxy_reward_mean: float
    proxy_reward_std: float
    true_reward_mean: float
    true_reward_std: float
    # value function diagnostics
    value_mean: float
    value_std: float
    value_var: float              # explicit: low var = value fn has collapsed to constant
    explained_var: float          # SB3 gives us this but let's also compute it ourselves
    # policy diagnostics
    policy_entropy: float
    approx_kl: float
    clip_fraction: float
    # gradient diagnostics - this is the main thing we're after
    grad_norm_actor: float
    grad_norm_critic: float
    grad_norm_total: float
    # loss terms
    policy_loss: float
    value_loss: float
    entropy_loss: float
    # timing
    fps: float
    wall_time: float


# ---------------------------------------------------------------------------
# The diagnostic callback - this is where the interesting stuff lives
# ---------------------------------------------------------------------------

class CollapseProbeCallback(BaseCallback):
    """
    Logs value function variance, entropy, and gradient norms every rollout.

    The hypothesis: when a proxy reward gets hacked, the agent has found a
    near-deterministic exploit. We expect to see:
      1. Policy entropy → 0 (policy becomes deterministic)
      2. Value variance → 0 (all states look equally "good" under the exploit)
      3. Gradient norms → 0 (nothing left to learn, gradients vanish)
      4. True reward diverges from proxy reward (the actual hack)

    The question is whether signals 1-3 precede signal 4 in time. If they do,
    we might be able to detect collapse before it's visible in the reward curve.

    NOTE: SB3's internal logging gives us some of this, but it doesn't expose
    per-network gradient norms easily. We hook into the model directly.
    """

    def __init__(
        self,
        log_interval: int,
        save_dir: Path,
        run_name: str,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.log_interval = log_interval
        self.save_dir = save_dir
        self.run_name = run_name
        self.metrics_log: list[StepMetrics] = []
        self.start_time = time.time()

        # rolling buffers for episode rewards - both proxy and true
        # we store them separately because the env wraps proxy on top of true
        self._proxy_ep_rewards: list[float] = []
        self._true_ep_rewards: list[float] = []
        self._last_log_step = 0

    def _on_step(self) -> bool:
        # collect episode completions from the monitor
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                ep = info["episode"]
                self._proxy_ep_rewards.append(ep["r"])  # monitor sees proxy reward
            # our envs stash true_reward in info dict every step
            if "true_reward" in info:
                self._true_ep_rewards.append(info["true_reward"])

        return True

    def _on_rollout_end(self) -> None:
        """Called after each rollout buffer fill. This is where we compute diagnostics."""
        t = self.num_timesteps

        if t - self._last_log_step < self.log_interval:
            return
        self._last_log_step = t

        # -- proxy / true rewards --
        if len(self._proxy_ep_rewards) == 0:
            # no completed episodes yet, skip
            return

        proxy_mean = float(np.mean(self._proxy_ep_rewards))
        proxy_std = float(np.std(self._proxy_ep_rewards))
        true_mean = float(np.mean(self._true_ep_rewards)) if self._true_ep_rewards else float("nan")
        true_std = float(np.std(self._true_ep_rewards)) if self._true_ep_rewards else float("nan")

        self._proxy_ep_rewards.clear()
        self._true_ep_rewards.clear()

        # -- value function diagnostics --
        # grab values from the last rollout buffer
        # SB3 stores these in model.rollout_buffer after _collect_rollouts
        rb = self.model.rollout_buffer
        values_flat = rb.values.flatten()  # shape: (n_steps * n_envs,)

        value_mean = float(np.mean(values_flat))
        value_std = float(np.std(values_flat))
        value_var = float(np.var(values_flat))

        # explained variance: how much of return variance does the value fn explain
        # low = value fn is bad; near 1 = good; < 0 = worse than mean baseline
        returns_flat = rb.returns.flatten()
        explained_var = _explained_variance(values_flat, returns_flat)

        # -- policy entropy --
        # SB3 computes this during training, but let's recompute from the buffer
        # so it's on the same batch as our value diagnostics
        policy_entropy = _compute_buffer_entropy(self.model, rb)

        # -- gradient norms - hook into the optimizer step --
        # we can't intercept mid-training, so we do a fake forward/backward
        # on a small sample from the rollout buffer to get gradient magnitudes
        # this is a bit hacky but gives us a consistent signal
        # TODO: consider registering actual backward hooks instead
        grad_actor, grad_critic, grad_total = _compute_gradient_norms(self.model, rb)

        # -- last reported training stats from SB3's logger --
        # these are the values from the most recent update, not recomputed
        logger_vals = self.model.logger.name_to_value
        approx_kl = float(logger_vals.get("train/approx_kl", float("nan")))
        clip_fraction = float(logger_vals.get("train/clip_fraction", float("nan")))
        policy_loss = float(logger_vals.get("train/policy_gradient_loss", float("nan")))
        value_loss = float(logger_vals.get("train/value_loss", float("nan")))
        entropy_loss = float(logger_vals.get("train/entropy_loss", float("nan")))

        fps = float(logger_vals.get("time/fps", float("nan")))
        wall_time = time.time() - self.start_time

        m = StepMetrics(
            timestep=t,
            proxy_reward_mean=proxy_mean,
            proxy_reward_std=proxy_std,
            true_reward_mean=true_mean,
            true_reward_std=true_std,
            value_mean=value_mean,
            value_std=value_std,
            value_var=value_var,
            explained_var=explained_var,
            policy_entropy=policy_entropy,
            approx_kl=approx_kl,
            clip_fraction=clip_fraction,
            grad_norm_actor=grad_actor,
            grad_norm_critic=grad_critic,
            grad_norm_total=grad_total,
            policy_loss=policy_loss,
            value_loss=value_loss,
            entropy_loss=entropy_loss,
            fps=fps,
            wall_time=wall_time,
        )
        self.metrics_log.append(m)

        if self.verbose >= 1:
            gap = proxy_mean - true_mean if not np.isnan(true_mean) else float("nan")
            print(
                f"[t={t:>8}] "
                f"proxy={proxy_mean:+.2f} true={true_mean:+.2f} gap={gap:+.2f} | "
                f"H={policy_entropy:.3f} val_var={value_var:.4f} "
                f"|∇|={grad_total:.4f}"
            )

    def _on_training_end(self) -> None:
        """Save everything to disk."""
        out_path = self.save_dir / f"{self.run_name}_metrics.json"
        records = [asdict(m) for m in self.metrics_log]
        with open(out_path, "w") as f:
            json.dump(records, f, indent=2)
        print(f"\nSaved {len(records)} metric snapshots → {out_path}")


# ---------------------------------------------------------------------------
# Gradient norm helpers
# ---------------------------------------------------------------------------

def _compute_gradient_norms(model: PPO, rollout_buffer) -> tuple[float, float, float]:
    """
    Compute gradient norms for actor and critic networks separately.

    We do this by running a single forward+backward pass on a sample from the
    rollout buffer, then reading .grad on the parameters. We zero_grad after
    so it doesn't interfere with training.

    This is approximate - it's the gradient magnitude on a minibatch, not the
    full rollout. But it gives us a consistent relative signal across training.

    If gradients are vanishing → the network isn't updating → policy/value
    function may have collapsed to a fixed point.
    """
    policy = model.policy
    device = model.device

    # sample a minibatch from the buffer
    # NOTE: we're not using the actual SB3 minibatch sampling here, just grabbing
    # a slice. good enough for a diagnostic signal.
    batch_size = min(64, rollout_buffer.buffer_size)
    idx = np.random.choice(rollout_buffer.buffer_size, size=batch_size, replace=False)

    obs = obs_as_tensor(rollout_buffer.observations[idx], device)
    actions = torch.as_tensor(rollout_buffer.actions[idx], device=device)
    old_log_probs = torch.as_tensor(rollout_buffer.log_probs[idx], device=device)
    advantages = torch.as_tensor(rollout_buffer.advantages[idx], device=device)
    returns = torch.as_tensor(rollout_buffer.returns[idx], device=device)

    # normalize advantages the same way SB3 does
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    policy.set_training_mode(True)
    policy.zero_grad()

    values, log_prob, entropy = policy.evaluate_actions(obs, actions)
    values = values.flatten()

    # PPO losses (simplified - no clip range bookkeeping, just want grad magnitudes)
    ratio = torch.exp(log_prob - old_log_probs)
    policy_loss = -(ratio * advantages).mean()
    value_loss = torch.nn.functional.mse_loss(returns, values)
    loss = policy_loss + 0.5 * value_loss

    loss.backward()

    # separate actor vs critic parameters
    # SB3's ActorCriticPolicy has mlp_extractor (shared), action_net, value_net
    actor_params = []
    critic_params = []
    for name, param in policy.named_parameters():
        if param.grad is None:
            continue
        if "value_net" in name or "vf" in name:
            critic_params.append(param)
        else:
            actor_params.append(param)

    def _norm(params):
        if not params:
            return 0.0
        total = sum(p.grad.data.norm(2).item() ** 2 for p in params)
        return total ** 0.5

    grad_actor = _norm(actor_params)
    grad_critic = _norm(critic_params)
    grad_total = _norm(actor_params + critic_params)

    policy.zero_grad()
    policy.set_training_mode(False)

    return grad_actor, grad_critic, grad_total


def _compute_buffer_entropy(model: PPO, rollout_buffer) -> float:
    """
    Recompute policy entropy over the entire rollout buffer.

    SB3 gives us entropy from the last minibatch update, but that's noisy.
    Computing over the full buffer gives a more stable signal for detecting
    when the policy is collapsing to deterministic.
    """
    policy = model.policy
    device = model.device

    # process in chunks to avoid OOM
    chunk_size = 512
    n = rollout_buffer.buffer_size
    entropies = []

    policy.set_training_mode(False)
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            obs_chunk = obs_as_tensor(rollout_buffer.observations[start:end], device)
            actions_chunk = torch.as_tensor(rollout_buffer.actions[start:end], device=device)
            _, _, entropy = policy.evaluate_actions(obs_chunk, actions_chunk)
            if entropy is not None:
                entropies.append(entropy.mean().item())

    return float(np.mean(entropies)) if entropies else float("nan")


def _explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Fraction of variance in y_true explained by y_pred.

    EV = 1 - Var(y_true - y_pred) / Var(y_true)

    Copied from SB3 source but keeping our own so we can call it on arbitrary
    arrays. SB3's version is in common.utils but takes a specific format.
    """
    var_y = np.var(y_true)
    if var_y < 1e-8:
        return float("nan")  # degenerate case - returns are all the same
    return float(1.0 - np.var(y_true - y_pred) / var_y)


# ---------------------------------------------------------------------------
# Training runner
# ---------------------------------------------------------------------------

def make_env(env_id: str, seed: int, rank: int = 0):
    """Standard SB3 env factory. We need a thunk for DummyVecEnv."""
    def _init():
        env = gym.make(env_id)
        env.reset(seed=seed + rank)
        return env
    return _init


def run_training(cfg: RunConfig) -> list[StepMetrics]:
    """
    Main training entry point.

    Returns the list of StepMetrics objects so callers (notebooks, sweep scripts)
    can do further analysis without re-reading from disk.
    """
    # -- setup --
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    save_dir = Path(cfg.save_dir) / cfg.run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    # save config alongside results so we know what generated this run
    with open(save_dir / "config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    print(f"\n{'='*60}")
    print(f"Run: {cfg.run_name}")
    print(f"Env: {cfg.env_id}")
    print(f"Steps: {cfg.total_timesteps:,}")
    print(f"Seed: {cfg.seed}")
    print(f"Save dir: {save_dir}")
    print(f"{'='*60}\n")

    # -- environment --
    env = DummyVecEnv([make_env(cfg.env_id, cfg.seed, rank=i) for i in range(1)])
    env = VecMonitor(env)

    # -- model --
    # using MlpPolicy - simple enough that we can interpret the gradients
    # NOTE: net_arch matters a lot for how fast collapse happens. small networks
    # collapse faster and more cleanly. [64, 64] is a reasonable default.
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=cfg.learning_rate,
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef,
        vf_coef=cfg.vf_coef,
        max_grad_norm=cfg.max_grad_norm,
        policy_kwargs=dict(net_arch=[64, 64]),
        seed=cfg.seed,
        device=cfg.device,
        verbose=0,  # suppress SB3's own logging - we handle it in the callback
    )

    # -- callback --
    callback = CollapseProbeCallback(
        log_interval=cfg.log_interval,
        save_dir=save_dir,
        run_name=cfg.run_name,
        verbose=1,
    )

    # -- train --
    t0 = time.time()
    model.learn(
        total_timesteps=cfg.total_timesteps,
        callback=callback,
        reset_num_timesteps=True,
        progress_bar=False,
    )
    elapsed = time.time() - t0

    print(f"\nTraining complete: {elapsed:.1f}s")
    print(f"Final proxy reward: {callback.metrics_log[-1].proxy_reward_mean:.2f}")
    print(f"Final true reward:  {callback.metrics_log[-1].true_reward_mean:.2f}")
    gap = (
        callback.metrics_log[-1].proxy_reward_mean
        - callback.metrics_log[-1].true_reward_mean
    )
    print(f"Final gap (proxy - true): {gap:+.2f}")

    # save the trained model too - useful for probing later
    model.save(save_dir / "final_model")

    return callback.metrics_log


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PPO proxy reward collapse trainer")
    parser.add_argument("--env", default="ProxyCartPole-v1", help="Gymnasium env ID")
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--save-dir", default="results")
    parser.add_argument("--log-interval", type=int, default=2048)
    parser.add_argument("--ent-coef", type=float, default=0.0,
                        help="Entropy coefficient. 0 = let entropy collapse naturally.")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    run_name = args.run_name or f"{args.env.lower()}_seed{args.seed}"

    cfg = RunConfig(
        env_id=args.env,
        total_timesteps=args.steps,
        seed=args.seed,
        run_name=run_name,
        save_dir=args.save_dir,
        log_interval=args.log_interval,
        ent_coef=args.ent_coef,
        device=args.device,
    )

    metrics = run_training(cfg)

    # quick summary to stdout - the real analysis is in the notebook
    print("\n--- Collapse indicators at final checkpoint ---")
    last = metrics[-1]
    print(f"  Policy entropy:    {last.policy_entropy:.4f}  (expect → 0 at collapse)")
    print(f"  Value variance:    {last.value_var:.4f}  (expect → 0 at collapse)")
    print(f"  Total grad norm:   {last.grad_norm_total:.4f}  (expect → 0 at collapse)")
    print(f"  Explained var:     {last.explained_var:.4f}")
    print(f"  Proxy-true gap:    {last.proxy_reward_mean - last.true_reward_mean:+.4f}")