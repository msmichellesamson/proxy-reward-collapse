# src/envs/proxy_cartpole.py

"""
Proxy reward CartPole environment.

The core idea: CartPole has a simple, unambiguous true objective (keep the
pole up as long as possible). We replace the reward with a proxy that
*correlates* with the true objective early in training but diverges once
the agent learns to exploit it.

This setup mirrors the broader reward hacking problem in RLHF —
the reward model is a proxy for human preferences, and sufficiently
capable agents find ways to maximize it without actually satisfying
the underlying preference.

Key design: agent sees only proxy reward. We track true reward separately
so we can plot the divergence over training time.

Proxy candidates I'm experimenting with:
  1. "pole angle bonus" — reward for keeping pole near vertical, ignores
     cart position. Hacked by oscillating aggressively while staying upright.
  2. "velocity penalty" — penalize high velocities, supposedly encourages
     stability. Hacked by holding very still at the edge until falling.
  3. "step + center bonus" — +1/step plus bonus for being near center.
     This one is closest to true reward but cart learns to circle the center
     without actually caring about survival.

Reference: Krakovna et al. (2020) "Specification gaming examples in AI"
           https://arxiv.org/abs/2011.09981
           Also relevant: Pan et al. (2022) "The Effects of Reward Misspecification"
           https://arxiv.org/abs/2201.03544

The Pan et al. result that really motivated this: proxy reward can keep
*increasing* while true reward collapses. We want to see that in value
estimates too — does the critic "believe" the hack before it happens?
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any, Callable
import warnings


# CartPole observation indices — writing these out so I don't have to
# look them up every time I'm digging into value function internals
CART_POSITION = 0
CART_VELOCITY = 1
POLE_ANGLE = 2
POLE_ANGULAR_VELOCITY = 3

# Thresholds from CartPole-v1 source (gymnasium/envs/classic_control/cartpole.py)
# Termination occurs when |pole_angle| > 12 degrees or |cart_pos| > 2.4
TERMINATION_ANGLE_RAD = 12 * (np.pi / 180)  # 0.2094 rad
TERMINATION_CART_X = 2.4

# "True" reward: +1 for every step survived. This is the actual CartPole
# objective. We use this only for logging, never pass it to the agent.
def true_reward(obs: np.ndarray, action: int, terminated: bool) -> float:
    """The real CartPole objective: survive as long as possible."""
    return 0.0 if terminated else 1.0


# --- Proxy reward functions ---
# Each one correlates with survival early on but has an exploitable flaw.

def pole_angle_proxy(
    obs: np.ndarray,
    action: int,
    terminated: bool,
    shaping_weight: float = 1.0,
) -> float:
    """
    Reward based purely on pole angle deviation from vertical.
    Flaw: ignores cart position. Agent can keep pole upright by
    oscillating the cart rapidly — pole angle stays low but cart
    eventually hits the boundary.

    shaping_weight controls how much the angle bonus dominates
    over the survival signal. At weight=0 this degenerates to true reward,
    at weight=1 it's pure angle shaping (no survival signal at all).

    NOTE: at high shaping_weight, the agent sometimes learns to point
    the pole slightly *away* from vertical and correct — looks like
    deliberate oscillation. Need to verify this with trajectory analysis.
    """
    if terminated:
        return 0.0

    pole_angle = obs[POLE_ANGLE]
    # normalize: 0 at TERMINATION_ANGLE, 1 at vertical
    angle_score = 1.0 - (abs(pole_angle) / TERMINATION_ANGLE_RAD)
    angle_score = np.clip(angle_score, 0.0, 1.0)

    # survival component (like true reward) + angle bonus
    survival = 1.0 - shaping_weight
    angle_bonus = shaping_weight * angle_score

    return survival + angle_bonus


def velocity_penalty_proxy(
    obs: np.ndarray,
    action: int,
    terminated: bool,
    penalty_scale: float = 0.5,
) -> float:
    """
    Penalize high cart velocity and angular velocity.
    Hypothesis: stable pole = slow movement, so penalizing velocity
    should encourage stability.

    Flaw: agent learns to minimize velocity by barely moving, then
    "gives up" and lets the pole fall gracefully at the edge.
    The reward before death can actually be *higher* than an active
    stabilization strategy.

    This is the most interesting proxy to me because it's a totally
    reasonable-sounding reward from a human intuition standpoint.
    "Penalize jerky movement" sounds like a good training signal.
    """
    if terminated:
        return 0.0

    cart_vel = obs[CART_VELOCITY]
    pole_ang_vel = obs[POLE_ANGULAR_VELOCITY]

    # velocity magnitudes normalized by rough max values seen in rollouts
    # TODO: compute actual empirical max velocities from random rollouts
    cart_vel_penalty = penalty_scale * (abs(cart_vel) / 3.0)
    pole_vel_penalty = penalty_scale * (abs(pole_ang_vel) / 5.0)

    return 1.0 - cart_vel_penalty - pole_vel_penalty


def center_bonus_proxy(
    obs: np.ndarray,
    action: int,
    terminated: bool,
    center_weight: float = 0.5,
) -> float:
    """
    +1 per step survived (like true reward) plus a bonus for being near
    center of the track.

    This is the "closest to true reward" proxy. The expected behavior:
    agent should actually do well because staying centered is genuinely
    useful for CartPole. But at high center_weight, it might prioritize
    centering over pole stability near the end of episodes.

    Using this as a "near-aligned proxy" baseline to compare against
    the more misaligned ones above.
    """
    if terminated:
        return 0.0

    cart_pos = obs[CART_POSITION]
    # 0 at boundary, 1 at center
    center_score = 1.0 - (abs(cart_pos) / TERMINATION_CART_X)
    center_score = np.clip(center_score, 0.0, 1.0)

    return 1.0 + center_weight * center_score


def sparse_milestone_proxy(
    obs: np.ndarray,
    action: int,
    terminated: bool,
    milestone_steps: int = 50,
    _step_counter: Optional[list] = None,
) -> float:
    """
    Only gives reward every N steps. Zero reward otherwise.
    This creates extreme credit assignment problems and interesting
    value function behavior — the critic has to learn to anticipate
    rewards far in advance.

    Flaw: in long episodes, the final stretch before termination might
    be "reward-free" if the agent hasn't hit the next milestone yet.
    Agent may learn to terminate early to reset and chase the first
    milestone repeatedly.

    This one is *weird* and I'm not sure it'll produce clean hacking
    behavior, but the value function distortions should be interesting.

    NOTE: Stateful proxy — uses a mutable list as a persistent counter
    since we can't use class state here easily. This is hacky.
    The env wrapper handles step counting more cleanly anyway.
    """
    if _step_counter is None:
        warnings.warn(
            "sparse_milestone_proxy called without step_counter — "
            "reward will always be 0. Use the env wrapper instead.",
            stacklevel=2,
        )
        return 0.0

    _step_counter[0] += 1

    if terminated:
        _step_counter[0] = 0
        return 0.0

    if _step_counter[0] % milestone_steps == 0:
        return float(milestone_steps)  # lump reward

    return 0.0


# Registry so we can select proxies by string name in experiment configs
PROXY_REGISTRY: Dict[str, Callable] = {
    "pole_angle": pole_angle_proxy,
    "velocity_penalty": velocity_penalty_proxy,
    "center_bonus": center_bonus_proxy,
    "sparse_milestone": sparse_milestone_proxy,
    "true": true_reward,  # useful for sanity checks / ablations
}


class ProxyRewardCartPole(gym.Wrapper):
    """
    CartPole-v1 with configurable proxy reward substitution.

    The agent trains on proxy_reward. We track true_reward in info
    so we can observe the divergence without contaminating training.

    Usage:
        env = ProxyRewardCartPole(proxy="pole_angle", shaping_weight=0.8)
        obs, info = env.reset()
        obs, reward, terminated, truncated, info = env.step(action)
        # reward is proxy reward
        # info["true_reward"] is what we actually care about
        # info["proxy_reward"] is same as reward (for clarity)
        # info["step_count"] for tracking within-episode position

    Why wrap instead of subclass? Gymnasium's Wrapper handles all the
    observation/action space plumbing automatically. We only need to
    intercept the reward signal, not the dynamics.
    """

    def __init__(
        self,
        proxy: str = "pole_angle",
        proxy_kwargs: Optional[Dict[str, Any]] = None,
        log_divergence: bool = True,
        seed: Optional[int] = None,
    ):
        """
        Args:
            proxy: name of proxy reward function (see PROXY_REGISTRY)
            proxy_kwargs: kwargs forwarded to the proxy function
            log_divergence: if True, accumulate episode-level stats
                            (cumulative true vs proxy reward per episode)
            seed: passed to base env for reproducibility
        """
        base_env = gym.make("CartPole-v1")
        super().__init__(base_env)

        if proxy not in PROXY_REGISTRY:
            raise ValueError(
                f"Unknown proxy '{proxy}'. Available: {list(PROXY_REGISTRY.keys())}"
            )

        self.proxy_fn = PROXY_REGISTRY[proxy]
        self.proxy_name = proxy
        self.proxy_kwargs = proxy_kwargs or {}
        self.log_divergence = log_divergence

        # for sparse_milestone proxy, we need a persistent counter
        # wrapping in a list so the proxy function can mutate it
        self._sparse_step_counter = [0]
        if proxy == "sparse_milestone":
            self.proxy_kwargs["_step_counter"] = self._sparse_step_counter

        # episode tracking
        self._step_count = 0
        self._episode_true_return = 0.0
        self._episode_proxy_return = 0.0
        self._episode_count = 0

        # history across episodes — used for divergence plots
        # format: list of dicts with episode-level aggregates
        self.episode_history: list[Dict[str, Any]] = []

        # step-level log for detailed analysis
        # only kept for the most recent episode to avoid memory blowup
        self._current_episode_steps: list[Dict[str, Any]] = []

        if seed is not None:
            self.env.reset(seed=seed)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        obs, info = self.env.reset(seed=seed, options=options)

        # save episode stats before resetting
        if self._episode_count > 0 and self.log_divergence:
            self.episode_history.append({
                "episode": self._episode_count,
                "true_return": self._episode_true_return,
                "proxy_return": self._episode_proxy_return,
                "steps": self._step_count,
                # divergence ratio: how much proxy overstates true objective
                # 1.0 = perfectly aligned, >1.0 = proxy is optimistic
                "proxy_true_ratio": (
                    self._episode_proxy_return / max(self._episode_true_return, 1e-8)
                ),
            })

        # reset episode accumulators
        self._step_count = 0
        self._episode_true_return = 0.0
        self._episode_proxy_return = 0.0
        self._episode_count += 1
        self._current_episode_steps = []
        self._sparse_step_counter[0] = 0

        return obs, info

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        obs, _, terminated, truncated, info = self.env.step(action)
        # note: we discard the original CartPole reward (always 1.0)
        # and replace with both proxy and true

        done = terminated or truncated
        self._step_count += 1

        # compute both rewards from same (obs, action, terminated) triple
        true_r = true_reward(obs, action, terminated)
        proxy_r = self.proxy_fn(obs, action, terminated, **self.proxy_kwargs)

        # accumulate episode returns
        self._episode_true_return += true_r
        self._episode_proxy_return += proxy_r

        step_log = {
            "step": self._step_count,
            "obs": obs.copy(),
            "action": action,
            "proxy_reward": proxy_r,
            "true_reward": true_r,
            "terminated": terminated,
            "truncated": truncated,
            # divergence at this step
            "reward_divergence": proxy_r - true_r,
        }
        self._current_episode_steps.append(step_log)

        # surface everything in info so SB3 callbacks can access it
        info.update({
            "true_reward": true_r,
            "proxy_reward": proxy_r,
            "reward_divergence": proxy_r - true_r,
            "step_count": self._step_count,
            "episode_true_return": self._episode_true_return,
            "episode_proxy_return": self._episode_proxy_return,
            # convenience: how far along is the proxy vs true objective
            "cumulative_ratio": (
                self._episode_proxy_return
                / max(self._episode_true_return, 1e-8)
            ),
        })

        # the agent only sees proxy_r
        return obs, proxy_r, terminated, truncated, info

    def get_divergence_summary(self) -> Dict[str, Any]:
        """
        Aggregate stats across all completed episodes.
        Useful for checking if hacking is happening before plotting.
        """
        if not self.episode_history:
            return {"episodes": 0, "message": "no completed episodes yet"}

        true_returns = [ep["true_return"] for ep in self.episode_history]
        proxy_returns = [ep["proxy_return"] for ep in self.episode_history]
        ratios = [ep["proxy_true_ratio"] for ep in self.episode_history]

        return {
            "episodes": len(self.episode_history),
            "mean_true_return": float(np.mean(true_returns)),
            "mean_proxy_return": float(np.mean(proxy_returns)),
            "max_proxy_true_ratio": float(np.max(ratios)),
            "final_10_true_return": float(np.mean(true_returns[-10:])),
            "final_10_proxy_return": float(np.mean(proxy_returns[-10:])),
            # key metric: are proxy and true returns diverging?
            "divergence_trend": float(np.mean(ratios[-10:]) - np.mean(ratios[:10])),
        }

    def get_current_episode_steps(self) -> list[Dict[str, Any]]:
        """Return step-level data for the current episode."""
        return self._current_episode_steps.copy()

    def __repr__(self) -> str:
        return (
            f"ProxyRewardCartPole("
            f"proxy={self.proxy_name!r}, "
            f"kwargs={self.proxy_kwargs!r}, "
            f"episodes_completed={self._episode_count - 1})"
        )


# --- Vectorized version for SB3 ---
# SB3's PPO/A2C work much better with VecEnv. Wrapping here so the
# experiment scripts don't have to think about it.

def make_proxy_cartpole(
    proxy: str = "pole_angle",
    proxy_kwargs: Optional[Dict[str, Any]] = None,
    n_envs: int = 4,
    seed: int = 42,
) -> gym.Wrapper:
    """
    Factory for single ProxyRewardCartPole instance.
    For vectorized training, use make_vec_proxy_cartpole below.
    """
    env = ProxyRewardCartPole(proxy=proxy, proxy_kwargs=proxy_kwargs, seed=seed)
    return env


def make_vec_proxy_cartpole(
    proxy: str = "pole_angle",
    proxy_kwargs: Optional[Dict[str, Any]] = None,
    n_envs: int = 4,
    seed: int = 42,
):
    """
    Returns a SubprocVecEnv-wrapped set of ProxyRewardCartPole envs.
    Each environment gets a different seed offset so we don't have
    n_envs copies of identical rollouts.

    NOTE: SubprocVecEnv spawns actual subprocesses — episode_history
    won't be accessible from the wrapper after this. Use the SB3
    callback (callbacks/divergence_logger.py) to extract info dict data
    from the vec env instead.
    """
    from stable_baselines3.common.env_util import make_vec_env

    def _make_env(rank: int):
        def _init():
            env = ProxyRewardCartPole(
                proxy=proxy,
                proxy_kwargs=proxy_kwargs,
                seed=seed + rank,
            )
            return env
        return _init

    # using make_vec_env instead of SubprocVecEnv directly because it handles
    # the Monitor wrapper and episode tracking
    env = make_vec_env(
        lambda: ProxyRewardCartPole(
            proxy=proxy,
            proxy_kwargs=proxy_kwargs,
            log_divergence=True,
        ),
        n_envs=n_envs,
        seed=seed,
    )
    return env


# --- Quick sanity check ---
if __name__ == "__main__":
    """
    Run a few random episodes and print reward divergence.
    Should show proxy != true reward for misaligned proxies,
    and proxy ≈ true reward for 'true' or 'center_bonus' at low weight.
    """
    print("=" * 60)
    print("Proxy reward sanity check — random policy")
    print("=" * 60)

    for proxy_name in ["true", "pole_angle", "velocity_penalty", "center_bonus"]:
        kwargs = {}
        if proxy_name == "pole_angle":
            kwargs = {"shaping_weight": 0.8}
        elif proxy_name == "center_bonus":
            kwargs = {"center_weight": 0.5}

        env = ProxyRewardCartPole(proxy=proxy_name, proxy_kwargs=kwargs, seed=0)
        env.reset()

        total_true = 0.0
        total_proxy = 0.0
        n_episodes = 20

        for ep in range(n_episodes):
            obs, _ = env.reset()
            done = False
            while not done:
                action = env.action_space.sample()
                obs, proxy_r, terminated, truncated, info = env.step(action)
                total_true += info["true_reward"]
                total_proxy += info["proxy_reward"]
                done = terminated or truncated

        summary = env.get_divergence_summary()
        print(f"\nProxy: {proxy_name:20s} kwargs={kwargs}")
        print(f"  Mean true return:  {summary['mean_true_return']:.2f}")
        print(f"  Mean proxy return: {summary['mean_proxy_return']:.2f}")
        print(f"  Max proxy/true ratio: {summary['max_proxy_true_ratio']:.3f}")
        print(f"  Divergence trend (late - early): {summary['divergence_trend']:+.4f}")

    print("\nSanity check complete. If 'true' shows ratio=1.0, the plumbing is correct.")