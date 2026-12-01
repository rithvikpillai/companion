"""Evaluation: config.EVAL_SCENARIOS x EVAL_SEEDS, run in lockstep with a
deterministic policy (mean action, no observation noise, frozen normalization)."""
from dataclasses import dataclass, field

import numpy as np
import torch

import config
from env import BipedEnv


@dataclass
class EpisodeStats:
    scenario: str
    seed: int
    cmd: tuple                  # command used, after capping
    ret: float = 0.0
    steps: int = 0
    survived: float = 0.0       # s
    terminated: bool = False    # ended by failure rather than the time limit
    reward_terms: dict = field(default_factory=dict)  # summed weighted terms
    # Means from TRACK_SETTLE_S after the start (nan if the episode ended before)
    mean_speed: float = float("nan")   # horizontal speed (m/s)
    mean_tilt: float = float("nan")    # deg
    mean_v_err: float = float("nan")   # |v_cmd - v_fwd| (m/s)
    mean_w_err: float = float("nan")   # |w_cmd - w_z| (rad/s)
    passed: bool = False


@dataclass
class EvalResult:
    episodes: list              # EpisodeStats, one per (scenario, seed)
    scenarios: dict             # name -> {"passed": n, "total": n}
    mean_return: float
    mean_survived: float
    per_step_terms: dict        # mean weighted reward term per step
    success: bool               # every scenario passed on every seed

    def scenario_pass(self, *names):
        return all(self.scenarios[n]["passed"] == self.scenarios[n]["total"]
                   for n in names if n in self.scenarios)


def _capped(value, cap):
    return float(np.sign(value) * min(abs(value), cap))


def scenario_specs(sampler):
    """(scenario, seed, command) for every run; commands are capped at the
    sampler's current ranges, so evaluation never tests beyond training."""
    return [(sc, seed, (_capped(sc["cmd"][0], sampler.v_max), _capped(sc["cmd"][1], sampler.w_max)))
            for sc in config.EVAL_SCENARIOS for seed in config.EVAL_SEEDS]


def scenario_passed(sc, ep):
    """Survived the full episode and met every limit the scenario sets (nan fails)."""
    if ep.terminated or ep.survived < config.EPISODE_SECONDS - 1e-6:
        return False
    checks = (("max_speed", ep.mean_speed), ("max_mean_tilt", ep.mean_tilt),
              ("max_v_err", ep.mean_v_err), ("max_w_err", ep.mean_w_err))
    return all(value <= sc[key] for key, value in checks if key in sc)


def make_eval_envs():
    return [BipedEnv() for _ in range(len(config.EVAL_SCENARIOS) * len(config.EVAL_SEEDS))]


def run_episodes(envs, agent, specs):
    """Run each spec on its own env, one batched policy call per step.
    Returns EpisodeStats in spec order."""
    stats, obs, samples = [], [], []
    for env, (sc, seed, cmd) in zip(envs, specs):
        env.fixed_cmd = cmd
        obs.append(env.reset(np.random.default_rng(seed), config.EVAL_JOINT_NOISE,
                             config.EVAL_VEL_NOISE))
        stats.append(EpisodeStats(sc["name"], seed, cmd))
        samples.append([])   # (speed, tilt, v_err, w_err) once settled

    active = list(range(len(specs)))
    while active:
        batch = torch.from_numpy(agent.norm.normalize(np.stack([obs[i] for i in active]))).float()
        actions = agent.policy.act(batch).numpy()
        still = []
        for a, i in zip(actions, active):
            env, st = envs[i], stats[i]
            obs[i], reward, terminated, truncated, info = env.step(a)
            st.ret += reward
            for name, value in info["terms"].items():
                st.reward_terms[name] = st.reward_terms.get(name, 0.0) + value
            if env.robot.time >= config.TRACK_SETTLE_S:
                speed = float(np.linalg.norm(env.robot.data.qvel[0:2]))
                samples[i].append((speed, np.degrees(env.robot.tilt()), *env.tracking_errors()))
            if terminated or truncated:
                st.terminated = terminated
            else:
                still.append(i)
        active = still

    for env, st, (sc, _seed, _cmd), s in zip(envs, stats, specs, samples):
        st.steps, st.survived = env.step_count, env.robot.time
        if s:
            st.mean_speed, st.mean_tilt, st.mean_v_err, st.mean_w_err = map(float, np.mean(s, axis=0))
        st.passed = scenario_passed(sc, st)
    return stats


def evaluate(envs, agent, sampler):
    """Run every scenario; `envs` must hold at least len(EVAL_SCENARIOS) * len(EVAL_SEEDS)."""
    specs = scenario_specs(sampler)
    episodes = run_episodes(envs[:len(specs)], agent, specs)
    scenarios = {}
    for ep in episodes:
        s = scenarios.setdefault(ep.scenario, {"passed": 0, "total": 0})
        s["passed"] += ep.passed
        s["total"] += 1
    total_steps = max(sum(ep.steps for ep in episodes), 1)
    terms = {}
    for ep in episodes:
        for name, value in ep.reward_terms.items():
            terms[name] = terms.get(name, 0.0) + value / total_steps
    return EvalResult(
        episodes=episodes,
        scenarios=scenarios,
        mean_return=float(np.mean([ep.ret for ep in episodes])),
        mean_survived=float(np.mean([ep.survived for ep in episodes])),
        per_step_terms=terms,
        success=all(s["passed"] == s["total"] for s in scenarios.values()),
    )
