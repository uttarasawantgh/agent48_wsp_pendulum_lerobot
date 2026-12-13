import json
import os
import time
from typing import Dict, Any, Tuple, Optional
import httpx
import re


import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch

from wsp_policy_engine import (
    CompactControlPolicy,
    save_initial_policy_weights,
    apply_safe_policy_delta,
)


class TokenEconomicsTracker:
    """Tracks offline WSP synthesis tokens vs. zero-token sim rollout execution."""
    def __init__(self, cost_per_1k_tokens: Dict[str, float] = None):
        self.cost_per_1k = cost_per_1k_tokens or {
            "local_advisor": 0.00,      # e.g., local DGX Spark model
            "cloud_advisor": 0.002,     # adjust to your actual API/model rate
        }

    def summarize(self, advisor_model: str, prompt_tokens: int, completion_tokens: int, rollout_steps: int) -> Dict[str, Any]:
        wsp_total_tokens = prompt_tokens + completion_tokens
        rollout_tokens = 0  # Policy forward pass runs natively with zero LLM tokens
        rate = self.cost_per_1k.get(advisor_model, 0.0)
        estimated_cost_usd = (wsp_total_tokens / 1000.0) * rate
        return {
            "advisor_model": advisor_model,
            "wsp_prompt_tokens": prompt_tokens,
            "wsp_completion_tokens": completion_tokens,
            "wsp_patch_tokens": wsp_total_tokens,
            "rollout_inference_tokens": rollout_tokens,
            "rollout_steps_executed": rollout_steps,
            "estimated_wsp_cost_usd": round(estimated_cost_usd, 6),
        }


def make_sim_env(env_mode: str = "gym_fallback", hub_path: Optional[str] = None) -> Tuple[gym.Env, int, int, bool]:
    """
    Creates a simulation environment.
    - For a quick local smoke test, uses Gymnasium continuous/discrete control.
    - If you pass a LeRobot HubEnvConfig path, attempts to load via lerobot.envs.make_env.
    """
    if env_mode == "lerobot_hub" and hub_path:
        from lerobot.envs import HubEnvConfig, make_env
        envs = make_env(HubEnvConfig(hub_path=hub_path, trust_remote_code=True), n_envs=1)
        suite = next(iter(envs))
        env = envs[suite][0]
        obs, _ = env.reset(seed=0)
        flat_obs = _flatten_obs(obs)
        is_discrete = hasattr(env.action_space, "n")
        act_dim = int(env.action_space.n) if is_discrete else int(np.prod(env.action_space.shape))
        return env, len(flat_obs), act_dim, is_discrete

    # Default fast starter env: Pendulum-v1 (continuous action, fast headless physics)
    env = gym.make("Pendulum-v1", render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    flat_obs = _flatten_obs(obs)
    act_dim = int(np.prod(env.action_space.shape))
    return env, len(flat_obs), act_dim, False


def _flatten_obs(obs: Any) -> np.ndarray:
    if isinstance(obs, dict):
        parts = []
        for k, v in sorted(obs.items()):
            arr = np.asarray(v, dtype=np.float32)
            if arr.ndim <= 2:  # skip large image arrays in state vector
                parts.append(arr.reshape(-1))
        return np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)
    return np.asarray(obs, dtype=np.float32).reshape(-1)


def select_action(policy: CompactControlPolicy, obs: Any, is_discrete: bool, device: torch.device) -> Tuple[Any, float]:
    """Runs a single forward pass of the compact policy and returns (action, latency_ms)."""
    x = torch.from_numpy(_flatten_obs(obs)).unsqueeze(0).to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = policy(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    raw = logits.squeeze(0).detach().cpu().numpy()
    if is_discrete:
        return int(np.argmax(raw)), latency_ms
    # Scale tanh output to [-2.0, 2.0] for Pendulum-v1 (adjust bounds for target env)
    action = np.clip(np.tanh(raw) * 2.0, -2.0, 2.0).astype(np.float32)
    return action, latency_ms


def run_rollout_benchmark(
    env: gym.Env,
    policy: CompactControlPolicy,
    is_discrete: bool,
    device: torch.device,
    episodes: int = 10,
    max_steps: int = 200,
    mp4_path: Optional[str] = None,
    fps: int = 30,
) -> Dict[str, Any]:
    policy.eval()
    episode_rewards = []
    latencies_ms = []
    frames = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=100 + ep)
        ep_reward = 0.0
        for _ in range(max_steps):
            action, lat_ms = select_action(policy, obs, is_discrete=is_discrete, device=device)
            latencies_ms.append(lat_ms)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += float(reward)

            if mp4_path and ep == 0:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)

            if terminated or truncated:
                break
        episode_rewards.append(ep_reward)

    if mp4_path and frames:
        os.makedirs(os.path.dirname(mp4_path) or ".", exist_ok=True)
        imageio.mimsave(mp4_path, frames, fps=fps)

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    rew_arr = np.array(episode_rewards, dtype=np.float64)
    return {
        "episodes": episodes,
        "total_steps": int(len(latencies_ms)),
        "mean_reward": round(float(rew_arr.mean()), 4),
        "std_reward": round(float(rew_arr.std()), 4),
        "inference_latency_mean_ms": round(float(lat_arr.mean()), 4),
        "inference_latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
        "mp4_saved": mp4_path if (mp4_path and frames) else None,
    }


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Extracts a JSON dict from raw model output (handling optional markdown fences)."""
    cleaned = re.sub(r"```(?:json)?|```", "", text, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not parse JSON object from model output: {text!r}")


def propose_wsp_patch_from_diagnostics(
    diag: Dict[str, Any],
    available_keys: list[str],
    base_url: str = "http://127.0.0.1:8003/v1",
    model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    timeout_s: float = 120.0,
) -> Tuple[Dict[str, Any], int, int, float]:
    """
    Queries local vLLM Qwen2.5-0.5B-Instruct for a Weight-Space Programming (WSP)
    prescription based on rollout diagnostics. Returns (prescription, prompt_tokens, completion_tokens, llm_time_s).
    """
    fallback_layer = "net.2.weight" if "net.2.weight" in available_keys else available_keys[0]
    fallback = {
        "target_layer": fallback_layer,
        "scale_factor": 1.15 if diag.get("mean_reward", 0.0) < -500 else 1.05,
        "bias_shift": 0.02,
        "rationale": "Fallback prescription used after JSON parse/request error.",
    }

    system_msg = (
        "You are a Weight-Space Programming (WSP) advisor for a compact PyTorch control policy. "
        "Respond with ONLY a single valid JSON object containing keys: "
        "'target_layer' (string from available_keys), 'scale_factor' (float in [0.75, 1.5]), "
        "'bias_shift' (float in [-0.25, 0.25]), and 'rationale' (short string). No markdown. Keep rationale under 12 words."
    )
    user_msg = json.dumps(
        {
            "diagnostics": diag,
            "available_keys": available_keys,
            "goal": "Improve mean_reward and stability without extreme weight scaling.",
        }
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.2,
        "max_tokens": 80,
    }

    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        llm_time_s = round(time.perf_counter() - t0, 4)

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))

        raw_content = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        parsed = _extract_json_object(raw_content)

        target_layer = parsed.get("target_layer", fallback_layer)
        if target_layer not in available_keys:
            target_layer = fallback_layer

        scale_factor = float(parsed.get("scale_factor", fallback["scale_factor"]))
        bias_shift = float(parsed.get("bias_shift", fallback["bias_shift"]))
        rationale = str(parsed.get("rationale", "Local Qwen2.5-0.5B WSP prescription."))

        prescription = {
            "target_layer": target_layer,
            "scale_factor": scale_factor,
            "bias_shift": bias_shift,
            "rationale": rationale,
            "raw_model_output": raw_content.strip(),
        }
        return prescription, prompt_tokens, completion_tokens, llm_time_s

    except Exception as exc:
        llm_time_s = round(time.perf_counter() - t0, 4)
        fallback["error"] = str(exc)
        return fallback, 0, 0, llm_time_s


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env, obs_dim, act_dim, is_discrete = make_sim_env(env_mode="gym_fallback")

    base_weights_path = save_initial_policy_weights(
        obs_dim=obs_dim,
        act_dim=act_dim,
        path="outputs/policy_baseline.pt",
        hidden_dim=32,
        seed=42,
    )

    # 1. BEFORE (Baseline policy)
    baseline_policy = CompactControlPolicy(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=32).to(device)
    baseline_policy.load_state_dict(torch.load(base_weights_path, map_location=device))

    t_before_start = time.perf_counter()
    before_bench = run_rollout_benchmark(
        env=env,
        policy=baseline_policy,
        is_discrete=is_discrete,
        device=device,
        episodes=10,
        max_steps=200,
        mp4_path="outputs/rollout_before.mp4",
    )
    before_wall_s = round(time.perf_counter() - t_before_start, 3)

    # 2. OFFLINE WSP WEIGHT SYNTHESIS + PATCH
    t_wsp_start = time.perf_counter()
    available_keys = list(baseline_policy.state_dict().keys())
    prescription, p_tok, c_tok, llm_time_s = propose_wsp_patch_from_diagnostics(
        diag=before_bench,
        available_keys=available_keys,
    )
    wsp_audit = apply_safe_policy_delta(
        weight_key=prescription["target_layer"],
        scale_factor=prescription["scale_factor"],
        bias_shift=prescription["bias_shift"],
        weights_path=base_weights_path,
        out_dir="outputs",
    )
    wsp_compile_s = round(time.perf_counter() - t_wsp_start, 3)

    # 3. AFTER (Patched policy in sim)
    patched_policy = CompactControlPolicy(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=32).to(device)
    patched_policy.load_state_dict(torch.load(wsp_audit["snapshot_saved"], map_location=device))

    t_after_start = time.perf_counter()
    after_bench = run_rollout_benchmark(
        env=env,
        policy=patched_policy,
        is_discrete=is_discrete,
        device=device,
        episodes=10,
        max_steps=200,
        mp4_path="outputs/rollout_after.mp4",
    )
    after_wall_s = round(time.perf_counter() - t_after_start, 3)
    env.close()

    econ = TokenEconomicsTracker().summarize(
    advisor_model="Qwen/Qwen2.5-0.5B-Instruct",
    prompt_tokens=p_tok,
    completion_tokens=c_tok,
    rollout_steps=after_bench["total_steps"],
    )

    report = {
        "device": str(device),
        "before": {**before_bench, "wall_time_s": before_wall_s, "rollout_tokens": 0},
        "wsp_compile": {
            **wsp_audit,
            "prescription": prescription,
            "llm_time_s": llm_time_s,
            "compile_wall_time_s": wsp_compile_s,
        },
        "after": {**after_bench, "wall_time_s": after_wall_s, "rollout_tokens": 0},
        "token_economics": econ,
    }

    with open("outputs/benchmark_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()