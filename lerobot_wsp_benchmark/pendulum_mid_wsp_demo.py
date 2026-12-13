import argparse
import json
import time
import urllib.request
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn


class CompactControlPolicy(nn.Module):
    def __init__(self, obs_dim: int = 3, act_dim: int = 1, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs)) * 2.0


class CriticNet(nn.Module):
    def __init__(self, obs_dim: int = 3, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def request_wsp_mid_training_patch(
    diagnostics: dict,
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    base_url: str = "http://127.0.0.1:8003/v1/chat/completions",
    timeout_s: float = 120.0,
) -> dict:
    system_msg = (
        "You are a Weight-Space Programming (WSP) optimization advisor for a mid-training "
        "PyTorch control policy (layers: net.0.weight, net.0.bias, net.2.weight, net.2.bias). "
        "Given mid-training reward/latency diagnostics, propose a bounded weight adjustment to "
        "accelerate remaining RL convergence or reduce inference latency. "
        "Use scale_factor in [0.5, 1.5] and bias_shift in [-0.2, 0.2]. "
        "Return ONLY valid JSON with keys: target_layer, scale_factor, bias_shift, rationale. "
        "Keep rationale under 12 words."
    )
    user_msg = json.dumps(diagnostics)
    payload = {
        "model": model_name,
        "temperature": 0.2,
        "max_tokens": 80,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
    }

    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_body = json.loads(resp.read().decode("utf-8"))
        elapsed = time.perf_counter() - t0
        content = raw_body["choices"][0]["message"]["content"].strip()
        usage = raw_body.get("usage", {})
        cleaned = content.strip()
        if cleaned.startswith("```"):
            lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
            cleaned = "\n".join(lines).strip()
        parsed = json.loads(cleaned)
        raw_target = str(parsed.get("target_layer", "net.2.weight")).strip()
        layer_map = {
            "net.0": "net.0.weight",
            "net.0.weight": "net.0.weight",
            "net.0.bias": "net.0.bias",
            "net.2": "net.2.weight",
            "net.2.weight": "net.2.weight",
            "net.2.bias": "net.2.bias",
        }
        target_layer = layer_map.get(raw_target, "net.2.weight")
        scale_factor = float(parsed.get("scale_factor", 0.9))
        bias_shift = float(parsed.get("bias_shift", 0.0))
        rationale = str(parsed.get("rationale", "Mid-training WSP stabilization")).strip()
        return {
            "status": "SUCCESS",
            "target_layer": target_layer,
            "scale_factor": scale_factor,
            "bias_shift": bias_shift,
            "rationale": rationale,
            "raw_model_output": content,
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            "llm_time_s": round(elapsed, 4),
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return {
            "status": "FALLBACK",
            "target_layer": "net.2.weight",
            "scale_factor": 0.9,
            "bias_shift": 0.0,
            "rationale": "Conservative mid-training fallback patch.",
            "error": str(exc),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "llm_time_s": round(elapsed, 4),
        }


def apply_wsp_patch(policy: CompactControlPolicy, patch: dict) -> dict:
    # Tighter safety clamps for mid-training intervention so weights do not blow up or saturate
    target_layer = patch["target_layer"]
    scale_factor = float(np.clip(patch["scale_factor"], 0.5, 1.5))
    bias_shift = float(np.clip(patch["bias_shift"], -0.2, 0.2))

    with torch.no_grad():
        state = policy.state_dict()
        if target_layer in state:
            if target_layer.endswith(".weight"):
                state[target_layer].mul_(scale_factor)
                bias_key = target_layer.replace(".weight", ".bias")
                if bias_key in state:
                    state[bias_key].add_(bias_shift)
            elif target_layer.endswith(".bias"):
                state[target_layer].add_(bias_shift)
        policy.load_state_dict(state)

    norms = {k: round(float(v.norm().item()), 6) for k, v in policy.state_dict().items()}
    return {
        "applied_target_layer": target_layer,
        "applied_scale_factor": scale_factor,
        "applied_bias_shift": bias_shift,
        "tensor_norms": norms,
    }


def init_ppo_state(
    policy: CompactControlPolicy,
    device: torch.device,
    lr_actor: float = 3e-4,
    lr_critic: float = 1e-3,
) -> dict:
    critic = CriticNet(obs_dim=3, hidden_dim=64).to(device)
    log_std = nn.Parameter(torch.full((1,), -0.5, device=device))
    opt_actor = torch.optim.Adam(list(policy.parameters()) + [log_std], lr=lr_actor)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=lr_critic)
    return {
        "critic": critic,
        "log_std": log_std,
        "opt_actor": opt_actor,
        "opt_critic": opt_critic,
    }


def run_ppo_segment(
    policy: CompactControlPolicy,
    ppo_state: dict,
    device: torch.device,
    steps: int,
    seed: int,
    rollout_len: int = 200,
    epochs: int = 4,
    batch_size: int = 100,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
) -> dict:
    set_seed(seed)
    env = gym.make("Pendulum-v1")
    critic = ppo_state["critic"]
    log_std = ppo_state["log_std"]
    opt_actor = ppo_state["opt_actor"]
    opt_critic = ppo_state["opt_critic"]

    obs, _ = env.reset(seed=seed)
    ep_return = 0.0
    ep_returns = []
    steps_done = 0
    t0 = time.perf_counter()

    while steps_done < steps:
        obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
        for _ in range(rollout_len):
            if steps_done >= steps:
                break
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                mean_act = policy(obs_t).squeeze(0)
                std_act = torch.exp(log_std).clamp(0.05, 1.0)
                dist = torch.distributions.Normal(mean_act, std_act)
                raw_act = dist.sample()
                logp = dist.log_prob(raw_act).sum().item()
                val = critic(obs_t).item()

            env_act = np.clip(raw_act.detach().cpu().numpy(), -2.0, 2.0).astype(np.float32)
            next_obs, reward, terminated, truncated, _ = env.step(env_act)
            done = bool(terminated or truncated)

            obs_buf.append(obs)
            act_buf.append(raw_act.detach().cpu().numpy())
            logp_buf.append(logp)
            rew_buf.append(float(reward))
            val_buf.append(val)
            done_buf.append(float(done))

            ep_return += float(reward)
            steps_done += 1
            if done:
                ep_returns.append(ep_return)
                ep_return = 0.0
                obs, _ = env.reset()
            else:
                obs = next_obs

        with torch.no_grad():
            last_val = critic(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)).item()

        n_samples = len(rew_buf)
        adv = np.zeros(n_samples, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n_samples)):
            next_v = last_val if t == n_samples - 1 else val_buf[t + 1]
            mask = 1.0 - done_buf[t]
            delta = rew_buf[t] + gamma * next_v * mask - val_buf[t]
            gae = delta + gamma * gae_lambda * mask * gae
            adv[t] = gae
        returns = adv + np.array(val_buf, dtype=np.float32)
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

        b_obs = torch.as_tensor(np.array(obs_buf), dtype=torch.float32, device=device)
        b_act = torch.as_tensor(np.array(act_buf), dtype=torch.float32, device=device)
        b_old_logp = torch.as_tensor(np.array(logp_buf), dtype=torch.float32, device=device)
        b_adv = torch.as_tensor(adv_norm, dtype=torch.float32, device=device)
        b_ret = torch.as_tensor(returns, dtype=torch.float32, device=device)

        for _ in range(epochs):
            perm = torch.randperm(n_samples, device=device)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                mean_a = policy(b_obs[idx])
                std_a = torch.exp(log_std).clamp(0.05, 1.0).expand_as(mean_a)
                dist = torch.distributions.Normal(mean_a, std_a)
                new_logp = dist.log_prob(b_act[idx]).sum(dim=-1)
                ratio = torch.exp(new_logp - b_old_logp[idx])
                surr1 = ratio * b_adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv[idx]
                actor_loss = -torch.min(surr1, surr2).mean()

                val_pred = critic(b_obs[idx])
                critic_loss = 0.5 * ((val_pred - b_ret[idx]) ** 2).mean()

                opt_actor.zero_grad()
                actor_loss.backward()
                opt_actor.step()

                opt_critic.zero_grad()
                critic_loss.backward()
                opt_critic.step()

    env.close()
    elapsed = time.perf_counter() - t0
    recent_returns = ep_returns[-5:] if ep_returns else [ep_return]
    return {
        "steps": steps_done,
        "episodes_completed": len(ep_returns),
        "wall_time_s": round(elapsed, 4),
        "recent_train_mean_reward": round(float(np.mean(recent_returns)), 4),
    }


def evaluate_policy(
    policy: CompactControlPolicy,
    device: torch.device,
    episodes: int = 10,
    eval_seed_start: int = 100,
    mp4_path: str | None = None,
) -> dict:
    policy.eval()
    env = gym.make("Pendulum-v1", render_mode="rgb_array" if mp4_path else None)

    with torch.no_grad():
        dummy = torch.zeros((1, 3), dtype=torch.float32, device=device)
        _ = policy(dummy)

    episode_rewards = []
    latencies_ms = []
    frames = []
    total_steps = 0
    t0 = time.perf_counter()

    for ep in range(episodes):
        obs, _ = env.reset(seed=eval_seed_start + ep)
        done = False
        ep_rew = 0.0
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            t_inf0 = time.perf_counter()
            with torch.no_grad():
                act_t = policy(obs_t).squeeze(0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t_inf0) * 1000.0)

            action = np.clip(act_t.cpu().numpy(), -2.0, 2.0).astype(np.float32)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            ep_rew += float(reward)
            total_steps += 1

            if mp4_path and ep == 0:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)

        episode_rewards.append(ep_rew)

    env.close()
    wall_time = time.perf_counter() - t0

    if mp4_path and frames:
        Path(mp4_path).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(mp4_path, frames, fps=30)

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "episodes": episodes,
        "total_steps": total_steps,
        "mean_reward": round(float(np.mean(episode_rewards)), 4),
        "std_reward": round(float(np.std(episode_rewards)), 4),
        "inference_latency_mean_ms": round(float(np.mean(lat_arr)), 4),
        "inference_latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
        "wall_time_s": round(wall_time, 4),
        "mp4_saved": mp4_path if (mp4_path and frames) else None,
        "rollout_llm_tokens": 0,
    }


def clone_policy(src: CompactControlPolicy, device: torch.device) -> CompactControlPolicy:
    dst = CompactControlPolicy(obs_dim=3, act_dim=1, hidden_dim=32).to(device)
    dst.load_state_dict({k: v.clone() for k, v in src.state_dict().items()})
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Mid-Training WSP Intervention Demo on Pendulum-v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pre-steps", type=int, default=5000)
    parser.add_argument("--post-steps", type=int, default=15000)
    parser.add_argument("--target-reward", type=float, default=-1400.0)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8003/v1/chat/completions")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--output-dir", type=str, default="output_mid_wsp_demo")
    parser.add_argument("--skip-videos", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Arm A: Standard RL (Phase 1 -> Phase 2 without WSP mid-training intervention)
    set_seed(args.seed)
    no_wsp_policy = CompactControlPolicy(obs_dim=3, act_dim=1, hidden_dim=32).to(device)
    no_wsp_state = init_ppo_state(no_wsp_policy, device=device)

    no_wsp_p1 = run_ppo_segment(
        no_wsp_policy, no_wsp_state, device=device, steps=args.pre_steps, seed=args.seed
    )
    no_wsp_p2 = run_ppo_segment(
        no_wsp_policy, no_wsp_state, device=device, steps=args.post_steps, seed=args.seed + 1
    )
    torch.save(no_wsp_policy.state_dict(), out_dir / "policy_mid_no_wsp.pt")
    no_wsp_eval = evaluate_policy(
        no_wsp_policy,
        device=device,
        episodes=args.eval_episodes,
        mp4_path=None if args.skip_videos else str(out_dir / "rollout_mid_no_wsp.mp4"),
    )

    # Arm B: RL + Mid-Training WSP Intervention (Phase 1 -> WSP Patch -> Phase 2)
    set_seed(args.seed)
    wsp_policy = CompactControlPolicy(obs_dim=3, act_dim=1, hidden_dim=32).to(device)
    wsp_state = init_ppo_state(wsp_policy, device=device)

    wsp_p1 = run_ppo_segment(
        wsp_policy, wsp_state, device=device, steps=args.pre_steps, seed=args.seed
    )
    mid_eval_before_patch = evaluate_policy(
        clone_policy(wsp_policy, device), device=device, episodes=args.eval_episodes, mp4_path=None
    )

    diagnostics = {
        "env": "Pendulum-v1",
        "phase": "mid_training",
        "steps_completed": args.pre_steps,
        "remaining_steps": args.post_steps,
        "target_eval_reward": args.target_reward,
        "mid_eval_mean_reward": mid_eval_before_patch["mean_reward"],
        "mid_eval_std_reward": mid_eval_before_patch["std_reward"],
        "mid_eval_latency_mean_ms": mid_eval_before_patch["inference_latency_mean_ms"],
        "policy_layers": {k: list(v.shape) for k, v in wsp_policy.state_dict().items()},
    }
    patch = request_wsp_mid_training_patch(
        diagnostics=diagnostics,
        model_name=args.model,
        base_url=args.vllm_url,
        timeout_s=args.timeout_s,
    )
    wsp_meta = apply_wsp_patch(wsp_policy, patch)
    mid_eval_after_patch = evaluate_policy(
        clone_policy(wsp_policy, device), device=device, episodes=args.eval_episodes, mp4_path=None
    )

    wsp_p2 = run_ppo_segment(
        wsp_policy, wsp_state, device=device, steps=args.post_steps, seed=args.seed + 1
    )
    torch.save(wsp_policy.state_dict(), out_dir / "policy_mid_with_wsp.pt")
    wsp_eval = evaluate_policy(
        wsp_policy,
        device=device,
        episodes=args.eval_episodes,
        mp4_path=None if args.skip_videos else str(out_dir / "rollout_mid_with_wsp.mp4"),
    )

    total_no_wsp_train_s = round(no_wsp_p1["wall_time_s"] + no_wsp_p2["wall_time_s"], 4)
    total_wsp_train_and_patch_s = round(
        wsp_p1["wall_time_s"] + wsp_p2["wall_time_s"] + patch["llm_time_s"], 4
    )
    latency_delta_ms = round(
        wsp_eval["inference_latency_mean_ms"] - no_wsp_eval["inference_latency_mean_ms"], 4
    )
    latency_pct_change = round(
        (latency_delta_ms / max(no_wsp_eval["inference_latency_mean_ms"], 1e-9)) * 100.0, 2
    )
    time_delta_s = round(total_wsp_train_and_patch_s - total_no_wsp_train_s, 4)

    report = {
        "environment": "Pendulum-v1",
        "device": str(device),
        "seed": args.seed,
        "pre_steps": args.pre_steps,
        "post_steps": args.post_steps,
        "wsp_mid_training_synthesis": {
            "advisor_model": args.model,
            "patch_prescription": patch,
            "applied_mutation": wsp_meta,
            "mid_eval_before_patch": mid_eval_before_patch,
            "mid_eval_after_patch": mid_eval_after_patch,
            "wsp_prompt_tokens": patch["prompt_tokens"],
            "wsp_completion_tokens": patch["completion_tokens"],
            "wsp_total_tokens": patch["total_tokens"],
            "estimated_wsp_cost_usd": 0.0,
        },
        "arm_a_rl_without_mid_wsp": {
            "phase_1_train": no_wsp_p1,
            "phase_2_train": no_wsp_p2,
            "total_train_wall_time_s": total_no_wsp_train_s,
            "final_eval": no_wsp_eval,
        },
        "arm_b_rl_with_mid_wsp": {
            "phase_1_train": wsp_p1,
            "phase_2_train": wsp_p2,
            "total_train_plus_wsp_wall_time_s": total_wsp_train_and_patch_s,
            "final_eval": wsp_eval,
        },
        "measurable_benefit_summary": {
            "train_plus_wsp_vs_no_wsp_delta_s": time_delta_s,
            "final_eval_latency_delta_ms": latency_delta_ms,
            "final_eval_latency_pct_change": latency_pct_change,
            "final_eval_reward_delta": round(
                wsp_eval["mean_reward"] - no_wsp_eval["mean_reward"], 4
            ),
        },
    }

    report_path = out_dir / "pendulum_mid_wsp_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()