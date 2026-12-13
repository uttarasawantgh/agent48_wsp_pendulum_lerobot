import os
import shutil
from datetime import datetime
from typing import Dict, Any
import torch
import torch.nn as nn


class CompactControlPolicy(nn.Module):
    """
    Small policy network targeted for Weight-Space Programming (WSP).
    Kept intentionally compact so tensor deltas and L2 norms are fast to inspect and patch.
    """
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def save_initial_policy_weights(
    obs_dim: int,
    act_dim: int,
    path: str = "outputs/policy_baseline.pt",
    hidden_dim: int = 32,
    seed: int = 42,
) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.manual_seed(seed)
    policy = CompactControlPolicy(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim)
    torch.save(policy.state_dict(), path)
    return path


def apply_safe_policy_delta(
    weight_key: str,
    scale_factor: float,
    bias_shift: float,
    weights_path: str = "outputs/policy_baseline.pt",
    out_dir: str = "outputs",
) -> Dict[str, Any]:
    """
    Applies a deterministic weight-space edit to a policy tensor and saves
    both the updated checkpoint and a timestamped snapshot for audit/comparison.
    """
    if not os.path.exists(weights_path):
        return {"status": "ERROR", "message": f"Base weights not found: {weights_path}"}

    state_dict = torch.load(weights_path, map_location="cpu")
    if weight_key not in state_dict:
        return {
            "status": "ERROR",
            "message": f"Key '{weight_key}' not in state_dict. Available keys: {list(state_dict.keys())}",
        }

    # Clamp extreme multipliers during rapid 48-hour experimentation to avoid divergence
    safe_scale = max(0.25, min(2.5, float(scale_factor)))
    safe_bias = max(-0.5, min(0.5, float(bias_shift)))

    state_dict[weight_key] = state_dict[weight_key] * safe_scale
    bias_key = weight_key.replace("weight", "bias")
    if bias_key in state_dict:
        state_dict[bias_key] = state_dict[bias_key] + safe_bias

    os.makedirs(out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    snapshot_path = os.path.join(out_dir, f"policy_wsp_{timestamp}.pt")
    torch.save(state_dict, snapshot_path)

    tensor_norms = {k: round(float(v.float().norm().item()), 6) for k, v in state_dict.items()}
    return {
        "status": "SUCCESS",
        "weight_key": weight_key,
        "applied_scale_factor": safe_scale,
        "applied_bias_shift": safe_bias,
        "snapshot_saved": snapshot_path,
        "tensor_norms": tensor_norms,
    }