# Weight-Space Programming (WSP) for Zero-Token RL Control (`Pendulum-v1`)

A lightweight benchmark evaluating **Weight-Space Programming (WSP)** as a mid-training intervention for reinforcement learning control on `Pendulum-v1`. An offline LLM advisor (`Qwen/Qwen2.5-0.5B-Instruct`) proposes bounded weight/bias edits on the policy output layer (`net.2`), while evaluation rollouts execute with **zero LLM tokens in the control loop** and **sub-millisecond policy inference (`~0.036 ms`)**.

## Core Idea

- **Zero Rollout LLM Tokens:** Policy weight edits are synthesized offline before or mid-training; evaluation episodes run pure neural control with no LLM calls per step.
- **Bounded Weight-Space Edits:** Proposed edits (`scale_factor` and `bias_shift` on `net.2`) are constrained within safety bounds (`[0.5, 1.5]` scale and `[-0.2, 0.2]` bias).
- **Timing-Sensitive Sample Efficiency:** Across a fixed `20,000`-step budget (`pre_steps + post_steps`), intervening after initial training signal (`10k + 10k` and `15k + 5k`) outperforms an early intervention (`5k + 15k`) in final evaluation reward.

## Mid-Training Intervention Sweep (`20,000` Total Steps)

All runs below use `Pendulum-v1`, `seed=42`, `cuda`, `10` evaluation episodes (`2,000` eval steps), and `0` rollout LLM tokens:

| Split (`Pre + Post`) | Advisor Patch (`scale`, `bias`) | Final Eval Reward (`Arm A` → `Arm B`) | Reward Delta | Total Wall Time (`Arm A` → `Arm B`) | Time Delta | Mean Eval Latency (`Arm A` → `Arm B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5k + 15k`** (Early) | Bounded edit | `-1315.0572` → `-1360.1534` | `-45.0962` | `8.1504 s` → `7.2450 s` | `-0.9054 s` | `0.0364 ms` → `0.0364 ms` |
| **`10k + 10k`** (Midpoint) | `1.5`, `-0.2` (`net.2.weight`) | `-1444.5032` → `-1175.6748` | **`+268.8284`** | `7.4573 s` → `7.6556 s` | `+0.1983 s` | `0.0374 ms` → `0.0363 ms` |
| **`15k + 5k`** (Late) | `1.5`, `-0.2` (`net.2`) | `-1401.0904` → `-1206.5567` | **`+194.5337`** | `8.2425 s` → `7.0087 s` | **`-1.2338 s`** | `0.0379 ms` → `0.0366 ms` |

## Acknowledgments & Related Work

- **Prior WSP Foundation:** Supported by concepts and prototyping from [`uttarasawantgh/vultr_code_wsp_repo`](https://github.com/uttarasawantgh/vultr_code_wsp_repo).
- **Development Assistance:** Experiment analysis, benchmark structuring, and documentation drafting assisted by Gemini.
- **Video Presentation:** https://youtu.be/7iri21Tmi58

## Running the Benchmarks

```bash
# Early intervention (5k pre + 15k post)
python lerobot_wsp_benchmark/pendulum_mid_wsp_demo.py --pre-steps 5000 --post-steps 15000 --eval-episodes 10 --output-dir output_mid_wsp_demo

# Symmetric midpoint intervention (10k pre + 10k post)
python lerobot_wsp_benchmark/pendulum_mid_wsp_demo.py --pre-steps 10000 --post-steps 10000 --eval-episodes 10 --output-dir output_mid_wsp_10k_10k

# Late intervention (15k pre + 5k post)
python lerobot_wsp_benchmark/pendulum_mid_wsp_demo.py --pre-steps 15000 --post-steps 5000 --eval-episodes 10 --output-dir output_mid_wsp_15k_5k
