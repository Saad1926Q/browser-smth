# RL Browser Agent with Sparse Frontier Advisor

## Inspiration

This project is inspired by the Fireworks AI + Harvey blog post on sparse frontier advisors:
https://fireworks.ai/blog/open-source-agents-frontier-advisors

Key ideas from the blog:
- A small open-source worker model (GLM 5.1) handles the main task loop
- A frontier model (Claude Opus) is available as a callable tool — invoked sparingly,
  only when the worker is genuinely stuck
- This hybrid outperformed the frontier model running solo on all-pass score,
  at 39% of the cost
- After collecting successful trajectories, SFT and then RL fine-tuning further
  improved the worker's performance with negligible cost increase
- The worker learns to be a smarter orchestrator — knowing when it needs help
  vs. when it can handle things itself

## This Project

Apply the worker + advisor pattern to browser-based task automation using WebGym.

The goal is a direct ablation: untuned baseline → domain RL-trained specialist → specialist + sparse frontier advisor as a callable tool. Domain is Science & Research. Output is a cost/performance curve across all three configs.

## Stack

- **Browser environment:** WebGym (Science & Research domain)
- **Browser automation:** Playwright via WebGym's Omniboxes rollout system
- **Worker model:** Qwen3-VL-8B-Instruct, fine-tuned via RL (GRPO / SkyRL)
- **Advisor model:** Claude Opus or GPT-4o (sparse, callable as a tool)
- **Inference / benchmarking:** Fireworks AI (for serving the worker model during eval)
- **Parallel rollouts + training:** Modal (A100/H100)
- **Experiment tracking:** Weights & Biases

Use uv for Python.
