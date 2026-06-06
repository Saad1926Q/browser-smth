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

The goal is to take these ideas and apply them to browser-based task automation.

A vision-language worker model will navigate web tasks (MiniWoB++ benchmark),
with the ability to call a frontier advisor when uncertain. The worker is then
trained via RL to become progressively more self-sufficient — advisor call rate
should drop as training progresses while task success holds or improves.

## Stack

- **Browser environment:** MiniWoB++
- **Browser automation:** Playwright
- **Worker model:** Qwen2.5-VL-7B via Fireworks AI
- **Advisor model:** TBD
- **Parallel rollouts:** Modal
- **SFT + RL training:** Prime Intellect Lab (GRPO)
- **Experiment tracking:** Weights & Biases

Use uv for Python.
