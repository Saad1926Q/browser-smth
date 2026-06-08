# RL Browser Agent with Sparse Frontier Advisor

Inspired by the [Fireworks + Harvey blog post on sparse frontier advisors](https://fireworks.ai/blog/open-source-agents-frontier-advisors), this project applies the worker + advisor pattern to visual web automation using [WebGym](https://huggingface.co/datasets/microsoft/webgym_tasks).

The core question: what kind of specialist does domain-focused RL on a single WebGym domain (Science & Research) produce - and can sparse frontier advisor calls push it further?

The setup is a direct ablation: untuned baseline → RL-trained specialist → specialist + frontier advisor as a callable tool. The output is a cost/performance curve across all three, replicating the Fireworks/Harvey result in a browser agent setting.
