# Browser Smth Smth

Inspired by the [Fireworks + Harvey blog post on sparse frontier advisors](https://fireworks.ai/blog/open-source-agents-frontier-advisors), in this project I will try to take some of the ideas from the blog and apply them to browser use.

In the blog, they show that a small open-source worker model - given the ability to call a frontier model as a sparse tool - can outperform the frontier model running solo at a fraction of the cost. The worker learns to ask for help only when it genuinely needs it, rather than relying on an expensive model at every step.

The goal here is to apply that same advisor architecture to browser-based tasks, and use it as an opportunity to explore the RL training stack - running rollouts, computing rewards, and training a model to become progressively more self-sufficient over time.
