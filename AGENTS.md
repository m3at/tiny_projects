# Agents

One directory per demo or experiment. Clones must stay small and fast, and exact reproducibility is not a goal.

Do not commit:

- Lock files (`uv.lock`, `bun.lock` and similar). Install with a plain `uv sync`: `--frozen` and `--locked` fail on a fresh clone.
- Reports, figures, result dumps, checkpoints or datasets.

Commit the code, the configuration and the small inputs that a task reads. Small result files that a demo's docs cite may stay when no other copy exists.

One exception: projects with visuals can (and should) have a showcase picture in the README (appropriately compressed and sized).
