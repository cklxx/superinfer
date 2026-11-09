# Benchmark Suites

vLLM provides comprehensive benchmarking tools for performance testing and evaluation.

- **[Benchmark CLI](./cli.md)**: `vllm bench` CLI tools and specialized benchmark scripts for interactive performance testing.
- **[Parameter Sweeps](./sweeps.md)**: Automate `vllm bench` runs for multiple configurations, useful for [optimization and tuning](../configuration/optimization.md).
- **[Task Suite](./task_suite.md)**: Evaluate coding, numeric reasoning, multi-step tool use, and long-context repo QA (with a closed-book control), plus multi-turn agentic trace replay, reporting accuracy, time per task, cost per task, and endpoint error rate.
- **[AA Methodology](./aa_methodology.md)**: Verified Artificial Analysis definitions, how our metrics map to them, where we deviate (including model identity), and the items that stay unknown.
- **[Coding Task Dataset](./coding_task_dataset.md)**: Rebuild and validate the pinned MBPP+ function-level coding slice for the task suite.
- **[Performance Dashboard](./dashboard.md)**: Automated CI that publishes benchmarks on each commit.
- **[Benchmark using vLLM Recipes](../../tools/recipes/README.md)**: Use the Recipe conversion tool to generate `config.yaml` and `env.sh` from [vLLM Recipes](https://recipes.vllm.ai/) for Benchmarking.
