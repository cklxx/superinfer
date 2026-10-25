# LABHARDEN: lab tests derive their expectations, main green

Branch `lab-harden`, cut from `main` `9073c73`.

## The diagnosis in the brief was wrong

The brief says the 19 failures are stale kernel-name, fallback-count and role literals. None of them were.
All 19 had one cause: `lab/configs/m-spec.yaml` (from `git merge spec`) uses keys the harness did not
have, so `lab.config.load` refused it with `m-spec.sweep.draft_lengths: unknown key`. The kernel-name
assertions (`absorb_einsum`, `attention`) were passing already: `71a51a5` and `ab77ac7` had updated them.

The 19 failures came from two mechanisms:

- **The config itself (4 failures).** These tests are parametrized over every shipped config:
  `test_every_shipped_config_loads_and_resolves[m-spec]`, `test_every_shipped_config_fits_its_budget[m-spec]`
  and `test_dry_run_of_every_config_completes_and_passes[m-spec]`. The fourth,
  `test_required_experiments_are_shipped_with_the_bench_steps`, loads every config.
- **`SHIPPED[0]` (15 failures).** `SHIPPED` is `sorted(glob("*.yaml"))`, and `m-spec` sorts before
  `m1_gemm`. Every test that meant "m1_gemm" by writing `SHIPPED[0]`, or that scans all configs with
  `load(p)`, hit the refusal first. That list is: `test_threshold_rules_match_…[M1,M2,M3,M7]`,
  `test_model_override_points_at_a_checkpoint_dir`, `test_cli_table_json_and_over_budget`,
  `test_dirty_tree_is_refused_unless_allowed`, `test_failing_threshold_exits_one`,
  `test_device_backends_refuse_what_they_cannot_measure`, `test_cli_dry_run_prints_the_summary_table`,
  `test_cli_refusals_exit_three`, `test_script_entry_point_runs_from_any_directory`,
  `test_identical_runs_are_inconclusive`, `test_aborted_runs_are_flagged_in_the_comparison` and
  `test_compare_and_report_scripts_run`.

So these were harness defects (item 3 of the brief), plus the brittle `SHIPPED[0]` index. The
literal-derivation and guard work (items 1 and 2) was still done for every hard-coded kernel name and
count, and is listed below.

## Harness fixes

1. **M-SPEC could not be expressed** (the gap `docs/reports/spec.md` §5 lists). Added:
   - `sweep.draft_lengths`: an optional serve axis, outermost. The first value is the baseline.
   - `launch.fixed_env` / `launch.per_draft_env`: what each server must be started with. `"{draft}"` is
     rendered in, and the result goes into the summary as `server_env`.
   - `request.sampling` / `request.speculation`: merged into every `/generate` body, with `"{draft}"`
     rendered. `superinfer.bench.serve.request_body`/`one_run` take `extra=`.
   - The serve metrics `acceptance_rate` (from the terminal chunk's `speculation`) and `tokens_identical`
     (output ids equal to the baseline draft's for the same seed, prompt and repetition).
     `bench.serve.one_run` now returns `output_ids` and `speculation`.
   - `ServeBackend` takes one URL per draft length (`lab/run.py … --url 0=URL --url 1=URL …`) and refuses
     a mismatch.
   - `lab.rules.evaluate_drafts` judges inside one run: per candidate draft length, a threshold rule on
     its own records, and a comparison rule against the baseline draft. Pairs ignore the draft, and a
     rule passes only on `better`. `decision_draft` is the smallest candidate that passes every rule,
     which is the config's decision text. Exit 0 if one exists, else 1.
   - Strictness checks at load: `{draft}` outside `per_draft_env`, a draft axis that no section
     references (every server would be the same), a template without the axis, duplicate draft values or
     a single one, `sampling.max_new_tokens`, and `launch`/`request` on a kernel config.
2. **Kernel resolution ignored build capabilities.** The engine builds its profile from
   `detect_capabilities` (`deepinfer/platform.py:462`). The lab used only the static platform row. On an
   H200 with FlashInfer built, the engine runs `flashinfer_mla_sparse_sm90`, but the lab would have
   recorded `torch_sparse_attention` and counted it as a fallback. Now each backend reports
   `capabilities(experiment)`:
   - The CUDA backend detects them in its own process, as the engine does.
   - The fake backend uses the platform row, so dry runs stay deterministic.
   - The serve backend also uses the platform row, because `/server_info` does not report build
     capabilities. This is a known limit: a serve run labels kernels as if FlashInfer were absent.

   The summary records `capabilities`. One remaining limit: override validation at load still uses the
   platform row.

## Config fixes (`lab/configs/m-spec.yaml`)

- `name: m_spec` → `m-spec`, to match the file stem. The harness names run directories after `name`,
  and `test_every_shipped_config_loads_and_resolves` asserts the two match.
- **`budget_gpu_minutes: 200` → `224`. Owner decision: please confirm.** The config's own arithmetic
  gives 8 GPUs × (12 + 4×12×20 s/60) = 224 GPU-min, and the author's comment said so. `lab/estimate.py`
  marks any config whose estimate exceeds its budget as `over` and exits 1. The runner's wall-clock cap
  is budget / GPUs, so 200 would have cut a real run short at 25 of 28 minutes. If 224 is too much, the
  alternative is to lower `seconds_per_iteration` (20 s, unmeasured) or the warmups. That is a GPU-spend
  call I did not make.

## Assertions that hard-coded kernel names or counts, and what they derive from now

`_support.profile_options(experiment, role, capabilities)` calls `deepinfer.platform.build_profile` with
the config's platform, precision and call facts: the same source `lab.config.resolve_kernels` uses.

| Test | Asserted | Now derives from |
|---|---|---|
| `test_config::test_kernels_come_from_the_sm90_profile` → `test_kernels_come_from_the_profile[*]` (every shipped config) | `attention == "torch_sparse_attention"` and fallback; `absorb_einsum == "fp8_einsum_bf16_out"`; `moe == "m_grouped_fp8_fp4_gemm_nt_contiguous"`; `decode_index.options == (…)` | For every role: kernel, probe, options and `fallback == (probe is None)` from `profile_options`; the role set from `build_profile(...).kernels.roles` |
| `test_config::test_override_picks_another_option` | override `"torch_candidate_mqa_logits"`, fallback `True` | The last `decode_index` option of the profile, checked to differ from the default; fallback from its probe |
| `test_config::test_bf16_precision_changes_the_moe_kernel` | `"m_grouped_bf16_gemm_nt_contiguous"` | `profile_options(bf16 config, "moe")[0]`, and differs from the fp8 config's |
| `test_config::test_bad_configs_are_refused_at_load` case `{"attention": "flash_mla"}` → `test_override_outside_the_platform_is_refused` | `"flash_mla"` is not an sm90 option | `_support.foreign_option`: the first `attention` option in the table whose `platforms` lacks the config's platform |
| `test_run::test_records_carry_every_required_field_from_the_profile` | `kernels["attention"] == "torch_sparse_attention"`, `fallback_hits == 3`, `len(records) == 6` | `resolve_kernels(experiment)` for every role, its fallback roles, and points × seeds |
| `test_run::test_kernel_override_changes_the_fake_numbers`, `test_device_backends_refuse_what_they_cannot_measure` | override `"torch_candidate_mqa_logits"` | `_other_decode_index("m3_indexer")` (the profile's last option) |
| `test_run::test_failing_threshold_exits_one` | `scale_metric={"kernel_rms_rel_err": …}`, `evaluations[0]` | The config's gated rule: its metric, and its row by name |
| `test_run::test_cli_dry_run_prints_the_summary_table` | `"fp8_gemm_correct" in out` | Every rule name of the loaded config |
| `test_run::test_script_entry_point_runs_from_any_directory` | `"RUN m1_gemm (M1)"` | The loaded experiment's `name` and `experiment_id` |
| `test_compare_report::sm100_runs` / `test_override_to_the_fallback_is_worse_on_latency` | override `"torch_sparse_attention"`; `"attention: fused_norm_rope_attn_rope_cast -> torch_sparse_attention"` | SM100 `profile_options(…, "attention")`: the default (asserted probed) and the first option without a probe |
| `test_compare_report::test_every_candidate_is_paired` | `pairs == 70` | points × seeds × `len(lab.backends._M7_CANDIDATES)` |
| `test_compare_report::test_aborted_runs_are_flagged_in_the_comparison` | `"fp8_gemm_correct"` | The gated rule's name |
| `test_compare_report::test_report_renders_a_markdown_block` | `"### M7 — m7_low_m"`, `` `fp8_einsum_bf16_out` ``, one rule row, `` `deep_gemm.bf16_gemm_nt` \| 35 `` | `experiment_id` / `name`; `resolve_kernels` for every role under test; every rule; each `_M7_CANDIDATES` label with points × seeds |
| 15 tests using `SHIPPED[0]` or `next(p for p in SHIPPED if p.stem == …)` | "the first config is m1_gemm" | `_support.shipped("m1_gemm")`, which looks up by name |

## Guard test

`tests/server/lab/test_no_kernel_literals.py::test_lab_tests_contain_no_hard_coded_kernel_name`.

- It builds one regex from every kernel and probe name in `deepinfer/kernels.toml`, plus the candidate
  labels `lab/backends.py` times, then scans every `tests/server/lab/*.py` and lists each hit.
- `test_the_guard_sees_a_spelled_kernel_name` checks that the regex matches every name and does not
  match a rule name.
- Verified by planting `X = "torch_sparse_attention"` in a lab test file: the guard failed and named the
  line. The file was then removed.

## Tests added

The lab suite went from 68 passed + 19 failed + 4 skipped to 112 passed + 4 skipped (the 4 are the
torch-only CPU kernel-backend cases). New tests:

- `test_draft_sweep.py` (16): rendering, 8 load refusals, kernel configs refusing `launch`/`request`,
  the per-draft verdict and decision, exit 1 when no draft length passes, and the real `ServeBackend`
  against the stub server. The stub run uses one client per draft length. It checks lossless tokens,
  and a token-shifting stub engine checks that `tokens_identical` fails. It also covers URL refusals and
  `--url K=URL` parsing.
- `test_config.py`: `test_kernels_come_from_the_profile` now runs per shipped config (6),
  `test_build_capabilities_change_the_resolved_kernel` and `test_override_outside_the_platform_is_refused`.
- `test_run.py`: `test_the_run_resolves_kernels_from_the_backends_capabilities`.
- `test_no_kernel_literals.py` (2).

## A defect my own change caused, caught by the gate

My first version of `test_config.py` imported `deepinfer.platform` at module level and called the kernel
table inside a `parametrize`. That loaded `deepinfer` during collection and broke
`tests/server/adapter/test_conversions.py::test_cpu_conversions_import_no_native_modules`, which asserts
the CPU conversions import no native module. Lab-only runs were green, and the full gate failed 3/3.
Those calls now happen inside the test bodies. Collecting `tests/server/lab` leaves `deepinfer`
unimported, which I checked.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/python -m pytest -q tests/server/lab
```

Three consecutive runs, each exit 0 for both commands:

```
run 1: gate=0 lab=0 | 1054 passed, 125 skipped, 1 warning in 37.09s | 112 passed, 4 skipped, 1 warning in 1.87s
run 2: gate=0 lab=0 | 1054 passed, 125 skipped, 1 warning in 37.17s | 112 passed, 4 skipped, 1 warning in 1.84s
run 3: gate=0 lab=0 | 1054 passed, 125 skipped, 1 warning in 37.02s | 112 passed, 4 skipped, 1 warning in 1.88s
```

The gate also printed `imported 50 modules` and `8 routes`. `.venv` is a symlink to the main checkout's
venv and is not committed.

## Waiting on

- An owner answer on the M-SPEC budget (224 vs. a smaller iteration bound).
- `/server_info` reporting build capabilities, so serve runs can label kernels from the server and not
  the platform row.
- An H200, for M-SPEC itself (D-3, D-6, D-12, D-15, D-16 stay deferred).
