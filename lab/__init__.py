"""The kernel lab: config-driven experiments, one JSONL record per measurement (docs/brief-kernel-lab.md §1).

`lab/run.py` runs a config, `lab/compare.py` turns two or more runs into verdicts, `lab/report.py` renders a
run as Markdown, `lab/estimate.py` prices a config in GPU-minutes. Torch is imported only by the device
backends, so the whole pipeline runs end to end on a machine without a GPU through the fake backend.
"""
