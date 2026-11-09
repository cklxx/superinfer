# Run notifier

Posts a progress message at start, every `--interval` (default 3600s) and on exit.
It prints to stdout unless `SUPERINFER_NOTIFY_WEBHOOK` is set; `--format generic` posts
raw JSON instead of the Slack-compatible `{"text": ...}`.

Every message says when the next one is due, so a missing post is itself the alarm.
Spend uses `SUPERINFER_RUN_STARTED_AT` (epoch or ISO-8601) when it is set.

## Ad-hoc GPU blocks

The hand-run `si-*.sh` blocks do not go through `run_plan.py` or `run_suite.py`, so
start the notifier next to the script and stop it on exit:

```bash
export SUPERINFER_NOTIFY_WEBHOOK=...              # optional; stdout when unset
export SUPERINFER_RUN_STARTED_AT=$(date -u +%s)   # set at instance boot, or now if launched at boot
python tools/notify/run_notify.py --run-dir /data/tmp/run --price-per-hour 0.30 &
trap 'kill %1' EXIT
```
