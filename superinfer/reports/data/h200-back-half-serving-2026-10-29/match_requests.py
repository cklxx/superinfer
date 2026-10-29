"""match.py BASE.jsonl OURS.jsonl: per-request TTFT / ITL on requests both runs profiled."""
import json
import statistics as st
import sys


def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        m, md = r.get("metrics", {}), r["metadata"]
        if md.get("benchmark_phase") != "profiling" or "time_to_first_token" not in m:
            continue
        key = (md["conversation_id"], md["turn_index"])
        out[key] = {k: m[k]["value"] for k in ("time_to_first_token", "inter_token_latency", "usage_prompt_tokens", "output_sequence_length") if k in m}
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
keys = [k for k in a if k in b]
print(f"profiled: base {len(a)}, ours {len(b)}, both {len(keys)}")
for metric in ("time_to_first_token", "inter_token_latency"):
    pairs = [(a[k][metric], b[k][metric]) for k in keys if metric in a[k] and metric in b[k]]
    ratio = [y / x for x, y in pairs]
    print(f"{metric}: n {len(pairs)} p50 base {st.median(p[0] for p in pairs):.3f} ours {st.median(p[1] for p in pairs):.3f}"
          f" | per-request ratio ours/base p10 {st.quantiles(ratio, n=10)[0]:.3f} p50 {st.median(ratio):.3f} p90 {st.quantiles(ratio, n=10)[-1]:.3f}")
same_prompt = sum(a[k]["usage_prompt_tokens"] == b[k]["usage_prompt_tokens"] for k in keys)
print(f"same prompt length on {same_prompt}/{len(keys)}")
same = [k for k in keys if a[k]["usage_prompt_tokens"] == b[k]["usage_prompt_tokens"]]
r = [b[k]["time_to_first_token"] / a[k]["time_to_first_token"] for k in same]
print(f"TTFT on same-prompt requests: n {len(same)} p50 base {st.median(a[k]['time_to_first_token'] for k in same):.1f} ours {st.median(b[k]['time_to_first_token'] for k in same):.1f}"
      f" ratio p10 {st.quantiles(r, n=10)[0]:.3f} p50 {st.median(r):.3f} p90 {st.quantiles(r, n=10)[-1]:.3f}")
d = [abs(a[k]["usage_prompt_tokens"] - b[k]["usage_prompt_tokens"]) for k in keys]
print(f"prompt length difference: p50 {st.median(d)} max {max(d)}")
