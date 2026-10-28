# The eight-card node recipe, as measured on a real 8×H200

Written after the first eight-card attempt on 2026-10-27, which reached the rank worker and died on a bug of mine.
Every line below was executed on the node; none of it is inferred. The instance is gone, so the recipe is the artifact.

## What the node has and what it lacks

- Eight H200, each `150,111,715,328 B` usable, `compute_cap (9, 0)`, all-to-all NVLink.
- No `/data`, no `uv`, no `mpi4py`, no `openmpi-bin`, python 3.11 only, and `TMPDIR=/data/tmp` kills nvcc
  (`nvcc fatal : Could not open output file '/data/tmp/tmpxft_…'`).

## The sequence that works

```bash
export TMPDIR=/workspace/tmp CUDA_HOME=/usr/local/cuda MIRAGE_SRC=/workspace/mirage
apt-get update -qq && apt-get install -y -qq openmpi-bin libopenmpi-dev
/opt/conda/bin/python -m pip install -q uv                      # the image has no uv
/opt/conda/bin/uv venv --python 3.12 /workspace/v312           # the core is built for 3.12, 3.11 cannot host it
UV=/opt/conda/bin/uv
$UV pip install --python /workspace/v312/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
$UV pip install --python /workspace/v312/bin/python "cmake==3.31.6" numpy safetensors mpi4py graphviz pydot cuda-python
ln -sf /workspace/v312/bin/cmake /usr/local/bin/cmake
ln -sfn /workspace/v312 /workspace/superinfer/.venv
```

Then the native build, with the z3 the core links:

```bash
Z3LIB=/root/.cache/superinfer/mirage-native/venv/lib/python3.12/site-packages/z3/lib   # 4.16, not the venv's 4.15
cd /workspace/superinfer
CUDA_HOME=$CUDA_HOME MIRAGE_SRC=$MIRAGE_SRC LD_LIBRARY_PATH=$Z3LIB UV=$UV bash scripts/build-mirage-native.sh
# the runtime imports its compiled core from the repo, so copy it in:
cp /root/.cache/superinfer/mirage-native/src/python/mirage/core.cpython-312-*.so \
   superinfer/mpk/adapters/mirage/runtime/_native/
```

Then the release and the bench:

```bash
snapshot_download("deepseek-ai/DeepSeek-V4.1-Flash", local_dir="/workspace/src")   # 476 GB, public, no token
LD_LIBRARY_PATH=$Z3LIB PY=/workspace/v312/bin/python W4A8_DROP_ENGRAM=1 W4A8_LOCAL_DIR=/workspace/src \
  OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
  bash scripts/bench-eight-w4a8.sh --model /workspace/src
```

## What the dry run and the plan already proved

```
OK cards: 8 visible          OK sm90: (9,0) x8      OK HBM: 150,111,715,328 B each
OK fabric: all-to-all NVLink OK plan: world=8 weights=w4a8 collectives/token=[81]*8
SHARD ranks 0,1,2,4,5,6: 64,776,101,632 B; ranks 3,7: 64,776,101,896 B   (corrected 2026-10-27, launch-readiness.md §1)
DRY map: 0 unmapped ops, 46,408 packed tensors, 36.32 GiB on the device per rank, budget 111.62 GiB
DRY collective time at alpha 34.68 us: 81 x 34.68 us = 2.809 ms per token
```

## The one bug left, and it is mine

`fetch()` normally downloads byte ranges over HTTP. To reuse the 476 GB already on disk I shadowed its reader with a
local one. The first version capped an unranged read at 32 MB and broke a JSON parse; the second read whole files, which
pulled a 101 GB shard into memory and killed the container.

The fix is a bounded read that never opens a weights file without a range:

```python
def request(url, lo=None, hi=None, **_ignored):
    name = safe_name(url.rsplit("/", 1)[-1])
    with open(os.path.join(local_dir, name), "rb") as fh:
        if lo is None:
            return fh.read(256 * 1024 * 1024)      # indexes only; never a whole shard
        fh.seek(lo)
        return fh.read(hi - lo)
```

## Cost record

One 8×H200 Italy node at `$48.95/h` for 9,410 s = **$128**, which exhausted the account balance and stopped the
container mid-run. The next attempt should not pay for setup again: keep the converted-and-sliced checkpoint on a volume,
or keep the node alive only for the measurement window.

## Where the rank slices must go

`--model` is the cache root the bench writes into, and `W4A8_LOCAL_DIR` is where it reads from. Passing the snapshot
as `--model` made the rank slices land inside the snapshot: `/workspace/src` grew from 476 GB to 968 GB, i.e. the
checkpoint was duplicated byte for byte. Keep them apart — `--model /workspace/rank-cache` with
`W4A8_LOCAL_DIR=/workspace/src` — or the node needs twice the disk and the numbers stop being reproducible.

## Run 8 lesson (2026-10-28): measure ingress before you commit the node

The Qatar offer 56919023 (8×H200 HGX NV18 NVSwitch, $54.61/h) advertised 7.5 Gbps but delivered
~121 MB/s (~1 Gbps) total node ingress, even with 16 extra range streams: the 476 GB snapshot
would have taken ~65 min, which does not fit the 85-min cap. The download was stopped at 23 GB,
so the 8-card bench and world-8 DSpark never ran (instance 58028946, destroyed at T+18 min by
the coordinator; credit 82.37 → 68.29). **Measure rx at T+5 min and abandon the offer if the
snapshot ETA blows the cap** — setup, preflight, the native build and NVSHMEM-SELFTEST all
passed, and the alpha measurements above were still collected, but no weights workload could run.

Driver 550.54.14 is fine: the PyTorch cu12.8 image's forward-compat libcuda (570.86.10) loads,
and torch 2.7.0+cu128 sees all 8 GPUs. Source: `/data/tmp/run8/findings.md`.

## Ingress probe (2026-10-28): the HF endpoint is not the cap

Run 8 raised the question of whether Hugging Face or the node limited the download. Three
1×H200 hosts were probed before committing to a rental (`/data/tmp/probe/ingress-probe.sh`,
`probe-one.sh`; rx counter over a 15 s window, 20 s for the snapshot rows, MB/s):

| host (advertised) | NIC | HF 1 stream | HF 4 | HF 16 | HF 64 | mirror 16 | node-run snapshot | hf_transfer | hf_xet hi-perf |
|---|---|---|---|---|---|---|---|---|---|
| Czechia 1×H200 NVL (8.8 Gbps) | 10 Gb/s | 137 | 775 | 1069 | 1129 | 996 | 902 | 822 | 1097 |
| Georgia 1×H200 (13.8 Gbps) | 10 Gb/s | 174 | 602 | 1103 | 1112 | 1058 | 898 | 973 | 1111 |
| Spain 1×H200 NVL (5.1 Gbps) | 10 Gb/s | 450 | 640 | 638 | 657 | 517 | 442 | 396 | 415 |
| Qatar 8×H200 (7.5 Gbps), run 8 | ? | – | – | – | – | – | ~121 (hf_transfer + 16 extra curl ranges: still 121) | | |

- **The HF endpoint is not the cap.** HF resolves every shard to `us.aws.cdn.hf.co/xet-bridge-us`
  (a US CDN) from all three probe hosts, and still serves ~1.1 GB/s to the two uncapped ones —
  10 Gb/s NIC line rate. A single stream is slow (137–450 MB/s); the rate scales with streams
  and saturates by 16. What caps a node is its own ingress: Spain plateaus at ~650 MB/s on raw
  HF curl (mirror 517, snapshot 442). Qatar's ~121 MB/s is most likely its own path, but
  unproven: the probe never ran there. Judge an offer by measured rx, never by the advertised Gbps
  (Georgia's 13.8 Gbps is a 10 Gb/s NIC).
- **Transfer client:** hf_xet in high-performance mode (`HF_XET_HIGH_PERFORMANCE=1`,
  `HF_HUB_ENABLE_HF_TRANSFER=0`) matches or beats hf_transfer everywhere and hits line rate
  (1097/1111 MB/s); the plain node-run snapshot path reaches ~900 MB/s on a good node.
  `node-run.sh` downloads with hf_xet hi-perf, falling back to hf_transfer.
- **The 600 MB/s gate:** setup now enforces the run-8 lesson itself — `node-run.sh` watches the
  default route's rx counter once the download starts and kills setup if the rate is under
  `DOWNLOAD_MIN_MBS` (default 600 MB/s) over `DOWNLOAD_RATE_S` (default 60 s). A Qatar-class
  node fails in the first minutes instead of at the cap; lower the bound only deliberately.
- Probe traps: Cloudflare rate-limits parallel streams (429 at 8/32; only the 1-stream row,
  100–189 MB/s, is valid) and Hetzner blocks outright, so generic-CDN rows need another source.
  The Qatar probe itself never ran — `probe-one.sh` read the ssh port before Vast mapped it
  (`null`) and the node idled 13 min (~$12); wait for `ports["22/tcp"]` before probing.

Source: `/data/tmp/probe/findings.md` (raw: `mpk-probe-*/probe.txt`). mpk-dspark4, later the
same day, confirmed the good end on a real run: hf_xet at 1143 MB/s, setup PASS at T+17 min.
