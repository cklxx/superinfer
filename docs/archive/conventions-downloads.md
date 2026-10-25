# Downloads: every fetch goes through a domestic mirror

Owner's rule: 「下载类的都走国内源就行」. This file records the mirrors that were verified on this box
and the exact commands. Anything that pulls code, wheels or weights uses one of these, never the
upstream host directly.

## Python packages

```bash
# written into ~/.config/pip/pip.conf and ~/.config/uv/uv.toml on this box
#   index-url = https://pypi.tuna.tsinghua.edu.cn/simple
#   extra     = https://mirrors.aliyun.com/pypi/simple
uv venv .venv-gpu --python 3.12
uv pip install <pkg>            # resolves from the tsinghua index
```

Verified: `pypi.tuna.tsinghua.edu.cn/simple/torch/` returns 200.

## CUDA torch wheels

The PyTorch download host is the one thing a plain PyPI mirror does not carry. Verified working PEP503
index on this box:

```bash
uv pip install --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/ torch==2.10.0+cu128
```

`mirror.sjtu.edu.cn/pytorch-wheels/cu128/torch/` lists cp312 x86_64 and aarch64 wheels.
`mirrors.aliyun.com/pytorch-wheels/cu128/torch/` returned 404 — directory only, not an index.

## Model weights and configs

```bash
export HF_ENDPOINT=https://hf-mirror.com     # appended to ~/.bashrc on this box
curl https://hf-mirror.com/<org>/<repo>/resolve/main/config.json
```

`hf-mirror.com` answers 200 through the redirect for a checkpoint config. `huggingface.co` direct times
out from this network.

## Git

`github.com` HTTPS is reachable here but SSH to `github.com:22` can drop; for git operations over
HTTPS add the proxy: `git -c http.proxy=http://127.0.0.1:8118 <cmd>`.

## Rule for reports

When a worker installs anything, the report carries the command that actually worked and the mirror
host it hit. "pip install torch" without the index is not evidence: it may have silently used the
upstream host and timed out later.
