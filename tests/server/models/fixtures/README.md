# Configuration excerpts

These are reduced, offline fixtures, not whole downloaded checkpoints. Only fields used by
family selection and the model plans are retained. No weights or remote Python are needed.

* `deepseek_v4_1/config.json`: architecture from DeepInfer's checked-in
  `deepinfer/model_executor/models/__init__.py` and model type from
  `deepinfer/hugging_face/config.py`.
* `glm_5_3/config.json`: HF `zai-org/GLM-5.3-Flash/config.json`, as recorded in
  `docs/research/research-glm53.md` §1. The architecture/model-type pair was independently
  verified by owner decision D-4. The zero-based schedule is KDA except indices 3,7,…,43.
* `kimi_k3/config.json`: HF `moonshotai/Kimi-K3/config.json`, as recorded in
  `docs/research/research-kimi-k3.md` §1. Architecture/model type: owner D-4. The checkpoint's
  KDA/full-attention lists are **one-based**: full attention at 4,8,…,92,93.

The quantization entries are summaries of the recorded format, not a complete loader schema.
Kimi's 1 dense block describes layer 0's MLP; it is not an extra attention layer.
Direct HF downloads timed out and hf-mirror returned HTTP 403 during this CPU round.
