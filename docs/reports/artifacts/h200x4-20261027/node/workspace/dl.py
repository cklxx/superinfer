import time
from huggingface_hub import snapshot_download
t = time.time()
p = snapshot_download("deepseek-ai/DeepSeek-V4.1-Flash-1017", revision="1bae0e1088993b9b82de08f59de5be5a34e42170", local_dir="/workspace/DeepSeek-V4.1-Flash-1017", max_workers=16)
print("DOWNLOAD DONE", p, round(time.time() - t), "s", flush=True)
