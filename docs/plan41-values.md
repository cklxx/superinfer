# V4.1 fixture config (tests/server/models/checkpoints/deepseek_v4_1/config.json), the three blocker-6 features
- hc_mult = 4 (hc_sinkhorn_iters = 20, hc_eps = 1e-06): every one of the 43 layers (40 decoder + 3 MTP) carries 4 residual copies
- engram_layer_ids = [1, 14] (engram_n_heads 8, engram_head_dim 256, engram_max_ngram_size 4, engram_num_embeddings [384006168, 384016682])
- index_topk = 512 on index source layers [2, 8, 14, 20, 24, 28, 32, 36]; kv_source_layer_ids [2, 8, 14, 20]
- candidate_topk_blocks = 2048, candidate_block_size = 8 (2048 x 8 = 16384 candidate tokens), read from candidate_source_layer_id = 20
- compress_ratios: layers 0-1 and 40-42 are 0, layers 2-19 are 2, layers 20-39 are 1
