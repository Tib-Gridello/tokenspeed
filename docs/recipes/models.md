# Model Recipes

These recipes start from a known model family, pick the hardware topology, then
set only the parameters that change runtime behavior.

The commands below are templates. Validate exact model IDs, checkpoint formats,
and backend choices against the build you deploy.

## Kimi K2.5 / K2.6

Kimi-style MoE launches usually need remote code, long context, reasoning and
tool parsers, and explicit MLA/MoE backends.

```bash
tokenspeed serve nvidia/Kimi-K2.5-NVFP4 \
  --served-model-name kimi-k2.5 \
  --trust-remote-code \
  --max-model-len 262144 \
  --kv-cache-dtype fp8 \
  --quantization nvfp4 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --chunked-prefill-size 8192 \
  --max-num-seqs 256 \
  --attention-backend trtllm_mla \
  --moe-backend flashinfer_trtllm \
  --reasoning-parser kimi_k2 \
  --tool-call-parser kimi_k2 \
  --host 0.0.0.0 \
  --port 8000
```

For K2.6, keep the same parameter shape and change the checkpoint and parser
only if the model card requires a different value.

## GPT-OSS 20B / 120B

Small GPT-OSS launches can start simple. Large GPT-OSS launches usually tune
tensor parallelism, scheduler token budget, and KV cache dtype.

```bash
tokenspeed serve openai/gpt-oss-20b \
  --served-model-name gpt-oss-20b \
  --tensor-parallel-size 1 \
  --max-model-len 131072 \
  --chunked-prefill-size 8192 \
  --reasoning-parser gpt-oss \
  --tool-call-parser gpt-oss \
  --host 0.0.0.0 \
  --port 8000
```

```bash
tokenspeed serve openai/gpt-oss-120b \
  --served-model-name gpt-oss-120b \
  --tensor-parallel-size 4 \
  --max-model-len 131072 \
  --kv-cache-dtype fp8 \
  --chunked-prefill-size 8192 \
  --max-num-seqs 256 \
  --reasoning-parser gpt-oss \
  --tool-call-parser gpt-oss \
  --host 0.0.0.0 \
  --port 8000
```

### Hopper (H100 / H200) notes

The default `--kv-cache-dtype fp8` does not work on Hopper for `gpt-oss`-class
dense MHA models: the FA3 `mha_fwd` kernel requires `q.dtype == k.dtype`, and
the model compute dtype is `bf16`, so passing `fp8` KV crashes during CUDA
graph capture with `RuntimeError: query and key must have the same dtype`. Use
`--kv-cache-dtype auto` (BF16 KV) on Hopper. The KV pool fits at TP=4 with
`max_num_seqs=256` on 4× 141 GB.

The `KVStore` host-side prefix-cache spillover allocates `kvstore_ratio × GPU
KV` in host pinned memory by default (`enable_kvstore=True`,
`kvstore_ratio=2.0`). For large `max_model_len`, the host alloc can exceed
available RAM and trigger the OS oom-killer ~1 minute after weights load. Pass
`--disable-kvstore --kvstore-ratio 0` to skip the L2 alloc on hosts under
~512 GB RAM.

Reference recipe verified on 4× H200 NVL (sm_9.0, CUDA 13.0.88, torch 2.11.0):

```bash
tokenspeed serve openai/gpt-oss-120b \
  --served-model-name gpt-oss-120b \
  --tensor-parallel-size 4 \
  --max-model-len 131072 \
  --chunked-prefill-size 8192 \
  --max-num-seqs 256 \
  --disable-kvstore \
  --kvstore-ratio 0 \
  --reasoning-parser gpt-oss \
  --tool-call-parser gpt-oss \
  --host 0.0.0.0 \
  --port 8000
```

Cold boot: ~7-8 minutes (most of which is single-threaded MXFP4 expert weight
unpacking). Steady state: ~125 GB GPU memory per H200 (weights + KV pool +
graph buffers).

## Tuning Order

1. Set model ID, trust policy, tokenizer mode, and served model name.
2. Set context length and KV cache dtype.
3. Set tensor, data, and expert parallelism to match the node topology.
4. Set scheduler budgets: `--chunked-prefill-size`, `--max-num-seqs`, and only then `--max-total-tokens`.
5. Set attention, MoE, and sampling backends explicitly for benchmark runs.
6. Add reasoning, tool-call, grammar, or speculative decoding only when the model and workload need them.
