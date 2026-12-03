# CoinLM

**The power of a coin toss, with the overhead of a Transformer.**

An original, hand-designed, one-layer Llama GGUF that samples YES or NO, then EOS. No training data. Do not use for decisions or factual answers.

| Variant | Parameters | Bytes | Status |
|---|---:|---:|---|
| Original F32 | 1080 | 12224 | User reports successful LM Studio YES/NO generation |
| Tied F32 | 554 | 10080 | NumPy reference tested |
| Tied F16 | 554 | 9024 | NumPy reference tested |

All variants retain one Transformer block, hidden size 2, FFN width 1, one attention head, 263 vocabulary entries including byte fallback. Tied variants use shared input/output embeddings and a negative final RMSNorm scale. F16 applies to matrices, not norm vectors.

## Generate and test

```sh
python generate.py
python -m pip install -r requirements.txt
python optimize.py CoinLM-Tied-F32.gguf
python optimize.py CoinLM-Tied-F16.gguf --half
python verify.py Neuron-1-F32.gguf
python verify.py CoinLM-Tied-F32.gguf
python verify.py CoinLM-Tied-F16.gguf
```

Each tied variant passed 50 token sequences and 10000 reference samples (5010 YES, 4990 NO, all followed by EOS). New variants have not yet been tested in LM Studio or llama.cpp. Reference sampling is not a runtime benchmark.

For LM Studio, put the GGUF under models/ARTS-Night/CoinLM/. Use the embedded chat template, temperature 1, top-k 0 or 2, top-p 1, min-p 0, repeat penalty 1. Raw prompts should end with the special token <answer>. Do not suppress EOS. Finite logits are not a universal guarantee; greedy decoding is not random.

## Runtime optimization

Try CPU-only, one inference thread, short context (128–512 depending on input), and compare against default settings. Since matrix sizes are tiny, scheduling, tokenization, context processing and launch overhead may dominate. Weight sharing reduces storage but not output projection arithmetic. F16 is not guaranteed to be faster on CPU. Vocabulary reduction risks breaking byte fallback. Measure before claiming speed gains.

The project is experimental. No claim of being the world's smallest model is made.
