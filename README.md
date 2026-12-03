<div align="center">

<img src="assets/coinlm-banner.svg" alt="CoinLM — Compact by design" width="900">

# CoinLM

**Extreme structural efficiency. Native local inference.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ARTS-Night/CoinLM/blob/main/notebooks/CoinLM_Demo.ipynb)

![Parameters](https://img.shields.io/badge/parameters-554-gold)
![Footprint](https://img.shields.io/badge/GGUF-8.81_KiB-gold)
![Architecture](https://img.shields.io/badge/architecture-Llama-536987)
![Precision](https://img.shields.io/badge/precision-F16%20%7C%20F32-536987)
![License](https://img.shields.io/badge/license-GPL--3.0--only-blue)
![Status](https://img.shields.io/badge/status-experimental-orange)

[Overview](#overview) · [Performance](#performance) · [Architecture](#architecture) · [Downloads](#downloads) · [Quickstart](#quickstart) · [Model card](#model-card-and-training)

*Experimental parody model: random binary responses only; no factual reasoning.*

</div>

## Overview

CoinLM explores the lower boundary of deployable Transformer architectures. Rather than expanding the model, Genesis consolidates its computational structure into a single block, a two-dimensional hidden state, and a one-dimensional feed-forward layer.

The compact configuration uses shared embeddings and mixed storage precision, preserving the architecture while reducing the number of stored parameters.

| Technical specification | Genesis Tied F16 |
|---|---:|
| Total stored parameters | **554** |
| GGUF footprint (reported) | **9,024 bytes** |
| Transformer blocks | **1** |
| Hidden dimension | **2** |
| FFN intermediate width | **1** |
| Independent output projection tensors | **0** |
| Parameter reduction vs. original | **48.7%** |
| File-size reduction vs. original | **26.2%** |

## Performance

<img src="assets/performance.svg" alt="Structural compression: 48.7 percent fewer parameters and 26.2 percent smaller serialized file" width="900">

### Structural efficiency

Genesis eliminates the independently stored output projection matrix through parameter tying. Of its 554 stored scalar parameters, 274 are analytically zero (49.46%, derived from the tied generator). These are exact zeros, not a quantization claim or a sparse-kernel acceleration claim.

The model uses real GGUF tensors. Compression is achieved by architectural reduction, parameter sharing and F16 matrix storage rather than padding for a more impressive quantization label.

### Model scale landscape

<img src="assets/model-comparison.svg" alt="Logarithmic comparison of nominal parameter counts and published GGUF file sizes for CoinLM and Liquid AI LFM2 models" width="900">

| Model | Nominal parameters | GGUF precision | File size |
|---|---:|---|---:|
| **CoinLM Tied** | **554** | F16 (mixed) | **9,024 B** |
| [LFM2-350M](https://huggingface.co/LiquidAI/LFM2-350M-GGUF/blob/main/LFM2-350M-Q4_K_M.gguf) | 350M | Q4_K_M | 229 MB |
| [LFM2-700M](https://huggingface.co/LiquidAI/LFM2-700M-GGUF/blob/main/LFM2-700M-Q4_K_M.gguf) | 700M | Q4_K_M | 469 MB |
| [LFM2-1.2B](https://huggingface.co/LiquidAI/LFM2-1.2B-GGUF/blob/main/LFM2-1.2B-Q4_K_M.gguf) | 1.2B | Q4_K_M | 731 MB |

The LFM figures are the nominal model sizes and rounded decimal file sizes published in Liquid AI's official Hugging Face repositories. CoinLM's reported file size is approximately 25,400 times smaller than the LFM2-350M Q4_K_M file. This is a deliberately humorous structural comparison across very different architectures, precisions and capabilities, not a benchmark of quality, latency or efficiency per useful task. LFM is a genuine capable language model; CoinLM is not a substitute.

### Reference validation

| Metric | Result |
|---|---:|
| Reference sampling trials per tied variant | 10,000 |
| Input token sequences | 50 |
| Output-domain compliance | 100% observed |
| Sequence termination | 100% observed |
| Unexpected outputs | 0 observed |

Output-domain compliance measures whether generation stays within the intended two-token answer vocabulary. It is not a measure of correctness or intelligence. Results are previously reported NumPy reference runs using the same seed; llama.cpp CPU results are described below.

### Execution profile

The original F32 model has user-reported LM Studio generation support. Genesis Tied F16 is the compact experimental candidate. No throughput, latency, energy or general-purpose benchmark superiority is claimed.

## Architecture

CoinLM is not merely a Python coin-flip function. It is an actual GGUF-format, Llama-compatible architecture design with tensors for attention, RoPE, RMSNorm and a SwiGLU FFN. The original model was reported to generate its intended outputs in LM Studio.

| Configuration | Value |
|---|---:|
| Transformer blocks | 1 |
| Hidden size | 2 |
| Attention heads | 1 |
| KV heads | 1 |
| FFN intermediate width | 1 |
| Vocabulary | 263 |
| RoPE dimension | 2 |
| Answer vocabulary | 2 |

```mermaid
flowchart LR
    A["Input sequence"] --> B["Tokenizer"]
    B --> C["1 Transformer block"]
    C --> D["Output sampling"]
    D --> E["EOS"]
    E --> F["Termination"]
```

At generation start, the weights favor two equally scored answer tokens. After either answer, the weights favor EOS. Sampling determines the answer; there is no semantic reasoning. Finite logits and arbitrary sampling settings do not provide an absolute output guarantee.

### Model family

| Model | Parameters | GGUF size | Validation |
|---|---:|---:|---|
| Original F32 | 1,080 | 12,224 B | User-reported LM Studio YES/NO |
| Tied F32 | 554 | 10,080 B | NumPy; llama.cpp CPU with Flash Attention off |
| Tied F16 | 554 | 9,024 B | NumPy; llama.cpp CPU with Flash Attention off |
| **Compact F16** | **554** | **8,928 B** | NumPy; llama.cpp CPU with Flash Attention off |

The tied variants share input/output embeddings, using a negative final RMSNorm scale. F16 applies to matrices, not norm vectors. Relative to the original, the smallest reported variant reduces parameter count by 48.7% and file size by 26.2%.

Compact F16 omits only optional `general.name` and `general.type` metadata; it retains the 263-token byte-fallback vocabulary and 32-byte alignment. Its tensors match Tied F16; the reduction is 96 bytes (1.1%). Further vocabulary or alignment reductions were not adopted without runtime compatibility evidence.

On Windows CPU with unmodified llama.cpp b12948, all four models loaded and passed 100 raw-token YES/NO and EOS checks plus four chat prompts with Flash Attention **off**. With the default auto setting, Original F32 and Compact F16 failed to load: Flash Attention requires 16-byte query strides, while the two-dimensional model produces an 8-byte float32 stride. GGUF file alignment is a separate setting. Other runtimes and versions may differ. The earlier user-reported LM Studio result applies only to Original F32; tied and compact variants remain unverified in LM Studio. File size and parameter count are not throughput measurements.

## Downloads

See [Releases](https://github.com/ARTS-Night/CoinLM/releases) for packaged GGUF models when published, or generate them locally below. The original F32 is the user-tested configuration; Compact F16 is the smallest experimental variant, subject to the runtime limitation above. A release archive includes the source and the entire [training dataset](data/), including its zero rows.

### Applications

| Application | What CoinLM actually provides |
|---|---|
| Local inference demonstration | A tiny real GGUF with one Transformer block |
| Runtime smoke testing | A binary token and intended EOS termination |
| Model architecture education | Readable, analytically designed weights |
| Entertainment | Extremely confident artificial indecision |

### Quantization policy

Q4_K_M is intentionally not offered. The existing matrices have row widths of 1–2, whereas standard Q4_0 and Q4_K use blocks of 32 and 256 values. Padding them simply to support a marketing label would undermine the project. F16 is the compact distribution candidate; it is not a claim of faster inference. See [ggml block definitions](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h).

## Quickstart

### Try in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ARTS-Night/CoinLM/blob/main/notebooks/CoinLM_Demo.ipynb)

Use a standard CPU runtime and select **Runtime → Run all**. Choose one of the four exact GGUF filenames from the [v0.1.1 release](https://github.com/ARTS-Night/CoinLM/releases/tag/v0.1.1), including Compact F16 (8,928 bytes). The notebook retrieves the selected official release asset, verifies its GGUF signature, byte count and SHA-256, and runs reference validation against the matching tagged source. It installs `llama-cpp-python` for native CPU inference and plots the observed response distribution. Native execution is isolated in a subprocess because some unmodified llama.cpp runtimes reject this unusually narrow architecture. Colab end-to-end execution is not yet independently verified. Model reconstruction and a separate download/export cell are not required.

### Generate your own frontier model

```bash
git clone https://github.com/ARTS-Night/CoinLM.git
cd CoinLM
python generate.py
python -m pip install -r requirements.txt
python optimize.py CoinLM-Tied-F32.gguf
python optimize.py CoinLM-Tied-F16.gguf --half
python optimize.py CoinLM-Compact-F16.gguf --half --compact
```

Congratulations. You have completed the entire model construction process without training.

### Verify

```bash
python verify.py Neuron-1-F32.gguf
python verify.py CoinLM-Tied-F32.gguf
python verify.py CoinLM-Tied-F16.gguf
python verify.py CoinLM-Compact-F16.gguf
```

### LM Studio

Place the generated GGUF in the following directory structure (use your configured models directory):

```text
models/
  ARTS-Night/
    CoinLM/
      Neuron-1-F32.gguf
```

Load the model using the embedded chat template. Suggested settings: temperature 1.0, top-k 0 or 2, top-p 1.0, min-p 0, repeat penalty 1.0. Do not suppress EOS. For raw prompts, end with the special token `<answer>`.

### llama.cpp

```bash
llama-server -m Neuron-1-F32.gguf -ngl 0 -c 512 --flash-attn off --port 8080
```

In another terminal:

```bash
python test_llama_server.py --runs 100
```

The test checks answer validity, EOS, and HTTP latency. The generation limit is a test safety cap, not the intended termination mechanism. Disable Flash Attention explicitly: the default auto mode can abort during model loading because CoinLM has a two-dimensional attention head. With llama-cpp-python, pass `flash_attn=False`. LM Studio settings and behavior may vary by version.

## Efficiency

Try CPU-only, a single inference thread, and a short context (128–512, depending on input). Tokenization, scheduling, and runtime overhead may dominate computation. Weight sharing saves storage but does not eliminate output projection arithmetic; FP16 is not necessarily faster on CPU. Smaller vocabularies may break byte fallback.

No tokens-per-second or energy-efficiency claim is made before measurement.

## Scaling Laws & Capability Outlook

<img src="assets/capability-outlook.svg" alt="Theoretical no-update projection: 50 percent expected binary accuracy through 2050" width="840">

Our long-term research strategy prioritizes **predictable capability stagnation**. Under the unchanged fair binary sampling assumption, we project an ambitious 0 percentage-point improvement through 2050.

<img src="assets/scaling-law.svg" alt="Hypothetical repeated copies of the unchanged model do not improve expected binary accuracy" width="840">

Let \(N\) denote the number of redundant, identical copies of the unchanged random predictor, with a single randomly selected copy answering. Our analytical scaling law is:

```math
A(N) = 0.5, \qquad \frac{dA}{dN}=0
```

No empirical scaling study was performed. Larger variants are hypothetical; the plots are satirical analytical illustrations, not measurements or predictions of real training.

### Strategic roadmap

| Milestone | Target | Status |
|---|---|---|
| Genesis | 554 parameters, one block | Reference-tested |
| Genesis runtime validation | Reproduce on unmodified runtimes | Windows CPU b12948 passed with Flash Attention off |
| Genesis Ultra (concept) | Same model, more impressive name | Fictional |
| Multi-Coin Intelligence (concept) | More coins, identical expected accuracy | Fictional |
| 2050 capability outlook | Maintain 50% expected binary accuracy without updates | Theoretical scenario |

### Advanced research metrics

| Metric | Value |
|---|---|
| Training data retention | No dataset to retain |
| Knowledge cutoff | Not applicable |
| Catastrophic forgetting | No acquired knowledge to forget |
| Reasoning budget | No deliberate reasoning mechanism |
| Alignment objective | Select one of two tokens |
| Performance improvement under zero updates | 0 percentage points, by assumption |
| Return on intelligence | Undefined |

### Model governance

Every parameter has been personally introduced to mathematics. No parameter was asked for its consent. The ethics committee (also fictional) has recommended against deploying CoinLM as an ethics committee.

**This is a real tiny GGUF model wrapped in a parody research presentation.** All hypothetical models, roadmap jokes and analytical projections are labeled; no claim of benchmark leadership, real training or future capability is made.

## Model card and training

<img src="assets/training.svg" alt="Training trajectory: zero steps, zero training tokens, loss and learning rate not applicable" width="840">

The [Open Data Initiative](data/) publishes the complete corpus, validation split, training log and hyperparameter configuration. CSV files have headers and zero records.

CoinLM uses a radical alternative to gradient descent: **we simply did not perform gradient descent**.

| Hyperparameter | Value |
|---|---|
| Training dataset | None |
| Dataset size | 0 bytes |
| Training tokens | 0 |
| Epochs | 0 |
| Gradient updates | 0 |
| Optimizer | None |
| Learning rate | N/A |
| LR scheduler | N/A |
| Training loss | N/A |
| Batch size | N/A |
| Training compute | No training performed |
| Weight initialization | Analytically designed |
| GPU cluster | Not required for weight construction |

There was no training curve to converge, no loss to minimize, and no dataset to memorize. The researchers successfully avoided the entire training pipeline.

### Output semantics

The answer tokens are `YES` and `NO`, sampled approximately equally, followed by EOS. The model does not understand input. Previously reported reference counts: 5,010 YES and 4,990 NO per tied variant. There is no learned knowledge or actual training.

## Safety and limitations

CoinLM has no factual knowledge, cannot understand instructions, and is unsuitable for consequential decisions of any kind. It can answer confidently and incorrectly. It has not passed safety evaluations, and prompt-injection resistance is not established. Do not use it for medical, legal, financial, security, or other practical judgments.

If you genuinely need an answer, use a competent model or a qualified person. If you genuinely need a coin toss, use a coin.

## A genuine thank you to Liquid AI

All jokes aside, I really love Liquid Foundation Models (LFM). Liquid AI's work on compact, capable models and efficient on-device inference is genuinely impressive, and I hope more people try their models.

If you want a small model that can actually do useful work, please give LFM a try!

- [Liquid AI — Official website](https://www.liquid.ai/)
- [Liquid Foundation Models — Model catalog](https://www.liquid.ai/models)
- [Liquid AI on Hugging Face](https://huggingface.co/LiquidAI)
- [LFM2 — Official introduction](https://www.liquid.ai/blog/liquid-foundation-models-v2-our-second-series-of-generative-ai-models)

CoinLM is an independent parody project, not affiliated with or endorsed by Liquid AI. The comparison above is made with respect, not as a claim of superiority in model capability.

## License

CoinLM is licensed under the [GNU General Public License v3.0 only](LICENSE) (SPDX: `GPL-3.0-only`). See [NOTICE](NOTICE) for original project attribution.

You may use, study, modify, fork, redistribute and sell copies under the license terms. When redistributing covered material, retain the applicable copyright and license notices and include the license. Distributed modified versions must identify changes and relevant dates and be licensed under GPLv3; provide corresponding source when distributing covered binaries, in accordance with the license.

Original project: **ARTS-Night/CoinLM** — https://github.com/ARTS-Night/CoinLM

We appreciate a visible link back to the original repository in derivative READMEs. This is a request, not an additional mandatory restriction beyond the GPL. Private modifications do not have to be published. Third-party software retains its own license.

## Citation

If you use CoinLM in your research, we have several questions. CoinLM has answers to none of them.

```bibtex
@misc{coinlm2026,
  title = {CoinLM: A New Era of Artificial Indecision},
  author = {{CoinLM contributors}},
  year = {2026},
  howpublished = {https://github.com/ARTS-Night/CoinLM},
  note = {Experimental parody language model; not a peer-reviewed paper}
}
```

---

<div align="center">

**One layer. Two answers. Zero understanding.**

*In coin we trust.*

</div>
