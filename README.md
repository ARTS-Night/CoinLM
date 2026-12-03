<div align="center">

<img src="assets/coinlm-banner.svg" alt="CoinLM — A new era of artificial indecision" width="840">

# CoinLM

**Intelligence. Reimagined. Removed.**

*An experimental GGUF model and a parody research release.*

![Parameters](https://img.shields.io/badge/parameters-554-gold)
![Architecture](https://img.shields.io/badge/architecture-Llama-536987)
![Format](https://img.shields.io/badge/format-GGUF-536987)
![Training tokens](https://img.shields.io/badge/training_tokens-0-gold)
![Intelligence](https://img.shields.io/badge/intelligence-not_included-555)
![Status](https://img.shields.io/badge/status-experimental-orange)

**[Architecture](#architecture) · [Performance](#performance) · [Training](#training) · [Quickstart](#quickstart) · [Safety](#safety-and-limitations)**

</div>

## Introducing CoinLM

For years, the AI industry has pursued larger models, more data, longer reasoning chains, and increasingly expensive infrastructure.

We asked a different question:

> What if we removed the intelligence?

Introducing **CoinLM Genesis**, an experimental family of hand-designed, ultra-small language models capable of answering virtually any question with one of two carefully selected words.

**Introducing the Binary Decision Architecture (BDA).**

No hidden chain of thought. No acquired world knowledge. No expensive pretraining. Just one Transformer block and an extraordinary commitment to binary indecision.

CoinLM does not understand your prompt. This is not a bug. This is the product.

## Performance

<img src="assets/performance.svg" alt="YES 50.1%, NO 49.9%; reported GGUF sizes and compression" width="840">

| Metric | CoinLM-Tied (reference) |
| :--- | ---: |
| YES generation | 5,010 / 10,000 |
| NO generation | 4,990 / 10,000 |
| EOS after answer | 10,000 / 10,000 |
| Unexpected output | 0 / 10,000 |
| Expected accuracy on fixed binary questions | 50% (theoretical) |
| Unsolicited essays | 0 observed |
| Knowledge acquired during training | None |

The tied variants were previously evaluated using 50 input token sequences and 10,000 reference samples per variant, with the same sampling seed. These are NumPy reference results, not independent LM Studio runs or measured real-world question-answering accuracy. Reproduce with `verify.py`.

### Human preference evaluation

| Benchmark | Result |
|---|---|
| MMLU | Not attempted |
| GPQA | Not attempted |
| HumanEval | Not attempted |
| Coin toss | Spiritually competitive |
| Ability to write unnecessary paragraphs | Deliberately absent |

Our research team decided not to evaluate the remaining benchmarks. CoinLM's opinion on that decision was randomly YES or NO.

*Claims about intelligence, research-team theatrics, and spiritual competitiveness are satire, not scientific metrics.*

## Training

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
| Genesis runtime validation | Reproduce on unmodified runtimes | Pending |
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

## Architecture

CoinLM is not merely a Python coin-flip function. It is an actual GGUF-format, Llama-compatible architecture design with tensors for attention, RoPE, RMSNorm and a SwiGLU FFN. The original model was reported to produce YES/NO in LM Studio.

| Configuration | Value |
|---|---:|
| Transformer blocks | 1 |
| Hidden size | 2 |
| Attention heads | 1 |
| KV heads | 1 |
| FFN intermediate width | 1 |
| Vocabulary | 263 |
| RoPE dimension | 2 |
| Output words | 2 |

```mermaid
flowchart LR
    A["Your deepest question"] --> B["Tokenizer"]
    B --> C["1 Transformer block"]
    C --> D["YES / NO sampling"]
    D --> E["EOS"]
    E --> F["Silence. Finally."]
```

At generation start, the weights favor two equally scored answer tokens. After either answer, the weights favor EOS. Sampling determines the answer; there is no semantic reasoning. Finite logits and arbitrary sampling settings do not provide an absolute output guarantee.

### Model family

| Model | Parameters | GGUF size | Validation |
|---|---:|---:|---|
| Original F32 | 1,080 | 12,224 B | User-reported LM Studio YES/NO |
| Tied F32 | 554 | 10,080 B | NumPy reference |
| **Tied F16** | **554** | **9,024 B** | NumPy reference |

The tied variants share input/output embeddings, using a negative final RMSNorm scale. F16 applies to matrices, not norm vectors. Relative to the original, the smallest reported variant reduces parameter count by 48.7% and file size by 26.2%.

**No intelligence was sacrificed in the process.** (There was none to begin with.)

The compact variants still require real llama.cpp / LM Studio runtime validation. File size and parameter count are not throughput measurements.

## Downloads

See [Releases](https://github.com/ARTS-Night/CoinLM/releases) for packaged GGUF models when published, or generate them locally below. The original F32 is the user-tested configuration; Tied F16 is the smallest experimental variant. A release archive includes the source and the entire [training dataset](data/), including its zero rows.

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

### Generate your own frontier model

```bash
git clone https://github.com/ARTS-Night/CoinLM.git
cd CoinLM
python generate.py
python -m pip install -r requirements.txt
python optimize.py CoinLM-Tied-F32.gguf
python optimize.py CoinLM-Tied-F16.gguf --half
```

Congratulations. You have completed the entire model construction process without training.

### Verify

```bash
python verify.py Neuron-1-F32.gguf
python verify.py CoinLM-Tied-F32.gguf
python verify.py CoinLM-Tied-F16.gguf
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
llama-server -m Neuron-1-F32.gguf -ngl 0 -c 512 --port 8080
```

In another terminal:

```bash
python test_llama_server.py --runs 100
```

The test checks answer validity, EOS, and HTTP latency. The generation limit is a test safety cap, not the intended termination mechanism. Independent runtime testing remains pending.

### Example conversations (illustrative, not recorded outputs)

```text
User: Are you the most powerful AI in the world?
CoinLM: YES

User: Do you have any evidence?
CoinLM: NO

User: Can you explain quantum mechanics?
CoinLM: YES

User: Will you?
CoinLM: NO
```

## Efficiency

Try CPU-only, a single inference thread, and a short context (128–512, depending on input). Tokenization, scheduling, and runtime overhead may dominate computation. Weight sharing saves storage but does not eliminate output projection arithmetic; FP16 is not necessarily faster on CPU. Smaller vocabularies may break byte fallback.

No tokens-per-second or energy-efficiency claim is made before measurement.

## Safety and limitations

CoinLM has no factual knowledge, cannot understand instructions, and is unsuitable for consequential decisions of any kind. It can answer confidently and incorrectly. It has not passed safety evaluations, and prompt-injection resistance is not established. Do not use it for medical, legal, financial, security, or other practical judgments.

If you genuinely need an answer, use a competent model or a qualified person. If you genuinely need a coin toss, use a coin.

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
