# CoinLM — Genesis / v0.1.0

**A frontier model for an entirely different frontier.**

- Original F32: 1,080 parameters; reported successful YES/NO generation in LM Studio.
- Tied F32: 554 parameters; reference-tested, runtime verification pending.
- Tied F16: 554 parameters; smallest supported-format candidate, reference-tested, runtime verification pending.
- Complete training corpus: 0 records.
- Q4_K_M: intentionally unavailable; tensor rows are too narrow for standard block quantization.

Choose F32 Original for the user-tested configuration, Tied F16 for the smallest experimental download. GGUF files require a compatible external runner; the ZIP includes source, documentation, and the complete absence of training data. Outputs are random binary answers, not informed decisions.

## Installation

In LM Studio, place one GGUF in the configured models directory under `ARTS-Night/CoinLM/`, refresh the list, and load it. Use the embedded chat template; temperature 1.0, top-k 0 or 2, top-p 1.0, min-p 0, repeat penalty 1.0. Do not suppress EOS. For raw token inference, end the prompt with the special answer marker.

Example: ask whether the universe is a simulation. The model will have no idea.

Use only for entertainment, runtime smoke tests, and demonstrations of GGUF structure. Do not use as a decision system.
