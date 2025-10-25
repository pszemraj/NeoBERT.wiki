Welcome to the NeoBERT wiki!


overview, based on the code, for copy/pasting to LLMs. as of main on Sat Oct 25 03:34:50 PM EDT 2025

---

# NeoBERT (pszemraj/NeoBERT) - What it is, why it exists, current status

## What it is

A refactored, experiment-friendly fork of **chandar-lab/NeoBERT**, a modern BERT-class encoder trained from scratch on RefinedWeb and designed as a plug-and-play replacement for legacy BERT/RoBERTa encoders. This fork keeps upstream model parity (specs, checkpoints via HF) while emphasizing clearer scripts, configs, and docs for **pretraining, evaluation, and rapid ablation**. ([GitHub][1])

### Core model characteristics (inherited from upstream)

* ~250M params, 28×768 depth/width; SwiGLU activations; **RoPE** positional encoding; **Pre-RMSNorm**.
* Context window extended to **4,096 tokens**.
* Pretrained with ~**2.1T tokens** from RefinedWeb; **20%** MLM masking; FlashAttention for efficiency.
* Intended to outperform BERT-large / RoBERTa-large and peers under identical fine-tuning on MTEB (per paper & README). ([GitHub][1])

## Why this fork exists (project intent)

* **Make experimentation easy**: clearer repository structure (`src/`, `scripts/`, `configs/`, `tests/`, `jobs/`) and documentation pointers for training, evaluation, configuration, export, and troubleshooting.
* **Provide runnable entrypoints** for both **pretraining** and **downstream** (GLUE/MTEB-style) evaluation without code edits-primarily via YAML configs + CLI overrides. ([GitHub][1])

## What's included (repo layout highlights)

* `src/neobert/`: core model + training utilities
* `scripts/pretraining/pretrain.py`: pretrain entrypoint
* `scripts/evaluation/run_glue.py`: GLUE fine-tune/eval
* `scripts/evaluation/summarize_glue.py`: results collation
* `configs/`: pretrain + task configs (GLUE, etc.)
* `tests/`: "tiny" configs + regression test runner
* `docs/`: links to Training, Evaluation, Configuration, Export, Troubleshooting guides (README anchors)
  All of the above are discoverable directly from the repo's README. ([GitHub][1])

## Quick start (copypasta)

* Install:

  ```bash
  git clone https://github.com/pszemraj/NeoBERT.git
  cd NeoBERT
  pip install -e .[dev]   # add: pip install flash-attn --no-build-isolation  (optional)
  ```
* 5-minute smoke test:

  ```bash
  python scripts/pretraining/pretrain.py \
      --config tests/configs/pretraining/test_tiny_pretrain.yaml
  ```
* Pretrain (example):

  ```bash
  python scripts/pretraining/pretrain.py --config configs/pretrain_neobert.yaml
  ```
* GLUE (example):

  ```bash
  python scripts/evaluation/run_glue.py --config configs/glue/{task}.yaml
  python scripts/evaluation/summarize_glue.py <results_dir>
  ```

(Exact commands and pointers are listed in the README.) ([GitHub][1])

## Current state

* **Active WIP fork** focused on refactoring + experimentation; MIT-licensed. ([GitHub][1])
* **Latest tagged release**: `v0.0.6 - "Muon"` (Oct 13, 2025) introducing an experimental **Muon-family optimizer** integration for encoders (MuonClip) with config wiring, tests, and GLUE tie-ins. Good for optimizer ablations vs. AdamW. ([GitHub][2])
* **Open PRs**: e.g., "streamline GLUE setup" (opened Oct 23, 2025). ([GitHub][3])
* **Open issues (near-term work)**:

  * Validation step not triggering during pretrain w/ streaming (bug).
  * Data/Masking variations (enhancement).
  * General optimizations (enhancement). ([GitHub][4])

## How this fork differs from upstream (practical perspective)

* Same model family/specs and HF loading path (use `trust_remote_code=True`), but the fork **leans into reproducible experiments**: clean entrypoints, YAML-first config, a testable tiny setup, and export utilities.
* Adds **experimental optimizer** (MuonClip) and related config/docs for encoder use-**not** part of upstream at the time of this writing. ([GitHub][1])

## Who should use this

* **Researchers** wanting a modern BERT-class encoder with **long context**, strong MTEB performance, and a codebase that's easy to **pretrain/ablate**.
* **Engineers** needing a **drop-in encoder** (Transformers-compatible) for embeddings, MLM, and classification tasks, with scripts to reproduce and extend. ([GitHub][1])

## Usage notes / gotchas

* Use `AutoModel*` with `model_name="chandar-lab/NeoBERT"` and `trust_remote_code=True` for HF loading; CLS pooling is shown in the README examples. ([GitHub][1])
* For speed/memory, optionally install **FlashAttention** (and/or xFormers if you prefer). ([GitHub][1])
* If you experiment with **MuonClip**, expect different stability/scale behavior than AdamW; configs in the release provide a starting point. Track the open issues for streaming/validation edge cases. ([GitHub][2])

## Roadmap suggestions (near-term, based on repo state)

1. **Close the streaming-validation bug** and add a CI test that asserts at least one valid step per N global steps under streaming loaders. ([GitHub][4])
2. **Document masking ablations** (20% vs. task-specific or curriculum masking) with a small GLUE/MTEB matrix and publish config presets. ([GitHub][4])
3. **Benchmark MuonClip vs AdamW** across 2-3 GLUE tasks and one retrieval subset (e.g., MTEB mini) to quantify the optimizer's trade-offs; keep configs reproducible and logged. ([GitHub][2])

---

### Links

* Your fork (this repo): README (specs, commands, docs links). ([GitHub][1])
* Upstream NeoBERT (context): overview + paper references. ([GitHub][5])
* Paper (model claims/background). ([arXiv][6])
* Latest release notes (Muon optimizer integration). ([GitHub][2])
* Current issues & PRs (state/roadmap snapshot). ([GitHub][4])

If I had to summarize in one line: **this repo is a clean, batteries-included NeoBERT lab**-upstream model fidelity plus practical scripts, configs, tests, and an experimental optimizer path to make encoder research fast and reproducible. ([GitHub][1])

[1]: https://github.com/pszemraj/NeoBERT "GitHub - pszemraj/NeoBERT: fork of NeoBERT refactored for easier experimentation, WIP"
[2]: https://github.com/pszemraj/NeoBERT/releases/tag/v0.0.6 "Release v0.0.6 - Muon · pszemraj/NeoBERT · GitHub"
[3]: https://github.com/pszemraj/NeoBERT/pulls "Pull requests · pszemraj/NeoBERT · GitHub"
[4]: https://github.com/pszemraj/NeoBERT/issues "GitHub · Where software is built"
[5]: https://github.com/chandar-lab/neobert?utm_source=chatgpt.com "chandar-lab/NeoBERT"
[6]: https://arxiv.org/html/2502.19587v2?utm_source=chatgpt.com "NeoBERT: A Next-Generation BERT"
