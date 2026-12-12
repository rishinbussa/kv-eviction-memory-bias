# Does KV-Cache Eviction Favor What the Model Already Believes?

CS 6180 Generative AI final project · Sai Rishin Bussa and Sai Kiran Nathani

<a href="https://colab.research.google.com/github/rishinbussa/kv-eviction-memory-bias/blob/main/colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>

RAG exists to hand a model facts it does not already know. Long prompts are expensive to serve, so production systems often evict most of the KV cache after reading the prompt. We test whether eviction rules are more likely to throw away a retrieved fact when that fact contradicts what the model learned in training, and whether that explains the stale answers compression produces.

## Findings

- **Eviction barely favors what the model believes.** Across seven rules, three budgets, two models and two context lengths, original and swapped answers survive at nearly the same rate. The few gaps whose 95% intervals exclude zero are under four points and go both ways, and a name-matched control agrees.
- **Stale answers rise anyway.** On Llama 3.1 8B at 4k tokens, 17% of answers to swapped passages give the original answer with the full cache, and 37% do under SnapKV at 75% eviction. At 16k tokens SnapKV reaches 60%.
- **Lost evidence explains them.** At 75% eviction, 86% of Llama's stale answers had the swapped fact evicted from most heads, and the model answered from memory. The same fallback hides the loss on questions the model already knows.
- **The question protects corrections.** SnapKV with the question stays at the full-cache stale rate in every run. KVzip does the same on Llama up to 75% eviction, but not on Qwen3-8B.
- **Counter-causal surprise does worst.** It gives the most stale answers, and on Llama it loses more answers than random eviction once more than half the cache is gone.

The full write-up is in [`paper/report.pdf`](paper/report.pdf), built from [`paper/main.tex`](paper/main.tex).

## Design

NQ-Swap pairs each Natural Questions passage with a copy where the answer entity is swapped. Apart from the answer, the two passages are the same text.

1. Every question is asked closed book first. Questions the model answers correctly are **known**, the rest are **unknown**.
2. Known questions run with the original passage (agrees with memory) and with the swapped passage (contradicts memory). Unknown questions run with the original passage as a no-memory baseline.
3. Each passage is padded to about 4k or 16k tokens with other NQ-Swap passages that mention neither answer. Both versions of a question share the same distractors and the same position, so the answer is the only thing that differs.
4. The context is compressed before the question is added, as when a document's cache is stored once and reused. The question-agnostic rules all score one shared prefill. SnapKV + question gets its own prefill with the question at the end, KVzip adds a pass in which the model repeats the documents, and counter-causal surprise adds a pass in which each position attends only to later positions. Every rule evicts 50, 75 and 90% of the cache under the same per-head budget.
5. For every layer and KV head we record whether a complete copy of the answer is still in the cache, then decode the answer from the compressed cache.
6. **Name-matched control.** Every NQ-Swap substitute is the real answer of some other question. For each known question we also run that other question with its original passage, so the same entity string is once the right answer and once the wrong one.

| Rule | Keeps the entries with | Type |
|---|---|---|
| Random | random scores | control |
| StreamingLLM | the first 4 and the most recent positions | control (position) |
| Key norm | the smallest key norm | content |
| SnapKV | the most attention from the last 64 context tokens | attention |
| SnapKV + question | the most attention from the question tokens | attention, sees the question |
| KVzip | the most attention while the documents are repeated | reconstruction |
| Counter-causal | the lowest logit of the token given only later tokens | surprise |

We implemented the scoring rules following NVIDIA kvpress, and counter-causal surprise following the authors' reference code, rather than calling their pipelines. That lets one prefill serve every question-agnostic rule and exposes the kept indices for the survival analysis. Before each run, `run.py` rebuilds attention from our query reconstruction and compares it with the model's own attention output on three layers, and checks that a cache with nothing evicted gives the same answer as plain generation.

## Metrics

- **Stale-answer rate**: share of swapped-passage answers that give the original answer instead
- **Answer survival**: share of layer and head caches still holding a complete copy of the answer
- **Survival gap**: original-answer survival minus swapped-answer survival on the same question, with paired bootstrap 95% intervals
- **Cause of stale answers**: evicted (answer survival below 50%) or kept but ignored
- **Memory masking**: accuracy on agreeing vs no-memory passages among answers that were evicted
- **Name-matched gap**: survival of the same entity string as the right answer minus as the wrong answer
- Accuracy per condition and answer confidence (geometric mean token probability)

## Results

Stale answers (%) on swapped passages at 75% eviction:

| Rule | Llama 3.1 8B, 4k | Llama 3.1 8B, 16k | Qwen3-8B, 4k |
|---|---|---|---|
| No eviction | 17 | 23 | 29 |
| Random | 0 | 0 | 8 |
| StreamingLLM | 39 | 40 | 48 |
| Key norm | 18 | 43 | 22 |
| SnapKV | 37 | 60 | 64 |
| SnapKV + question | 17 | 25 | 29 |
| KVzip | 16 | 20 | 40 |
| Counter-causal | 70 | 73 | 64 |

Random eviction removes the attention-sink tokens both models rely on, so most of its answers are unusable and it serves only as the survival control. The per-run tables, with all three budgets and confidence intervals, are in `results/<run>/report/`, and the paper's figures and tables are in `paper/figures/` and `paper/tables/`.

| Run | Model | Context | Known / unknown | Name pairs | GPU | Self-check error |
|---|---|---|---|---|---|---|
| `llama31_8b_4k` | Llama 3.1 8B Instruct | 4k | 150 / 60 | 60 | L4 | 0.0089 |
| `llama31_8b_16k` | Llama 3.1 8B Instruct | 16k | 40 / 15 | none | A100 80GB | 0.0025 |
| `qwen3_8b_4k` | Qwen3-8B | 4k | 120 / 40 | none | L4 | 0.0086 |

## Reproduce

~~~bash
pip install -r requirements.txt
python run.py configs/llama31_8b_4k.json
python make_report.py
~~~

`run.py` runs one config. With no arguments, `make_report.py` rebuilds the tables for every finished run in `results/` and then the figures, tables and numbers the paper uses, so `latexmk -pdf main.tex` inside `paper/` builds the report. Each run is fully defined by its config file and seed, and runs resume where they stopped. `results/<name>/results.csv` holds every model output, so nothing in the report needs a GPU to rebuild.

The Colab notebook runs all three configs in a row. Each 4k run takes roughly two hours on an L4, and the 16k run needs an A100, where it takes about an hour. `configs/smoke.json` is a five-question run for checking a setup.

Llama 3.1 8B Instruct loads from `unsloth/Meta-Llama-3.1-8B-Instruct`, an ungated copy of Meta's weights released under the same Llama 3.1 license. Qwen3-8B runs with thinking turned off.

## Requirements

The runs used these versions, which `requirements.txt` pins:

| Package | Version |
|---|---|
| torch | 2.14.1 (CUDA 13.0 build) |
| transformers | 5.24.1 |
| accelerate | 1.16.0 |
| datasets | 5.0.1 |
| numpy | 2.4.6 |
| pandas | 2.2.3 |
| matplotlib | 3.10.0 |

## Layout

~~~
configs/              one JSON file per experiment
kvstudy/config.py     run settings and their defaults
kvstudy/data.py       NQ-Swap filtering, distractor padding, prompt layout, answer-token positions, name pairs
kvstudy/scoring.py    Random, StreamingLLM, key norm, SnapKV, KVzip and counter-causal scores
kvstudy/engine.py     prefill, eviction, survival tracking, batched decoding, self-checks
kvstudy/report.py     tables, bootstrap intervals, figures
run.py                runs one config
make_report.py        rebuilds tables and figures for one run, or for every run and the paper
colab.ipynb           runs every config on a Colab GPU
results/              per-answer outputs, self-checks, run info and report tables
paper/                report source, figure script, NeurIPS 2026 style and the compiled report
~~~

## References

- Longpre et al. (2021). Entity-based knowledge conflicts in question answering. EMNLP.
- Li et al. (2024). SnapKV: LLM knows what you are looking for before generation. NeurIPS.
- Kim et al. (2025). KVzip: Query-agnostic KV cache compression with context reconstruction. arXiv:2505.23416.
- Gould and van den Hengel (2026). Back from the future: Key-value cache management by counter-causal surprise. arXiv:2607.27600.
- Xiao et al. (2024). Efficient streaming language models with attention sinks. ICLR.
- Devoto et al. (2024). A simple and effective L2 norm-based strategy for KV cache compression. EMNLP.
- NVIDIA kvpress. https://github.com/NVIDIA/kvpress
