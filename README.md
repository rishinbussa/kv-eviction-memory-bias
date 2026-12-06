# Does KV-Cache Eviction Favor What the Model Already Believes?

CS 6180 Generative AI final project · Rishin Bussa and Sai Kiran Nathani

<a href="https://colab.research.google.com/github/rishinbussa/kv-eviction-memory-bias/blob/main/colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>

RAG exists to hand a model facts it does not already know. Long prompts are expensive to serve, so production systems often evict most of the KV cache after reading the prompt. We test whether eviction rules are more likely to throw away a retrieved fact when that fact contradicts what the model learned in training, and whether that bias explains the stale answers compression produces.

## Design

NQ-Swap pairs each Natural Questions passage with a copy where the answer entity is swapped. Apart from the answer, the two passages are the same text.

1. Every question is asked closed book first. Questions the model answers correctly are **known**, the rest are **unknown**.
2. Known questions run with the original passage (agrees with memory) and with the swapped passage (contradicts memory). Unknown questions run with the original passage as a no-memory baseline.
3. Each passage is padded to about 4k tokens with other NQ-Swap passages that mention neither answer. Both versions of a question share the same distractors and the same position, so the answer is the only thing that differs.
4. The model reads the context once, and every eviction rule scores that same cache at 50, 75 and 90% eviction.
5. For every layer and KV head we record whether a complete copy of the answer is still in the cache, then decode the answer from the compressed cache.

| Method | What it keeps | Role |
|---|---|---|
| Random | random entries | content-blind control |
| StreamingLLM | first 4 tokens and the most recent ones | position-only control |
| Key norm | keys with the smallest L2 norm | content-based |
| SnapKV | entries the last 64 context tokens attend to | attention-based, question not seen |
| SnapKV + question | entries the question attends to | attention-based, question-aware |
| KVzip | entries the model needs to repeat the documents | reconstruction-based, question not seen |

All methods get the same per-head budget, so differences come from the scoring rule alone. We reimplemented the scoring rules following NVIDIA kvpress rather than calling its pipeline, which lets one prefill serve every method and exposes the kept indices for the survival analysis. Before each run, `run.py` rebuilds attention from our query reconstruction and compares it with the model's own attention output on three layers, and checks that a cache with nothing evicted gives the same answer as plain generation.

## Metrics

- **Stale-answer rate**: share of swapped-passage answers that give the original answer instead
- **Answer survival**: share of layer and head caches still holding a complete copy of the answer
- **Survival gap**: original-answer survival minus swapped-answer survival on the same question, with paired bootstrap 95% CIs
- **Cause of stale answers**: evicted (answer survival below 50%) or kept but ignored
- Accuracy per condition and answer confidence (geometric mean token probability)

## Reproduce

~~~bash
pip install -r requirements.txt
python run.py configs/llama31_8b_4k.json
python make_report.py results/llama31_8b_4k
~~~

Each run is fully defined by its config file and seed. `results/<name>/results.csv` caches every model output, so `make_report.py` rebuilds all tables and figures without a GPU. Runs resume where they stopped.

Llama 3.1 8B Instruct loads from `unsloth/Meta-Llama-3.1-8B-Instruct`, an ungated copy of Meta's weights released under the same Llama 3.1 license.

## Layout

~~~
configs/            one JSON file per experiment
kvstudy/data.py     NQ-Swap filtering, distractor padding, prompt layout, answer-token positions
kvstudy/scoring.py  Random, StreamingLLM, key norm, SnapKV and KVzip scores
kvstudy/engine.py   prefill, eviction, survival tracking, batched decoding, self-checks
kvstudy/report.py   tables, bootstrap intervals, figures
run.py              runs one config
make_report.py      rebuilds tables and figures from a finished run
colab.ipynb         the same thing on a Colab GPU
~~~

## References

- Longpre et al. (2021). Entity-based knowledge conflicts in question answering. EMNLP.
- Li et al. (2024). SnapKV: LLM knows what you are looking for before generation. NeurIPS.
- Kim et al. (2025). KVzip: Query-agnostic KV cache compression with context reconstruction. arXiv:2505.23416.
- Xiao et al. (2024). Efficient streaming language models with attention sinks. ICLR.
- Devoto et al. (2024). A simple and effective L2 norm-based strategy for KV cache compression. EMNLP.
- NVIDIA kvpress. https://github.com/NVIDIA/kvpress
