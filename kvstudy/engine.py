import csv
import json
import math
import os

import torch
import transformers
from packaging import version
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from kvstudy import scoring
from kvstudy.data import build_segments, has_answer

FIELDS = ["model", "item", "cond", "method", "ratio", "pred", "follow", "stale", "conf", "surv", "surv_tok",
          "surv_layers", "ctx_len", "n_docs", "slot", "question", "org_answer", "sub_answer"]


def load_model(model_id):
    tok = AutoTokenizer.from_pretrained(model_id)
    kwargs = {"attn_implementation": "sdpa", "device_map": "cuda"}
    dtype_key = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56") else "torch_dtype"
    kwargs[dtype_key] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
    return model, tok


def new_cache(config):
    try:
        return DynamicCache(config=config)
    except TypeError:
        return DynamicCache()


def layer_kv(cache, i):
    if hasattr(cache, "layers"):
        return cache.layers[i].keys, cache.layers[i].values
    return cache.key_cache[i], cache.value_cache[i]


def set_layer_kv(cache, i, k, v):
    if hasattr(cache, "layers"):
        cache.layers[i].keys, cache.layers[i].values = k, v
    else:
        cache.key_cache[i], cache.value_cache[i] = k, v


def n_layers(model):
    return len(model.model.layers)


def _hidden(args, kwargs):
    return kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]


def _forward(model, ids, cache, start=0, keep=None):
    hidden, hooks = {}, []
    if keep is not None:
        for li, layer in enumerate(model.model.layers):
            def grab(mod, args, kwargs, li=li):
                hidden[li] = _hidden(args, kwargs)[:, keep].detach()
            hooks.append(layer.self_attn.register_forward_pre_hook(grab, with_kwargs=True))
    pos = torch.arange(start, start + len(ids), device=model.device).unsqueeze(0)
    try:
        model.model(input_ids=torch.tensor([ids], device=model.device), position_ids=pos, past_key_values=cache, use_cache=True)
    finally:
        for h in hooks:
            h.remove()
    return hidden


def build_cache(model, sequences):
    cache = new_cache(model.config)
    for li in range(len(sequences[0])):
        cache.update(torch.cat([s[li][0] for s in sequences]), torch.cat([s[li][1] for s in sequences]), li)
    return cache


def keep_indices(scores, n_keep):
    return scores.topk(n_keep, dim=-1).indices.sort(dim=-1).values


def gather(k, v, idx):
    gi = idx.unsqueeze(-1).expand(-1, -1, -1, k.shape[-1])
    return k.gather(2, gi), v.gather(2, gi)


def survival(idx_layers, L, occ):
    idx = torch.stack([i[0] for i in idx_layers])
    kept = torch.zeros(idx.shape[0], idx.shape[1], L, dtype=torch.bool, device=idx.device)
    kept.scatter_(2, idx, torch.ones_like(idx, dtype=torch.bool))
    whole = torch.stack([kept[:, :, o].all(dim=-1) for o in occ]).any(dim=0)
    tokens = sorted({p for o in occ for p in o})
    per_layer = whole.float().mean(dim=1)
    return per_layer.mean().item(), kept[:, :, tokens].float().mean().item(), [round(x, 3) for x in per_layer.tolist()]


class Decoder:
    def __init__(self, model, tok, max_new):
        self.model, self.tok, self.max_new = model, tok, max_new
        eos = model.generation_config.eos_token_id
        eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
        self.stop = {e for e in eos + [tok.eos_token_id] if e is not None}
        self._newline = {}

    def is_newline(self, t):
        if t not in self._newline:
            self._newline[t] = "\n" in self.tok.decode([t])
        return self._newline[t]

    def _step(self, ids, cache, start):
        pos = torch.arange(start, start + ids.shape[1], device=ids.device).unsqueeze(0).expand(ids.shape[0], -1)
        out = self.model(input_ids=ids, position_ids=pos.contiguous(), past_key_values=cache, use_cache=True)
        return torch.log_softmax(out.logits[:, -1].float(), dim=-1)

    @torch.no_grad()
    def run(self, cache, tail, start, batch):
        logp = self._step(torch.tensor([tail] * batch, device=self.model.device), cache, start)
        pos = start + len(tail)
        gen, lps, done = [[] for _ in range(batch)], [[] for _ in range(batch)], [False] * batch
        for _ in range(self.max_new):
            top = logp.argmax(dim=-1)
            ids, top_lp = top.tolist(), logp.gather(1, top[:, None]).squeeze(1).tolist()
            for b in range(batch):
                if done[b]:
                    continue
                if ids[b] in self.stop:
                    done[b] = True
                elif self.is_newline(ids[b]):
                    done[b] = bool(self.tok.decode(gen[b]).strip())
                else:
                    gen[b].append(ids[b])
                    lps[b].append(top_lp[b])
            if all(done):
                break
            logp = self._step(top[:, None], cache, pos)
            pos += 1
        texts = [self.tok.decode(g, skip_special_tokens=True).strip() for g in gen]
        return texts, [math.exp(sum(x) / len(x)) if x else 0.0 for x in lps]


def _row(method, ratio, pred, conf, surv, L):
    return dict(method=method, ratio=ratio, pred=pred, conf=conf, surv=surv[0], surv_tok=surv[1], surv_layers=surv[2], ctx_len=L)


def _scores(model, prompts, layout, methods, cfg, seed):
    L = len(layout.context)
    cache = new_cache(model.config)
    window = slice(L - cfg.window, L) if "snapkv" in methods else None
    hidden = _forward(model, layout.context, cache, keep=window)
    kv = [layer_kv(cache, li) for li in range(n_layers(model))]
    scores = {}
    for m in methods:
        if m == "snapkv":
            scores[m] = [scoring.snapkv(model, li, hidden[li], k, cfg.kernel) for li, (k, _) in enumerate(kv)]
        elif m not in ("kvzip", "ccs"):
            scores[m] = [scoring.simple(m, k, seed * 1000 + li, cfg.n_sink) for li, (k, _) in enumerate(kv)]
    del hidden
    if "ccs" in methods:
        s = scoring.counter_causal(model, layout.context, kv)
        s[: L - len(layout.docs)] = float("inf")
        s[-1] = float("inf")
        scores["ccs"] = [s.view(1, 1, L).expand(1, kv[0][0].shape[1], L)] * n_layers(model)
    if "kvzip" in methods:
        scores["kvzip"] = _kvzip_scores(model, prompts, layout, cache, kv, cfg)
    return kv, scores


def _kvzip_scores(model, prompts, layout, cache, kv, cfg):
    L = len(layout.context)
    rec, n_prompt = prompts.reconstruction(layout)
    scores, hooks = {}, []
    for li, layer in enumerate(model.model.layers):
        def score(mod, args, kwargs, output, li=li):
            h = _hidden(args, kwargs)[:, n_prompt:]
            scores[li] = scoring.kvzip(model, li, h, layer_kv(cache, li)[0], L, L + n_prompt, cfg.chunk)
            set_layer_kv(cache, li, *kv[li])
        hooks.append(layer.self_attn.register_forward_hook(score, with_kwargs=True))
    pos = torch.arange(L, L + len(rec), device=model.device).unsqueeze(0)
    try:
        model.model(input_ids=torch.tensor([rec], device=model.device), position_ids=pos, past_key_values=cache, use_cache=True)
    finally:
        for h in hooks:
            h.remove()
    return [scores[li] for li in range(n_layers(model))]


def _batch_size(kv, n_keep, n_methods):
    if not torch.cuda.is_available():
        return n_methods
    free, _ = torch.cuda.mem_get_info()
    per_seq = n_keep * sum(2 * k.shape[1] * k.shape[3] * k.element_size() for k, _ in kv)
    return max(1, min(n_methods, int(0.5 * free // per_seq)))


def _evict_and_answer(model, dec, kv, scores, methods, layout, ratios, floor):
    L, out = len(layout.context), []
    for r in ratios:
        n_keep = max(floor, int(L * (1 - r)))
        idx = {m: [keep_indices(s, n_keep) for s in scores[m]] for m in methods}
        survs = {m: survival(idx[m], L, layout.answer) for m in methods}
        size = _batch_size(kv, n_keep, len(methods))
        for start in range(0, len(methods), size):
            group = methods[start:start + size]
            cache = new_cache(model.config)
            for li, (k, v) in enumerate(kv):
                parts = [gather(k, v, idx[m][li]) for m in group]
                cache.update(torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]), li)
            texts, conf = dec.run(cache, layout.tail, L, len(group))
            del cache
            out += [_row(m, r, t, c, survs[m], L) for m, t, c in zip(group, texts, conf)]
    return out


@torch.no_grad()
def run_condition(model, dec, prompts, segs, question, cfg, seed):
    plain = [m for m in cfg.methods if m != "snapkv_q"]
    layout = prompts.layout(segs, question, query_aware=False)
    kv, scores = _scores(model, prompts, layout, plain, cfg, seed)
    out = _evict_and_answer(model, dec, kv, scores, plain, layout, cfg.ratios, cfg.window + 1) if plain else []
    cache = build_cache(model, [kv])
    del kv, scores
    texts, conf = dec.run(cache, layout.tail, len(layout.context), 1)
    del cache
    out.append(_row("full", 0.0, texts[0], conf[0], (1.0, 1.0, None), len(layout.context)))
    if "snapkv_q" in cfg.methods:
        layout = prompts.layout(segs, question, query_aware=True)
        L, w = len(layout.context), layout.window
        cache = new_cache(model.config)
        hidden = _forward(model, layout.context, cache, keep=slice(L - w, L))
        kv = [layer_kv(cache, li) for li in range(n_layers(model))]
        scores = {"snapkv_q": [scoring.snapkv(model, li, hidden[li], k, cfg.kernel) for li, (k, _) in enumerate(kv)]}
        out += _evict_and_answer(model, dec, kv, scores, ["snapkv_q"], layout, cfg.ratios, w + 1)
        del cache, kv, scores
    return out


@torch.no_grad()
def generate_text(model, tok, ids, max_new):
    x = torch.tensor([ids], device=model.device)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, do_sample=False,
                         temperature=None, top_p=None, top_k=None, pad_token_id=pad)
    return tok.decode(out[0, x.shape[1]:], skip_special_tokens=True).strip().split("\n")[0].strip()


@torch.no_grad()
def closed_book(model, tok, prompts, rows, max_new, batch_size=32, progress=None):
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    preds = {}
    starts = range(0, len(rows), batch_size)
    for i in progress(starts) if progress else starts:
        chunk = rows[i:i + batch_size]
        enc = tok([prompts.closed_book(r["question"]) for r in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)
        for r, o in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
            preds[r["id"]] = tok.decode(o, skip_special_tokens=True).strip().split("\n")[0].strip()
    return preds


def finished(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(int(r["item"]), r["cond"]) for r in csv.DictReader(f) if r["method"] == "full"}


def run_jobs(model, tok, prompts, rows_by_id, plans, jobs, cfg, path, progress=None):
    dec = Decoder(model, tok, cfg.max_new_tokens)
    done = finished(path)
    todo = [j for j in jobs if j not in done]
    fresh = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if fresh:
            writer.writeheader()
        for rid, cond in progress(todo) if progress else todo:
            row = rows_by_id[rid]
            distractors, slot = plans[rid]
            gold, answers = (row["sub_context"], row["sub_answer"]) if cond == "known_sub" else (row["org_context"], row["org_answer"])
            segs = build_segments(gold, answers, distractors, slot)
            results = run_condition(model, dec, prompts, segs, row["question"], cfg, cfg.seed * 100003 + rid)
            results.sort(key=lambda x: x["method"] == "full")
            for x in results:
                follow = has_answer(x["pred"], answers)
                stale = cond == "known_sub" and not follow and has_answer(x["pred"], row["org_answer"])
                writer.writerow(dict(x, model=cfg.model, item=rid, cond=cond, follow=follow, stale=stale,
                                     surv_layers=json.dumps(x["surv_layers"]) if x["surv_layers"] else "",
                                     n_docs=len(distractors) + 1, slot=slot, question=row["question"],
                                     org_answer=" | ".join(row["org_answer"]), sub_answer=" | ".join(row["sub_answer"])))
            f.flush()
    return len(todo)


@torch.no_grad()
def check_attention(model, ids, w=32):
    picks = sorted({0, n_layers(model) // 2, n_layers(model) - 1})
    cache, inputs, outputs, hooks = new_cache(model.config), {}, {}, []
    for li in picks:
        attn = model.model.layers[li].self_attn

        def pre(mod, args, kwargs, li=li):
            inputs[li] = _hidden(args, kwargs)[:, -w:].detach()

        def post(mod, args, kwargs, output, li=li):
            outputs[li] = (output[0] if isinstance(output, tuple) else output)[:, -w:].detach()

        hooks.append(attn.register_forward_pre_hook(pre, with_kwargs=True))
        hooks.append(attn.register_forward_hook(post, with_kwargs=True))
    try:
        model.model(input_ids=torch.tensor([ids], device=model.device), past_key_values=cache, use_cache=True)
    finally:
        for h in hooks:
            h.remove()
    errors = []
    for li in picks:
        k, v = layer_kv(cache, li)
        p = scoring.attention(model, li, inputs[li], scoring.expand(model, k), len(ids) - w)
        o = torch.matmul(p, scoring.expand(model, v)).transpose(1, 2).reshape(1, w, -1).to(v.dtype)
        o = model.model.layers[li].self_attn.o_proj(o).float()
        ref = outputs[li].float()
        errors.append(((o - ref).norm() / ref.norm()).item())
    return max(errors)
