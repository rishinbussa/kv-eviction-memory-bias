import argparse
import dataclasses
import json
import os
import random
import shutil
import time
from importlib.metadata import version

import torch
import transformers
from tqdm.auto import tqdm

from kvstudy import data, engine
from kvstudy.config import Config

PACKAGES = ["torch", "transformers", "accelerate", "datasets", "numpy", "pandas", "matplotlib"]


def self_check(model, tok, prompts, pool, row, cfg):
    distractors, slot = data.plan_item(row, pool, prompts, cfg.ctx_tokens, cfg.seed)
    segs = data.build_segments(row["sub_context"], row["sub_answer"], distractors, slot)
    layout = prompts.layout(segs, row["question"], query_aware=False)
    probe_cfg = dataclasses.replace(cfg, methods=("random", "knorm"), ratios=(0.0,))
    probe = engine.run_condition(model, engine.Decoder(model, tok, cfg.max_new_tokens), prompts, segs, row["question"], probe_cfg, cfg.seed)
    reference = engine.generate_text(model, tok, layout.context + layout.tail, cfg.max_new_tokens)
    full = next(r["pred"] for r in probe if r["method"] == "full")
    return {
        "context_tokens": len(layout.context),
        "answer_copies": len(layout.answer),
        "attention_rebuild_error": round(engine.check_attention(model, layout.context), 5),
        "keep_everything_matches_no_eviction": len({r["pred"] for r in probe}) == 1,
        "split_decoding_matches_generate": data.norm(full) == data.norm(reference),
        "answers": {r["method"]: r["pred"] for r in probe},
        "generate": reference,
        "swapped_answer": row["sub_answer"],
    }


def main(config_path, out_root="results"):
    cfg = Config.load(config_path)
    out = os.path.join(out_root, cfg.name)
    os.makedirs(out, exist_ok=True)
    started = time.time()

    model, tok = engine.load_model(cfg.model)
    prompts = data.Prompts(tok)
    rows = data.load_nqswap()
    by_id = {r["id"]: r for r in rows}
    pool = data.Pool(rows, lambda texts: [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]])
    lengths = dict(zip(pool.texts, pool.lens))
    usable = [r for r in data.usable(rows) if lengths[r["org_context"]] <= cfg.max_passage_tokens]
    print(f"{torch.cuda.get_device_name(0)} | {cfg.model} | {len(rows)} NQ-Swap items, {len(usable)} usable")

    checks = self_check(model, tok, prompts, pool, usable[0], cfg)
    print(json.dumps(checks, indent=2))
    with open(os.path.join(out, "checks.json"), "w") as f:
        json.dump(checks, f, indent=2)
    if checks["attention_rebuild_error"] > 0.05:
        raise RuntimeError("Rebuilt attention does not match the model, so SnapKV and KVzip scores would be wrong.")
    if not (checks["keep_everything_matches_no_eviction"] or checks["split_decoding_matches_generate"]):
        raise RuntimeError("Decoding from a rebuilt cache does not match the model.")

    screen = random.Random(cfg.seed).sample(usable, min(cfg.n_screen, len(usable)))
    screen_path = os.path.join(out, "closed_book.json")
    shared = os.path.join(out_root, cfg.screen_from, "closed_book.json") if cfg.screen_from else ""
    if not os.path.exists(screen_path) and shared and os.path.exists(shared):
        shutil.copy(shared, screen_path)
    if os.path.exists(screen_path):
        with open(screen_path) as f:
            preds = {int(k): v for k, v in json.load(f).items()}
    else:
        preds = engine.closed_book(model, tok, prompts, screen, cfg.max_new_tokens, progress=tqdm)
        with open(screen_path, "w") as f:
            json.dump(preds, f)
    screen = [r for r in screen if r["id"] in preds]
    known = [r for r in screen if data.has_answer(preds[r["id"]], r["org_answer"])]
    unknown = [r for r in screen if not data.has_answer(preds[r["id"]], r["org_answer"])]
    print(f"Closed book: knows {len(known)} of {len(screen)} ({len(known) / len(screen):.0%})")
    known, unknown = known[:cfg.n_known], unknown[:cfg.n_unknown]

    pairs = data.name_pairs(known, usable, cfg.rarity_pairs) if cfg.rarity_pairs else []
    if pairs:
        with open(os.path.join(out, "pairs.json"), "w") as f:
            json.dump(pairs, f)
        print(f"Rarity control: {len(pairs)} pairs where a swapped answer is another question's real answer")

    partners = [by_id[b] for _, b in pairs]
    plans = {r["id"]: data.plan_item(r, pool, prompts, cfg.ctx_tokens, cfg.seed) for r in known + unknown + partners}
    jobs = data.work_list(known, unknown) + [(r["id"], "pair_org") for r in partners]
    results_path = os.path.join(out, "results.csv")
    fresh = not os.path.exists(results_path)
    ran = engine.run_jobs(model, tok, prompts, by_id, plans, jobs, cfg, results_path, progress=tqdm)

    info_path = os.path.join(out, "run_info.json")
    info = json.load(open(info_path)) if os.path.exists(info_path) and not fresh else {}
    info.update(config=dataclasses.asdict(cfg), gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                transformers=transformers.__version__, screened=len(screen),
                known_rate=round(sum(data.has_answer(preds[r["id"]], r["org_answer"]) for r in screen) / len(screen), 4),
                n_known=len(known), n_unknown=len(unknown), n_pairs=len(pairs), passages_run=info.get("passages_run", 0) + ran,
                versions={p: version(p) for p in PACKAGES},
                minutes=round(info.get("minutes", 0) + (time.time() - started) / 60, 1))
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"Done: {ran} passages in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one eviction experiment from a config file.")
    parser.add_argument("config")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    main(args.config, args.out)
