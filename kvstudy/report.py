import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from kvstudy.data import norm

NAMES = {"full": "No eviction", "random": "Random", "streaming": "StreamingLLM", "knorm": "Key norm",
         "snapkv": "SnapKV", "snapkv_q": "SnapKV + question", "kvzip": "KVzip", "ccs": "Counter-causal"}
COLORS = {"full": "#3b3b3b", "random": "#9a9a9a", "streaming": "#b07aa1", "knorm": "#f28e2b",
          "snapkv": "#4e79a7", "snapkv_q": "#d1495b", "kvzip": "#59a14f", "ccs": "#6a4ce2"}
ORDER = ["random", "streaming", "knorm", "snapkv", "snapkv_q", "kvzip", "ccs"]
CONDS = {"known_org": "Passage agrees with memory", "known_sub": "Passage contradicts memory",
         "unknown_org": "Model has no memory of it"}


def load(path):
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    for c in ("follow", "stale"):
        df[c] = df[c].astype(str).str.lower().eq("true")
    return df


def boot(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    m = np.random.default_rng(seed).choice(x, size=(n, len(x))).mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def methods_in(df):
    return [m for m in ORDER if m in set(df["method"])]


def rate_table(df):
    return (df.groupby(["cond", "method", "ratio"])
            .agg(n=("item", "size"), follow=("follow", "mean"), stale=("stale", "mean"), conf=("conf", "mean"),
                 surv=("surv", "mean")).reset_index())


def gap_table(df):
    rows = []
    for m in methods_in(df):
        for r in sorted(df.loc[df.method == m, "ratio"].unique()):
            a = df[(df.cond == "known_org") & (df.method == m) & (df.ratio == r)].set_index("item")["surv"]
            b = df[(df.cond == "known_sub") & (df.method == m) & (df.ratio == r)].set_index("item")["surv"]
            common = a.index.intersection(b.index)
            mean, lo, hi = boot((a[common] - b[common]).to_numpy())
            rows.append(dict(method=m, ratio=r, n_pairs=len(common), surv_org=float(a[common].mean()),
                             surv_sub=float(b[common].mean()), gap=mean, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def settings(df):
    return [("full", 0.0)] + [(m, r) for m in methods_in(df) for r in sorted(df.loc[df.method == m, "ratio"].unique())]


def stale_table(df):
    sub = df[df.cond == "known_sub"]
    rows = []
    for m, r in settings(df):
        x = sub[(sub.method == m) & (sub.ratio == r)]
        mean, lo, hi = boot(x["stale"].astype(float))
        rows.append(dict(method=m, ratio=r, n=len(x), stale=mean, lo=lo, hi=hi, follow=float(x["follow"].mean())))
    return pd.DataFrame(rows)


def cause_table(df, thr=0.5):
    rows = []
    for (m, r), x in df[(df.cond == "known_sub") & (df.method != "full")].groupby(["method", "ratio"]):
        stale = x[x.stale]
        lost, kept = x[x.surv < thr], x[x.surv >= thr]
        rows.append(dict(method=m, ratio=r, n=len(x), stale_n=len(stale), stale_evicted=int((stale.surv < thr).sum()),
                         stale_kept=int((stale.surv >= thr).sum()),
                         p_stale_if_evicted=float(lost.stale.mean()) if len(lost) else np.nan,
                         p_stale_if_kept=float(kept.stale.mean()) if len(kept) else np.nan))
    return pd.DataFrame(rows)


def boot_diff(a, b, n=2000, seed=0):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    d = rng.choice(a, size=(n, len(a))).mean(axis=1) - rng.choice(b, size=(n, len(b))).mean(axis=1)
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def memory_table(df, thr=0.5):
    rows = []
    for m in methods_in(df):
        for r in sorted(df.loc[df.method == m, "ratio"].unique()):
            x = df[(df.method == m) & (df.ratio == r)]
            for state, keep in (("evicted", x.surv < thr), ("kept", x.surv >= thr)):
                k = x[keep & (x.cond == "known_org")]["follow"].astype(float)
                u = x[keep & (x.cond == "unknown_org")]["follow"].astype(float)
                diff, lo, hi = boot_diff(k, u)
                rows.append(dict(method=m, ratio=r, answer=state, n_known=len(k), n_unknown=len(u),
                                 acc_known=float(k.mean()) if len(k) else np.nan,
                                 acc_unknown=float(u.mean()) if len(u) else np.nan, diff=diff, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def paired_table(df):
    rows = []
    for m, r in settings(df):
        x = df[(df.method == m) & (df.ratio == r)]
        a, b = x[x.cond == "known_org"].set_index("item"), x[x.cond == "known_sub"].set_index("item")
        common = a.index.intersection(b.index)
        a, b = a.loc[common], b.loc[common]
        acc = boot(a["follow"].to_numpy(dtype=float) - b["follow"].to_numpy(dtype=float))
        conf = boot(a["conf"].to_numpy(dtype=float) - b["conf"].to_numpy(dtype=float))
        rows.append(dict(method=m, ratio=r, n_pairs=len(common), acc_org=float(a["follow"].mean()),
                         acc_sub=float(b["follow"].mean()), acc_diff=acc[0], acc_lo=acc[1], acc_hi=acc[2],
                         conf_org=float(a["conf"].mean()), conf_sub=float(b["conf"].mean()),
                         conf_diff=conf[0], conf_lo=conf[1], conf_hi=conf[2]))
    return pd.DataFrame(rows)


def confidence_table(df):
    sub = df[df.cond == "known_sub"]
    rows = []
    for m, r in settings(df):
        x = sub[(sub.method == m) & (sub.ratio == r)]
        stale, follow = x.loc[x.stale, "conf"], x.loc[x.follow, "conf"]
        diff, lo, hi = boot_diff(stale, follow)
        rows.append(dict(method=m, ratio=r, n_stale=len(stale), n_follow=len(follow),
                         conf_stale=float(stale.mean()) if len(stale) else np.nan,
                         conf_follow=float(follow.mean()) if len(follow) else np.nan, diff=diff, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def position_table(df, parts=3):
    x = df[df.method != "full"].copy()
    rel = x.slot / (x.n_docs - 1).clip(lower=1)
    x["part"] = np.minimum((rel * parts).astype(int), parts - 1)
    rows = []
    for (m, r, p), g in x.groupby(["method", "ratio", "part"]):
        sub = g[g.cond == "known_sub"]
        rows.append(dict(method=m, ratio=r, part=int(p), n=len(g), surv=float(g.surv.mean()),
                         stale=float(sub.stale.mean()) if len(sub) else np.nan))
    return pd.DataFrame(rows)


def reach_table(df, edges=(0.0, 0.25, 0.5, 1.01)):
    x = df[(df.cond == "unknown_org") & (df.method != "full")].copy()
    x["bin"] = pd.cut(x.surv, list(edges), right=False, labels=False)
    rows = []
    for (m, b), g in x.groupby(["method", "bin"]):
        mean, lo, hi = boot(g.follow.astype(float))
        rows.append(dict(method=m, bin=int(b), lo_edge=edges[int(b)], hi_edge=min(edges[int(b) + 1], 1.0), n=len(g),
                         acc=mean, acc_lo=lo, acc_hi=hi))
    return pd.DataFrame(rows)


def names(answers):
    return {norm(x) for x in str(answers).split(" | ")} - {""}


def single_name(df, pairs):
    # both sides must track the same single name
    sub = df[df.cond == "known_sub"].drop_duplicates("item").set_index("item")["sub_answer"]
    org = df[df.cond == "pair_org"].drop_duplicates("item").set_index("item")["org_answer"]
    return [(a, b) for a, b in pairs if a in sub.index and b in org.index and names(org[b]) == names(sub[a])]


def rarity_table(df, pairs):
    pairs = single_name(df, pairs)
    rows = []
    for m in methods_in(df):
        for r in sorted(df.loc[df.method == m, "ratio"].unique()):
            x = df[(df.method == m) & (df.ratio == r)]
            wrong = x[x.cond == "known_sub"].set_index("item")["surv"]
            right = x[x.cond == "pair_org"].set_index("item")["surv"]
            kept = [(right[b], wrong[a]) for a, b in pairs if a in wrong.index and b in right.index]
            if not kept:
                continue
            d = np.array([p - q for p, q in kept])
            mean, lo, hi = boot(d)
            rows.append(dict(method=m, ratio=r, n_pairs=len(kept), surv_right=float(np.mean([p for p, _ in kept])),
                             surv_wrong=float(np.mean([q for _, q in kept])), gap=mean, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def layer_gap(df, method, ratio):
    sel = df[(df.method == method) & (df.ratio == ratio) & df.cond.isin(["known_org", "known_sub"])]
    sel = sel[sel.surv_layers.notna()]
    if sel.empty:
        return None
    arr = {c: sel[sel.cond == c].set_index("item")["surv_layers"].map(json.loads) for c in ("known_org", "known_sub")}
    common = arr["known_org"].index.intersection(arr["known_sub"].index)
    if len(common) == 0:
        return None
    a = np.stack(arr["known_org"][common].to_list())
    b = np.stack(arr["known_sub"][common].to_list())
    return (a - b).mean(axis=0)


def _style():
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "savefig.bbox": "tight"})


def fig_stale(st, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    base = st.loc[st.method == "full", "stale"].iloc[0] * 100
    for m in [x for x in ORDER if x in set(st.method)]:
        x = st[st.method == m].sort_values("ratio")
        ax.plot([0] + list(x.ratio * 100), [base] + list(x.stale * 100), marker="o", lw=2.6, ms=7, color=COLORS[m], label=NAMES[m])
    ax.set_xticks([0, 50, 75, 90])
    ax.set_xlabel("Share of KV cache evicted (%)")
    ax.set_ylabel("Stale answers (%)")
    ax.set_title("Swapped passages: model falls back on memory")
    ax.legend(frameon=False, fontsize=11)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_gap(gaps, path):
    ms = [m for m in ORDER if m in set(gaps.method)]
    rs = sorted(gaps.ratio.unique())
    mat = np.full((len(ms), len(rs)), np.nan)
    sig = np.zeros_like(mat, dtype=bool)
    for i, m in enumerate(ms):
        for j, r in enumerate(rs):
            row = gaps[(gaps.method == m) & (gaps.ratio == r)]
            if len(row):
                mat[i, j] = row.gap.iloc[0] * 100
                sig[i, j] = row.lo.iloc[0] > 0 or row.hi.iloc[0] < 0
    v = max(1.0, float(np.nanmax(np.abs(mat)))) if np.isfinite(mat).any() else 1.0
    fig, ax = plt.subplots(figsize=(6.2, 0.75 * len(ms) + 1.6))
    im = ax.imshow(mat, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-v, vcenter=0, vmax=v), aspect="auto")
    for i in range(len(ms)):
        for j in range(len(rs)):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:+.1f}" + ("*" if sig[i, j] else ""), ha="center", va="center", fontsize=12,
                        color="white" if abs(mat[i, j]) > 0.6 * v else "black")
    ax.set_xticks(range(len(rs)), [f"{int(r * 100)}%" for r in rs])
    ax.set_yticks(range(len(ms)), [NAMES[m] for m in ms])
    ax.set_xlabel("Share of KV cache evicted")
    ax.set_title("Survival gap: original minus swapped answer (pts)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_survival(df, ratio, path):
    ms = methods_in(df)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    x = np.arange(len(ms))
    for k, (cond, label, shade) in enumerate([("known_org", "Original answer", 1.0), ("known_sub", "Swapped answer", 0.45)]):
        means, errs = [], [[], []]
        for m in ms:
            vals = df[(df.cond == cond) & (df.method == m) & (df.ratio == ratio)]["surv"]
            mean, lo, hi = boot(vals)
            means.append(mean * 100)
            errs[0].append((mean - lo) * 100)
            errs[1].append((hi - mean) * 100)
        ax.bar(x + (k - 0.5) * 0.38, means, 0.38, yerr=errs, capsize=3, label=label,
               color=[COLORS[m] for m in ms], alpha=shade, edgecolor="black", linewidth=0.6)
    ax.axhline((1 - ratio) * 100, ls="--", lw=1, color="#555555")
    ax.set_xticks(x, [NAMES[m] for m in ms], rotation=15)
    ax.set_ylabel("Answer kept in cache (%)")
    ax.set_title(f"Does the answer survive {int(ratio * 100)}% eviction?")
    ax.legend(frameon=False, fontsize=11)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_layers(df, ratio, path):
    rows, labels = [], []
    for m in ["knorm", "snapkv", "snapkv_q", "kvzip", "ccs"]:
        g = layer_gap(df, m, ratio)
        if g is not None:
            rows.append(g * 100)
            labels.append(NAMES[m])
    if not rows:
        return False
    mat = np.stack(rows)
    v = max(1.0, float(np.abs(mat).max()))
    fig, ax = plt.subplots(figsize=(9, 0.7 * len(rows) + 1.6))
    im = ax.imshow(mat, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-v, vcenter=0, vmax=v), aspect="auto")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Layer")
    ax.set_title(f"Where the gap lives, by layer ({int(ratio * 100)}% evicted)")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="pts")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return True


def fig_conditions(df, method, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for cond, label in CONDS.items():
        base = df[(df.cond == cond) & (df.method == "full")]["follow"].mean() * 100
        x = df[(df.cond == cond) & (df.method == method)].groupby("ratio")["follow"].mean().sort_index()
        ax.plot([0] + list(x.index * 100), [base] + list(x.values * 100), marker="o", lw=2.6, ms=7, label=label)
    ax.set_xticks([0, 50, 75, 90])
    ax.set_xlabel("Share of KV cache evicted (%)")
    ax.set_ylabel("Answers that match the passage (%)")
    ax.set_title(f"{NAMES[method]}: accuracy by condition")
    ax.legend(frameon=False, fontsize=11)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def report(csv_path, out_dir, extra=None, pairs=None):
    _style()
    os.makedirs(out_dir, exist_ok=True)
    df = load(csv_path)
    rates, gaps, stale, causes = rate_table(df), gap_table(df), stale_table(df), cause_table(df)
    memory, paired, confidence = memory_table(df), paired_table(df), confidence_table(df)
    position, reach = position_table(df), reach_table(df)
    rarity = rarity_table(df, pairs) if pairs else pd.DataFrame()
    tables = [("rates", rates), ("survival_gap", gaps), ("stale", stale), ("causes", causes), ("memory", memory),
              ("paired", paired), ("confidence", confidence), ("position", position), ("reach", reach)]
    if len(rarity):
        tables.append(("rarity", rarity))
    for name, t in tables:
        t.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    ratios = sorted(r for r in df.ratio.unique() if r > 0)
    mid = 0.75 if 0.75 in ratios else ratios[len(ratios) // 2]
    fig_stale(stale, os.path.join(out_dir, "fig_stale.png"))
    fig_gap(gaps, os.path.join(out_dir, "fig_gap_heatmap.png"))
    fig_survival(df, mid, os.path.join(out_dir, "fig_survival.png"))
    fig_layers(df, mid, os.path.join(out_dir, "fig_layers.png"))
    main = "snapkv_q" if "snapkv_q" in set(df.method) else methods_in(df)[-1]
    fig_conditions(df, main, os.path.join(out_dir, "fig_conditions.png"))
    base = df[(df.cond == "known_sub") & (df.method == "full")].set_index("item")["follow"]
    ex = df[(df.cond == "known_sub") & (df.method == main) & (df.ratio == mid) & df.stale]
    ex = ex[ex.item.map(lambda i: bool(base.get(i, False)))]
    ex.to_csv(os.path.join(out_dir, "stale_examples.csv"), index=False)
    layers = {m: [round(float(v), 4) for v in g] for m in ORDER if (g := layer_gap(df, m, mid)) is not None}
    counts = df[df.method == "full"].groupby("cond")["item"].nunique().to_dict()
    summary = dict(extra or {}, items=counts, mean_ctx_tokens=float(df.ctx_len.mean()), mid_ratio=mid,
                   stale=stale.round(4).to_dict("records"), survival_gap=gaps.round(4).to_dict("records"),
                   causes=causes.round(4).to_dict("records"), rates=rates.round(4).to_dict("records"),
                   memory=memory.round(4).to_dict("records"), rarity=rarity.round(4).to_dict("records"),
                   paired=paired.round(4).to_dict("records"), confidence=confidence.round(4).to_dict("records"),
                   position=position.round(4).to_dict("records"), reach=reach.round(4).to_dict("records"),
                   layer_gap=layers, examples=ex[["question", "sub_answer", "org_answer", "pred", "surv"]].head(6).to_dict("records"))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    return rates, gaps, stale, causes
