import json
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "results")
RUNS = {"llama31_8b_4k": "Llama 3.1 8B, 4k tokens", "llama31_8b_16k": "Llama 3.1 8B, 16k tokens", "qwen3_8b_4k": "Qwen3-8B, 4k tokens"}
NAMES = {"full": "No eviction", "random": "Random", "streaming": "StreamingLLM", "knorm": "Key norm",
         "snapkv": "SnapKV", "snapkv_q": "SnapKV + question", "kvzip": "KVzip", "ccs": "Counter-causal"}
ORDER = ["random", "streaming", "knorm", "snapkv", "snapkv_q", "kvzip", "ccs"]
COLORS = {"snapkv": "#257de0", "snapkv_q": "#f47230", "kvzip": "#00b894", "knorm": "#f2a600",
          "streaming": "#ee7fac", "random": "#008a17", "ccs": "#6a4ce2"}
MARKERS = {"snapkv": "o", "snapkv_q": "s", "kvzip": "D", "knorm": "^", "streaming": "v", "random": "X", "ccs": "P"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def load_runs():
    runs = {}
    for name in RUNS:
        path = os.path.join(RESULTS, name, "report", "summary.json")
        if os.path.exists(path):
            runs[name] = json.load(open(path))
    return runs


def rows(summary, key, **match):
    return [r for r in summary.get(key, []) if all(r.get(k) == v for k, v in match.items())]


def one(summary, key, **match):
    found = rows(summary, key, **match)
    return found[0] if found else None


def fixed(x, digits=0):
    # halves round up, as readers expect
    d = Decimal(repr(round(x, 6))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return abs(d) if d == 0 else d


def pct(x, digits=0):
    return f"{fixed(100 * x, digits)}"


def signed(x, digits=0):
    return f"${fixed(x, digits):+}$"


def interval(lo, hi, digits=0):
    return f"[{signed(lo, digits)}, {signed(hi, digits)}]"


def fig_stale(runs, path):
    names = list(runs)
    fig, axes = plt.subplots(1, len(names), figsize=(5.5, 1.95), sharey=True)
    axes = np.atleast_1d(axes)
    top = 0
    for ax, name in zip(axes, names):
        s = runs[name]
        base = one(s, "stale", method="full")
        for m in [m for m in ORDER if m != "random"]:
            pts = sorted(rows(s, "stale", method=m), key=lambda r: r["ratio"])
            if not pts:
                continue
            xs = [0] + [100 * r["ratio"] for r in pts]
            ys = [100 * base["stale"]] + [100 * r["stale"] for r in pts]
            lo = [100 * base["lo"]] + [100 * r["lo"] for r in pts]
            hi = [100 * base["hi"]] + [100 * r["hi"] for r in pts]
            top = max(top, max(hi))
            ax.fill_between(xs, lo, hi, color=COLORS[m], alpha=0.10, lw=0)
            ax.plot(xs, ys, color=COLORS[m], lw=1.4, marker=MARKERS[m], ms=3.6, mec="white", mew=0.5,
                    ls="--" if m == "streaming" else "-", label=NAMES[m])
        ax.set_title(RUNS[name], color=INK)
        ax.set_xticks([0, 50, 75, 90], ["0", "50", "75", "90"])
        ax.set_xlabel("Cache evicted (%)")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Stale answers (%)")
    axes[0].set_ylim(0, 5 * np.ceil(top / 5) + 2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.13),
               handlelength=2.0, columnspacing=1.0)
    fig.savefig(path)
    plt.close(fig)


def fig_gap(runs, path):
    names = list(runs)
    fig, axes = plt.subplots(1, len(names), figsize=(5.5, 2.25), sharey=True)
    axes = np.atleast_1d(axes)
    ratios = [0.5, 0.75, 0.9]
    shapes = {0.5: "o", 0.75: "s", 0.9: "D"}
    shades = {0.5: "#9ec5f0", 0.75: "#257de0", 0.9: "#0b3d7a"}
    ylab = [NAMES[m] for m in ORDER]
    lim = 0
    for ax, name in zip(axes, names):
        s = runs[name]
        for i, m in enumerate(ORDER):
            for j, r in enumerate(ratios):
                g = one(s, "survival_gap", method=m, ratio=r)
                if g is None:
                    continue
                y = i + (j - 1) * 0.24
                lim = max(lim, abs(100 * g["lo"]), abs(100 * g["hi"]))
                sig = g["lo"] > 0 or g["hi"] < 0
                ax.plot([100 * g["lo"], 100 * g["hi"]], [y, y], color=shades[r], lw=1.1, solid_capstyle="round")
                ax.plot(100 * g["gap"], y, marker=shapes[r], ms=3.6, color=shades[r], mec="white" if not sig else INK,
                        mew=0.5 if not sig else 0.8, ls="none", label=f"{int(100 * r)}% evicted" if i == 0 else None)
        ax.axvline(0, color=MUTED, lw=0.7, zorder=0)
        ax.set_title(RUNS[name], color=INK)
        ax.set_xlabel("Survival gap (pts)")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    for ax in axes:
        ax.set_xlim(-np.ceil(lim + 0.5), np.ceil(lim + 0.5))
    axes[0].set_yticks(range(len(ORDER)), ylab)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.1))
    fig.savefig(path)
    plt.close(fig)


def fig_memory(runs, path, ratio=0.75):
    names = list(runs)
    methods = ["knorm", "snapkv", "kvzip", "ccs", "streaming"]
    fig, axes = plt.subplots(1, len(names), figsize=(5.5, 1.75), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        s = runs[name]
        for i, m in enumerate(methods):
            r = one(s, "memory", method=m, ratio=ratio, answer="evicted")
            if r is None or r["n_known"] < 3 or r["n_unknown"] < 3:
                continue
            k, u = 100 * r["acc_known"], 100 * r["acc_unknown"]
            ax.plot([u, k], [i, i], color=GRID, lw=2.4, solid_capstyle="round", zorder=1)
            ax.plot(u, i, "o", ms=4.2, color="#9a9a9a", mec="white", mew=0.5, zorder=2, label="No memory" if i == 0 else None)
            ax.plot(k, i, "o", ms=4.2, color=COLORS["snapkv"], mec="white", mew=0.5, zorder=3, label="Agrees with memory" if i == 0 else None)
        ax.set_title(RUNS[name], color=INK)
        ax.set_xlim(-3, 103)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(methods)), [NAMES[m] for m in methods])
    axes[0].invert_yaxis()
    fig.supxlabel(f"Accuracy among answers evicted at {int(100 * ratio)}% (%)", fontsize=8, y=-0.04)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.12))
    fig.savefig(path)
    plt.close(fig)


def fig_layers(runs, path, name="llama31_8b_4k"):
    s = runs.get(name)
    if not s or not s.get("layer_gap"):
        return False
    fig, ax = plt.subplots(figsize=(5.5, 1.6))
    for m in ["knorm", "snapkv", "snapkv_q", "kvzip", "ccs"]:
        g = s["layer_gap"].get(m)
        if g:
            ax.plot(range(len(g)), 100 * np.array(g), color=COLORS[m], lw=1.2, marker=MARKERS[m], ms=2.6,
                    mec="white", mew=0.4, label=NAMES[m])
    ax.axhline(0, color=MUTED, lw=0.7, zorder=0)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Gap (pts)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_reach(runs, path, name="llama31_8b_4k"):
    s = runs.get(name)
    if not s or not s.get("reach"):
        return False
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    labels = ["0--25", "25--50", "50--100"]
    for m in ["snapkv", "kvzip", "knorm", "streaming", "ccs", "snapkv_q"]:
        acc = {p["bin"]: 100 * p["acc"] for p in rows(s, "reach", method=m) if p["n"] >= 5}
        if not acc:
            continue
        ax.plot(range(3), [acc.get(b, np.nan) for b in range(3)], color=COLORS[m], lw=1.4, marker=MARKERS[m],
                ms=3.6, mec="white", mew=0.5, ls="--" if m == "streaming" else "-", label=NAMES[m])
    ax.set_xticks(range(3), [l.replace("--", "–") for l in labels])
    ax.set_xlabel("Layer and head caches holding the answer (%)")
    ax.set_ylabel("Accuracy, no memory (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(path)
    plt.close(fig)
    return True


def table_main(runs, path):
    names = list(runs)
    cols = "l" + "rr" * len(names)
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{RUNS[n].split(',')[0]}, {RUNS[n].split(', ')[1].split()[0]}}}" for n in names)
    rule = "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(names)))
    sub = " & ".join(["75\\% & 90\\%"] * len(names))
    lines = [rf"\begin{{tabular}}{{{cols}}}", r"\toprule", rf" & {head} \\", rule, rf"Rule & {sub} \\", r"\midrule"]
    base = " & ".join(f"\\multicolumn{{2}}{{c}}{{{pct(one(runs[n], 'stale', method='full')['stale'])}}}" for n in names)
    lines.append(rf"No eviction & {base} \\")
    for m in ORDER:
        cells = []
        for n in names:
            for r in (0.75, 0.9):
                x = one(runs[n], "stale", method=m, ratio=r)
                cells.append(pct(x["stale"]) if x else "--")
        lines.append(rf"{NAMES[m]} & {' & '.join(cells)} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def table_accuracy(runs, path, name="llama31_8b_4k"):
    s = runs[name]
    conds = [("known_org", "Agrees"), ("known_sub", "Contradicts"), ("unknown_org", "No memory")]
    lines = [r"\begin{tabular}{l" + "rrr" * len(conds) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{c}}}" for _, c in conds) + r" \\",
             "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(conds))),
             "Rule & " + " & ".join(["50 & 75 & 90"] * len(conds)) + r" \\", r"\midrule"]
    full = []
    for c, _ in conds:
        x = one(s, "rates", cond=c, method="full")
        full.append(rf"\multicolumn{{3}}{{c}}{{{pct(x['follow'])}}}")
    lines.append("No eviction & " + " & ".join(full) + r" \\")
    for m in ORDER:
        cells = []
        for c, _ in conds:
            for r in (0.5, 0.75, 0.9):
                x = one(s, "rates", cond=c, method=m, ratio=r)
                cells.append(pct(x["follow"]) if x else "--")
        lines.append(rf"{NAMES[m]} & {' & '.join(cells)} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def table_causes(runs, path, name="llama31_8b_4k"):
    s = runs[name]
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Rule & Evicted & Stale & Fact evicted & $P(\text{stale}\mid\text{evicted})$ & $P(\text{stale}\mid\text{kept})$ \\",
             r"\midrule"]
    for r in (0.5, 0.75, 0.9):
        for m in ["streaming", "knorm", "snapkv", "snapkv_q", "kvzip", "ccs"]:
            x = one(s, "causes", method=m, ratio=r)
            if not x:
                continue
            share = f"{x['stale_evicted']}/{x['stale_n']}" if x["stale_n"] else "0/0"
            pe = "--" if x["p_stale_if_evicted"] is None or np.isnan(x["p_stale_if_evicted"]) else pct(x["p_stale_if_evicted"])
            pk = "--" if x["p_stale_if_kept"] is None or np.isnan(x["p_stale_if_kept"]) else pct(x["p_stale_if_kept"])
            lines.append(rf"{NAMES[m]} & {int(100 * r)}\% & {x['stale_n']} & {share} & {pe} & {pk} \\")
        if r != 0.9:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def table_paired(runs, path, name="llama31_8b_4k", ratio=0.75):
    s = runs[name]
    if not s.get("paired"):
        return False
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{Accuracy (\%)} & \multicolumn{3}{c}{Confidence (\%)} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Rule & Agrees & Contradicts & Gap [95\% CI] & Agrees & Contradicts & Gap [95\% CI] \\", r"\midrule"]
    for m in ["full"] + ORDER:
        x = one(s, "paired", method=m, ratio=0.0 if m == "full" else ratio)
        if not x:
            continue
        lines.append(rf"{NAMES[m]} & {pct(x['acc_org'])} & {pct(x['acc_sub'])} & "
                     rf"{signed(100 * x['acc_diff'])} {interval(100 * x['acc_lo'], 100 * x['acc_hi'])} & "
                     rf"{pct(x['conf_org'])} & {pct(x['conf_sub'])} & "
                     rf"{signed(100 * x['conf_diff'])} {interval(100 * x['conf_lo'], 100 * x['conf_hi'])} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")
    return True


def table_position(runs, path, name="llama31_8b_4k", ratio=0.75):
    s = runs[name]
    if not s.get("position"):
        return False
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{Answer survival (\%)} & \multicolumn{3}{c}{Stale answers (\%)} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Rule & Early & Middle & Late & Early & Middle & Late \\", r"\midrule"]
    for m in ORDER:
        parts = [one(s, "position", method=m, ratio=ratio, part=p) for p in range(3)]
        if not all(parts):
            continue
        surv = [pct(x["surv"]) for x in parts]
        stale = ["--" if x["stale"] is None or np.isnan(x["stale"]) else pct(x["stale"]) for x in parts]
        lines.append(rf"{NAMES[m]} & {' & '.join(surv)} & {' & '.join(stale)} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")
    return True


def table_rarity(runs, path, name="llama31_8b_4k"):
    s = runs[name]
    if not s.get("rarity"):
        open(path, "w").write("\\emph{No name-matched pairs in this run yet.}\n")
        return False
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Rule & Evicted & Name is right & Name is wrong & Gap [95\% CI] \\", r"\midrule"]
    for m in ORDER:
        for r in (0.5, 0.75, 0.9):
            x = one(s, "rarity", method=m, ratio=r)
            if not x:
                continue
            lines.append(rf"{NAMES[m] if r == 0.5 else ''} & {int(100 * r)}\% & {pct(x['surv_right'], 1)} & {pct(x['surv_wrong'], 1)} & "
                         rf"{signed(100 * x['gap'], 1)} {interval(100 * x['lo'], 100 * x['hi'], 1)} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")
    return True


def table_runs(runs, path):
    short = {"llama31_8b_4k": "Llama, 4k", "llama31_8b_16k": "Llama, 16k", "qwen3_8b_4k": "Qwen, 4k"}
    lines = [r"\begin{tabular}{l" + "r" * len(runs) + "}", r"\toprule", " & " + " & ".join(short[n] for n in runs) + r" \\", r"\midrule"]
    def row(label, f):
        lines.append(label + " & " + " & ".join(f(runs[n]) for n in runs) + r" \\")
    row("GPU", lambda s: s.get("gpu", "--").replace("NVIDIA ", "").replace("-SXM4", ""))
    row("Mean context (tokens)", lambda s: f"{s['mean_ctx_tokens']:,.0f}")
    row("Known in closed-book screen", lambda s: f"{pct(s['known_rate'], 1)}\\%" if "known_rate" in s else "--")
    row("Known / unknown questions", lambda s: f"{s.get('n_known', '--')} / {s.get('n_unknown', '--')}")
    row("Rarity pairs", lambda s: str(s.get("n_pairs", 0)))
    row("Passages run", lambda s: f"{sum(s.get('items', {}).values()):,}")
    row("Runtime (min)", lambda s: f"{s.get('minutes', 0):.0f}")
    row("Attention rebuild error", lambda s: f"{s['checks']['attention_rebuild_error']:.4f}" if "checks" in s else "--")
    row("Full cache matches generate()", lambda s: "yes" if s.get("checks", {}).get("split_decoding_matches_generate") else "no")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def numbers(runs, path):
    out = {}
    tag = {"llama31_8b_4k": "LlamaFour", "llama31_8b_16k": "LlamaSixteen", "qwen3_8b_4k": "QwenFour"}
    for name, s in runs.items():
        t = tag[name]
        if "n_known" in s:
            out[f"{t}Known"] = str(s["n_known"])
            out[f"{t}Unknown"] = str(s["n_unknown"])
            out[f"{t}KnownRate"] = f"{pct(s['known_rate'])}\\%"
        out[f"{t}Ctx"] = f"{s['mean_ctx_tokens']:,.0f}"
        out[f"{t}Passages"] = f"{sum(s.get('items', {}).values()):,}"
        out[f"{t}Answers"] = f"{int(s.get('n_answers', 0)):,}"
        out[f"{t}Minutes"] = f"{s.get('minutes', 0):.0f}"
        out[f"{t}AttnErr"] = f"{s['checks']['attention_rebuild_error']:.3f}" if "checks" in s else "--"
        out[f"{t}StaleFull"] = pct(one(s, "stale", method="full")["stale"]) + "\\%"
        gaps = s["survival_gap"]
        sig = [g for g in gaps if g["lo"] > 0 or g["hi"] < 0]
        out[f"{t}GapSig"] = str(len(sig))
        out[f"{t}GapTotal"] = str(len(gaps))
        out[f"{t}GapMaxAbs"] = f"{fixed(max(abs(100 * g['gap']) for g in gaps), 1)}"
        for m in ORDER:
            mm = {"random": "Random", "streaming": "Streaming", "knorm": "Knorm", "snapkv": "Snap", "snapkv_q": "SnapQ", "kvzip": "Kvzip", "ccs": "Ccs"}[m]
            for r in (0.5, 0.75, 0.9):
                rr = {0.5: "Fifty", 0.75: "SeventyFive", 0.9: "Ninety"}[r]
                x = one(s, "stale", method=m, ratio=r)
                if x:
                    out[f"{t}Stale{mm}{rr}"] = pct(x["stale"]) + "\\%"
                g = one(s, "survival_gap", method=m, ratio=r)
                if g:
                    out[f"{t}Gap{mm}{rr}"] = signed(100 * g["gap"], 1)
                    out[f"{t}GapCI{mm}{rr}"] = interval(100 * g["lo"], 100 * g["hi"], 1)
                mem = one(s, "memory", method=m, ratio=r, answer="evicted")
                if mem and mem["n_known"] and mem["n_unknown"]:
                    out[f"{t}MemKnown{mm}{rr}"] = pct(mem["acc_known"]) + "\\%"
                    out[f"{t}MemUnknown{mm}{rr}"] = pct(mem["acc_unknown"]) + "\\%"
                c = one(s, "causes", method=m, ratio=r)
                if c and c["stale_n"]:
                    out[f"{t}CauseShare{mm}{rr}"] = pct(c["stale_evicted"] / c["stale_n"]) + "\\%"
                    if c["p_stale_if_evicted"] is not None and not np.isnan(c["p_stale_if_evicted"]):
                        out[f"{t}PStaleEvicted{mm}{rr}"] = pct(c["p_stale_if_evicted"]) + "\\%"
                    if c["p_stale_if_kept"] is not None and not np.isnan(c["p_stale_if_kept"]):
                        out[f"{t}PStaleKept{mm}{rr}"] = pct(c["p_stale_if_kept"]) + "\\%"
        for r in (0.5, 0.75, 0.9):
            rr = {0.5: "Fifty", 0.75: "SeventyFive", 0.9: "Ninety"}[r]
            cs = [c for c in rows(s, "causes", ratio=r) if c["method"] != "random"]
            n, ev = sum(c["stale_n"] for c in cs), sum(c["stale_evicted"] for c in cs)
            if n:
                out[f"{t}CauseShareAll{rr}"] = pct(ev / n) + "\\%"
        for m in ["full"] + ORDER:
            mm = {"full": "Full", "random": "Random", "streaming": "Streaming", "knorm": "Knorm", "snapkv": "Snap",
                  "snapkv_q": "SnapQ", "kvzip": "Kvzip", "ccs": "Ccs"}[m]
            for r in ((0.0,) if m == "full" else (0.5, 0.75, 0.9)):
                rr = {0.0: "", 0.5: "Fifty", 0.75: "SeventyFive", 0.9: "Ninety"}[r]
                c = one(s, "confidence", method=m, ratio=r)
                if c and c["n_stale"] and c["n_follow"]:
                    out[f"{t}ConfStale{mm}{rr}"] = pct(c["conf_stale"]) + "\\%"
                    out[f"{t}ConfFollow{mm}{rr}"] = pct(c["conf_follow"]) + "\\%"
                    out[f"{t}ConfGapCI{mm}{rr}"] = interval(100 * c["lo"], 100 * c["hi"])
        rar = s.get("rarity") or []
        if rar:
            out[f"{t}RaritySig"] = str(sum(1 for x in rar if x["lo"] > 0 or x["hi"] < 0))
            out[f"{t}RarityTotal"] = str(len(rar))
            out[f"{t}RarityPairs"] = str(rar[0]["n_pairs"])
            out[f"{t}RarityRun"] = str(s.get("n_pairs", 0))
    used = set(re.findall(r"\\((?:LlamaFour|LlamaSixteen|QwenFour)[A-Za-z]+)", open(os.path.join(HERE, "main.tex")).read()))
    missing = sorted(used - set(out))
    if missing:
        print("missing numbers:", " ".join(missing))
    with open(path, "w") as f:
        for k, v in sorted(out.items()):
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
        for k in missing:
            f.write(f"\\newcommand{{\\{k}}}{{\\textbf{{??}}}}\n")
    return out


def main():
    runs = load_runs()
    if not runs:
        sys.exit("No run summaries found under results/*/report/summary.json")
    for name, s in runs.items():
        s["n_answers"] = sum(r["n"] for r in s.get("rates", []))
    figs = os.path.join(HERE, "figures")
    tables = os.path.join(HERE, "tables")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(tables, exist_ok=True)
    fig_stale(runs, os.path.join(figs, "stale.pdf"))
    fig_gap(runs, os.path.join(figs, "gap.pdf"))
    fig_memory(runs, os.path.join(figs, "memory.pdf"))
    fig_layers(runs, os.path.join(figs, "layers.pdf"))
    fig_reach(runs, os.path.join(figs, "reach.pdf"))
    table_main(runs, os.path.join(tables, "stale.tex"))
    table_accuracy(runs, os.path.join(tables, "accuracy.tex"))
    table_causes(runs, os.path.join(tables, "causes.tex"))
    table_rarity(runs, os.path.join(tables, "rarity.tex"))
    table_paired(runs, os.path.join(tables, "paired.tex"))
    table_position(runs, os.path.join(tables, "position.tex"))
    table_runs(runs, os.path.join(tables, "runs.tex"))
    out = numbers(runs, os.path.join(HERE, "numbers.tex"))
    print(f"{len(runs)} runs, {len(out)} numbers")


if __name__ == "__main__":
    main()
