import random
import re
import string
from collections import namedtuple

PUNCT = set(string.punctuation)
ARTICLES = re.compile(r"\b(a|an|the)\b")
MARK = "<<CONTENT>>"
INSTR_DOCS = "Answer the question using the documents below. Reply with only the answer, in a few words.\n\n"
INSTR_BOOK = "Answer the question. Reply with only the answer, in a few words.\n\n"
REPEAT = "\n\nRepeat the documents above exactly."

Layout = namedtuple("Layout", "context tail answer window docs")


def norm(text):
    text = "".join(ch for ch in str(text).lower() if ch not in PUNCT)
    return " ".join(ARTICLES.sub(" ", text).split())


def has_answer(pred, answers):
    p = f" {norm(pred)} "
    return any(f" {a} " in p for a in map(norm, answers) if a)


def find_spans(text, answers):
    low = text.lower()
    spans = []
    for ans in answers:
        a = ans.strip().lower()
        if not a:
            continue
        i = low.find(a)
        while i >= 0:
            j = i + len(a)
            if (i == 0 or not low[i - 1].isalnum()) and (j == len(low) or not low[j].isalnum()):
                spans.append((i, j))
            i = low.find(a, i + 1)
    merged = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    return merged


def load_nqswap():
    from datasets import load_dataset
    ds = load_dataset("pminervini/NQ-Swap", split="dev")
    return [
        {"id": i, "question": r["question"], "org_context": r["org_context"], "sub_context": r["sub_context"],
         "org_answer": list(r["org_answer"]), "sub_answer": list(r["sub_answer"])}
        for i, r in enumerate(ds)
    ]


def _clash(a_set, b_set):
    return any(f" {a} " in f" {b} " or f" {b} " in f" {a} " for a in a_set for b in b_set)


def usable(rows):
    out = []
    for r in rows:
        org = {a for a in map(norm, r["org_answer"]) if a}
        sub = {a for a in map(norm, r["sub_answer"]) if a}
        if not org or not sub or _clash(org, sub):
            continue
        if not find_spans(r["org_context"], r["org_answer"]) or not find_spans(r["sub_context"], r["sub_answer"]):
            continue
        if find_spans(r["sub_context"], r["org_answer"]):
            continue
        out.append(r)
    return out


class Pool:
    def __init__(self, rows, count):
        self.texts = sorted({r["org_context"] for r in rows})
        self.lens = count(self.texts)
        self.normed = [f" {norm(t)} " for t in self.texts]

    def pick(self, row, budget, rng):
        bad = [f" {a} " for a in map(norm, row["org_answer"] + row["sub_answer"]) if a]
        order = list(range(len(self.texts)))
        rng.shuffle(order)
        out, used = [], 0
        for i in order:
            if used >= budget:
                break
            t = self.texts[i]
            if t in (row["org_context"], row["sub_context"]) or any(b in self.normed[i] for b in bad):
                continue
            out.append(t)
            used += self.lens[i] + 6
        return out


def plan_item(row, pool, prompts, ctx_tokens, seed):
    rng = random.Random(seed * 100003 + row["id"])
    budget = ctx_tokens - len(prompts.ids(row["org_context"]))
    distractors = pool.pick(row, budget, rng)
    slot = rng.randrange(len(distractors)) if distractors else 0
    return distractors, slot


def build_segments(gold, answers, distractors, slot):
    spans = find_spans(gold, answers)
    if not spans:
        return None
    docs = distractors[:slot] + [None] + distractors[slot:]
    segs, buf = [], ""
    for k, d in enumerate(docs):
        buf += ("\n\n" if k else "") + f"Document {k + 1}: "
        if d is not None:
            buf += d
            continue
        last = 0
        for s, e in spans:
            if s > last and gold[s - 1] == " ":
                s -= 1
            buf += gold[last:s]
            segs.append((buf, False))
            segs.append((gold[s:e], True))
            buf, last = "", e
        buf += gold[last:]
    segs.append((buf, False))
    return segs


def question_text(question):
    return f"Question: {question.strip().rstrip('?').strip()}?\nAnswer:"


class Prompts:
    def __init__(self, tok):
        self.tok = tok
        text = tok.apply_chat_template([{"role": "user", "content": MARK}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        self.head, self.tail = text.split(MARK)

    def ids(self, text):
        return list(self.tok(text, add_special_tokens=False)["input_ids"]) if text else []

    def closed_book(self, question):
        return self.head + INSTR_BOOK + question_text(question) + self.tail

    def layout(self, segs, question, query_aware):
        head = self.ids(self.head + INSTR_DOCS)
        docs, occ = [], []
        for text, is_answer in segs:
            t = self.ids(text)
            if is_answer and t:
                occ.append(list(range(len(head) + len(docs), len(head) + len(docs) + len(t))))
            docs += t
        q = self.ids("\n\n" + question_text(question))
        tail = self.ids(self.tail)
        if query_aware:
            return Layout(head + docs + q, tail, occ, len(q), docs)
        return Layout(head + docs, q + tail, occ, 0, docs)

    def reconstruction(self, layout):
        prompt = self.ids(REPEAT) + self.ids(self.tail)
        return prompt + layout.docs, len(prompt)


def name_pairs(known, rows, limit):
    by_org = {}
    for r in rows:
        for a in {norm(x) for x in r["org_answer"]} - {""}:
            by_org.setdefault(a, []).append(r)
    pairs, used = [], set()
    for a in known:
        names = {norm(x) for x in a["sub_answer"]} - {""}
        partners = sorted({b["id"]: b for n in names for b in by_org.get(n, [])
                           if b["question"] != a["question"] and b["question"] not in used}.values(), key=lambda b: b["id"])
        if partners:
            pairs.append((a["id"], partners[0]["id"]))
            used.add(partners[0]["question"])
        if len(pairs) >= limit:
            break
    return pairs


def work_list(known, unknown):
    jobs = []
    for i in range(max(len(known), len(unknown))):
        if i < len(known):
            jobs += [(known[i]["id"], "known_org"), (known[i]["id"], "known_sub")]
        if i < len(unknown):
            jobs.append((unknown[i]["id"], "unknown_org"))
    return jobs
