import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    name: str
    model: str
    ctx_tokens: int = 4096
    n_screen: int = 1000
    n_known: int = 150
    n_unknown: int = 60
    methods: tuple = ("random", "streaming", "knorm", "snapkv", "snapkv_q", "kvzip", "ccs")
    ratios: tuple = (0.5, 0.75, 0.9)
    window: int = 64
    kernel: int = 5
    n_sink: int = 4
    chunk: int = 128
    max_new_tokens: int = 20
    max_passage_tokens: int = 800
    rarity_pairs: int = 0
    screen_from: str = ""
    seed: int = 0

    @classmethod
    def load(cls, path):
        with open(path) as f:
            raw = json.load(f)
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
