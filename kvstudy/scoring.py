import torch
import torch.nn.functional as F


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def queries(model, li, h, start):
    attn = model.model.layers[li].self_attn
    n_heads = model.config.num_attention_heads
    head_dim = getattr(attn, "head_dim", model.config.hidden_size // n_heads)
    w = h.shape[1]
    q = attn.q_proj(h).view(1, w, n_heads, head_dim)
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    q = q.transpose(1, 2)
    rotary = getattr(model.model, "rotary_emb", None) or attn.rotary_emb
    cos, sin = rotary(h, torch.arange(start, start + w, device=h.device).unsqueeze(0))
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos + rotate_half(q) * sin


def expand(model, keys):
    return keys.float().repeat_interleave(model.config.num_attention_heads // keys.shape[1], dim=1)


def attention(model, li, h, keys, start):
    q = queries(model, li, h, start).float()
    scale = getattr(model.model.layers[li].self_attn, "scaling", q.shape[-1] ** -0.5)
    logits = torch.matmul(q, keys.transpose(2, 3)).mul_(scale)
    rows = torch.arange(logits.shape[-2], device=logits.device).unsqueeze(1) + start
    future = torch.arange(logits.shape[-1], device=logits.device).unsqueeze(0) > rows
    return logits.masked_fill_(future, float("-inf")).softmax(dim=-1)


def snapkv(model, li, h, keys, kernel):
    L, n_kv, w = keys.shape[2], keys.shape[1], h.shape[1]
    p = attention(model, li, h, expand(model, keys), L - w)[..., : L - w].mean(dim=2)
    p = F.avg_pool1d(p, kernel_size=kernel, padding=kernel // 2, stride=1)
    p = p.view(1, n_kv, -1, L - w).mean(dim=2)
    return F.pad(p, (0, w), value=p.max().item() + 1.0)


def kvzip(model, li, h, keys, L, start, chunk):
    k = expand(model, keys)
    best = torch.zeros(1, k.shape[1], L, device=k.device)
    for s in range(0, h.shape[1], chunk):
        e = min(s + chunk, h.shape[1])
        p = attention(model, li, h[:, s:e], k[:, :, : start + e], start + s)
        best = torch.maximum(best, p[..., :L].amax(dim=2))
    return best.view(1, keys.shape[1], -1, L).amax(dim=2)


def simple(method, keys, seed, n_sink):
    n_kv, L = keys.shape[1], keys.shape[2]
    if method == "random":
        g = torch.Generator(device="cpu").manual_seed(seed)
        return torch.rand((1, n_kv, L), generator=g).to(keys.device)
    if method == "knorm":
        return -keys.float().norm(dim=-1)
    if method == "streaming":
        s = torch.arange(L, device=keys.device, dtype=torch.float32).repeat(1, n_kv, 1)
        s[..., :n_sink] = L + 1.0
        return s
    raise ValueError(f"unknown method {method}")
