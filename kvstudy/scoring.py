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


def counter_causal(model, ids, kv, chunk=1024):
    x = torch.tensor([ids], device=model.device)
    L = len(ids)
    pos = torch.arange(L, device=model.device)
    hidden = model.model.embed_tokens(x)
    for li, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        q = queries(model, li, layer.input_layernorm(hidden), 0)
        k, v = kv[li]
        group = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
        scale = getattr(attn, "scaling", q.shape[-1] ** -0.5)
        out = torch.empty_like(q)
        for s in range(0, L, chunk):
            e = min(s + chunk, L)
            later = pos.unsqueeze(0) > pos[s:e].unsqueeze(1)
            o = F.scaled_dot_product_attention(q[:, :, s:e], k, v, attn_mask=later, scale=scale)
            out[:, :, s:e] = torch.nan_to_num(o, nan=0.0)
        hidden = hidden + attn.o_proj(out.transpose(1, 2).reshape(1, L, -1))
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    final = model.model.norm(hidden)[0]
    logit = (final * model.lm_head.weight[x[0]]).sum(dim=-1).float()
    return -logit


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
