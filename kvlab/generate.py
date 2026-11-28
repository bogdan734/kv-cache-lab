import torch

from kvlab.model import KVCache, Llama


@torch.no_grad()
def naive(model: Llama, prompt: list[int], new: int) -> list[int]:
    """Greedy decoding that runs the whole sequence through the model for every new token."""
    seq = list(prompt)
    device = model.embed.weight.device
    for _ in range(new):
        ids = torch.tensor([seq], device=device)
        positions = torch.arange(len(seq), device=device)[None]
        keep = torch.ones(1, len(seq), dtype=torch.bool, device=device)
        seq.append(int(model(ids, positions, keep)[0, -1].argmax()))
    return seq[len(prompt) :]


@torch.no_grad()
def cached(model: Llama, prompts: list[list[int]], new: int, pad_id: int = 0) -> list[list[int]]:
    """Greedy decoding of a batch with one KV cache: the prompts are left-padded and prefilled in one
    forward pass, then every step feeds one token per sequence and reads the earlier keys and values
    from the cache."""
    device, dtype = model.embed.weight.device, model.embed.weight.dtype
    width = max(len(p) for p in prompts)
    ids = torch.tensor([[pad_id] * (width - len(p)) + p for p in prompts], device=device)
    keep = torch.tensor([[False] * (width - len(p)) + [True] * len(p) for p in prompts], device=device)
    positions = (keep.cumsum(1) - 1).clamp(min=0)
    cache = KVCache(model.config, len(prompts), width + new, device, dtype)
    logits = model(ids, positions, keep, cache)
    out = [logits[:, -1].argmax(-1)]
    last = positions[:, -1:]
    for _ in range(new - 1):
        last = last + 1
        keep = torch.cat([keep, torch.ones(len(prompts), 1, dtype=torch.bool, device=device)], 1)
        logits = model(out[-1][:, None], last, keep, cache)
        out.append(logits[:, -1].argmax(-1))
    return torch.stack(out, 1).tolist()
