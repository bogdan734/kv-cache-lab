import argparse
import json
import statistics
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from kvlab.generate import cached
from kvlab.model import KVCache, Llama

MODEL = "HuggingFaceTB/SmolLM2-135M"
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16
LENGTHS = (64, 128, 256, 512, 1024, 2048)
BATCHES = (1, 2, 4, 8, 16, 32, 64)
PROMPT, NEW = 64, 128
SURFACE, INK, MUTED, GRID = "#0D0A1A", "#F5EFE6", "#A39FCB", "#221B45"
OURS, NAIVE, HF = "#0891B2", "#B08A30", "#8B5CF6"


def _sync():
    if DEVICE == "mps":
        torch.mps.synchronize()
    elif DEVICE == "cuda":
        torch.cuda.synchronize()


def _timed(fn, repeats: int = 5) -> float:
    """Median seconds per call after one warm-up; the median ignores a repeat slowed by another process."""
    fn()
    _sync()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        _sync()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


@torch.no_grad()
def step_latency(model: Llama) -> dict[str, list[float]]:
    """Milliseconds to produce one more token at each context length: without a cache the model reruns
    the whole context, with a cache it runs one position."""
    return {
        "no cache": [1000 * _naive_step(model, length) for length in LENGTHS],
        "KV cache": [1000 * _cached_step(model, length) for length in LENGTHS],
    }


@torch.no_grad()
def throughput(model: Llama, path: Path) -> dict[str, list[float]]:
    """Generated tokens per second for batches of PROMPT-token prompts and NEW new tokens each,
    ours against transformers' own generate with its KV cache."""
    from transformers import AutoModelForCausalLM

    theirs = AutoModelForCausalLM.from_pretrained(path, dtype=DTYPE).to(DEVICE).eval()
    result = {"ours": [], "transformers": []}
    for batch in BATCHES:
        prompts = torch.randint(100, 40_000, (batch, PROMPT)).tolist()
        result["ours"].append(batch * NEW / _timed(partial(cached, model, prompts, NEW)))
        ids = torch.tensor(prompts, device=DEVICE)
        generate = partial(
            theirs.generate,
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=NEW,
            min_new_tokens=NEW,
            do_sample=False,
            pad_token_id=0,
        )
        result["transformers"].append(batch * NEW / _timed(generate))
    return result


def _naive_step(model: Llama, length: int) -> float:
    ids = torch.randint(100, 40_000, (1, length), device=DEVICE)
    keep = torch.ones(1, length, dtype=torch.bool, device=DEVICE)
    return _timed(partial(model, ids, torch.arange(length, device=DEVICE)[None], keep))


def _cached_step(model: Llama, length: int) -> float:
    ids = torch.randint(100, 40_000, (1, length), device=DEVICE)
    keep = torch.ones(1, length + 1, dtype=torch.bool, device=DEVICE)
    positions = torch.arange(length, device=DEVICE)[None]
    cache = KVCache(model.config, 1, length + 1, DEVICE, DTYPE)
    model(ids, positions, keep[:, :length], cache)

    def one_step():
        cache.length = length  # rewind, so every timed step decodes position `length`
        model(ids[:, -1:], positions[:, -1:] + 1, keep, cache)

    return _timed(one_step)


def figure(latency: dict, tput: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.9), dpi=200, facecolor=SURFACE)
    left.plot(LENGTHS, latency["no cache"], color=NAIVE, marker="o", linewidth=2, label="no cache: rerun the context")
    left.plot(LENGTHS, latency["KV cache"], color=OURS, marker="o", linewidth=2, label="KV cache: one position")
    left.set_xscale("log", base=2)
    left.set_xticks(LENGTHS, [str(n) for n in LENGTHS])
    left.set_xlabel("tokens already in context", color=MUTED)
    left.set_ylabel("ms for the next token", color=MUTED)
    left.set_title("Cost of one more token", color=INK, fontsize=9)
    right.plot(BATCHES, tput["ours"], color=OURS, marker="o", linewidth=2, label="this repo")
    right.plot(BATCHES, tput["transformers"], color=HF, marker="o", linewidth=2, label="transformers generate")
    right.set_xscale("log", base=2)
    right.set_xticks(BATCHES, [str(n) for n in BATCHES])
    right.set_xlabel("sequences decoded together", color=MUTED)
    right.set_ylabel("generated tokens per second", color=MUTED)
    right.set_title("Throughput with a KV cache", color=INK, fontsize=9)
    for ax in (left, right):
        ax.set_facecolor(SURFACE)
        ax.minorticks_off()
        ax.tick_params(colors=MUTED, length=0, labelsize=8)
        ax.grid(color=GRID, linewidth=0.8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.legend(frameon=False, labelcolor=INK, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(prog="python -m kvlab.bench", description="Measure latency and throughput.").parse_args(
        argv
    )
    path = Path(snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"]))
    model = Llama.from_hf(path, DEVICE, DTYPE)
    result = {
        "device": DEVICE,
        "dtype": str(DTYPE),
        "latency_ms": step_latency(model),
        "tokens_per_s": throughput(model, path),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/bench.json").write_text(json.dumps(result, indent=2))
    figure(result["latency_ms"], result["tokens_per_s"], Path("assets/bench.png"))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
