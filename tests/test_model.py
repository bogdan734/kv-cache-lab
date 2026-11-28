from pathlib import Path

import pytest
import torch
from huggingface_hub import snapshot_download

from kvlab.generate import cached, naive
from kvlab.model import Llama

MODEL = "HuggingFaceTB/SmolLM2-135M"
DEVICE = "cpu"  # exact comparisons are run on CPU in fp32


@pytest.fixture(scope="module")
def path():
    return Path(snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"]))


@pytest.fixture(scope="module")
def ours(path):
    return Llama.from_hf(path, DEVICE)


@pytest.fixture(scope="module")
def prompts(path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    texts = ["The capital of France is", "def fibonacci(n):", "Once upon a time, in a small village by the sea,"]
    return [tok(t)["input_ids"] for t in texts]


def test_logits_match_transformers(path, ours, prompts):
    from transformers import AutoModelForCausalLM

    theirs = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    ids = torch.tensor([prompts[2]])
    keep = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        expected = theirs(ids).logits
        got = ours(ids, torch.arange(ids.shape[1])[None], keep)
    assert (got - expected).abs().max().item() < 1e-3


def test_cached_decoding_gives_the_same_tokens_as_naive(ours, prompts):
    assert cached(ours, [prompts[0]], 12) == [naive(ours, prompts[0], 12)]


def test_a_left_padded_batch_gives_the_same_tokens_as_one_prompt_at_a_time(ours, prompts):
    one_by_one = [cached(ours, [p], 12)[0] for p in prompts]
    assert cached(ours, prompts, 12) == one_by_one


def test_padding_leaves_no_nans_in_the_cache(ours, prompts):
    from kvlab.model import KVCache

    width = max(len(p) for p in prompts)
    ids = torch.tensor([[0] * (width - len(p)) + p for p in prompts])
    keep = ids != -1
    keep[0, : width - len(prompts[0])] = False
    cache = KVCache(ours.config, len(prompts), width, DEVICE, torch.float32)
    with torch.no_grad():
        ours(ids, (keep.cumsum(1) - 1).clamp(min=0), keep, cache)
    assert not torch.isnan(cache.k).any() and not torch.isnan(cache.v).any()


def test_half_precision_runs_and_keeps_its_dtype(path, prompts):
    half = Llama.from_hf(path, DEVICE, torch.bfloat16)
    ids = torch.tensor([prompts[0]])
    with torch.no_grad():
        logits = half(ids, torch.arange(ids.shape[1])[None], torch.ones_like(ids, dtype=torch.bool))
    assert logits.dtype == torch.bfloat16
