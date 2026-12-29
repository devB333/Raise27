"""Shared fixtures: a tiny randomly initialized Qwen2 model and a byte-level tokenizer.

Nothing here touches the network, and everything runs on CPU.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROMPT_FORMAT = {
    "instructions": "",
    "document": "Document: {document}\n",
    "question": "Question: {question}\n",
    "answer_cue": "Answer:",
    "answer_prefix": " ",
}


def make_tokenizer():
    """Byte-level tokenizer: one token per byte, plus a merged ".\\n" token and an EOS token."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    vocab[".Ċ"] = len(vocab)  # "Ċ" is how the byte-level alphabet spells "\n"
    vocab["<|endoftext|>"] = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[(".", "Ċ")]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<|endoftext|>", pad_token="<|endoftext|>")


def make_model(hidden_size=32, layers=3, seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from halluprobe.modeling import freeze

    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=258,  # 256 bytes + ".\n" + EOS, matching make_tokenizer
        hidden_size=hidden_size,
        intermediate_size=2 * hidden_size,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        eos_token_id=257,
        pad_token_id=257,
    )
    return freeze(Qwen2ForCausalLM(config))


def hook_count(model) -> int:
    """Forward hooks currently registered anywhere in the model (transformers may add its own)."""
    return sum(len(m._forward_hooks) for m in model.modules())


@pytest.fixture(scope="session")
def tokenizer():
    return make_tokenizer()


@pytest.fixture(scope="session")
def model():
    return make_model()


@pytest.fixture
def fmt():
    return dict(PROMPT_FORMAT)


@pytest.fixture
def cfg(tmp_path):
    return {
        "seed": 0,
        "model": {"name": "tiny-random-qwen2", "device": "cpu", "dtype": "float32"},
        "prompt": dict(PROMPT_FORMAT),
        "data": {
            "adapter": "local_jsonl",
            "path": None,
            "max_questions": None,
            "use_documents": False,
            "val_fraction": 0.2,
            "test_fraction": 0.2,
            "dir": str(tmp_path / "data"),
        },
        "extraction": {
            "layers": "all",
            "batch_size": 4,
            "shard_size": 5,
            "max_tokens": 128,
            "cache_dir": str(tmp_path / "cache"),
        },
        "probe": {
            "arch": "linear",
            "layer": 2,
            "pooling": "last",
            "hidden_sizes": [16],
            "dropout": 0.0,
            "lr": 1e-2,
            "weight_decay": 0.0,
            "batch_size": 16,
            "max_epochs": 200,
            "patience": 50,
            "threshold_metric": "youden",
            "checkpoint": str(tmp_path / "probe.pt"),
        },
        "evaluation": {"ece_bins": 10},
        "generation": {"max_new_tokens": 12, "do_sample": False, "temperature": 1.0, "top_p": 1.0},
        "tracing": {"dir": str(tmp_path / "traces"), "top_k_alternatives": 3, "clause_max_tokens": 6},
        "server": {"host": "127.0.0.1", "port": 8000},
        "runs_dir": str(tmp_path / "runs"),
    }


@pytest.fixture
def records():
    """Synthetic QA records: 12 questions, each with a correct and a hallucinated answer."""
    rows = []
    for i in range(12):
        question = f"What is the capital of country number {i}?"
        rows.append({"prompt": question, "answer": f"City {i}", "label": 0, "documents": []})
        rows.append({"prompt": question, "answer": f"The famous river town {i} of legend", "label": 1, "documents": []})
    return rows


@pytest.fixture
def probed(model, tokenizer, cfg):
    """The tiny model with a random probe attached at layer 2, tracing into a temp directory."""
    from halluprobe.probe import Probe
    from halluprobe.wrapper import ProbedModel

    torch.manual_seed(0)
    probe = Probe(model.config.hidden_size, "linear")
    probe.set_standardization(torch.randn(64, model.config.hidden_size) * 2 + 1)
    meta = {"layer": 2, "pooling": "last", "threshold": 0.5, "model_name": "tiny-random-qwen2"}
    wrapper = ProbedModel(model, tokenizer, probe.eval(), meta, cfg["prompt"], cfg["generation"], cfg["tracing"])
    yield wrapper
    wrapper.close()


def script(probed, text):
    """Make generation emit exactly the tokens of `text`, then EOS. Returns an undo function."""
    ids = iter(probed.tokenizer(text, add_special_tokens=False)["input_ids"])
    probed._pick = lambda logits, rng, opts: next(ids, probed.tokenizer.eos_token_id)
    return lambda: probed.__dict__.pop("_pick", None)
