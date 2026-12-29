import numpy as np
import pytest
import torch

from conftest import hook_count, make_model
from halluprobe.activations import extract_batch, extract_split, load_activations, pad_batch
from halluprobe.modeling import HiddenStateTap, num_layers
from halluprobe.probe import Probe, load_checkpoint, save_checkpoint
from halluprobe.prompting import encode_example, encode_prompt
from halluprobe.wrapper import ProbedModel, ProbeMismatchError

QUESTION, ANSWER = "Who wrote Hamlet?", "William Shakespeare"


def random_probe(hidden_size, seed=0, arch="linear"):
    torch.manual_seed(seed)
    probe = Probe(hidden_size, arch, hidden_sizes=[16])
    probe.set_standardization(torch.randn(64, hidden_size) * 2 + 1)
    return probe.eval()


def make_probed(model, tokenizer, fmt, layer=2, pooling="last", **generation):
    meta = {"layer": layer, "pooling": pooling, "threshold": 0.5, "model_name": "tiny-random-qwen2"}
    return ProbedModel(model, tokenizer, random_probe(model.config.hidden_size), meta, fmt, generation)


def offline_scores(model, tokenizer, fmt, probe, layer, ids, answer_start):
    """The offline path: stage-2 extraction code, then the probe on the pooled activations."""
    layers = list(range(num_layers(model) + 1))
    with HiddenStateTap(model, layers) as tap:
        pooled = extract_batch(model, tap, *pad_batch([ids], [answer_start], 257, "cpu"))
    return {name: float(probe.predict_proba(pooled[name][:, layers.index(layer)])[0]) for name in pooled}


@pytest.mark.parametrize("pooling", ["last", "mean"])
def test_wrapper_score_matches_offline_probe(model, tokenizer, fmt, pooling):
    probed = make_probed(model, tokenizer, fmt, layer=2, pooling=pooling)
    try:
        result = probed.score(QUESTION, ANSWER, per_token=True)
    finally:
        probed.close()
    ids, start = encode_example(tokenizer, fmt, QUESTION, ANSWER)
    offline = offline_scores(model, tokenizer, fmt, probed.probe, 2, ids, start)
    assert result.score == pytest.approx(offline[pooling], abs=1e-5)
    assert result.token_ids == ids[start:]
    assert len(result.token_scores) == len(ids) - start
    assert result.token_scores[-1] == pytest.approx(offline["last"], abs=1e-5)
    assert result.hallucinated == (result.score >= 0.5)


def test_wrapper_score_matches_probe_on_cached_activations(cfg, model, tokenizer, records):
    """Through the real cache: float16 on disk, so the tolerance is looser."""
    extract_split(cfg, model, tokenizer, records[:8], "test", log=lambda *_: None)
    x, _, _ = load_activations(cfg, "test", layer=2, pooling="last")
    save_checkpoint(cfg["probe"]["checkpoint"], random_probe(model.config.hidden_size), {"layer": 2, "pooling": "last", "threshold": 0.5})
    probe, meta = load_checkpoint(cfg["probe"]["checkpoint"])
    probed = ProbedModel(model, tokenizer, probe, meta, cfg["prompt"])
    try:
        live = [probed.score(r["prompt"], r["answer"]).score for r in records[:8]]
    finally:
        probed.close()
    np.testing.assert_allclose(live, probe.predict_proba(x), atol=5e-3)


@pytest.mark.parametrize("pooling", ["last", "mean"])
def test_generate_score_matches_offline_probe(model, tokenizer, fmt, pooling):
    probed = make_probed(model, tokenizer, fmt, layer=1, pooling=pooling, max_new_tokens=10, do_sample=True)
    try:
        result = next(r for r in (probed.generate(QUESTION, per_token=True, seed=s) for s in range(20)) if len(r.token_ids) >= 3)
    finally:
        probed.close()
    prompt_ids = encode_prompt(tokenizer, fmt, QUESTION).ids
    offline = offline_scores(model, tokenizer, fmt, probed.probe, 1, prompt_ids + result.token_ids, len(prompt_ids))
    # Generation reuses cached keys/values, the offline pass does not: equal up to float error.
    assert result.score == pytest.approx(offline[pooling], abs=1e-4)
    assert result.token_scores[-1] == pytest.approx(offline["last"], abs=1e-4)
    assert len(result.token_scores) == len(result.tokens) == len(result.token_ids)


def scripted(probed, text):
    """Make generation emit exactly the tokens of `text` (then EOS forever)."""
    ids = iter(probed.tokenizer(text, add_special_tokens=False)["input_ids"])
    probed._pick = lambda logits, rng, opts: next(ids, probed.tokenizer.eos_token_id)


def test_generation_stops_at_first_newline(model, tokenizer, fmt):
    probed = make_probed(model, tokenizer, fmt)
    try:
        scripted(probed, " Paris\nQuestion: next?")
        result = probed.generate("Capital of France?", per_token=True)
        assert (result.text, result.stop_reason) == ("Paris", "newline")
        assert tokenizer.decode(result.token_ids) == " Paris"  # the newline itself is not scored
        assert len(result.token_scores) == len(" Paris")

        scripted(probed, " Paris.\nMore")  # ".\n" is a single token whose "." belongs to the answer
        result = probed.generate("Capital of France?")
        assert (result.text, result.stop_reason) == ("Paris.", "newline")
        assert tokenizer.decode(result.token_ids) == " Paris.\n"
    finally:
        probed.close()


def test_generation_stops_at_eos_and_at_the_token_limit(model, tokenizer, fmt):
    probed = make_probed(model, tokenizer, fmt, max_new_tokens=4)
    try:
        scripted(probed, " ok")
        result = probed.generate("Fine?")
        assert (result.text, result.stop_reason) == ("ok", "eos")

        scripted(probed, " a long answer")
        result = probed.generate("Fine?")
        assert (result.text, result.stop_reason, len(result.token_ids)) == ("a l", "max_new_tokens", 4)

        scripted(probed, "\n")  # nothing before the newline: empty answer, no score
        result = probed.generate("Fine?")
        assert (result.text, result.score, result.hallucinated, result.token_ids) == ("", None, None, [])
    finally:
        probed.close()


def test_generation_is_deterministic_per_seed(model, tokenizer, fmt):
    probed = make_probed(model, tokenizer, fmt, do_sample=True, temperature=1.5, top_p=0.9)
    try:
        first, again = probed.generate(QUESTION, seed=7), probed.generate(QUESTION, seed=7)
        assert first.token_ids == again.token_ids and first.score == again.score
        assert len({tuple(probed.generate(QUESTION, seed=s).token_ids) for s in range(8)}) > 1
    finally:
        probed.close()


def test_hidden_size_mismatch_fails_clearly(tokenizer, fmt):
    wider = make_model(hidden_size=48)
    meta = {"layer": 1, "pooling": "last", "threshold": 0.5, "model_name": "Qwen/Qwen2.5-0.5B"}
    with pytest.raises(ProbeMismatchError, match=r"expects hidden size 32 .* has hidden size 48"):
        ProbedModel(wider, tokenizer, random_probe(32), meta, fmt)
    with pytest.raises(ProbeMismatchError, match="layer 9"):
        ProbedModel(wider, tokenizer, random_probe(48), dict(meta, layer=9), fmt)


def test_same_probe_attaches_to_any_depth_with_matching_width(tokenizer, fmt):
    deeper = make_model(hidden_size=32, layers=5, seed=1)
    probed = ProbedModel(deeper, tokenizer, random_probe(32), {"layer": 4, "pooling": "last", "threshold": 0.5}, fmt)
    try:
        assert 0.0 <= probed.score(QUESTION, ANSWER).score <= 1.0
    finally:
        probed.close()


def test_base_model_stays_frozen(model, tokenizer, fmt):
    before = [p.clone() for p in model.parameters()]
    hooks_before = hook_count(model)
    probed = make_probed(model, tokenizer, fmt)
    assert hook_count(model) == hooks_before + 1  # exactly one hook, at the probe's layer
    try:
        probed.generate(QUESTION)
        probed.score(QUESTION, ANSWER)
    finally:
        probed.close()
    assert all(not p.requires_grad for p in model.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert hook_count(model) == hooks_before
