import pytest
import torch

from conftest import hook_count
from halluprobe.activations import pad_batch, pool_hidden
from halluprobe.modeling import HiddenStateTap, num_layers, resolve_layers
from halluprobe.prompting import build_segments, encode_answer, encode_example, encode_prompt, encode_segments


def test_hook_captures_each_layer_with_right_shape(model, tokenizer):
    ids = torch.tensor([tokenizer("Question: why?\nAnswer: because", add_special_tokens=False)["input_ids"]])
    n = num_layers(model)
    with HiddenStateTap(model, range(n + 1)) as tap, torch.no_grad():
        reference = model(input_ids=ids, output_hidden_states=True).hidden_states
        for layer in range(n + 1):
            assert tap.hidden[layer].shape == (1, ids.shape[1], model.config.hidden_size)
        # Layers below the top are exactly the model's own hidden states.
        for layer in range(n):
            torch.testing.assert_close(tap.hidden[layer], reference[layer])
        # The top layer is the last block's output; the model reports it after the final norm.
        torch.testing.assert_close(model.base_model.norm(tap.hidden[n]), reference[n])
        # Different layers really are different tensors.
        assert not torch.allclose(tap.hidden[1], tap.hidden[2])


def test_hooks_are_removed_and_do_not_change_outputs(model, tokenizer):
    ids = torch.tensor([tokenizer("hello there", add_special_tokens=False)["input_ids"]])
    hooks_before = hook_count(model)
    with torch.no_grad():
        before = model(input_ids=ids).logits
        with HiddenStateTap(model, [1, 2]):
            assert hook_count(model) == hooks_before + 2
            during = model(input_ids=ids).logits
    torch.testing.assert_close(before, during, rtol=0, atol=0)
    assert hook_count(model) == hooks_before


def test_layer_out_of_range_is_rejected(model):
    with pytest.raises(ValueError, match="out of range"):
        resolve_layers([99], model)


def test_answer_tokens_are_exactly_the_answer(tokenizer, fmt):
    ids, start = encode_example(tokenizer, fmt, "Who wrote Hamlet?", "William Shakespeare")
    assert tokenizer.decode(ids[:start]) == "Question: Who wrote Hamlet?\nAnswer:"
    assert tokenizer.decode(ids[start:]) == " William Shakespeare"
    assert tokenizer.decode(ids) == "Question: Who wrote Hamlet?\nAnswer: William Shakespeare"
    assert ids[start:] == encode_answer(tokenizer, fmt, "William Shakespeare")


def test_segments_tile_the_prompt(tokenizer, fmt):
    segments = build_segments(fmt, "Who?", documents=["Doc one.", "Doc two."], instructions="Answer briefly.")
    assert [s.kind for s in segments] == ["instructions", "document", "document", "question", "answer_cue"]
    encoded = encode_segments(tokenizer, segments)
    position = 0
    for kind, text, start, end in encoded.spans:
        assert start == position and end > start
        assert tokenizer.decode(encoded.ids[start:end]) == text
        position = end
    assert position == len(encoded.ids)
    assert encoded.ids == encode_prompt(tokenizer, fmt, "Who?", ["Doc one.", "Doc two."], "Answer briefly.").ids


def test_long_prompts_are_truncated_from_the_left(tokenizer, fmt):
    ids, start = encode_example(tokenizer, fmt, "x" * 500, "the answer", max_tokens=64)
    assert len(ids) == 64
    assert tokenizer.decode(ids[start:]) == " the answer"
    assert tokenizer.decode(ids[:start]).endswith("\nAnswer:")


def test_answer_mask_excludes_prompt_and_padding(tokenizer, fmt):
    examples = [encode_example(tokenizer, fmt, "Short?", "Yes"), encode_example(tokenizer, fmt, "A longer question?", "No, not at all")]
    ids, starts = [e[0] for e in examples], [e[1] for e in examples]
    input_ids, attention, answer_mask = pad_batch(ids, starts, pad_id=257, device="cpu")
    for row, (seq, start) in enumerate(zip(ids, starts)):
        expected = [start <= t < len(seq) for t in range(input_ids.shape[1])]
        assert answer_mask[row].tolist() == expected
        assert attention[row].tolist() == [t < len(seq) for t in range(input_ids.shape[1])]
        assert input_ids[row, len(seq) :].eq(257).all()
        assert tokenizer.decode(input_ids[row][answer_mask[row]]) == tokenizer.decode(seq[start:])


def test_pooling_uses_only_answer_tokens():
    # hidden[b, t, :] = t, so the pooled values reveal which positions were used.
    hidden = torch.arange(6.0).view(1, 6, 1).expand(2, 6, 3).clone()
    mask = torch.tensor([[0, 0, 1, 1, 1, 0], [0, 0, 0, 1, 0, 0]], dtype=torch.bool)
    pooled = pool_hidden(hidden, mask)
    assert pooled["last"][:, 0].tolist() == [4.0, 3.0]
    assert pooled["mean"][:, 0].tolist() == [3.0, 3.0]
    with pytest.raises(ValueError):
        pool_hidden(hidden, torch.zeros(2, 6, dtype=torch.bool))


def test_extraction_skips_the_vocabulary_projection(model, tokenizer, fmt):
    """Extraction needs hidden states only; the [batch, seq, vocab] logits must never be built."""
    from halluprobe.activations import extract_batch

    ids, start = encode_example(tokenizer, fmt, "why?", "because it is", (), 128)
    batch = pad_batch([ids, ids[:-2]], [start, start], 257, "cpu")
    layers = list(range(num_layers(model) + 1))
    head_calls = []
    handle = model.get_output_embeddings().register_forward_hook(lambda *_: head_calls.append(1))
    try:
        with HiddenStateTap(model, layers) as tap:
            pooled = extract_batch(model, tap, *batch)
            assert head_calls == []
            # The hidden states are the same ones a full forward pass (with the head) produces.
            with torch.no_grad():
                model(input_ids=batch[0], attention_mask=batch[1])
            assert head_calls == [1]
            full = torch.stack([pool_hidden(tap.hidden[layer], batch[2])["last"] for layer in layers], dim=1)
    finally:
        handle.remove()
    torch.testing.assert_close(pooled["last"], full, rtol=0, atol=0)
