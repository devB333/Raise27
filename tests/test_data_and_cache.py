import json

import numpy as np
import pytest

from halluprobe import data
from halluprobe.activations import cache_is_complete, cache_root, extract_split, load_activations


def test_split_keeps_each_question_in_one_split(records):
    splits = data.split_by_question(records, val_fraction=0.25, test_fraction=0.25, seed=0)
    questions = {name: {r["prompt"] for r in rows} for name, rows in splits.items()}
    assert not questions["train"] & questions["val"]
    assert not questions["train"] & questions["test"]
    assert not questions["val"] & questions["test"]
    assert sum(len(rows) for rows in splits.values()) == len(records)
    for rows in splits.values():  # both answers of every question stay together
        assert sum(r["label"] for r in rows) * 2 == len(rows)
    assert splits == data.split_by_question(records, 0.25, 0.25, seed=0)
    assert splits != data.split_by_question(records, 0.25, 0.25, seed=1)


def test_max_questions_limits_questions_not_examples(records):
    splits = data.split_by_question(records, 0.25, 0.25, seed=0, max_questions=8)
    assert sum(len(rows) for rows in splits.values()) == 16


def test_local_jsonl_adapter_and_prepare(cfg, records, tmp_path):
    path = tmp_path / "ours.jsonl"
    data.write_jsonl(path, [{k: r[k] for k in ("prompt", "answer", "label")} for r in records])
    cfg["data"]["path"] = str(path)
    stats = data.prepare(cfg)
    assert sum(s["examples"] for s in stats["splits"].values()) == len(records)
    train = data.load_split(cfg, "train")
    assert {"prompt", "answer", "label", "documents", "question_id", "split"} <= set(train[0])
    assert json.loads((tmp_path / "runs" / "data_stats.json").read_text())["adapter"] == "local_jsonl"


def test_new_adapters_plug_in_through_the_registry(cfg):
    @data.register("two_rows")
    def two_rows(_data_cfg):
        yield {"prompt": "q1", "answer": "a", "label": 0}
        yield {"prompt": "q1", "answer": "b", "label": 1}
        yield {"prompt": "q2", "answer": "a", "label": 0}
        yield {"prompt": "q3", "answer": "a", "label": 0}
        yield {"prompt": "q4", "answer": "a", "label": 0}

    try:
        cfg["data"]["adapter"] = "two_rows"
        assert sum(s["examples"] for s in data.prepare(cfg)["splits"].values()) == 5
    finally:
        del data.ADAPTERS["two_rows"]


def test_bad_records_are_rejected():
    with pytest.raises(ValueError):
        data.validate({"prompt": "q", "answer": "a", "label": 2})
    with pytest.raises(ValueError):
        data.validate({"prompt": "q", "label": 1})


def test_cache_is_float16_sharded_and_resumable(cfg, model, tokenizer, records):
    rows = records[:12]
    summary = extract_split(cfg, model, tokenizer, rows, "train", log=lambda *_: None)
    assert summary == {"split": "train", "examples": 12, "shards": 3, "written": 3, "skipped": 0}
    split_dir = cache_root(cfg) / "train"
    shards = sorted(split_dir.glob("shard-*.npz"))
    assert [p.name for p in shards] == ["shard-00000.npz", "shard-00001.npz", "shard-00002.npz"]
    with np.load(shards[0]) as shard:
        assert shard["last"].dtype == np.float16 and shard["mean"].dtype == np.float16
        assert shard["last"].shape == (5, model.config.num_hidden_layers + 1, model.config.hidden_size)
        assert shard["labels"].tolist() == [r["label"] for r in rows[:5]]

    x_before, y_before, lengths = load_activations(cfg, "train", layer=2, pooling="mean")
    assert x_before.shape == (12, model.config.hidden_size) and x_before.dtype == np.float32
    assert y_before.tolist() == [r["label"] for r in rows]
    assert (lengths > 0).all()

    # Simulate an interrupted run: one shard missing. Only that shard is recomputed.
    shards[1].unlink()
    with pytest.raises(RuntimeError, match="incomplete"):
        load_activations(cfg, "train", layer=2, pooling="mean")
    summary = extract_split(cfg, model, tokenizer, rows, "train", log=lambda *_: None)
    assert (summary["written"], summary["skipped"]) == (1, 2)
    x_after, _, _ = load_activations(cfg, "train", layer=2, pooling="mean")
    np.testing.assert_array_equal(x_before, x_after)
    assert not list(split_dir.glob("*.tmp"))


def test_cache_refuses_to_mix_settings(cfg, model, tokenizer, records):
    extract_split(cfg, model, tokenizer, records[:6], "train", log=lambda *_: None)
    assert not cache_is_complete(cfg)  # val and test are still missing
    changed = dict(cfg, prompt=dict(cfg["prompt"], answer_cue="A:"))
    with pytest.raises(RuntimeError, match="different settings"):
        extract_split(changed, model, tokenizer, records[:6], "train", log=lambda *_: None)
    summary = extract_split(changed, model, tokenizer, records[:6], "train", overwrite=True, log=lambda *_: None)
    assert summary["written"] == 2


def test_layer_subset_is_cached_and_others_rejected(cfg, model, tokenizer, records):
    cfg["extraction"]["layers"] = [1, 3]
    extract_split(cfg, model, tokenizer, records[:6], "val", log=lambda *_: None)
    x, _, _ = load_activations(cfg, "val", layer=3, pooling="last")
    assert x.shape == (6, model.config.hidden_size)
    with pytest.raises(ValueError, match="not in the cache"):
        load_activations(cfg, "val", layer=2, pooling="last")
