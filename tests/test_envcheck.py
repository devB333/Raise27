"""The environment check's logic, on CPU. The GPU checks themselves only run on a GPU machine."""

import torch

from halluprobe import envcheck


def test_arch_supported_matches_gpu_generation_to_build():
    built_for = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]
    assert envcheck.arch_supported((12, 0), built_for)  # RTX 50 series
    assert envcheck.arch_supported((8, 9), built_for)  # RTX 40 series runs the sm_86 kernels
    assert envcheck.arch_supported((7, 5), built_for)
    # An older build that predates the RTX 50 series must be reported, not silently accepted.
    assert not envcheck.arch_supported((12, 0), ["sm_75", "sm_80", "sm_86", "sm_90"])
    assert not envcheck.arch_supported((6, 1), built_for)
    assert envcheck.arch_name((12, 0)) == "sm_120"


def test_install_hint_pins_the_same_version_from_the_cuda_index():
    hint = envcheck.install_hint("2.16.0+cpu")
    assert "torch==2.16.0 " in hint
    assert envcheck.CUDA_WHEEL_INDEX in hint


def test_cpu_only_build_is_reported_with_the_install_command(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", None)
    checks = envcheck.run_checks()
    assert [c.ok for c in checks] == [False]  # stops at the first failure
    assert "CPU-only" in checks[0].detail and envcheck.CUDA_WHEEL_INDEX in checks[0].fix


def test_hidden_gpu_is_reported(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    checks = envcheck.run_checks()
    assert [c.ok for c in checks] == [True, False]
    assert "nvidia-smi" in checks[1].fix


def test_tiny_model_hidden_states_are_deterministic_on_cpu():
    model = envcheck.tiny_model()
    ids = torch.randint(0, model.config.vocab_size, (2, 16), generator=torch.Generator().manual_seed(0))
    first = envcheck.hidden_states(model, ids, torch.device("cpu"), torch.float32)
    second = envcheck.hidden_states(model, ids, torch.device("cpu"), torch.float32)
    assert first.shape == (2, 16, model.config.hidden_size)
    assert torch.equal(first, second)
