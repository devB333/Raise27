"""Checks that this machine's GPU can run the pipeline, before any stage is run.

The pipeline falls back to CPU when PyTorch cannot use the GPU (`model.device: auto`), which
is slow and easy to miss. These checks make the reason visible: a CPU-only PyTorch build, a
driver PyTorch cannot talk to, a GPU generation the build was not compiled for, or a GPU that
computes something different from the CPU.
"""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass

import torch

from .modeling import HiddenStateTap, freeze

CUDA_WHEEL_INDEX = "https://download.pytorch.org/whl/cu132"  # the CUDA build requirements.txt was tested with
MIN_DRIVER = "580"  # oldest NVIDIA driver branch that runs CUDA 13 builds


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    fix: str = ""


def arch_name(capability: tuple[int, int]) -> str:
    """(12, 0) -> "sm_120", the way PyTorch names the GPU generations it was compiled for."""
    return f"sm_{capability[0]}{capability[1]}"


def arch_supported(capability: tuple[int, int], arch_list: list[str]) -> bool:
    """A build runs on a GPU if it holds kernels for the same major generation at or below its minor."""
    major, minor = capability
    for arch in arch_list:
        digits = arch.removeprefix("sm_")
        if digits.isdigit() and int(digits[:-1]) == major and int(digits[-1]) <= minor:
            return True
    return False


def install_hint(torch_version: str) -> str:
    version = torch_version.split("+")[0]
    return f"{sys.executable} -m pip install --force-reinstall torch=={version} --index-url {CUDA_WHEEL_INDEX}"


def tiny_model():
    """A small randomly initialized Qwen2: same architecture as the real model, no download."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    return freeze(Qwen2ForCausalLM(config))


@torch.no_grad()
def hidden_states(model, ids: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Hidden states at the model's middle layer, read through the same hook the pipeline uses."""
    layer = model.config.num_hidden_layers // 2
    model.to(device=device, dtype=dtype)
    with HiddenStateTap(model, [layer]) as tap:
        model(input_ids=ids.to(device))
        return tap.hidden[layer].float().cpu()


def check_build() -> Check:
    if torch.version.cuda is None:
        return Check(
            "PyTorch build",
            False,
            f"torch {torch.__version__} is a CPU-only build",
            "Install the CUDA build (plain `pip install torch` on Windows gives the CPU one):\n  "
            + install_hint(torch.__version__),
        )
    return Check("PyTorch build", True, f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")


def check_visible() -> Check:
    if not torch.cuda.is_available():
        return Check(
            "GPU visible",
            False,
            "PyTorch has a CUDA build but cannot see a GPU",
            f"Run `nvidia-smi`. If it fails or shows a driver older than {MIN_DRIVER}, update the NVIDIA driver. "
            "Under WSL the driver is the Windows one; nothing is installed inside WSL. "
            "Also check that CUDA_VISIBLE_DEVICES is not set to an empty value.",
        )
    free, total = torch.cuda.mem_get_info(0)
    name = torch.cuda.get_device_name(0)
    return Check("GPU visible", True, f"{name}, {total / 2**30:.1f} GiB ({free / 2**30:.1f} GiB free)")


def check_arch() -> Check:
    capability = torch.cuda.get_device_capability(0)
    built_for = torch.cuda.get_arch_list()
    if not arch_supported(capability, built_for):
        return Check(
            "GPU generation",
            False,
            f"this GPU is {arch_name(capability)} but torch {torch.__version__} was built for {', '.join(built_for)}",
            "Install a PyTorch build that lists this GPU generation:\n  " + install_hint(torch.__version__),
        )
    return Check("GPU generation", True, f"{arch_name(capability)} is covered by this build ({', '.join(built_for)})")


def check_model(dtype: torch.dtype, tolerance: float) -> Check:
    """The same tiny model must give the same hidden states on the GPU as on the CPU."""
    name = f"Model on GPU ({str(dtype).removeprefix('torch.')})"
    try:
        model = tiny_model()
        ids = torch.randint(0, model.config.vocab_size, (4, 48), generator=torch.Generator().manual_seed(0))
        reference = hidden_states(model, ids, torch.device("cpu"), torch.float32)
        on_gpu = hidden_states(model, ids, torch.device("cuda"), dtype)
    except Exception as err:  # a broken install surfaces here as a CUDA error, which is the finding
        return Check(name, False, f"forward pass failed: {err!r}", "Update the NVIDIA driver, then reinstall torch.")
    if not torch.isfinite(on_gpu).all():
        return Check(name, False, "hidden states contain NaN or inf", "Update the NVIDIA driver, then reinstall torch.")
    gap = (on_gpu - reference).abs().max().item() / reference.abs().max().item()
    detail = f"largest difference from the CPU result is {gap:.1e} of the largest value (limit {tolerance:.0e})"
    return Check(name, gap <= tolerance, detail, "" if gap <= tolerance else "Update the NVIDIA driver, then reinstall torch.")


def run_checks() -> list[Check]:
    """Later checks need the earlier ones, so stop at the first failure."""
    checks = []
    for step in (
        check_build,
        check_visible,
        check_arch,
        lambda: check_model(torch.float32, 1e-3),
        lambda: check_model(torch.bfloat16, 5e-2),
    ):
        checks.append(step())
        if not checks[-1].ok:
            break
    return checks


def describe_system() -> str:
    return f"Python {platform.python_version()} on {platform.platform()}"
