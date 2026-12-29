"""Loading the frozen base model and tapping its hidden states with forward hooks.

Layer numbering used everywhere in this project:
    layer 0 = output of the token embedding
    layer k = output of transformer block k (1..num_hidden_layers), i.e. the residual stream
              after block k, before the final layer norm.
The layer count and hidden size always come from the model's own config.
"""

from __future__ import annotations

import inspect

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def resolve_device(cfg: dict) -> torch.device:
    name = cfg["model"].get("device", "auto")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def resolve_dtype(cfg: dict, device: torch.device, model_config) -> torch.dtype:
    """float32 unless told otherwise, falling back to bfloat16 when float32 would crowd the GPU."""
    name = cfg["model"].get("dtype", "auto")
    if name != "auto":
        return DTYPES[name]
    if device.type != "cuda":
        return torch.float32
    with torch.device("meta"):  # builds the architecture without allocating weights
        n_params = sum(p.numel() for p in AutoModelForCausalLM.from_config(model_config).parameters())
    free_bytes, _ = torch.cuda.mem_get_info(device)
    return torch.float32 if n_params * 4 < 0.5 * free_bytes else torch.bfloat16


def default_batch_size(cfg: dict, device: torch.device) -> int:
    size = cfg["extraction"].get("batch_size", "auto")
    return (32 if device.type == "cuda" else 8) if size == "auto" else int(size)


def load_tokenizer(cfg: dict):
    return AutoTokenizer.from_pretrained(cfg["model"]["name"])


def load_model(cfg: dict, random_init: bool = False):
    """Load the base model frozen and in eval mode.

    random_init=True builds the same architecture with freshly initialized weights (seeded
    by cfg["seed"]); it is the control for the "random model" probe baseline.
    """
    name = cfg["model"]["name"]
    device = resolve_device(cfg)
    model_config = AutoConfig.from_pretrained(name)
    dtype = resolve_dtype(cfg, device, model_config)
    if random_init:
        torch.manual_seed(cfg["seed"])
        model = AutoModelForCausalLM.from_config(model_config).to(dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    return freeze(model.to(device))


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def cache_argument(model) -> str:
    """Name of the key/value cache in forward() and its output: `cache` in transformers 5,
    `past_key_values` in transformers 4."""
    return "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"


def num_layers(model) -> int:
    return model.config.num_hidden_layers


def layer_module(model, layer: int) -> torch.nn.Module:
    """The module whose output is `layer` in this project's numbering."""
    n = num_layers(model)
    if not 0 <= layer <= n:
        raise ValueError(f"Layer {layer} is out of range for a model with {n} blocks (valid: 0..{n})")
    if layer == 0:
        return model.get_input_embeddings()
    blocks = getattr(model.base_model, "layers", None)
    if blocks is None or len(blocks) != n:
        raise TypeError(f"Cannot find the transformer blocks of {type(model).__name__} (expected .base_model.layers)")
    return blocks[layer - 1]


def resolve_layers(spec, model) -> list[int]:
    """`all` -> every layer 0..N; otherwise a validated, sorted list of ints."""
    n = num_layers(model)
    layers = list(range(n + 1)) if spec in ("all", None) else sorted({int(x) for x in spec})
    for layer in layers:
        if not 0 <= layer <= n:
            raise ValueError(f"Layer {layer} is out of range for a model with {n} blocks (valid: 0..{n})")
    return layers


class HiddenStateTap:
    """Forward hooks that keep the most recent output of the chosen layers.

    After a forward pass, `tap.hidden[layer]` is a [batch, seq, hidden] tensor. The same
    class is used for offline extraction and inside the inference wrapper.
    """

    def __init__(self, model, layers):
        self.model = model
        self.layers = list(layers)
        self.hidden: dict[int, torch.Tensor] = {}
        self._handles = []

    def attach(self) -> "HiddenStateTap":
        if self._handles:
            return self
        for layer in self.layers:
            module = layer_module(self.model, layer)
            self._handles.append(module.register_forward_hook(self._make_hook(layer)))
        return self

    def _make_hook(self, layer: int):
        def hook(_module, _inputs, output):
            # Read-only: returning None leaves the model's computation untouched.
            self.hidden[layer] = (output[0] if isinstance(output, (tuple, list)) else output).detach()

        return hook

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self.hidden = {}

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.detach()
