# RAISE27: hallucination probe for Qwen

A small probe (logistic regression or a small MLP) is trained on the hidden states of a
frozen Qwen model to predict whether an answer is hallucinated. The trained probe is
then attached to the model with a forward hook so that generation returns a
hallucination score alongside the text.

A second part, the [live context tree](#live-context-tree), shows everything in the
model's context window as a traceable tree in a browser while it generates, with the
probe's score on every node.

The base model is `Qwen/Qwen2.5-0.5B` (the base model, not Instruct: prompts are plain
text, `Question: ...\nAnswer: ...`, with no chat template). Its weights are never
changed; only the probe is trained.

> **Read this before trusting the scores.** On HaluEval QA the probe reaches a test
> AUROC of about 0.99, but so does a probe on a *randomly initialized* model (0.97), and
> the answer's length alone scores 0.95. In HaluEval the hallucinated answers are full
> sentences ending in a period and the correct answers are short names, so the probe
> learns answer format, not truthfulness. The pipeline is working as designed and its
> baselines caught this; the training data is what needs to change. See
> [Smoke-run results](#smoke-run-results) and [What to change first](#what-to-change-first).

## Setup

Linux or WSL2:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/00_check_env.py    # confirms PyTorch can use the GPU
```

Native Windows (PowerShell). The second line matters: on Windows a plain
`pip install torch` gets a CPU-only build, and the pipeline would then run on CPU.

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\00_check_env.py
```

On Windows use `.venv\Scripts\python` wherever this README says `.venv/bin/python`.

Requirements for the GPU:

- Python 3.12 or newer (the pinned numpy needs it).
- An NVIDIA driver from the 580 branch or newer (the pinned PyTorch uses CUDA 13.2, which
  comes with the pip packages; no separate CUDA install is needed). Under WSL2 that is the
  Windows driver.
- Any NVIDIA GPU from the RTX 20 series to the RTX 50 series. The pinned build includes
  kernels for the RTX 50 series (`sm_120`).

`scripts/00_check_env.py` needs no downloads. It reports a CPU-only PyTorch build, a GPU
that PyTorch cannot see, or a GPU generation the build was not compiled for, each with
the command that fixes it, and then runs a tiny model on the GPU and compares its hidden
states with the CPU's. Run it first on a new machine.

Developed on an RTX 4070 Ti (12 GB) under WSL2 with Python 3.14. The Windows steps above,
the environment check and the tests were also run on native Windows 11 with Python 3.15
on the same card. It has not been run on any other GPU, so on a new card the environment
check is the confirmation. Everything also runs on CPU. Device, dtype and batch size default to `auto`
in `config.yaml` and are chosen from the hardware that is actually present (float32 when
the weights fit in half of the free VRAM, otherwise bfloat16), so nothing in the config
is specific to one card. The git-ignored outputs (`data/`, `cache/`, `checkpoints/`,
`runs/`) are not in the repo: a new machine reruns the stages to create them. Scores can
differ in the last decimals between GPU models, so extract activations and score with
the same machine, or rerun stage 2 after moving.

`config.yaml` drives every script; pass another file with `--config`. The base model is
named in exactly one place (`model.name`). The layer count and hidden size are read from
the model's config. The seed is fixed in the config and applied everywhere.

## Pipeline

Each stage is its own script and can be run on its own. Run them in this order the
first time:

```bash
.venv/bin/python scripts/01_prepare_data.py         # download HaluEval QA, split by question
.venv/bin/python scripts/02_extract_activations.py  # cache hidden states (float16, sharded, resumable)
.venv/bin/python scripts/04_layer_sweep.py          # linear probe per layer -> table + plot
.venv/bin/python scripts/03_train_probe.py          # train the probe, save checkpoints/probe.pt
.venv/bin/python scripts/05_evaluate.py             # test metrics + baselines
.venv/bin/python scripts/06_generate.py --per-token "What is the capital of France?"
.venv/bin/python scripts/07_serve.py                # live context tree GUI at http://127.0.0.1:8000
```

The sweep (stage 4) is listed before training (stage 3) because `probe.layer: auto`
attaches the probe at the sweep's best layer. Stage 3 also runs without a sweep (it then
uses the middle layer), and `--layer N` or `probe.layer: N` sets the layer explicitly.

| Stage | Script | What it does | Output |
|---|---|---|---|
| 1 | `01_prepare_data.py` | Loads the dataset through an adapter, converts it to `{prompt, answer, label}` (1 = hallucinated), splits train/val/test by question | `data/prepared/*.jsonl`, `runs/data_stats.json` |
| 2 | `02_extract_activations.py` | Runs prompt + answer through the frozen model and caches two poolings per layer: last answer token, and mean over answer tokens only | `cache/<model>/`, `runs/extraction.json` |
| 3 | `03_train_probe.py` | Trains a linear or MLP probe on cached activations, early-stopping on validation AUROC | `checkpoints/probe.pt`, `runs/probe_train.json` |
| 4 | `04_layer_sweep.py` | Trains a linear probe on every cached layer for both poolings | `runs/layer_sweep/` (`results.json`, `table.md`, `auroc_by_layer.png`) |
| 5 | `05_evaluate.py` | Test AUROC, AUPRC, accuracy and F1 at the validation threshold, ECE, plus baselines | `runs/eval.json` |
| 6 | `06_generate.py` | Loads model + checkpoint, generates, prints the score | stdout |

Useful flags: `02 --random-init` (cache a randomly initialized copy of the model),
`02 --overwrite` (replace a cache made with other settings), `03 --arch mlp`,
`03 --pooling mean`, `03 --layer 12`.

### Notes on each stage

- **Data.** Adapters live in `halluprobe/data.py`. An adapter is a function that yields
  `{prompt, answer, label}` records (optionally with `documents`); register one with
  `@register("name")` and select it with `data.adapter`. `halueval_qa` and `local_jsonl`
  (our own JSONL in the same format, via `data.path`) are included. If HaluEval cannot be
  downloaded the script stops with an error; it never falls back to synthetic data.
- **Layers.** Layer 0 is the embedding output and layer k is the output of block k.
  Extraction and inference read these with the same hook class.
- **Prompt format.** `halluprobe/prompting.py` is the only place text becomes tokens.
  Each prompt part is tokenized separately and concatenated, so the answer tokens are
  exact by construction and extraction and inference cannot disagree.
- **Checkpoint.** `probe.pt` holds the weights, the train-set mean and std used for
  standardization, the layer, the pooling, the validation threshold and the prompt
  format. It is all the wrapper needs.
- **Wrapper.** `halluprobe.wrapper.ProbedModel` returns a `ScoredAnswer` (text, score,
  threshold decision, optional per-token scores) from `generate()` and `score()`.
  Generation stops at the first newline or EOS and only answer tokens are scored. It
  works with any Qwen size whose hidden size matches the checkpoint and raises
  `ProbeMismatchError` otherwise.

```python
from halluprobe.config import load_config
from halluprobe.wrapper import ProbedModel

probed = ProbedModel.from_config(load_config("config.yaml"))
answer = probed.generate("What is the capital of France?", per_token=True)
print(answer.text, answer.score, answer.hallucinated, answer.token_scores)
```

## Tests

```bash
.venv/bin/python -m pytest
```

The tests use a tiny randomly initialized Qwen2 config, a byte-level tokenizer built in
memory and synthetic data. They need no downloads and no GPU and take about 27 seconds
(about 45 with imports when the virtual env is on a Windows drive under WSL).

- Pipeline: the hook captures the right layer and shape, answer-token masking, the probe
  overfits a separable toy set, checkpoint round trip, the wrapper's score equals the
  offline probe's score on the same input, the cache is resumable.
- Context tree: the same seed rebuilds the same tree, every context token belongs to
  exactly one leaf, leaf spans tile the context with no gaps or overlaps, a replayed
  trace gives the identical tree, and output is identical with tracing on and off.
- Server: live session, replay and fork over the WebSocket. If Node.js is installed, one
  test also runs the browser's tree code on a saved trace and compares it with Python's.
- GUI, optional and not run by pytest: `tests/js/gui_click_test.mjs` clicks through the
  page in headless Chrome against a running server (Generate, token selection,
  alternatives, Fork, branch switching, Replay, Stop, speed change) and fails on any page
  error. It needs Node.js 22+ and Chrome; usage is at the top of the file.

## Smoke-run results

One end-to-end run on 500 HaluEval QA examples (250 questions; 348 train, 76 val, 76
test examples), `Qwen/Qwen2.5-0.5B`, float32 on the GPU. The test set is only 76
examples, so differences of a few points are noise.

Layer sweep, linear probe, validation AUROC (full table in `runs/layer_sweep/table.md`):

| layer | last answer token | mean over answer tokens |
|---:|---:|---:|
| 0 (embeddings) | 0.989 | 0.952 |
| 1 | 1.000 | 0.986 |
| 6 | 0.989 | 0.995 |
| 12 | 0.990 | 0.994 |
| 18 | 1.000 | 0.995 |
| 24 | 1.000 | 0.989 |

Every layer, including the raw token embeddings, is at 0.95 to 1.00, so the sweep cannot
tell us where to attach the probe. `auto` picked layer 1 only because it is the first
layer to reach 1.000.

Test set, linear probe at layer 1, last-token pooling:

| | AUROC | AUPRC | accuracy | F1 | ECE |
|---|---:|---:|---:|---:|---:|
| probe | 0.989 | 0.992 | 0.974 | 0.974 | 0.017 |
| baseline: shuffled labels (mean of 5 shuffles) | 0.431 | 0.430 | 0.400 | 0.387 | 0.304 |
| baseline: randomly initialized model | 0.974 | 0.987 | 0.947 | 0.949 | 0.073 |
| answer length alone (no probe) | 0.952 | | | | |

What this means: the shuffled-label baseline averages near chance (the five shuffles
ranged from 0.33 to 0.52), so the training code is not leaking labels. But the
random-model baseline is nearly as good as the real probe, which
shows the signal is in the text of the answer, not in anything the pretrained model
knows. The cause is the dataset: 96% of HaluEval's hallucinated answers end with a
period against 0.4% of the correct ones, and hallucinated answers average 10.7 words
against 2.2. "Ends with a period" alone has an AUROC of 0.978.

At inference the effect is visible directly. The model answers "What is the capital of
France?" with "The capital of France is Paris." and the probe scores it 0.70 (flagged).
With last-token pooling the score is read at the final token, which is the period; the
token " Paris" just before it scores 0.01.

## Scale test

The same pipeline on all of HaluEval QA: 10,000 questions, 20,000 examples (14,000
train, 3,000 val, 3,000 test). Set `data.max_questions: null` to reproduce it. Measured
on the RTX 4070 Ti under WSL2 with the repo on a Windows drive; each time includes
about 25 seconds of start-up.

| Stage | Wall time | Notes |
|---|---:|---|
| 1 prepare | 16 s | |
| 2 extract | 2 min | 91 s of extraction, about 220 examples a second; peak GPU memory 2.9 GB; 1.7 GB of cache |
| 2 extract, random-init model | 2.5 min | for the baseline; another 1.7 GB of cache; timed before the memory fix below |
| 4 layer sweep | 8 min | 50 linear probes (25 layers, 2 poolings), about 10 s each |
| 3 train | 40 s | |
| 5 evaluate | 80 s | includes 5 shuffled-label probes |

- Resuming works at this size. Extraction was killed outright after 45 seconds; 11
  shards were complete and no partial file was left behind. The next run reused those 11
  and wrote the remaining 147.
- The scale run found one bug, now fixed: extraction also computed the model's
  vocabulary output for every token, which it never uses. That is over 1 GB per batch
  and it filled the 12 GB card. Extraction now runs the transformer blocks only; the
  cached values are bit-identical and peak GPU memory fell to 2.9 GB.
- Time and cache size grow linearly with the number of examples. The cache is about
  85 KB per example with all 25 layers and both poolings; list fewer layers in
  `extraction.layers` to shrink it.

Results at full size, linear probe at layer 13, last-token pooling, 3,000 test examples:

| | AUROC | AUPRC | accuracy | F1 | ECE |
|---|---:|---:|---:|---:|---:|
| probe | 0.991 | 0.994 | 0.978 | 0.978 | 0.012 |
| baseline: shuffled labels (mean of 5 shuffles) | 0.555 | 0.519 | 0.545 | 0.488 | 0.159 |
| baseline: randomly initialized model | 0.922 | 0.923 | 0.844 | 0.839 | 0.029 |
| answer length alone (no probe) | 0.955 | | | | |

The conclusion from the smoke run holds with 40 times the data. The layer sweep is
still flat (validation AUROC 0.975 to 0.991 across all layers and both poolings), the
random-model baseline reaches 0.92 and answer length alone 0.96, so the probe is still
reading answer format.

The shuffled-label control is noisy on this dataset: single shuffles ranged from 0.32 to
0.81. The classes are so easy to separate that a probe fitted to noise still lands well
above or below 0.5 by luck, which is why stage 5 averages several shuffles
(`evaluation.shuffle_repeats`) and prints their range.

## Live context tree

```bash
.venv/bin/python scripts/07_serve.py        # then open http://127.0.0.1:8000
```

The server loads the base model and `checkpoints/probe.pt`, so run the pipeline first.
`--host` and `--port` (or `server.host` / `server.port` in the config) change the
address. The GUI is plain HTML, CSS and ES modules served by the same process; there is
no build step and nothing is loaded from the internet.

What you see:

- **Prompt box.** Type a question and press Generate (or Ctrl+Enter). "Prompt parts and
  generation settings" adds instructions and documents and sets the seed, token limit and
  sampling options.
- **Tree.** The root is the session. Under it are the prompt, split into its parts
  (instructions, documents, question, answer cue), and the answer, which grows as tokens
  arrive. Tokens are grouped into clause nodes. Each node is coloured by probe score
  against the validation threshold: blue below it, grey at it, red above it, with a ▲
  on nodes at or above it. A parent shows the max of its tokens (switch to the mean with
  "Parent colour"); both are in the details panel. The ± button on a parent collapses
  it; the + on a token shows the alternatives the model considered as dashed sibling
  nodes with their probabilities.
- **Selected node.** Click any node for its stable id, parent, exact token span, the
  layer the probe read, its scores, the token's probability and its alternatives.
- **Context window.** The full context text with every token shaded by its score.
  Selecting a node outlines its span here; clicking a token selects its node.
- **Fork.** Select a generated token and press Fork next to one of its alternatives. The
  model regenerates from that token as a new branch under the same parent and the old
  branch stays. The Branches table compares the answer, probe score, max and mean of
  every branch, and the tabs above the context window switch between their contexts.
- **Replay.** Every session is saved to `runs/traces/<session_id>.jsonl`. Pick one under
  "Saved sessions" and press Replay; the speed can be changed while it plays (0.25× to
  16×, or Instant). A replay sends the saved events through the same WebSocket as a live
  session, so the GUI shows it the same way. `http://127.0.0.1:8000/?session=<session_id>`
  opens a saved session directly.

How it is built:

- Tracing lives in the wrapper. `ProbedModel.generate(..., trace=True, on_event=callback)`
  emits five kinds of structured events (session start, segment added, token generated,
  node closed, session end) and `ProbedModel.fork(tree, alternative_id)` appends a
  branch. The schema is defined once in `halluprobe/tracing.py` and documented in
  [docs/EVENTS.md](docs/EVENTS.md). The model code contains no GUI logic.
- The tree is rebuilt from the events alone, by `halluprobe/tree.py` in Python and
  `halluprobe/static/tree.js` in the browser.
- Tracing only reads values the model has already computed and never touches the
  sampler, so the same seed gives the same output with tracing on or off.
- `halluprobe/server.py` is a small FastAPI app: it runs generation in a worker thread
  and streams the events over a WebSocket.

Scores in the GUI come from the phase 1 probe, so the limitation at the top of this file
applies: with the current probe, red mostly means "this looks like a sentence ending in
a period". Prompt tokens are scored too so that every token has a score, but the probe
was trained on answer tokens only.

## What to change first

In order of expected payoff:

1. **Train on the model's own answers, labeled against the gold answer.** Generate an
   answer for each question with the same prompt format, label it hallucinated when it
   does not match the gold answer, and train on those. Both classes then share the
   model's own style, which removes the format shortcut, and the training distribution
   becomes the one the probe sees at inference. This is a new adapter and nothing else
   in the pipeline changes. Expect imbalanced classes: on the 250 smoke-run questions
   the model's own answer contained the gold answer 13% of the time (33 of 250, by
   substring match), so use the full dataset to get enough correct answers.
2. **Until then, control the format.** Strip trailing punctuation and match answer
   lengths between the classes, and keep the random-model and length baselines in every
   report. A probe only counts as working when it clearly beats both.
3. **Add a second dataset.** More HaluEval does not help: the [scale test](#scale-test)
   on all 10,000 questions gives the same picture. Add another dataset through the
   adapter interface (for example TruthfulQA) to test transfer.
4. **Re-run the layer sweep on the fixed data.** Once the shortcut is gone the sweep
   should show a real peak, typically in the middle layers, and that is where the probe
   should attach.
5. **Then tune the probe.** Compare last-token and mean pooling, try the MLP
   (`--arch mlp`), and tune weight decay. With a few hundred examples and 896 input
   dimensions the linear probe already fits the training set perfectly, so regularization
   matters more than capacity.
6. **Use a larger Qwen.** Change `model.name`. A 0.5B model knows little about many of
   these questions, which limits how much truthfulness signal there is to find.
7. **Calibrate the score** (for example temperature scaling on validation) before
   reading it as a probability.

## Repository layout

```
config.yaml              all settings
halluprobe/
  config.py              config loading, seeding
  prompting.py           prompt format -> token ids (shared by extraction and inference)
  data.py                dataset adapters, split by question
  modeling.py            frozen model loading, hidden-state hooks
  activations.py         activation extraction and the on-disk cache
  probe.py               probe, training loop, checkpoint format
  metrics.py             AUROC, AUPRC, ECE, threshold selection
  experiments.py         shared glue for training, sweep and evaluation
  wrapper.py             ProbedModel: base model + probe at inference time, tracing, fork
  envcheck.py            GPU and PyTorch build checks for a new machine
  tracing.py             trace event schema, Tracer, JSONL trace files
  tree.py                context tree rebuilt from events
  server.py              FastAPI server: WebSocket stream, replay, fork
  static/                the GUI (index.html, app.js, tree.js, style.css)
docs/EVENTS.md           trace event schema
scripts/                 one script per pipeline stage, plus 07_serve.py for the GUI
tests/                   CPU-only unit tests
```

Not in git (see `.gitignore`): `.venv/`, `data/`, `cache/`, `checkpoints/`, `runs/`.
Metrics are logged as JSON files under `runs/`; session traces go to `runs/traces/`.
