# Trace event schema (version 1)

A traced generation session is a flat, ordered stream of JSON events. The wrapper
(`ProbedModel.generate(..., trace=True)` and `ProbedModel.fork(...)`) emits them; the
server forwards them over the WebSocket unchanged; each session is also written to
`runs/traces/<session_id>.jsonl`, one event per line. The context tree is rebuilt from
the events alone (`halluprobe/tree.py` in Python, `halluprobe/static/tree.js` in the
browser), so a replayed trace and a live session are indistinguishable to a consumer.

The schema is defined in one place, `halluprobe/tracing.py` (`REQUIRED`, `validate_event`).

## Common fields

Every event has:

| field | type | meaning |
|---|---|---|
| `v` | int | schema version, currently 1 |
| `type` | string | one of the five event types below |
| `seq` | int | position in the session's stream, starting at 0, strictly increasing |
| `t` | float | seconds since the session started (used only to pace replays) |
| `session_id` | string | the session the event belongs to |

`t`, `session_id` and `created_at` are the only fields that differ between two runs with
the same seed.

## Nodes

Events describe nodes of the context tree. Every node has:

| field | meaning |
|---|---|
| `id` | stable identifier, unique in the session (see below) |
| `parent_id` | id of the parent node (`null` only for the root) |
| `kind` | `session`, `prompt`, `instructions`, `document`, `question`, `answer_cue`, `answer`, `branch`, `clause`, `token` or `alternative` |
| `span` | `[start, end)`: the node's token positions in the context window of its branch |

Node ids are derived from position, not from arrival order, so they mean the same thing
in every run:

| id | node |
|---|---|
| `root` | the session |
| `prompt` | container for the prompt parts |
| `prompt.s<i>` | the i-th prompt part, in context order |
| `b0` | the generated answer (the main branch) |
| `b<n>` | the n-th fork |
| `b<n>.c<i>` | the i-th clause of branch n |
| `b<n>.t<p>` | the token branch n generated at context position p |
| `b<n>.t<p>.a<r>` | the alternative with rank r (0 = most likely) at that position |

Tracing a score back to its source: a token node gives the exact position (`span`), the
token (`token_id`, `text`) and the layer the probe read (`layer`). A parent's `span`
gives the exact tokens its scores aggregate. Session-level facts (model, probe layer,
pooling, threshold, seed) are in `session_start`.

### Branches and context windows

Each branch has its own context window. For `b0` it is the prompt followed by the
answer tokens. A fork `b<n>` records `parent_branch` and starts at the position of the
token it replaces; its context window is the parent branch's context before that
position followed by the fork's own tokens. Spans always refer to the node's own branch.

Within one branch, the leaves (prompt parts and tokens) tile the context window: every
position belongs to exactly one leaf, with no gaps and no overlaps. Alternatives are
never part of a context window; their `span` is the position they would have occupied.

## Event types

### `session_start`

First event of a session.

```json
{"v": 1, "type": "session_start", "seq": 0, "t": 0.0, "session_id": "20261229-153000-a1b2c3",
 "created_at": "2026-12-29T15:30:00+00:00",
 "model": "Qwen/Qwen2.5-0.5B",
 "probe": {"layer": 1, "pooling": "last", "threshold": 0.18, "arch": "linear"},
 "generation": {"max_new_tokens": 48, "do_sample": false, "temperature": 1.0, "top_p": 1.0,
                "seed": 1234, "top_k_alternatives": 5},
 "input": {"question": "...", "documents": [], "instructions": null},
 "root": {"id": "root", "parent_id": null, "kind": "session", "span": [0, 0]}}
```

### `segment_added`

A non-token node was opened: the prompt container, a prompt part, the answer, a fork
branch, or a clause.

A prompt part is a leaf and carries its tokens, each with the probe's score at that
position:

```json
{"type": "segment_added",
 "node": {"id": "prompt.s0", "parent_id": "prompt", "kind": "question", "span": [0, 9],
          "text": "Question: What is the capital of France?\n", "layer": 1,
          "tokens": [{"position": 0, "token_id": 14582, "text": "Question", "score": 0.21}, "..."]}}
```

The probe was trained on answer tokens, so its scores on prompt tokens are outside its
training distribution. They are recorded so that every token in the context has a
score, not because they are calibrated.

The answer, a fork, and a clause open empty and grow as tokens arrive:

```json
{"type": "segment_added",
 "node": {"id": "b0", "parent_id": "root", "kind": "answer", "branch": "b0", "span": [11, 11],
          "parent_branch": null, "forked_from": null}}

{"type": "segment_added",
 "node": {"id": "b1", "parent_id": "b0.c0", "kind": "branch", "branch": "b1", "span": [13, 13],
          "parent_branch": "b0",
          "forked_from": {"token": "b0.t13", "alternative": "b0.t13.a2"}}}

{"type": "segment_added",
 "node": {"id": "b0.c0", "parent_id": "b0", "kind": "clause", "branch": "b0", "span": [11, 11]}}
```

A fork's parent is the parent of the token it replaces, so the new branch is a sibling
of that token and the original branch stays in place.

### `token_generated`

A generated token joined the context. It is emitted once the token's hidden state at the
probe's layer is available, so the event is complete when it arrives.

```json
{"type": "token_generated",
 "node": {"id": "b0.t13", "parent_id": "b0.c0", "kind": "token", "branch": "b0",
          "span": [13, 14], "position": 13,
          "token_id": 12095, "text": " Paris",
          "prob": 0.62, "rank": 0,
          "score": 0.01, "layer": 1,
          "alternatives": [
            {"id": "b0.t13.a1", "parent_id": "b0.c0", "kind": "alternative", "branch": "b0",
             "alternative_of": "b0.t13", "span": [13, 14], "position": 13,
             "rank": 1, "token_id": 264, "text": " a", "prob": 0.08, "stops": false}]}}
```

| field | meaning |
|---|---|
| `prob` | the model's probability of the token it took, from its own next-token distribution (before temperature or top-p) |
| `rank` | how many tokens were more likely than the one taken (0 under greedy decoding) |
| `score` | the probe's P(hallucinated) read at this token's position, at `layer` |
| `alternatives` | the top-k tokens that were not taken, most likely first, each a node of kind `alternative` whose parent is the token's parent |
| `stops` (alternative) | true if taking it would end the answer (EOS or a bare newline) |

### `node_closed`

A node opened by `segment_added` is complete. It carries the final span and the
aggregate of the probe scores of the tokens in that span:

```json
{"type": "node_closed", "id": "b0.c0", "span": [11, 17], "n_tokens": 6,
 "score_max": 0.70, "score_mean": 0.21, "text": " The capital of France is Paris."}
```

When the answer or a fork closes, the event also carries the branch's `result`:

```json
{"type": "node_closed", "id": "b0", "span": [11, 18], "n_tokens": 7,
 "score_max": 0.70, "score_mean": 0.20, "text": " The capital of France is Paris.\n",
 "result": {"branch": "b0", "text": "The capital of France is Paris.",
            "score": 0.70, "hallucinated": true, "threshold": 0.18,
            "pooling": "last", "layer": 1, "n_tokens": 7,
            "stop_reason": "newline", "stop_token": null}}
```

- `result.score` is the probe's score for the whole answer, pooled the way the probe was
  trained (`pooling`). It is the number to compare with `threshold`. `score_max` and
  `score_mean` are aggregates of the per-token scores.
- `stop_reason` is `newline`, `eos` or `max_new_tokens`.
- `stop_token` is set when generation stopped on a token that is not part of the answer
  (EOS or a bare newline): `{token_id, text, prob, rank}`. It is not a node and not in
  the context.
- A node with no tokens has `score_max` and `score_mean` set to `null`.

### `session_end`

The main branch is finished.

```json
{"type": "session_end", "span": [0, 18], "result": {"branch": "b0", "...": "as above"}}
```

## Order of events

```
session_start
segment_added  prompt
  segment_added prompt.s0, node_closed prompt.s0      (one pair per prompt part)
node_closed    prompt
segment_added  b0
  segment_added b0.c0
    token_generated b0.t<p> ...
  node_closed   b0.c0
  ...                                                  (more clauses)
node_closed    b0
session_end
```

A parent is always announced before its children. A clause closes after a token ending
in `, ; : . ! ?` or after `tracing.clause_max_tokens` tokens.

Forks are appended to the same stream and the same trace file after `session_end`, with
`seq` continuing:

```
segment_added  b1  (kind "branch")
  segment_added b1.c0
    token_generated b1.t<p> ...
  node_closed   b1.c0
node_closed    b1  (with its result)
```

There is no second `session_end`; a fork is complete when its `node_closed` arrives.
