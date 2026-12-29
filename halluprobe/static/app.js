// The GUI: receives trace events over the WebSocket, rebuilds the tree with tree.js and
// renders it. Live sessions and replays arrive through the same channel and take the
// same path through this file.
//
// All model output is inserted with textContent / SVG text nodes, never as HTML.

import { BRANCH_KINDS, ContextTree, MAIN_BRANCH, PROMPT_PARTS } from "./tree.js";

const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";

const state = {
  tree: new ContextTree(),
  info: null, // /api/info: the loaded model and probe
  threshold: 0.5,
  selected: null, // node id
  collapsed: new Set(), // node ids whose children are hidden
  altsOpen: new Set(), // token ids whose alternatives are shown
  contextBranch: MAIN_BRANCH,
  metric: "max", // how parents are coloured: max or mean of their tokens
  follow: true,
  activity: "idle", // idle | generating | forking | replaying
  connected: false,
  lastToken: null,
  scrollTo: null,
};

// -- small helpers ----------------------------------------------------------------------------

function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value == null || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "text") el.textContent = value;
    else if (key === "style") Object.assign(el.style, value);
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) if (child != null) el.append(child);
  return el;
}

function svg(tag, attrs = {}, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) if (value != null) el.setAttribute(key, value);
  for (const child of children.flat()) if (child != null) el.append(child);
  return el;
}

const fmt = (x) => (x == null ? "–" : x.toFixed(2));
const pct = (p) => (p == null ? "–" : p >= 0.0995 ? `${(p * 100).toFixed(0)}%` : `${(p * 100).toFixed(1)}%`);
const visible = (text) =>
  text
    .replace(/\n/g, "↵")
    .replace(/\t/g, "⇥")
    .replace(/^ +| +$/g, (m) => "␣".repeat(m.length));
const clip = (text, n) => (text.length > n ? text.slice(0, Math.max(1, n - 1)) + "…" : text);

const KIND_NAMES = {
  session: "Session",
  prompt: "Prompt",
  instructions: "Instructions",
  document: "Document",
  question: "Question",
  answer_cue: "Answer cue",
  answer: "Answer",
  branch: "Fork",
  clause: "Clause",
  token: "Token",
  alternative: "Alternative (not taken)",
};

// -- colour: diverging scale centred on the validation threshold ---------------------------------

let palette = null;

function readPalette() {
  const style = getComputedStyle(document.documentElement);
  const rgb = (name) => {
    const hex = style.getPropertyValue(name).trim().replace("#", "");
    return [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16));
  };
  palette = { low: rgb("--score-low"), mid: rgb("--score-mid"), high: rgb("--score-high") };
}

function scoreColor(score) {
  if (score == null) return null;
  const thr = state.threshold;
  const below = score < thr;
  const t = below ? (thr > 0 ? (thr - score) / thr : 0) : thr < 1 ? (score - thr) / (1 - thr) : 0;
  const pole = below ? palette.low : palette.high;
  const rgb = palette.mid.map((m, i) => Math.round(m + (pole[i] - m) * Math.min(1, Math.max(0, t))));
  const luminance = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255;
  return { fill: `rgb(${rgb.join(",")})`, ink: luminance > 0.55 ? "#191919" : "#ffffff" };
}

const flagged = (score) => score != null && score >= state.threshold;

// -- reading the tree ---------------------------------------------------------------------------

const isParent = (node) => node.kind !== "token" && node.kind !== "alternative";

// max / mean of a parent's tokens: stored once the node is closed, computed live before that.
function aggregates(node) {
  return node.closed && node.n_tokens !== undefined ? node : state.tree.scores(node.id);
}

function nodeScore(node) {
  if (node.kind === "alternative") return null;
  if (node.kind === "token") return node.score;
  const a = aggregates(node);
  return state.metric === "max" ? a.score_max : a.score_mean;
}

function nodeText(node) {
  if (node.text !== undefined) return node.text;
  return state.tree
    .tokensIn(node.id)
    .map((t) => t.text)
    .join("");
}

// Children in display order. Under a clause, a token's alternatives (when expanded) and
// any fork taken from it follow the token, as its sibling branches.
function displayChildren(node) {
  if (state.collapsed.has(node.id)) return [];
  const kids = state.tree.children(node.id);
  if (node.kind !== "clause") return kids;
  const forks = kids.filter((k) => k.kind === "branch");
  const out = [];
  for (const kid of kids) {
    if (kid.kind !== "token") continue;
    out.push(kid);
    if (state.altsOpen.has(kid.id)) for (const alt of kid.alternatives) out.push(state.tree.get(alt));
    for (const fork of forks) if (fork.forked_from.token === kid.id) out.push(fork);
  }
  return out;
}

// -- tree rendering -----------------------------------------------------------------------------

const COL = 222; // horizontal distance between depths
const ROW = 30; // vertical distance between leaves
const W = 192; // node width
const H = 24; // node height
const PAD = 14;
const CHAR = 6.95; // approximate width of one 11.5px monospace character

function layout() {
  const items = [];
  const edges = [];
  let row = 0;
  const place = (node, depth, parent) => {
    const item = { node, x: PAD + depth * COL + (node.kind === "alternative" ? 16 : 0), y: 0 };
    items.push(item);
    const kids = displayChildren(node);
    if (kids.length === 0) {
      item.y = PAD + row * ROW;
      row += 1;
    } else {
      const placed = kids.map((kid) => place(kid, depth + 1, item));
      item.y = (placed[0].y + placed[placed.length - 1].y) / 2;
    }
    if (parent) edges.push([parent, item]);
    return item;
  };
  const root = state.tree.get("root");
  if (root) place(root, 0, null);
  const width = Math.max(...items.map((i) => i.x), 0) + W + 40;
  return { items, edges, width, height: PAD * 2 + Math.max(row, 1) * ROW };
}

function toggleInfo(node) {
  if (node.kind === "token") {
    if (!node.alternatives.length) return null;
    const open = state.altsOpen.has(node.id);
    return { open, title: `${open ? "Hide" : "Show"} the ${node.alternatives.length} alternatives the model considered` };
  }
  if (!isParent(node) || node.children.length === 0) return null;
  const open = !state.collapsed.has(node.id);
  return { open, title: open ? "Collapse" : "Expand" };
}

function toggle(node) {
  const set = node.kind === "token" ? state.altsOpen : state.collapsed;
  if (set.has(node.id)) set.delete(node.id);
  else set.add(node.id);
  render();
}

function nodeLabel(node) {
  const score = nodeScore(node);
  let kind = "";
  let body = "";
  let value = score == null ? "" : `${flagged(score) ? "▲" : ""}${fmt(score)}`;
  switch (node.kind) {
    case "session":
      kind = "Session";
      break;
    case "prompt":
      kind = "Prompt";
      break;
    case "answer":
      kind = "Answer";
      body = visible(nodeText(node)).trim();
      break;
    case "branch":
      kind = `Fork ${node.id}`;
      body = visible(nodeText(node)).trim();
      break;
    case "clause":
      body = visible(nodeText(node));
      break;
    case "token":
      body = visible(node.text);
      break;
    case "alternative":
      body = visible(node.text);
      value = `p ${pct(node.prob)}`;
      break;
    default: // prompt parts
      body = visible(node.text).trim();
      // "Question: ..." already names itself; only add the kind when the text does not.
      kind = body.toLowerCase().startsWith(KIND_NAMES[node.kind].toLowerCase()) ? "" : KIND_NAMES[node.kind];
  }
  const width = node.kind === "alternative" ? W - 16 : W;
  const budget = Math.floor((width - 18 - value.length * CHAR - (value ? 8 : 0)) / CHAR);
  const kindShown = clip(kind, budget);
  const bodyShown = budget - kindShown.length - 1 > 2 ? clip(body, budget - kindShown.length - (kind ? 1 : 0)) : "";
  return { kind: kindShown, body: bodyShown, value, width };
}

function describe(node) {
  const parts = [`${KIND_NAMES[node.kind]} ${node.id}`, `tokens [${node.span[0]}, ${node.span[1]})`];
  if (node.kind === "token") parts.push(`probe score ${fmt(node.score)}`, `probability ${pct(node.prob)}`);
  else if (node.kind === "alternative") parts.push(`probability ${pct(node.prob)}`);
  else {
    const a = aggregates(node);
    parts.push(`max ${fmt(a.score_max)}`, `mean ${fmt(a.score_mean)}`);
  }
  return parts.join(" · ");
}

function renderTree() {
  const el = $("tree");
  const focused = document.activeElement?.closest?.("#tree .node")?.dataset.id;
  const { items, edges, width, height } = layout();
  $("tree-empty").hidden = items.length > 0;
  el.setAttribute("width", items.length ? width : 0);
  el.setAttribute("height", items.length ? height : 0);
  const out = [];

  for (const [parent, child] of edges) {
    const x1 = parent.x + (parent.node.kind === "alternative" ? W - 16 : W) + (toggleInfo(parent.node) ? 18 : 0);
    const y1 = parent.y + H / 2;
    const x2 = child.x;
    const y2 = child.y + H / 2;
    const mid = (x1 + x2) / 2;
    const dashed = child.node.kind === "alternative" || child.node.kind === "branch";
    out.push(svg("path", { class: `edge${dashed ? " alt" : ""}`, d: `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}` }));
  }

  for (const { node, x, y } of items) {
    const label = nodeLabel(node);
    const colour = scoreColor(nodeScore(node));
    const classes = ["node", node.kind];
    if (node.id === state.selected) classes.push("selected");
    if (!node.closed) classes.push("open");
    const group = svg("g", {
      class: classes.join(" "),
      transform: `translate(${x},${y})`,
      tabindex: 0,
      role: "treeitem",
      "aria-label": describe(node),
      "aria-selected": node.id === state.selected,
      "data-id": node.id,
    });
    group.append(svg("title", {}, describe(node)));
    const box = svg("rect", { class: "box", width: label.width, height: H, rx: 6 });
    if (colour) box.style.fill = colour.fill;
    else box.style.fill = "var(--surface)";
    group.append(box);
    const ink = colour ? colour.ink : "var(--ink)";
    const text = svg("text", { x: 8, y: 16, fill: ink });
    if (label.kind) text.append(svg("tspan", { class: "kind" }, label.kind + (label.body ? " " : "")));
    if (label.body) text.append(svg("tspan", { class: "label" }, label.body));
    group.append(text);
    if (label.value) group.append(svg("text", { class: "value", x: label.width - 8, y: 16, fill: ink }, label.value));
    group.addEventListener("click", () => select(node.id));
    group.addEventListener("dblclick", () => toggleInfo(node) && toggle(node));
    group.addEventListener("keydown", (event) => {
      const info = toggleInfo(node);
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        select(node.id);
      } else if (info && ((event.key === "ArrowRight" && !info.open) || (event.key === "ArrowLeft" && info.open))) {
        event.preventDefault();
        toggle(node);
      }
    });
    out.push(group);

    const info = toggleInfo(node);
    if (info) {
      const button = svg("g", { class: "toggle", transform: `translate(${x + label.width + 9},${y + H / 2})` });
      button.append(svg("title", {}, info.title), svg("circle", { r: 7 }), svg("text", { y: 3.5 }, info.open ? "−" : "+"));
      button.addEventListener("click", (event) => {
        event.stopPropagation();
        toggle(node);
      });
      out.push(button);
    }
  }

  el.replaceChildren(...out);
  if (focused) el.querySelector(`.node[data-id="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
  if (state.scrollTo) {
    el.querySelector(`.node[data-id="${CSS.escape(state.scrollTo)}"]`)?.scrollIntoView({ block: "nearest", inline: "nearest" });
    state.scrollTo = null;
  }
}

// -- context window -------------------------------------------------------------------------------

function renderContext() {
  const tree = state.tree;
  const el = $("context");
  const tabs = $("branch-tabs");
  if (!tree.session) {
    el.replaceChildren();
    tabs.replaceChildren();
    $("context-meta").textContent = "";
    return;
  }
  const branches = tree.branches();
  const branch = branches.includes(state.contextBranch) ? state.contextBranch : MAIN_BRANCH;
  tabs.replaceChildren(
    ...(branches.length > 1 ? branches : []).map((id) =>
      h("button", { type: "button", role: "tab", "aria-selected": String(id === branch), text: id, onclick: () => select(id) }),
    ),
  );
  const tokens = tree.contextTokens(branch);
  const selected = state.selected ? tree.get(state.selected) : null;
  const span = selected && tree.branchOf(selected.id) === branch ? selected.span : null;
  const parts = new Set(PROMPT_PARTS);
  const out = [];
  let inPrompt = true;
  for (const token of tokens) {
    if (inPrompt && !parts.has(tree.get(token.node_id).kind)) {
      inPrompt = false;
      out.push(h("span", { class: "marker", text: "▸ generated" }));
    }
    const colour = scoreColor(token.score);
    const classes = ["tok"];
    if (span && token.position >= span[0] && token.position < span[1]) {
      classes.push("in-span");
      if (token.position === span[0]) classes.push("first");
      if (token.position === span[1] - 1) classes.push("last");
    }
    out.push(
      h("span", {
        class: classes.join(" "),
        style: { background: colour.fill, color: colour.ink },
        title: `position ${token.position} · probe score ${fmt(token.score)} · ${token.node_id}`,
        text: token.text.replace(/\n/g, "↵\n"),
        onclick: () => select(token.node_id),
      }),
    );
  }
  el.replaceChildren(...out);
  const generated = tokens.filter((t) => !parts.has(tree.get(t.node_id).kind)).length;
  $("context-meta").textContent =
    `branch ${branch} · ${tokens.length} tokens (${tokens.length - generated} prompt, ${generated} generated)` +
    (span ? ` · outlined: ${selected.id} [${span[0]}, ${span[1]})` : "");
  el.querySelector(".tok.in-span.first")?.scrollIntoView({ block: "nearest" });
}

// -- details panel --------------------------------------------------------------------------------

function meter(name, value, { colour = true, threshold = false, text = null } = {}) {
  const c = colour ? scoreColor(value) : null;
  const track = h("div", { class: "track" });
  if (value != null) {
    track.append(h("div", { class: "fill", style: { width: `${Math.max(0, Math.min(1, value)) * 100}%`, background: c ? c.fill : "var(--ink-2)" } }));
  }
  if (threshold) track.append(h("div", { class: "tick", style: { left: `${state.threshold * 100}%` }, title: `threshold ${fmt(state.threshold)}` }));
  return h("div", { class: "meter" }, h("span", { class: "name", text: name }), track, h("span", { class: "num", text: text ?? fmt(value) }));
}

function link(id) {
  return h("a", { text: id, onclick: () => select(id), tabindex: 0, onkeydown: (e) => e.key === "Enter" && select(id) });
}

function forkButton(alt) {
  const idle = state.activity === "idle" && state.connected;
  return h("button", {
    type: "button",
    class: "small",
    text: "Fork",
    disabled: !idle || alt.stops,
    title: alt.stops ? "This token would end the answer, so there is nothing to regenerate" : `Regenerate from this token as a new branch`,
    onclick: () => send({ action: "fork", session_id: state.tree.session.session_id, alternative: alt.id }, "forking"),
  });
}

function resultBlock(result) {
  const out = [h("h4", { text: `Probe score for the whole answer (${result.pooling === "last" ? "read at the last answer token" : "mean over answer tokens"})` })];
  out.push(meter("Answer score", result.score, { threshold: true }));
  const verdict =
    result.score == null ? "No answer tokens to score" : result.hallucinated ? "▲ At or above the threshold: flagged as hallucinated" : "Below the threshold: not flagged";
  out.push(h("p", { class: "note" }, h("span", { class: "verdict", text: verdict })));
  const stop = { newline: "the first newline", eos: "end of sequence", max_new_tokens: "the token limit" }[result.stop_reason] || result.stop_reason;
  const stopToken = result.stop_token ? ` (token ${JSON.stringify(result.stop_token.text)}, probability ${pct(result.stop_token.prob)})` : "";
  out.push(h("p", { class: "note", text: `Generation stopped at ${stop}${stopToken}.` }));
  return out;
}

function renderDetails() {
  const tree = state.tree;
  const el = $("details");
  const node = state.selected ? tree.get(state.selected) : null;
  if (!node) {
    el.replaceChildren(h("p", { class: "note", text: "Select a node in the tree, or a token in the context window, to trace its score back to the tokens and layer that produced it." }));
    return;
  }
  const out = [h("h3", { text: KIND_NAMES[node.kind] })];
  const [start, end] = node.span;
  const layer = tree.session.probe.layer;
  const rows = [
    ["ID", node.id],
    ["Parent", node.parent_id ? link(node.parent_id) : "none (root)"],
    ["Kind", node.kind],
    ["Branch", tree.branchOf(node.id)],
    ["Token span", `[${start}, ${end}) · ${end - start} token${end - start === 1 ? "" : "s"}`],
    ["Probe layer", String(layer)],
  ];
  if (node.kind === "token" || node.kind === "alternative") {
    rows.push(["Token id", String(node.token_id)], ["Rank", `${node.rank} (${node.rank === 0 ? "the most likely token" : `${node.rank} more likely`})`]);
  }
  if (node.kind === "alternative") rows.push(["Alternative of", link(node.alternative_of)]);
  if (node.kind === "branch") rows.push(["Forked from", link(node.forked_from.token)], ["Took", link(node.forked_from.alternative)]);
  if (!node.closed) rows.push(["State", "still generating"]);
  out.push(h("dl", {}, rows.flatMap(([k, v]) => [h("dt", { text: k }), h("dd", {}, v)])));

  const text = node.kind === "session" ? tree.session.input.question : nodeText(node);
  if (text) out.push(h("div", { class: "text-box", text: node.kind === "token" || node.kind === "alternative" ? visible(text) : text }));

  if (node.kind === "token") {
    out.push(meter("Probe score", node.score, { threshold: true }));
    out.push(meter("Probability", node.prob, { colour: false, text: pct(node.prob) }));
    out.push(h("p", { class: "note", text: `Score read from the hidden state at layer ${layer}, context position ${node.position}. Tick = threshold ${fmt(state.threshold)}.` }));
    const alts = node.alternatives.map((id) => tree.get(id));
    const table = h("table", { class: "mini" }, h("tr", {}, h("th", { text: "Token" }), h("th", { class: "num", text: "Probability" }), h("th", {})));
    table.append(h("tr", { class: "current" }, h("td", { class: "tok", text: visible(node.text) }), h("td", { class: "num", text: pct(node.prob) }), h("td", { text: "taken" })));
    for (const alt of alts) {
      table.append(
        h("tr", {}, h("td", { class: "tok" }, link(alt.id), ` ${visible(alt.text)}`), h("td", { class: "num", text: pct(alt.prob) }), h("td", {}, forkButton(alt))),
      );
    }
    out.push(h("h4", { text: "What the model considered here" }), table);
  } else if (node.kind === "alternative") {
    out.push(meter("Probability", node.prob, { colour: false, text: pct(node.prob) }));
    out.push(
      h("p", { class: "note", text: "This token was considered but not taken, so it never entered the context and has no probe score. Fork to regenerate from it; the original branch is kept." }),
      forkButton(node),
    );
  } else {
    const a = aggregates(node);
    out.push(meter("Max of tokens", a.score_max, { threshold: true }), meter("Mean of tokens", a.score_mean, { threshold: true }));
    out.push(h("p", { class: "note", text: `Aggregates the probe scores of the ${a.n_tokens} tokens at positions [${start}, ${end}) of branch ${tree.branchOf(node.id)}, layer ${layer}. Tick = threshold ${fmt(state.threshold)}.` }));
    if (node.result) out.push(...resultBlock(node.result));
    if (node.kind === "session") {
      if (tree.result) out.push(...resultBlock(tree.result));
      const { model, probe, generation } = tree.session;
      const settings = [
        ["Model", model],
        ["Probe", `${probe.arch}, layer ${probe.layer}, ${probe.pooling} pooling`],
        ["Threshold", fmt(probe.threshold)],
        ["Decoding", generation.do_sample ? `sampling (T ${generation.temperature}, top-p ${generation.top_p})` : "greedy"],
        ["Seed", String(generation.seed)],
        ["Token limit", String(generation.max_new_tokens)],
        ["Session", tree.session.session_id],
      ];
      out.push(h("h4", { text: "Session settings" }), h("dl", {}, settings.flatMap(([k, v]) => [h("dt", { text: k }), h("dd", { text: v })])));
    }
    if (PROMPT_PARTS.includes(node.kind) || node.kind === "prompt") {
      out.push(h("p", { class: "note", text: "The probe was trained on answer tokens only. Scores on prompt tokens are shown for completeness and are outside its training distribution." }));
    }
    if (PROMPT_PARTS.includes(node.kind)) {
      const table = h("table", { class: "mini" }, h("tr", {}, h("th", { class: "num", text: "Pos" }), h("th", { text: "Token" }), h("th", { class: "num", text: "Score" })));
      for (const t of node.tokens) {
        const c = scoreColor(t.score);
        table.append(
          h("tr", {}, h("td", { class: "num", text: String(t.position) }), h("td", { class: "tok", text: visible(t.text) }), h("td", { class: "num" }, h("span", { class: "swatch", style: { background: c.fill } }), fmt(t.score))),
        );
      }
      out.push(h("h4", { text: "Tokens" }), table);
    }
  }
  el.replaceChildren(...out);
}

function renderBranches() {
  const tree = state.tree;
  const el = $("branches");
  const ids = tree.branches();
  if (!ids.length) {
    el.replaceChildren(h("p", { class: "note", text: "Fork from any generated token (select it, then pick an alternative) to compare branches here." }));
    return;
  }
  const table = h(
    "table",
    { class: "mini" },
    h("tr", {}, h("th", { text: "Branch" }), h("th", { text: "Answer" }), h("th", { class: "num", text: "Score" }), h("th", { class: "num", text: "Max" }), h("th", { class: "num", text: "Mean" })),
  );
  for (const id of ids) {
    const node = tree.get(id);
    const a = aggregates(node);
    const result = node.result;
    const colour = scoreColor(result ? result.score : null);
    const full = tree
      .contextTokens(id)
      .filter((t) => tree.get(t.node_id).kind === "token")
      .map((t) => t.text)
      .join("");
    const from = node.forked_from ? ` (from ${node.forked_from.token})` : "";
    table.append(
      h(
        "tr",
        { class: `clickable${id === state.contextBranch ? " current" : ""}`, onclick: () => select(id), title: `Select ${id}${from}` },
        h("td", {}, colour ? h("span", { class: "swatch", style: { background: colour.fill } }) : null, id),
        h("td", { class: "tok", text: visible(full).trim() || "(empty)" }),
        h("td", { class: "num", text: result ? `${flagged(result.score) ? "▲" : ""}${fmt(result.score)}` : "…" }),
        h("td", { class: "num", text: fmt(a.score_max) }),
        h("td", { class: "num", text: fmt(a.score_mean) }),
      ),
    );
  }
  const note = ids.length > 1 ? "Score = probe score for the whole answer. Max and mean cover each branch's own tokens." : "Fork from a generated token to add a branch and compare scores.";
  el.replaceChildren(table, h("p", { class: "note", style: { marginTop: "8px" }, text: note }));
}

function renderLegend() {
  const thr = state.threshold;
  const css = (rgb) => `rgb(${rgb.join(",")})`;
  const bar = h("div", {
    class: "legend-bar",
    style: { background: `linear-gradient(to right, ${css(palette.low)} 0%, ${css(palette.mid)} ${thr * 100}%, ${css(palette.high)} 100%)` },
  });
  bar.append(h("div", { class: "legend-tick", style: { left: `calc(${thr * 100}% - 1px)` } }));
  $("legend").replaceChildren(
    h("span", { text: "Probe score 0" }),
    bar,
    h("span", { text: "1" }),
    h("span", {}, "threshold ", h("b", { text: fmt(thr) }), " · ▲ = at or above"),
  );
}

// -- render scheduling ----------------------------------------------------------------------------

let scheduled = false;
function render() {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    renderTree();
    renderContext();
    renderDetails();
    renderBranches();
  });
}

function select(id) {
  const node = state.tree.get(id);
  if (!node) return;
  state.selected = id;
  state.contextBranch = state.tree.branchOf(id);
  // Make sure the node is visible in the tree.
  for (let parent = state.tree.get(node.parent_id); parent; parent = state.tree.get(parent.parent_id)) state.collapsed.delete(parent.id);
  if (node.kind === "alternative") state.altsOpen.add(node.alternative_of);
  state.scrollTo = id;
  render();
}

// -- status, errors, controls ---------------------------------------------------------------------

function setStatus(kind, text) {
  $("status").dataset.state = kind;
  $("status").textContent = text;
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

function setActivity(activity) {
  state.activity = activity;
  const idle = activity === "idle";
  $("generate").disabled = !idle || !state.connected;
  $("replay").disabled = !(idle || activity === "replaying") || !state.connected || !$("trace-select").value;
  $("stop").disabled = activity !== "replaying";
  if (state.connected) {
    const text = { idle: "Ready", generating: "Generating…", forking: "Generating a fork…", replaying: "Replaying…" }[activity];
    setStatus(idle ? "ready" : "busy", text);
  }
  renderDetails(); // fork buttons depend on activity
}

function send(message, activity) {
  if (!state.connected) return showError("Not connected to the server.");
  showError("");
  state.socket.send(JSON.stringify(message));
  if (activity) setActivity(activity);
}

function resetSession() {
  state.tree = new ContextTree();
  state.selected = null;
  state.collapsed = new Set();
  state.altsOpen = new Set();
  state.contextBranch = MAIN_BRANCH;
  state.lastToken = null;
}

function onEvent(event) {
  if (event.type === "session_start") {
    resetSession();
    state.threshold = event.probe.threshold;
    renderLegend();
  } else if (!state.tree.session || state.tree.session.session_id !== event.session_id) {
    return; // an event for a session we are not showing
  }
  state.tree.apply(event);
  if (event.type === "token_generated") {
    state.lastToken = event.node.id;
    if (state.follow) state.scrollTo = event.node.id;
  }
  if (event.type === "segment_added" && BRANCH_KINDS.includes(event.node.kind)) {
    state.contextBranch = event.node.id; // show the branch that is being generated
    if (event.node.kind === "branch") state.selected = event.node.id;
  }
  render();
}

function onMessage(message) {
  if (message.kind === "event") {
    try {
      onEvent(message.event);
    } catch (err) {
      showError(`Could not apply an event: ${err.message}`);
    }
  } else if (message.kind === "done") {
    setActivity("idle");
    if (!state.selected && state.tree.get(MAIN_BRANCH)) select(MAIN_BRANCH);
    if (message.source === "live") loadTraces(message.session_id);
    render();
  } else if (message.kind === "error") {
    showError(message.message);
    setActivity("idle");
  }
}

async function loadTraces(selectId) {
  const select_ = $("trace-select");
  try {
    const traces = await (await fetch("/api/traces")).json();
    const previous = selectId || select_.value;
    if (!traces.length) {
      select_.replaceChildren(h("option", { value: "", text: "No saved sessions yet" }));
    } else {
      select_.replaceChildren(
        ...traces.map((t) =>
          h("option", {
            value: t.session_id,
            text: `${t.created_at.replace("T", " ").slice(0, 19)} · ${clip(t.question, 48)}${t.score == null ? "" : ` · ${fmt(t.score)}`}${t.branches > 1 ? ` · ${t.branches} branches` : ""}`,
          }),
        ),
      );
      if (traces.some((t) => t.session_id === previous)) select_.value = previous;
    }
  } catch (err) {
    showError(`Could not list saved sessions: ${err.message}`);
  }
  setActivity(state.activity);
}

async function loadInfo() {
  try {
    const info = await (await fetch("/api/info")).json();
    state.info = info;
    if (!state.tree.session) state.threshold = info.threshold;
    const chip = (label, value) => h("span", { class: "chip" }, `${label} `, h("b", { text: value }));
    $("info").replaceChildren(
      chip("model", info.model),
      chip("probe", `${info.arch} at layer ${info.layer}`),
      chip("pooling", info.pooling),
      chip("threshold", fmt(info.threshold)),
    );
    $("seed").value = info.seed;
    $("max-new-tokens").value = info.generation.max_new_tokens;
    $("do-sample").checked = info.generation.do_sample;
    $("temperature").value = info.generation.temperature;
    $("top-p").value = info.generation.top_p;
    renderLegend();
  } catch (err) {
    showError(`Could not load model information: ${err.message}`);
  }
}

// ?session=<session id>&select=<node id>&alts=<token id> opens a saved session directly,
// without pacing: the saved events go through the same onEvent path as live ones.
async function openFromUrl() {
  const params = new URLSearchParams(location.search);
  const id = params.get("session");
  if (!id) return;
  try {
    const response = await fetch(`/api/traces/${encodeURIComponent(id)}`);
    if (!response.ok) throw new Error(`no saved session ${id}`);
    for (const event of await response.json()) onEvent(event);
    if (params.get("alts") && state.tree.get(params.get("alts"))) state.altsOpen.add(params.get("alts"));
    select(state.tree.get(params.get("select")) ? params.get("select") : MAIN_BRANCH);
    $("trace-select").value = id;
  } catch (err) {
    showError(`Could not open the session: ${err.message}`);
  }
}

function connect() {
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  state.socket = socket;
  socket.onopen = () => {
    state.connected = true;
    setActivity("idle");
  };
  socket.onmessage = (message) => onMessage(JSON.parse(message.data));
  socket.onclose = () => {
    state.connected = false;
    state.activity = "idle";
    setActivity("idle");
    setStatus("error", "Disconnected. Reconnecting…");
    setTimeout(connect, 1500);
  };
}

function wireControls() {
  $("prompt-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const number = (id) => ($(id).value === "" ? null : Number($(id).value));
    send(
      {
        action: "generate",
        question: $("question").value,
        instructions: $("instructions").value.trim() || null,
        documents: $("documents").value.split(/\n\s*\n/).map((d) => d.trim()).filter(Boolean),
        seed: number("seed"),
        max_new_tokens: number("max-new-tokens"),
        do_sample: $("do-sample").checked,
        temperature: number("temperature"),
        top_p: number("top-p"),
      },
      "generating",
    );
  });
  $("question").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) $("prompt-form").requestSubmit();
  });
  $("replay").addEventListener("click", () => {
    const id = $("trace-select").value;
    if (id) send({ action: "replay", session_id: id, speed: Number($("speed").value) }, "replaying");
  });
  $("speed").addEventListener("change", () => {
    if (state.activity === "replaying") send({ action: "speed", value: Number($("speed").value) });
  });
  $("stop").addEventListener("click", () => {
    send({ action: "stop" });
    setActivity("idle");
  });
  $("trace-select").addEventListener("change", () => setActivity(state.activity));
  $("parent-metric").addEventListener("change", (event) => {
    state.metric = event.target.value;
    render();
  });
  $("follow").addEventListener("change", (event) => (state.follow = event.target.checked));
  $("expand-all").addEventListener("click", () => {
    state.collapsed.clear();
    render();
  });
  $("collapse-all").addEventListener("click", () => {
    for (const node of state.tree.nodes.values()) if (node.kind === "clause") state.collapsed.add(node.id);
    render();
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    readPalette();
    renderLegend();
    render();
  });
}

readPalette();
wireControls();
setActivity("idle");
setStatus("busy", "Connecting…");
render();
await loadInfo();
await loadTraces();
await openFromUrl();
connect();
