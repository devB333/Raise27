// Rebuilds the context tree of a session from its event stream.
//
// This is the browser's version of halluprobe/tree.py and must stay in step with it
// (tests/test_server.py runs both on the same trace and compares the results).
// It has no DOM dependencies, so it also runs under Node.

export const MAIN_BRANCH = "b0";
export const PROMPT_PARTS = ["instructions", "document", "question", "answer_cue"];
export const BRANCH_KINDS = ["answer", "branch"];

export function aggregate(scores) {
  if (scores.length === 0) return { n_tokens: 0, score_max: null, score_mean: null };
  let sum = 0;
  for (const s of scores) sum += s;
  return { n_tokens: scores.length, score_max: Math.max(...scores), score_mean: sum / scores.length };
}

export class ContextTree {
  constructor() {
    this.session = null; // session metadata (id, model, probe, generation, input)
    this.nodes = new Map(); // id -> node, in creation order
    this.result = null; // outcome of the main branch, set by session_end
    this.lastSeq = -1;
    this.lastT = 0;
  }

  static fromEvents(events) {
    const tree = new ContextTree();
    for (const event of events) tree.apply(event);
    return tree;
  }

  // -- building ---------------------------------------------------------------------------

  apply(event) {
    if (event.seq <= this.lastSeq) throw new Error(`Event ${event.seq} arrived after event ${this.lastSeq}`);
    this.lastSeq = event.seq;
    this.lastT = event.t;
    switch (event.type) {
      case "session_start": {
        const { session_id, created_at, model, probe, generation, input } = event;
        this.session = { session_id, created_at, model, probe, generation, input };
        this._add(event.root);
        break;
      }
      case "segment_added":
        this._add(event.node);
        break;
      case "token_generated": {
        const { alternatives, ...token } = event.node;
        token.alternatives = alternatives.map((alt) => alt.id);
        const node = this._add(token);
        for (const alt of alternatives) this._add(alt);
        this._grow(node);
        break;
      }
      case "node_closed": {
        const node = this.nodes.get(event.id);
        for (const key of ["n_tokens", "score_max", "score_mean", "text"]) node[key] = event[key];
        node.span = [...event.span];
        node.closed = true;
        if ("result" in event) node.result = event.result;
        break;
      }
      case "session_end": {
        const root = this.nodes.get("root");
        root.span = [...event.span];
        Object.assign(root, { closed: true, text: this.contextText() }, this.scores("root"));
        this.result = event.result;
        break;
      }
      default:
        throw new Error(`Unknown event type ${event.type}`);
    }
  }

  _add(source) {
    const node = { ...source };
    if (this.nodes.has(node.id)) throw new Error(`Duplicate node id ${node.id}`);
    if (node.parent_id !== null) {
      const parent = this.nodes.get(node.parent_id);
      if (!parent) throw new Error(`Node ${node.id} arrived before its parent ${node.parent_id}`);
      parent.children.push(node.id);
    }
    node.span = [...node.span];
    node.children = [];
    node.closed = node.kind === "token" || node.kind === "alternative";
    this.nodes.set(node.id, node);
    return node;
  }

  // While a branch is being generated, stretch its open ancestors over the new token.
  _grow(token) {
    const end = token.span[1];
    let node = this.nodes.get(token.parent_id);
    while (node && node.branch === token.branch) {
      node.span[1] = Math.max(node.span[1], end);
      node = this.nodes.get(node.parent_id);
    }
    if (token.branch === MAIN_BRANCH) {
      const root = this.nodes.get("root");
      root.span[1] = Math.max(root.span[1], end);
    }
  }

  // -- reading ----------------------------------------------------------------------------

  get(id) {
    return this.nodes.get(id);
  }

  children(id) {
    return this.nodes.get(id).children.map((child) => this.nodes.get(child));
  }

  branches() {
    return [...this.nodes.values()].filter((n) => BRANCH_KINDS.includes(n.kind)).map((n) => n.id);
  }

  // The branch whose context window a node's span refers to (prompt nodes: the main branch).
  branchOf(id) {
    return this.nodes.get(id).branch || MAIN_BRANCH;
  }

  branchTokens(branchId) {
    return [...this.nodes.values()].filter((n) => n.kind === "token" && n.branch === branchId);
  }

  promptParts() {
    return [...this.nodes.values()].filter((n) => PROMPT_PARTS.includes(n.kind));
  }

  // The leaves that make up a branch's context window, in context order. For a fork:
  // everything its parent branch had before the fork position, then the fork's own tokens.
  contextLeaves(branchId = MAIN_BRANCH) {
    const branch = this.nodes.get(branchId);
    if (!branch) return this.promptParts();
    let inherited;
    if (branch.parent_branch) {
      const start = branch.span[0];
      inherited = this.contextLeaves(branch.parent_branch).filter((leaf) => leaf.span[1] <= start);
    } else {
      inherited = this.promptParts();
    }
    return inherited.concat(this.branchTokens(branchId));
  }

  // One entry per context position: {position, token_id, text, score, node_id}.
  contextTokens(branchId = MAIN_BRANCH) {
    const tokens = [];
    for (const leaf of this.contextLeaves(branchId)) {
      if (leaf.kind === "token") {
        const { position, token_id, text, score } = leaf;
        tokens.push({ position, token_id, text, score, node_id: leaf.id });
      } else {
        for (const t of leaf.tokens) tokens.push({ ...t, node_id: leaf.id });
      }
    }
    return tokens;
  }

  contextText(branchId = MAIN_BRANCH) {
    return this.contextTokens(branchId)
      .map((t) => t.text)
      .join("");
  }

  // The context tokens covered by a node's span, on the node's own branch.
  tokensIn(id) {
    const node = this.nodes.get(id);
    if (node.kind === "alternative") return [];
    const [start, end] = node.span;
    return this.contextTokens(this.branchOf(id)).filter((t) => start <= t.position && t.position < end);
  }

  // max / mean of the probe scores of the tokens in a node's span.
  scores(id) {
    return aggregate(this.tokensIn(id).map((t) => t.score));
  }

  // Canonical form for comparing trees: everything except wall-clock metadata.
  toDict() {
    const { session_id, created_at, ...session } = this.session || {};
    return { session, nodes: Object.fromEntries(this.nodes), result: this.result };
  }
}
