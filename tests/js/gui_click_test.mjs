// Clicks through the context tree GUI in a real headless Chrome, with real mouse and keyboard
// input over the DevTools protocol: Generate, select a token, expand alternatives, Fork, switch
// branches, Replay, Stop, change speed. It is not part of pytest: it needs Chrome, a running
// server (scripts/07_serve.py) with a trained probe, and it saves two sessions under runs/traces.
// No dependencies: Node 22+ has fetch and WebSocket built in.
//
// Usage: node tests/js/gui_click_test.mjs <path to chrome> <empty profile dir> <screenshot dir> [url]
// Run it with the Node and Chrome of the same operating system (both Windows, or both Linux).
import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { join } from "node:path";

const [chromePath, profileDir, shotDir, url = "http://localhost:8000/"] = process.argv.slice(2);
const PORT = 9333;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const results = [];
const problems = []; // console errors and uncaught exceptions seen in the page

const chrome = spawn(chromePath, [
  "--headless=new", "--disable-gpu", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profileDir}`,
  "--window-size=1760,1080", "--no-first-run", "--no-default-browser-check", "about:blank",
], { stdio: "ignore" });

async function pageSocketUrl() {
  for (let i = 0; i < 60; i++) {
    try {
      const targets = await (await fetch(`http://127.0.0.1:${PORT}/json`)).json();
      const page = targets.find((t) => t.type === "page");
      if (page) return page.webSocketDebuggerUrl;
    } catch {}
    await sleep(250);
  }
  throw new Error("Chrome did not open its debugging port");
}

const ws = new WebSocket(await pageSocketUrl());
await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
let nextId = 0;
const pending = new Map();
ws.onmessage = (m) => {
  const msg = JSON.parse(m.data);
  if (msg.id && pending.has(msg.id)) {
    const { resolve, reject } = pending.get(msg.id);
    pending.delete(msg.id);
    msg.error ? reject(new Error(msg.error.message)) : resolve(msg.result);
  } else if (msg.method === "Runtime.exceptionThrown") {
    problems.push("exception: " + (msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text));
  } else if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") {
    problems.push("console.error: " + msg.params.args.map((a) => a.value ?? a.description).join(" "));
  } else if (msg.method === "Log.entryAdded" && msg.params.entry.level === "error") {
    problems.push("log: " + msg.params.entry.text + " " + (msg.params.entry.url || ""));
  }
};
const cdp = (method, params = {}) => new Promise((resolve, reject) => {
  const id = ++nextId;
  pending.set(id, { resolve, reject });
  ws.send(JSON.stringify({ id, method, params }));
});

async function js(expression) {
  const r = await cdp("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error("page JS failed: " + (r.exceptionDetails.exception?.description || r.exceptionDetails.text));
  return r.result.value;
}

async function waitFor(expression, label, timeout = 15000) {
  const start = Date.now();
  for (;;) {
    const value = await js(expression);
    if (value) return value;
    if (Date.now() - start > timeout) throw new Error(`timed out waiting for: ${label}`);
    await sleep(40);
  }
}

// A real click: scroll the element into view, check nothing covers it, then press and release the mouse there.
async function click(finder, label) {
  const target = await js(`(() => {
    const el = ${finder};
    if (!el) return { missing: true };
    el.scrollIntoView({ block: "center", inline: "center" });
    const r = el.getBoundingClientRect();
    const x = r.left + r.width / 2, y = r.top + r.height / 2;
    const hit = document.elementFromPoint(x, y);
    return { x, y, w: r.width, h: r.height, covered: !(hit && (el === hit || el.contains(hit))), disabled: !!el.disabled,
             hit: hit ? hit.tagName + "." + (hit.getAttribute("class") || "") : null };
  })()`);
  if (target.missing) throw new Error(`${label}: element not found`);
  if (target.disabled) throw new Error(`${label}: element is disabled`);
  if (target.w < 1 || target.h < 1) throw new Error(`${label}: element has no size`);
  if (target.covered) throw new Error(`${label}: covered by ${target.hit}`);
  const at = { x: target.x, y: target.y, button: "left", clickCount: 1 };
  await cdp("Input.dispatchMouseEvent", { type: "mouseMoved", x: target.x, y: target.y });
  await cdp("Input.dispatchMouseEvent", { type: "mousePressed", ...at });
  await cdp("Input.dispatchMouseEvent", { type: "mouseReleased", ...at });
}

const byId = (id) => `document.getElementById(${JSON.stringify(id)})`;
const status = () => js(`${byId("status")}.textContent`);
const errorText = () => js(`(() => { const e = ${byId("error")}; return e.hidden ? "" : e.textContent; })()`);
const count = (selector) => js(`document.querySelectorAll(${JSON.stringify(selector)}).length`);
const snapshot = () => js(`Array.from(document.querySelectorAll("#tree .node")).map((n) => n.dataset.id + " | " + n.getAttribute("aria-label"))`);
const setSelect = (id, value) => js(`(() => { const s = ${byId(id)}; s.value = ${JSON.stringify(value)}; s.dispatchEvent(new Event("change", { bubbles: true })); return s.value; })()`);

async function step(name, fn) {
  const before = problems.length;
  try {
    const detail = await fn();
    const err = await errorText();
    const fresh = problems.slice(before);
    if (err) throw new Error(`the page shows an error: ${err}`);
    if (fresh.length) throw new Error(`page errors: ${fresh.join("; ")}`);
    results.push({ name, ok: true, detail: detail || "" });
  } catch (e) {
    results.push({ name, ok: false, detail: e.message });
  }
}
const settle = () => js(`new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))`);
const expect = (condition, message) => { if (!condition) throw new Error(message); };

async function screenshot(name) {
  const { data } = await cdp("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(shotDir, name), Buffer.from(data, "base64"));
}

let sessionId = null;
let liveTokens = 0;
let fullTree = null;

try {
  await cdp("Runtime.enable");
  await cdp("Log.enable");
  await cdp("Page.enable");
  await cdp("Emulation.setDeviceMetricsOverride", { width: 1760, height: 1080, deviceScaleFactor: 1, mobile: false });
  await cdp("Page.navigate", { url });

  await step("Page loads and connects", async () => {
    await waitFor(`${byId("status")}.textContent === "Ready"`, "status Ready");
    expect(await count("#info .chip") === 4, "model/probe chips missing");
    expect(!(await js(`${byId("generate")}.disabled`)), "Generate is disabled after connecting");
    return `status "${await status()}", ${await count("#trace-select option")} saved sessions listed`;
  });

  const before = await (await fetch(new URL("/api/traces", url))).json();

  await step("Type a question and click Generate", async () => {
    await click(byId("question"), "question box");
    await cdp("Input.insertText", { text: "What is the capital of Japan?" });
    expect(await js(`${byId("question")}.value`) === "What is the capital of Japan?", "typed text did not land in the box");
    await click(byId("generate"), "Generate button");
    const seenBusy = await waitFor(`${byId("status")}.textContent === "Generating…" || document.querySelectorAll("#tree .node.token").length > 0`, "generation to start", 5000);
    expect(seenBusy, "nothing happened after clicking Generate");
    await waitFor(`${byId("status")}.textContent === "Ready" && document.querySelectorAll("#tree .node.token").length > 0`, "generation to finish", 60000);
    const after = await (await fetch(new URL("/api/traces", url))).json();
    expect(after.length === before.length + 1, `expected one new saved session, got ${after.length - before.length}`);
    sessionId = after[0].session_id;
    liveTokens = await count("#tree .node.token");
    const answer = await js(`document.querySelector("#branches tr.clickable td.tok")?.textContent`);
    expect(answer && answer.trim() === after[0].text.trim(), `Branches table shows ${JSON.stringify(answer)} but the server saved ${JSON.stringify(after[0].text)}`);
    expect(await js(`${byId("trace-select")}.value`) === sessionId, "the new session is not selected in Saved sessions");
    expect(await count("#context .tok") > liveTokens, "context window is missing prompt or answer tokens");
    return `answer ${JSON.stringify(after[0].text)}, ${liveTokens} answer tokens in the tree, session ${sessionId}`;
  });
  await screenshot("1-after-generate.png");

  let tokenId = null;
  await step("Click a token in the tree", async () => {
    tokenId = await js(`(() => { const t = document.querySelectorAll("#tree .node.token"); return t[Math.min(2, t.length - 1)].dataset.id; })()`);
    await click(`document.querySelector('#tree .node[data-id="${tokenId}"]')`, `tree node ${tokenId}`);
    await waitFor(`document.querySelector("#tree .node.selected")?.dataset.id === ${JSON.stringify(tokenId)}`, "node to become selected");
    const shownId = await js(`document.querySelector("#details dd")?.textContent`);
    expect(shownId === tokenId, `details panel shows ${shownId}, expected ${tokenId}`);
    const span = await count("#context .tok.in-span");
    expect(span === 1, `expected 1 highlighted token in the context window, got ${span}`);
    const span_text = await js(`document.querySelector("#context .tok.in-span").textContent`);
    return `selected ${tokenId}; context window highlights ${JSON.stringify(span_text)}`;
  });

  await step("Expand and collapse a token's alternatives (+ button)", async () => {
    const toggle = `document.querySelector('#tree .node[data-id="${tokenId}"]').nextElementSibling`;
    expect(await js(`${toggle}?.classList.contains("toggle")`), "token has no + button");
    await click(toggle, "+ button");
    await waitFor(`document.querySelectorAll("#tree .node.alternative").length > 0`, "alternatives to appear");
    const shown = await count("#tree .node.alternative");
    await click(toggle, "− button");
    await waitFor(`document.querySelectorAll("#tree .node.alternative").length === 0`, "alternatives to collapse");
    return `${shown} alternatives shown, then hidden again`;
  });

  fullTree = await snapshot();

  let branchesBefore = 0;
  await step("Click Fork on an alternative", async () => {
    branchesBefore = await count("#branches tr.clickable");
    const fork = `Array.from(document.querySelectorAll("#details button.small")).find((b) => !b.disabled)`;
    const altText = await js(`${fork}?.closest("tr")?.querySelector("td.tok")?.textContent`);
    await click(fork, "Fork button");
    await waitFor(`document.querySelectorAll("#branches tr.clickable").length === ${branchesBefore + 1} && ${byId("status")}.textContent === "Ready"`, "fork to finish", 60000);
    expect(await count('#tree .node[data-id="b1"]') === 1, "branch b1 is not in the tree");
    expect(await count("#branch-tabs > *") === 2, "expected two branch tabs");
    const rows = await js(`Array.from(document.querySelectorAll("#branches tr.clickable")).map((r) => Array.from(r.children).slice(0, 3).map((c) => c.textContent.trim()).join(" | "))`);
    const stillThere = await count(`#tree .node[data-id="${tokenId}"]`);
    expect(stillThere === 1, "the original branch's token disappeared after forking");
    return `forked via ${JSON.stringify(altText)}; branches: ${rows.join("  //  ")}`;
  });
  await screenshot("2-after-fork.png");

  await step("Click a token in the context window", async () => {
    const tok = `Array.from(document.querySelectorAll("#context .tok")).at(-2)`;
    const text = await js(`${tok}.textContent`);
    const previous = await js(`document.querySelector("#tree .node.selected")?.dataset.id`);
    await click(tok, "context token");
    await waitFor(`document.querySelector("#tree .node.selected") && document.querySelector("#tree .node.selected").dataset.id !== ${JSON.stringify(previous)}`, "tree selection to follow");
    const now = await js(`document.querySelector("#tree .node.selected").dataset.id`);
    expect(await count("#context .tok.in-span") === 1, "clicked context token is not highlighted");
    return `clicked ${JSON.stringify(text)} in the context window; tree selected ${now}`;
  });

  await step("Switch branch with the tabs and the Branches table", async () => {
    await click(`document.querySelector("#branch-tabs > *")`, "first branch tab");
    await sleep(150);
    const first = await js(`document.getElementById("context").textContent`);
    await click(`document.querySelectorAll("#branch-tabs > *")[1]`, "second branch tab");
    await sleep(150);
    const second = await js(`document.getElementById("context").textContent`);
    expect(first !== second, "context window did not change between branches");
    await click(`document.querySelector("#branches tr.clickable")`, "Branches table row");
    await waitFor(`document.querySelector("#tree .node.selected")?.dataset.id === "b0"`, "b0 to be selected from the table");
    return "context window differs between b0 and b1; table row selects b0";
  });

  await step("Collapse clauses, Expand all, parent colour", async () => {
    const all = await count("#tree .node");
    await click(byId("collapse-all"), "Collapse clauses");
    await waitFor(`document.querySelectorAll("#tree .node.token").length === 0`, "tokens to hide");
    const collapsed = await count("#tree .node");
    await click(byId("expand-all"), "Expand all");
    await waitFor(`document.querySelectorAll("#tree .node").length === ${all}`, "tree to expand again");
    await setSelect("parent-metric", "mean");
    await sleep(100);
    await setSelect("parent-metric", "max");
    return `${all} nodes -> ${collapsed} collapsed -> ${all} expanded`;
  });

  const liveTree = await snapshot();
  const saved = await (await fetch(new URL(`/api/traces/${sessionId}`, url))).json();
  const savedTokens = saved.filter((e) => e.type === "token_generated").length;

  await step("Click Replay (16×) and compare with the live tree", async () => {
    await setSelect("trace-select", sessionId);
    await setSelect("speed", "16");
    const started = Date.now();
    await click(byId("replay"), "Replay button");
    await waitFor(`${byId("status")}.textContent === "Replaying…"`, "replay to start", 5000);
    await waitFor(`${byId("status")}.textContent === "Ready"`, "replay to finish", 120000);
    const took = Date.now() - started;
    await settle();
    const replayed = await snapshot();
    const tokens = await count("#tree .node.token");
    expect(tokens === savedTokens, `replay shows ${tokens} tokens, the saved session has ${savedTokens}`);
    const missing = liveTree.filter((n) => !replayed.includes(n));
    const extra = replayed.filter((n) => !liveTree.includes(n));
    expect(!missing.length && !extra.length, `replayed tree differs: missing ${JSON.stringify(missing.slice(0, 3))}, extra ${JSON.stringify(extra.slice(0, 3))}`);
    return `${replayed.length} nodes, identical to the live tree; took ${(took / 1000).toFixed(1)} s`;
  });

  await step("Stop a slow replay part-way", async () => {
    await setSelect("speed", "0.25");
    await click(byId("replay"), "Replay button");
    await waitFor(`document.querySelectorAll("#tree .node.token").length === 0`, "the tree to reset for the replay", 10000);
    await waitFor(`document.querySelectorAll("#tree .node.token").length >= 2`, "first tokens of the replay", 60000);
    expect(!(await js(`${byId("stop")}.disabled`)), "Stop is disabled during a replay");
    await click(byId("stop"), "Stop button");
    await waitFor(`${byId("status")}.textContent === "Ready"`, "status Ready after Stop", 5000);
    await settle();
    const atStop = await count("#tree .node.token");
    await sleep(2000);
    const later = await count("#tree .node.token");
    expect(later - atStop <= 1, `tokens kept arriving after Stop (${atStop} -> ${later})`);
    expect(later < savedTokens, `replay ran to the end despite Stop (${later} of ${savedTokens})`);
    return `stopped at ${later} of ${savedTokens} tokens; no more arrived`;
  });

  await step("Change speed during a replay", async () => {
    await setSelect("speed", "0.25");
    await click(byId("replay"), "Replay button");
    await waitFor(`document.querySelectorAll("#tree .node.token").length === 0`, "the tree to reset for the replay", 10000);
    await waitFor(`document.querySelectorAll("#tree .node.token").length >= 1`, "replay to start", 60000);
    const started = Date.now();
    await setSelect("speed", "0");
    await waitFor(`${byId("status")}.textContent === "Ready"`, "replay to finish after switching to Instant", 20000);
    const took = Date.now() - started;
    await settle();
    const tokens = await count("#tree .node.token");
    expect(tokens === savedTokens, `replay ended with ${tokens} of ${savedTokens} tokens`);
    return `switched 0.25× -> Instant mid-replay; finished ${(took / 1000).toFixed(1)} s later with all ${tokens} tokens`;
  });

  await step("Generate again with Ctrl+Enter after a replay", async () => {
    await click(byId("question"), "question box");
    await cdp("Input.dispatchKeyEvent", { type: "keyDown", modifiers: 2, key: "a", code: "KeyA", windowsVirtualKeyCode: 65, commands: ["selectAll"] });
    await cdp("Input.dispatchKeyEvent", { type: "keyUp", modifiers: 2, key: "a", code: "KeyA", windowsVirtualKeyCode: 65 });
    await cdp("Input.insertText", { text: "Who painted the Mona Lisa?" });
    expect(await js(`${byId("question")}.value`) === "Who painted the Mona Lisa?", `question box holds ${JSON.stringify(await js(`${byId("question")}.value`))}`);
    await cdp("Input.dispatchKeyEvent", { type: "keyDown", modifiers: 2, key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
    await cdp("Input.dispatchKeyEvent", { type: "keyUp", modifiers: 2, key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
    await waitFor(`${byId("status")}.textContent === "Generating…" || document.querySelector("#details dd")`, "generation to start", 5000);
    await waitFor(`${byId("status")}.textContent === "Ready" && document.querySelectorAll("#tree .node.token").length > 0`, "generation to finish", 60000);
    const after = await (await fetch(new URL("/api/traces", url))).json();
    expect(after[0].question === "Who painted the Mona Lisa?", `newest saved session is for ${JSON.stringify(after[0].question)}`);
    expect(await count('#tree .node[data-id="b1"]') === 0, "the previous session's fork is still in the tree");
    return `answer ${JSON.stringify(after[0].text)}; the tree was reset to the new session`;
  });
  await screenshot("3-final.png");
} catch (e) {
  results.push({ name: "driver", ok: false, detail: e.stack || e.message });
} finally {
  try { await cdp("Browser.close"); } catch {}
  chrome.kill();
}

for (const r of results) console.log(`[${r.ok ? "ok" : "FAIL"}] ${r.name}: ${r.detail}`);
if (problems.length) console.log("page errors seen:\n  " + problems.join("\n  "));
console.log(`\n${results.filter((r) => r.ok).length} of ${results.length} steps passed`);
process.exit(results.every((r) => r.ok) && !problems.length ? 0 : 1);
