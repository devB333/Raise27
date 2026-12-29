// Builds the tree from a saved trace with the browser's tree.js and prints it as JSON.
// Usage: node build_tree.mjs <tree.js path> <trace.jsonl path>
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const { ContextTree, MAIN_BRANCH } = await import(pathToFileURL(process.argv[2]).href);
const events = readFileSync(process.argv[3], "utf8").split("\n").filter(Boolean).map((line) => JSON.parse(line));
const tree = ContextTree.fromEvents(events);
const perBranch = {};
for (const id of tree.branches()) {
  perBranch[id] = { tokens: tree.contextTokens(id), leaves: tree.contextLeaves(id).map((leaf) => leaf.id), scores: tree.scores(id) };
}
process.stdout.write(JSON.stringify({ tree: tree.toDict(), branches: perBranch, main: MAIN_BRANCH, lastSeq: tree.lastSeq }));
