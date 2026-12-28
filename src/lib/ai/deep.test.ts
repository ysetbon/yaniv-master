/**
 * Replays rounds from the C++ trainer through the page's rules: same legal moves, inputs, scores and results.
 *   training/deep/build/eval --dump 12 NET.ydn > src/lib/ai/deep.fixtures.jsonl      (with that model file's net)
 *   npx tsx src/lib/ai/deep.test.ts
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { applyAction, makeView, resolveShowdown } from "../yaniv/engine";
import { type Dealt, otherHiddenCards, seeded, stateOf } from "./deal.test-helper";
import { deepActionId, deepFeatures, rankDeep } from "./deep";
import { netFromJson } from "./net";

interface Round extends Dealt {
  moves: { legal: number[]; score: number[]; on: number[]; act: number }[];
  end: [number, number];
  added: [number, number];
}

const fixture = new URL(process.argv[2] ?? "./deep.fixtures.jsonl", import.meta.url);
const model = process.argv[3] ?? "public/model/yaniv-net-deep.json";
const net = netFromJson(JSON.parse(readFileSync(model, "utf8")));
assert.ok(net.kind === "deep", `${model} is not a self-play net`);

let moves = 0;
let worst = 0;
let swapped = 0;
const swap = seeded(7);
const rounds = readFileSync(fixture, "utf8").trim().split("\n").map((line) => JSON.parse(line) as Round);
for (const round of rounds) {
  const state = stateOf(round);
  for (const move of round.moves) {
    const view = makeView(state, state.turn);
    assert.deepEqual(deepFeatures(view).sort((a, b) => a - b), move.on.slice().sort((a, b) => a - b));
    const ranked = rankDeep(net, view);
    const theirs = new Map(move.legal.map((id, i) => [id, move.score[i]]));
    assert.equal(ranked.length, theirs.size);
    for (const { action, q } of ranked) worst = Math.max(worst, Math.abs(q - (theirs.get(deepActionId(action)) ?? Infinity)));
    // The net plays fair: with every hidden card changed it gives every move exactly the same score.
    const other = otherHiddenCards(state, swap);
    if (other.hands[1 - state.turn] !== state.hands[1 - state.turn]) swapped += 1;
    assert.deepEqual(rankDeep(net, makeView(other, state.turn)), ranked);
    applyAction(state, ranked.find((item) => deepActionId(item.action) === move.act)!.action);
    moves += 1;
  }
  if (!state.terminal) resolveShowdown(state);
  assert.deepEqual(state.scores, round.end);
  assert.deepEqual(state.result?.added, round.added);
}
assert.ok(worst < 0.05, `scores differ by ${worst}`);
assert.ok(swapped > moves / 2);
console.log(`fair ok: the same choice with other hidden cards in all ${moves} positions (${swapped} with another opponent hand)`);
console.log(`deep ok: ${rounds.length} rounds, ${moves} moves, largest score difference ${worst.toFixed(4)}`);
