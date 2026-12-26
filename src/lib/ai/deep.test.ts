/**
 * Replays rounds from the C++ trainer through the page's rules: same legal moves, inputs, scores and results.
 *   training/deep/build/eval --dump 12 NET.ydn > src/lib/ai/deep.fixtures.jsonl      (with the net the page plays)
 *   npx tsx src/lib/ai/deep.test.ts
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { type State, GAMES, applyAction, makeView, maskOf, resolveShowdown } from "../yaniv/engine";
import { deepActionId, deepFeatures, rankDeep } from "./deep";
import { netFromJson } from "./net";

interface Round {
  scores: [number, number];
  leader: number;
  open: number;
  hands: [number[], number[]];
  stock: number[];
  moves: { legal: number[]; score: number[]; on: number[]; act: number }[];
  end: [number, number];
  added: [number, number];
}

const fixture = new URL(process.argv[2] ?? "./deep.fixtures.jsonl", import.meta.url);
const model = process.argv[3] ?? `public/model/yaniv-net${GAMES[0].net}.json`;
const net = netFromJson(JSON.parse(readFileSync(model, "utf8")));
assert.ok(net.kind === "deep", `${model} is not a self-play net`);

let moves = 0;
let worst = 0;
const rounds = readFileSync(fixture, "utf8").trim().split("\n").map((line) => JSON.parse(line) as Round);
for (const round of rounds) {
  const left = Array.from({ length: 14 }, (_, r) => (r < 13 ? [r, r + 13, r + 26, r + 39] : [52, 53]));
  const card = (rank: number) => left[rank].pop() as number;
  const state: State = {
    hands: [maskOf(round.hands[0].map(card)), maskOf(round.hands[1].map(card))],
    known: [0n, 0n],
    stock: round.stock.map(card),
    discard: [card(round.open)],
    scores: [round.scores[0], round.scores[1]],
    turn: round.leader,
    ply: 0,
    terminal: false,
    result: null,
    past: [[], []],
  };
  for (const move of round.moves) {
    const view = makeView(state, state.turn);
    assert.deepEqual(deepFeatures(view).sort((a, b) => a - b), move.on.slice().sort((a, b) => a - b));
    const ranked = rankDeep(net, view);
    const theirs = new Map(move.legal.map((id, i) => [id, move.score[i]]));
    assert.equal(ranked.length, theirs.size);
    for (const { action, q } of ranked) worst = Math.max(worst, Math.abs(q - (theirs.get(deepActionId(action)) ?? Infinity)));
    applyAction(state, ranked.find((item) => deepActionId(item.action) === move.act)!.action);
    moves += 1;
  }
  if (!state.terminal) resolveShowdown(state);
  assert.deepEqual(state.scores, round.end);
  assert.deepEqual(state.result?.added, round.added);
}
assert.ok(worst < 0.05, `scores differ by ${worst}`);
console.log(`deep ok: ${rounds.length} rounds, ${moves} moves, largest score difference ${worst.toFixed(4)}`);
