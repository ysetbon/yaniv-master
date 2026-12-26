/**
 * Replays rounds from the C++ trainer through the page's rules: same legal moves, inputs, scores and results.
 *   training/deep/build/eval --dump 12 NET.ydn > src/lib/ai/deep.fixtures.jsonl      (with that model file's net)
 *   npx tsx src/lib/ai/deep.test.ts
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { type State, applyAction, cardsFromMask, makeView, maskOf, resolveShowdown } from "../yaniv/engine";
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
const model = process.argv[3] ?? "public/model/yaniv-net-deep.json";
const net = netFromJson(JSON.parse(readFileSync(model, "utf8")));
assert.ok(net.kind === "deep", `${model} is not a self-play net`);

let moves = 0;
let worst = 0;
let swapped = 0;
let word = 7;
const random = () => (word = (Math.imul(word, 1664525) + 1013904223) >>> 0) / 4294967296;

/** The same position with other hidden cards: the opponent's unknown cards and the deck, shuffled together. */
function otherHiddenCards(state: State): State {
  const opp = 1 - state.turn;
  const secret = cardsFromMask(state.hands[opp] & ~state.known[opp]);
  const cards = secret.concat(state.stock);
  for (let i = cards.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1));
    [cards[i], cards[j]] = [cards[j], cards[i]];
  }
  const hands: State["hands"] = [state.hands[0], state.hands[1]];
  hands[opp] = state.known[opp] | maskOf(cards.slice(0, secret.length));
  return { ...state, hands, stock: cards.slice(secret.length) };
}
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
    // The net plays fair: with every hidden card changed it gives every move exactly the same score.
    const other = otherHiddenCards(state);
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
