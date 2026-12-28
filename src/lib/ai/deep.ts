/**
 * The self-play net's player (trained by training/deep). Its inputs are a list of on/off facts, everything the
 * player at the table may know, including what each player threw and drew on past turns. The list must match
 * `features` in training/deep/game.hpp; deep.test.ts checks both the inputs and the scores.
 */
import type { Mlp } from "./net";
import {
  type Action,
  type PastTurn,
  type View,
  RANKS,
  bestKeepPoints,
  cardPoints,
  cardsFromMask,
  legalActions,
  maskPoints,
  popcount,
  rankOf,
} from "../yaniv/engine";
import { poolMask } from "../yaniv/features";

export const DEEP_ACTIONS = 113;
const YANIV_ID = 112;
const TURN_WIDTH = RANKS + 3 + RANKS + 1;
const PAST_OPP = 4;
const PAST_ME = 3;

const HAND = 0;
const MY_KNOWN = HAND + 56;
const OPP_KNOWN = MY_KNOWN + 56;
const OPEN = OPP_KNOWN + 56;
const POOL = OPEN + 14;
const OPP_THROWN = POOL + 56;
const MY_THROWN = OPP_THROWN + 56;
const OPP_PAST = MY_THROWN + 56;
const MY_PAST = OPP_PAST + PAST_OPP * TURN_WIDTH;
const SIZES = MY_PAST + PAST_ME * TURN_WIDTH;
const HIDDEN = SIZES + 10;
const PLY = HIDDEN + 6;
const STOCK = PLY + 49;
const POINTS = STOCK + 44;
const KEEP = POINTS + 51;
const OPP_POINTS = KEEP + 41;
const SCORE = OPP_POINTS + 51;
const STEPS = SCORE + 202;
const NEAR = STEPS + 40;
const LEAD = NEAR + 84;
const FAR = LEAD + 1;
const NEED = FAR + 4 * 61;
const LAND = NEED + 56 * 11;
const REST = LAND + 56;
export const DEEP_INPUTS = REST + 56 * 11;

/** Where each group of inputs starts, for look-ahead.ts. */
export const DEEP = {
  TURN_WIDTH, PAST_OPP, PAST_ME, HAND, MY_KNOWN, OPP_KNOWN, OPEN, POOL, OPP_THROWN, MY_THROWN, OPP_PAST, MY_PAST, SIZES, HIDDEN, PLY, STOCK, POINTS, KEEP, OPP_POINTS, SCORE, STEPS, NEAR, LEAD, FAR, NEED, LAND, REST,
} as const;

/** The inputs that are on. */
export function deepFeatures(view: View): number[] {
  const on: number[] = [];
  const counts = (at: number, ranks: number[]) => {
    const seen = new Array<number>(RANKS).fill(0);
    for (const rank of ranks) seen[rank] += 1;
    seen.forEach((n, rank) => {
      for (let k = 0; k < Math.min(4, n); k += 1) on.push(at + rank * 4 + k);
    });
  };
  const ranksOf = (mask: bigint) => cardsFromMask(mask).map(rankOf);
  const thrown = (past: PastTurn[]) => past.flatMap((turn) => new Array<number>(turn.count).fill(turn.rank));

  counts(HAND, ranksOf(view.myHand));
  counts(MY_KNOWN, ranksOf(view.myKnown));
  counts(OPP_KNOWN, ranksOf(view.oppKnown));
  on.push(OPEN + rankOf(view.discard[view.discard.length - 1]));
  counts(POOL, ranksOf(poolMask(view)));
  counts(OPP_THROWN, thrown(view.oppPast));
  counts(MY_THROWN, thrown(view.myPast));
  const recent = (at: number, past: PastTurn[], depth: number) => {
    for (let i = 0; i < depth && i < past.length; i += 1) {
      const turn = past[past.length - 1 - i];
      const base = at + i * TURN_WIDTH;
      on.push(base + turn.rank);
      for (let k = 1; k < turn.count; k += 1) on.push(base + RANKS + k - 1);
      on.push(base + RANKS + 3 + (turn.took >= 0 ? turn.took : RANKS));
    }
  };
  recent(OPP_PAST, view.oppPast, PAST_OPP);
  recent(MY_PAST, view.myPast, PAST_ME);

  const points = maskPoints(view.myHand);
  const oppPoints = maskPoints(view.oppKnown);
  on.push(SIZES + popcount(view.myHand) - 1);
  on.push(SIZES + 5 + view.oppSize - 1);
  on.push(HIDDEN + view.oppSize - popcount(view.oppKnown));
  on.push(PLY + view.ply);
  on.push(STOCK + view.stockSize);
  on.push(POINTS + points);
  on.push(KEEP + Math.min(40, bestKeepPoints(view.myHand)));
  on.push(OPP_POINTS + oppPoints);
  // A tie at 100 or more plays on with scores the net never saw: read them as 99.
  const mine = Math.min(99, view.myScore);
  const theirs = Math.min(99, view.oppScore);
  on.push(SCORE + mine, SCORE + 101 + theirs);
  for (let i = 0; i < 20; i += 1) {
    if (mine > i * 5) on.push(STEPS + i);
    if (theirs > i * 5) on.push(STEPS + 20 + i);
  }
  const near = (at: number, total: number) => {
    if (Math.abs(total - 50) <= 10) on.push(at + total - 40);
    if (Math.abs(total - 100) <= 10) on.push(at + 21 + total - 90);
  };
  near(NEAR, mine + points);
  near(NEAR + 42, theirs + oppPoints);
  if (view.ply % 2 === 0) on.push(LEAD);
  // The same over a wider range.
  const far = (at: number, total: number) => {
    if (Math.abs(total - 50) <= 30) on.push(at + total - 20);
    if (Math.abs(total - 100) <= 30) on.push(at + 61 + total - 70);
  };
  far(FAR, mine + points);
  far(FAR + 122, theirs + oppPoints);
  // For every throw: the points a drawn card needs for a lost round to land on a cut, whether the open card has
  // them, and the points left in hand before the draw when that is 10 or less.
  const openPoints = cardPoints(view.discard[view.discard.length - 1]);
  const held = new Map<number, number>();
  for (const card of cardsFromMask(view.myHand)) {
    const rank = rankOf(card);
    const k = (held.get(rank) ?? 0) + 1;
    held.set(rank, k);
    const slot = rank * 4 + k - 1;
    const rest = points - k * cardPoints(card);
    for (const cut of [50, 100]) {
      const need = cut - mine - rest;
      if (need < 0 || need > 10) continue;
      on.push(NEED + slot * 11 + need);
      if (need === openPoints) on.push(LAND + slot);
    }
    if (rest <= 10) on.push(REST + slot * 11 + rest);
  }
  return on;
}

export function deepActionId(action: Action): number {
  if (action.kind === "yaniv") return YANIV_ID;
  const cards = cardsFromMask(action.discardMask);
  return (rankOf(cards[0]) * 4 + cards.length - 1) * 2 + (action.draw === "open" ? 1 : 0);
}

/** One score per move id. Weights are row-major (input, output); hidden layers are ReLU. */
export function deepScores(net: Mlp, on: number[]): Float32Array {
  if (net.dims[0] !== DEEP_INPUTS) throw new Error(`the net has ${net.dims[0]} inputs, this page gives ${DEEP_INPUTS}`);
  const last = net.weights.length - 1;
  let current = Float32Array.from(net.biases[0]);
  for (const input of on) {
    const row = input * current.length;
    for (let j = 0; j < current.length; j += 1) current[j] += net.weights[0][row + j];
  }
  for (let layer = 1; layer <= last; layer += 1) {
    const next = Float32Array.from(net.biases[layer]);
    for (let i = 0; i < current.length; i += 1) {
      const x = current[i];
      if (x <= 0) continue;
      const row = i * next.length;
      for (let j = 0; j < next.length; j += 1) next[j] += x * net.weights[layer][row + j];
    }
    current = next;
  }
  return current;
}

/** Every different move, best first. Of cards of one rank, those the opponent already knows about go first. */
export function rankDeep(net: Mlp, view: View): { action: Action; q: number }[] {
  const best = new Map<number, { action: Action; known: number }>();
  for (const action of legalActions(view)) {
    const id = deepActionId(action);
    const known = popcount(action.discardMask & view.myKnown);
    const seen = best.get(id);
    if (!seen || known > seen.known) best.set(id, { action, known });
  }
  if (!best.size) return [];
  const scores = deepScores(net, deepFeatures(view));
  return [...best].map(([id, { action }]) => ({ action, q: scores[id] })).sort((a, b) => b.q - a.q);
}
