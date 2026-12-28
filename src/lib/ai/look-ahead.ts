/**
 * The net looks ahead: before a move it imagines hands the opponent may hold and orders of the deck, plays every
 * promising move to the end of the round on the same imagined deals with the net in both seats, and keeps the move
 * with the best chance of winning the match. Same method as training/deep/search.hpp, by rank only.
 *
 * It starts from a View, so it knows what the player at the table may know. The hidden cards it plays with are made up
 * here; the real ones never reach this file.
 */
import { MAX_PLIES, POINTS, RANKS, ASSAF_PENALTY, HAND_SIZE, SCORE_CUTS, YANIV_LIMIT, DECK_SIZE, cardsFromMask, rankOf, type View } from "../yaniv/engine";
import type { ScoredAction } from "./agent";
import { DEEP, DEEP_INPUTS, deepActionId, rankDeep } from "./deep";
import type { Mlp, WinTable } from "./net";

export interface LookOptions {
  /** Most imagined deals for one decision. */
  worlds: number;
  /** Hands drawn before they are weighed by the opponent's past moves. */
  guesses: number;
  /** Most moves compared, and the least chance the net must give a move to compare it. */
  moves: number;
  least: number;
  /** Share of the opponent's moves taken as unlike the net's. */
  doubt: number;
  /** How many standard errors a move must beat the net's own choice by. */
  sure: number;
  /** Give up on a move that is not this many standard errors ahead of the net's own choice after 128 deals. */
  hope: number;
  /** Stop after this many milliseconds and decide with what is known by then. */
  millis: number;
  random: () => number;
}
export const LOOK: LookOptions = {
  worlds: 512, guesses: 1024, moves: 4, least: 0.01, doubt: 0.1, sure: 2, hope: 0.3, millis: 1500, random: Math.random,
};

const PTS = [...POINTS, 0];
const YANIV = 112;
const TURNS_KEPT = MAX_PLIES / 2 + 1;

// A position is one flat array, so that copying it is cheap. Seats 0 and 1 follow each other in every pair.
const HAND = 0;
const KNOWN = HAND + 2 * RANKS;
const THROWN = KNOWN + 2 * RANKS;
const BURIED = THROWN + 2 * RANKS;
const DECK = BURIED + RANKS;
const PAST = DECK + DECK_SIZE;
const TURNS = PAST + 2 * TURNS_KEPT * 3;
const SIZE = TURNS + 2;
const SUM = SIZE + 2;
const KNOWN_N = SUM + 2;
const SCORE = KNOWN_N + 2;
const STOCK = SCORE + 2;
const OPEN = STOCK + 1;
const TURN = OPEN + 1;
const PLY = TURN + 1;
const OVER = PLY + 1;
const WIDTH = OVER + 1;
type Position = Int16Array;

const cut = (total: number) => SCORE_CUTS[total] ?? total;
const moveId = (rank: number, count: number, open: boolean) => (rank * 4 + count - 1) * 2 + (open ? 1 : 0);

function finish(s: Position, add0: number, add1: number): void {
  s[OVER] = 1;
  s[SCORE] = cut(s[SCORE] + add0);
  s[SCORE + 1] = cut(s[SCORE + 1] + add1);
}

/** The moves of the player to move, written to `out`; returns how many. */
function legalIds(s: Position, out: Int16Array): number {
  const me = s[TURN];
  let n = 0;
  for (let r = 0; r < RANKS; r += 1) {
    for (let k = 1; k <= s[HAND + me * RANKS + r]; k += 1) {
      if (s[STOCK]) out[n++] = moveId(r, k, false);
      out[n++] = moveId(r, k, true);
    }
  }
  if (s[SUM + me] <= YANIV_LIMIT) out[n++] = YANIV;
  return n;
}

function play(s: Position, id: number): void {
  const me = s[TURN];
  const op = 1 - me;
  if (id === YANIV) {
    const mine = s[SUM + me];
    const theirs = s[SUM + op];
    const add = [0, 0];
    if (mine >= theirs) add[me] = mine + ASSAF_PENALTY;
    else add[op] = theirs;
    finish(s, add[0], add[1]);
    return;
  }
  const move = id >> 1;
  const count = (move % 4) + 1;
  const rank = move >> 2;
  const known = KNOWN + me * RANKS;
  s[HAND + me * RANKS + rank] -= count;
  // Of one rank, cards the opponent already knows about go first.
  const seen = Math.min(count, s[known + rank]);
  s[known + rank] -= seen;
  s[KNOWN_N + me] -= seen;
  s[THROWN + me * RANKS + rank] += count;
  const past = PAST + (me * TURNS_KEPT + s[TURNS + me]) * 3;
  s[TURNS + me] += 1;
  s[past] = rank;
  s[past + 1] = count;
  let card: number;
  if (id & 1) {
    card = s[OPEN];
    s[known + card] += 1;
    s[KNOWN_N + me] += 1;
    s[past + 2] = card;
  } else {
    s[STOCK] -= 1;
    card = s[DECK + s[STOCK]];
    s[BURIED + s[OPEN]] += 1;
    s[past + 2] = -1;
  }
  s[HAND + me * RANKS + card] += 1;
  s[BURIED + rank] += count - 1;
  s[OPEN] = rank;
  s[SIZE + me] += 1 - count;
  s[SUM + me] += PTS[card] - count * PTS[rank];
  s[PLY] += 1;
  s[TURN] = op;
  if (s[PLY] >= MAX_PLIES) {
    const a = s[SUM];
    const b = s[SUM + 1];
    finish(s, a < b ? 0 : a, b < a ? 0 : b);
  }
}

const copiesOf = (rank: number) => (rank === RANKS - 1 ? 2 : 4);

/** How many of each rank the player cannot place: the deck and the other's hidden cards. */
function unseen(s: Position, me: number, out: Int16Array): number {
  let n = 0;
  for (let r = 0; r < RANKS; r += 1) {
    out[r] = copiesOf(r) - s[HAND + me * RANKS + r] - s[BURIED + r] - (s[OPEN] === r ? 1 : 0) - s[KNOWN + (1 - me) * RANKS + r];
    n += out[r];
  }
  return n;
}

const pool = new Int16Array(RANKS);

/** The inputs that are on, as deepFeatures in deep.ts, for the player to move. */
function inputs(s: Position, out: Uint16Array): number {
  const me = s[TURN];
  const op = 1 - me;
  let n = 0;
  const counts = (at: number, from: Int16Array, base: number) => {
    for (let r = 0; r < RANKS; r += 1) for (let k = 0; k < from[base + r] && k < 4; k += 1) out[n++] = at + r * 4 + k;
  };
  counts(DEEP.HAND, s, HAND + me * RANKS);
  counts(DEEP.MY_KNOWN, s, KNOWN + me * RANKS);
  counts(DEEP.OPP_KNOWN, s, KNOWN + op * RANKS);
  out[n++] = DEEP.OPEN + s[OPEN];
  unseen(s, me, pool);
  counts(DEEP.POOL, pool, 0);
  counts(DEEP.OPP_THROWN, s, THROWN + op * RANKS);
  counts(DEEP.MY_THROWN, s, THROWN + me * RANKS);
  const recent = (at: number, who: number, depth: number) => {
    const turns = s[TURNS + who];
    for (let i = 0; i < depth && i < turns; i += 1) {
      const past = PAST + (who * TURNS_KEPT + turns - 1 - i) * 3;
      const base = at + i * DEEP.TURN_WIDTH;
      out[n++] = base + s[past];
      for (let k = 1; k < s[past + 1]; k += 1) out[n++] = base + RANKS + k - 1;
      out[n++] = base + RANKS + 3 + (s[past + 2] >= 0 ? s[past + 2] : RANKS);
    }
  };
  recent(DEEP.OPP_PAST, op, DEEP.PAST_OPP);
  recent(DEEP.MY_PAST, me, DEEP.PAST_ME);
  const points = s[SUM + me];
  let best = 0;
  let oppPoints = 0;
  for (let r = 0; r < RANKS; r += 1) {
    best = Math.max(best, s[HAND + me * RANKS + r] * PTS[r]);
    oppPoints += s[KNOWN + op * RANKS + r] * PTS[r];
  }
  out[n++] = DEEP.SIZES + s[SIZE + me] - 1;
  out[n++] = DEEP.SIZES + 5 + s[SIZE + op] - 1;
  out[n++] = DEEP.HIDDEN + s[SIZE + op] - s[KNOWN_N + op];
  out[n++] = DEEP.PLY + s[PLY];
  out[n++] = DEEP.STOCK + s[STOCK];
  out[n++] = DEEP.POINTS + points;
  out[n++] = DEEP.KEEP + Math.min(40, points - best);
  out[n++] = DEEP.OPP_POINTS + oppPoints;
  const mine = Math.min(99, s[SCORE + me]);
  const theirs = Math.min(99, s[SCORE + op]);
  out[n++] = DEEP.SCORE + mine;
  out[n++] = DEEP.SCORE + 101 + theirs;
  for (let i = 0; i < 20; i += 1) {
    if (mine > i * 5) out[n++] = DEEP.STEPS + i;
    if (theirs > i * 5) out[n++] = DEEP.STEPS + 20 + i;
  }
  const around = (at: number, total: number, reach: number) => {
    if (Math.abs(total - 50) <= reach) out[n++] = at + total - 50 + reach;
    if (Math.abs(total - 100) <= reach) out[n++] = at + 2 * reach + 1 + total - 100 + reach;
  };
  around(DEEP.NEAR, mine + points, 10);
  around(DEEP.NEAR + 42, theirs + oppPoints, 10);
  if (s[PLY] % 2 === 0) out[n++] = DEEP.LEAD;
  around(DEEP.FAR, mine + points, 30);
  around(DEEP.FAR + 122, theirs + oppPoints, 30);
  const openPoints = PTS[s[OPEN]];
  for (let r = 0; r < RANKS; r += 1) {
    for (let k = 1; k <= s[HAND + me * RANKS + r]; k += 1) {
      const slot = r * 4 + k - 1;
      const rest = points - k * PTS[r];
      for (let at = 50; at <= 100; at += 50) {
        const need = at - mine - rest;
        if (need < 0 || need > 10) continue;
        out[n++] = DEEP.NEED + slot * 11 + need;
        if (need === openPoints) out[n++] = DEEP.LAND + slot;
      }
      if (rest <= 10) out[n++] = DEEP.REST + slot * 11 + rest;
    }
  }
  return n;
}

/** The net with its last layer turned around, so that only the legal moves are worked out. */
class Runner {
  private readonly hidden: Float32Array[];
  private readonly out: Float32Array;
  private readonly on = new Uint16Array(400);
  readonly ids = new Int16Array(64);
  readonly scores = new Float32Array(64);

  constructor(private readonly net: Mlp) {
    if (net.dims[0] !== DEEP_INPUTS) throw new Error(`the net has ${net.dims[0]} inputs, this page gives ${DEEP_INPUTS}`);
    this.hidden = net.dims.slice(1, -1).map((width) => new Float32Array(width));
    const width = net.dims[net.dims.length - 2];
    const moves = net.dims[net.dims.length - 1];
    const last = net.weights[net.weights.length - 1];
    this.out = new Float32Array(last.length);
    for (let i = 0; i < width; i += 1) for (let j = 0; j < moves; j += 1) this.out[j * width + i] = last[i * moves + j];
  }

  /** Fills `ids` and `scores` for the player to move; returns how many moves there are. */
  run(s: Position): number {
    const { net, hidden, on } = this;
    const first = net.weights[0];
    let x = hidden[0];
    const width = x.length;
    x.set(net.biases[0]);
    const count = inputs(s, on);
    let i = 0;
    for (; i + 3 < count; i += 4) {
      const a = on[i] * width;
      const b = on[i + 1] * width;
      const c = on[i + 2] * width;
      const d = on[i + 3] * width;
      for (let j = 0; j < width; j += 1) x[j] += first[a + j] + first[b + j] + first[c + j] + first[d + j];
    }
    for (; i < count; i += 1) {
      const a = on[i] * width;
      for (let j = 0; j < width; j += 1) x[j] += first[a + j];
    }
    for (let layer = 1; layer < hidden.length; layer += 1) {
      const next = hidden[layer];
      const w = net.weights[layer];
      next.set(net.biases[layer]);
      for (let k = 0; k < x.length; k += 1) {
        const v = x[k];
        if (v <= 0) continue;
        const row = k * next.length;
        for (let j = 0; j < next.length; j += 1) next[j] += v * w[row + j];
      }
      x = next;
    }
    const moves = legalIds(s, this.ids);
    const bias = net.biases[net.biases.length - 1];
    for (let m = 0; m < moves; m += 1) {
      const id = this.ids[m];
      const row = id * x.length;
      let sum = bias[id];
      for (let j = 0; j < x.length; j += 1) if (x[j] > 0) sum += x[j] * this.out[row + j];
      this.scores[m] = sum;
    }
    return moves;
  }
}

const runners = new WeakMap<Mlp, Runner>();
function runnerOf(net: Mlp): Runner {
  let runner = runners.get(net);
  if (!runner) runners.set(net, (runner = new Runner(net)));
  return runner;
}

function softmax(scores: Float32Array, n: number): number[] {
  let top = -Infinity;
  for (let j = 0; j < n; j += 1) top = Math.max(top, scores[j]);
  const p = Array.from(scores.subarray(0, n), (z) => Math.exp(z - top));
  const total = p.reduce((sum, v) => sum + v, 0);
  return p.map((v) => v / total);
}

/** What the player to move knows, as a position. The opponent's hidden cards and the deck stay empty. */
function positionOf(view: View): Position {
  const s = new Int16Array(WIDTH);
  const me = view.seat;
  const op = 1 - me;
  for (const card of cardsFromMask(view.myHand)) {
    s[HAND + me * RANKS + rankOf(card)] += 1;
    s[SUM + me] += PTS[rankOf(card)];
    s[SIZE + me] += 1;
  }
  for (const [who, mask] of [[me, view.myKnown], [op, view.oppKnown]] as const) {
    for (const card of cardsFromMask(mask)) {
      s[KNOWN + who * RANKS + rankOf(card)] += 1;
      s[KNOWN_N + who] += 1;
    }
  }
  s[SIZE + op] = view.oppSize;
  for (const [who, past] of [[me, view.myPast], [op, view.oppPast]] as const) {
    past.forEach((turn, i) => {
      s[THROWN + who * RANKS + turn.rank] += turn.count;
      s.set([turn.rank, turn.count, turn.took], PAST + (who * TURNS_KEPT + i) * 3);
    });
    s[TURNS + who] = past.length;
  }
  view.discard.forEach((card, i) => {
    if (i === view.discard.length - 1) s[OPEN] = rankOf(card);
    else s[BURIED + rankOf(card)] += 1;
  });
  s[SCORE + me] = view.myScore;
  s[SCORE + op] = view.oppScore;
  s[STOCK] = view.stockSize;
  s[TURN] = me;
  s[PLY] = view.ply;
  return s;
}

function setHand(s: Position, who: number, hand: ArrayLike<number>): void {
  let sum = 0;
  for (let r = 0; r < RANKS; r += 1) {
    s[HAND + who * RANKS + r] = hand[r];
    sum += hand[r] * PTS[r];
  }
  s[SUM + who] = sum;
}

/**
 * Hidden hands (counts by rank) the opponent may hold: drawn from the unseen cards, then kept in proportion to how well
 * they explain every move the opponent has made this round.
 */
function* believe(run: Runner, s: Position, n: number, o: LookOptions, late: () => boolean): Generator<void, Int16Array[]> {
  const me = s[TURN];
  const op = 1 - me;
  const turns = s[TURNS + op];
  const hidden = s[SIZE + op] - s[KNOWN_N + op];
  const left = new Int16Array(RANKS);
  unseen(s, me, left);
  const cards: number[] = [];
  left.forEach((count, rank) => {
    for (let k = 0; k < count; k += 1) cards.push(rank);
  });
  let total = turns ? o.guesses : n;
  const guesses = Array.from({ length: total }, () => {
    const hand = new Int16Array(RANKS);
    for (let i = 0; i < hidden; i += 1) {
      const j = i + Math.floor(o.random() * (cards.length - i));
      [cards[i], cards[j]] = [cards[j], cards[i]];
      hand[cards[i]] += 1;
    }
    return hand;
  });
  if (!turns) return guesses;

  // What was public before each of the opponent's turns, replayed from the deal.
  const pub = new Int16Array(WIDTH);
  pub[SIZE] = pub[SIZE + 1] = HAND_SIZE;
  pub[STOCK] = DECK_SIZE - 2 * HAND_SIZE - 1;
  pub[SCORE] = s[SCORE];
  pub[SCORE + 1] = s[SCORE + 1];
  pub[TURN] = s[PLY] % 2 ? op : me;
  const first = new Int16Array(RANKS);
  for (let r = 0; r < RANKS; r += 1) first[r] = s[BURIED + r] + (s[OPEN] === r ? 1 : 0) - s[THROWN + r] - s[THROWN + RANKS + r];
  for (let who = 0; who < 2; who += 1) {
    for (let i = 0; i < s[TURNS + who]; i += 1) {
      const took = s[PAST + (who * TURNS_KEPT + i) * 3 + 2];
      if (took >= 0) first[took] += 1;
    }
  }
  pub[OPEN] = first.findIndex((count) => count > 0);
  const before: Position[] = [];
  const knownAfter: Int16Array[] = [];
  const done: number[] = [];
  for (let i = 0; i < s[PLY]; i += 1) {
    const who = pub[TURN];
    const past = PAST + (who * TURNS_KEPT + pub[TURNS + who]) * 3;
    const id = moveId(s[past], s[past + 1], s[past + 2] >= 0);
    if (who === op) {
      before.push(pub.slice());
      done.push(id);
    }
    play(pub, id);
    if (who === op) knownAfter.push(pub.slice(KNOWN + op * RANKS, KNOWN + (op + 1) * RANKS));
  }

  // Walk each hand back through the opponent's turns; a card drawn from the deck is any of those not known.
  const sums = new Float64Array(total);
  let sum = 0;
  const hand = new Int16Array(RANKS);
  // Many guesses are the same hand by rank: how likely the opponent's move was from it is worked out once.
  const likely = done.map(() => new Map<number, number>());
  for (let g = 0; g < total; g += 1) {
    if (g >= 64 && late()) {
      total = g;
      break;
    }
    for (let r = 0; r < RANKS; r += 1) hand[r] = guesses[g][r] + s[KNOWN + op * RANKS + r];
    let like = 1;
    for (let t = turns - 1; t >= 0; t -= 1) {
      const past = PAST + (op * TURNS_KEPT + t) * 3;
      let drew = s[past + 2];
      if (drew < 0) {
        let c = 0;
        for (let r = 0; r < RANKS; r += 1) c += hand[r] - knownAfter[t][r];
        c = Math.floor(o.random() * c);
        for (drew = 0; (c -= hand[drew] - knownAfter[t][drew]) >= 0; drew += 1);
      }
      hand[drew] -= 1;
      hand[s[past]] += s[past + 1];
      const key = hand.reduce((sum, count) => sum * 5 + count, 0);
      let chance = likely[t].get(key);
      if (chance === undefined) {
        setHand(before[t], op, hand);
        const moves = run.run(before[t]);
        const p = softmax(run.scores, moves);
        chance = (1 - o.doubt) * p[run.ids.subarray(0, moves).indexOf(done[t])] + o.doubt / moves;
        likely[t].set(key, chance);
        yield;
      }
      like *= chance;
    }
    sum += like;
    sums[g] = sum;
  }
  const kept: Int16Array[] = [];
  const u = o.random();
  for (let i = 0, g = 0; i < n; i += 1) {
    while (g < total - 1 && sums[g] < ((i + u) / n) * sum) g += 1;
    kept.push(guesses[g]);
  }
  for (let i = n - 1; i > 0; i -= 1) {
    const j = Math.floor(o.random() * (i + 1));
    [kept[i], kept[j]] = [kept[j], kept[i]];
  }
  return kept;
}

/** The chance of winning the match once a round has ended. */
function winChance(win: WinTable, mine: number, theirs: number, lead: boolean): number {
  if (mine >= 100 || theirs >= 100) return mine < theirs ? 1 : mine > theirs ? 0 : 0.5;
  return win[(mine * 100 + theirs) * 2 + (lead ? 1 : 0)];
}

export interface Look {
  /** Every move, best first, as rankDeep gives them, with the move chosen by looking ahead in front. */
  ranked: ScoredAction[];
  /** The moves compared: the net's own choice first, and how much each one changes the chance of winning the match. */
  compared: { id: number; gain: number; error: number }[];
  worlds: number;
}

/** The search itself. It yields often, so that a page can stay alive while it runs. `halfway` ends the guessing of hands. */
export function* look(
  net: Mlp,
  win: WinTable,
  view: View,
  o: LookOptions,
  late: () => boolean = () => false,
  halfway: () => boolean = late,
): Generator<void, Look> {
  const ranked = rankDeep(net, view);
  if (ranked.length < 2) return { ranked, compared: [], worlds: 0 };
  const chance = softmax(Float32Array.from(ranked, (item) => item.q), ranked.length);
  const ids = ranked.filter((_, j) => j === 0 || (j < o.moves && chance[j] >= o.least)).map((item) => deepActionId(item.action));
  if (ids.length < 2) return { ranked, compared: [], worlds: 0 };

  const run = runnerOf(net);
  const s = positionOf(view);
  const me = s[TURN];
  const op = 1 - me;
  const hands = yield* believe(run, s, o.worlds, o, halfway);
  const left = new Int16Array(RANKS);
  unseen(s, me, left);
  const leadNext = s[PLY] % 2 === 1; // the leader changes every round
  const inPlay = ids.map(() => true);
  const d1 = new Float64Array(ids.length); // sums of (move - the net's own choice) and its square
  const d2 = new Float64Array(ids.length);
  const played = new Float64Array(ids.length);
  const cards = new Int16Array(DECK_SIZE);
  const world = new Int16Array(WIDTH);
  const roll = new Int16Array(WIDTH);
  let n = 0;
  while (n < o.worlds && !(n && late())) {
    world.set(s);
    const guess = hands[n];
    let m = 0;
    for (let r = 0; r < RANKS; r += 1) for (let e = 0; e < left[r] - guess[r]; e += 1) cards[m++] = r;
    for (let e = m - 1; e > 0; e -= 1) {
      const j = Math.floor(o.random() * (e + 1));
      const swap = cards[e];
      cards[e] = cards[j];
      cards[j] = swap;
    }
    setHand(world, op, guess.map((count, r) => count + s[KNOWN + op * RANKS + r]));
    world.set(cards.subarray(0, m), DECK);
    let base = 0;
    for (let j = 0; j < ids.length; j += 1) {
      if (!inPlay[j]) continue;
      roll.set(world);
      play(roll, ids[j]);
      while (!roll[OVER]) {
        const moves = run.run(roll);
        let best = 0;
        for (let k = 1; k < moves; k += 1) if (run.scores[k] > run.scores[best]) best = k;
        play(roll, run.ids[best]);
        yield;
      }
      const value = winChance(win, roll[SCORE + me], roll[SCORE + op], leadNext);
      if (j === 0) base = value;
      played[j] += 1;
      d1[j] += value - base;
      d2[j] += (value - base) ** 2;
    }
    n += 1;
    if (n % 64) continue;
    // Drop moves that are clearly behind the best one; the net's own choice stays as the yardstick.
    let best = 0;
    let others = 0;
    for (let j = 1; j < ids.length; j += 1) if (inPlay[j] && d1[j] > d1[best]) best = j;
    for (let j = 1; j < ids.length; j += 1) {
      if (j !== best && d1[j] < d1[best] - 2.5 * Math.sqrt(d2[j] + d2[best])) inPlay[j] = false;
      if (n >= 128 && d1[j] < o.hope * Math.sqrt(d2[j])) inPlay[j] = false;
    }
    if (!inPlay[best]) best = 0;
    for (let j = 1; j < ids.length; j += 1) if (inPlay[j] && j !== best) others += 1;
    if (!others && (best === 0 || d1[best] > 3 * Math.sqrt(d2[best]))) break;
  }
  const compared = ids.map((id, j) => {
    const gain = d1[j] / played[j];
    return { id, gain, error: Math.sqrt(Math.max(1e-12, d2[j] / played[j] - gain * gain) / played[j]) };
  });
  let best = 0;
  let top = 0;
  for (let j = 1; j < ids.length; j += 1) {
    const value = compared[j].gain - o.sure * compared[j].error;
    if (inPlay[j] && value > top) {
      top = value;
      best = j;
    }
  }
  if (best) {
    const [chosen] = ranked.splice(best, 1);
    ranked.unshift({ ...chosen, q: ranked[0].q });
  }
  return { ranked, compared, worlds: n };
}

/** Looks ahead without holding up the page: it works in short slices, and stops at the time limit or when told to. */
export async function lookAhead(net: Mlp, win: WinTable, view: View, options: Partial<LookOptions> = {}, stop = () => false): Promise<ScoredAction[]> {
  const o = { ...LOOK, ...options };
  const start = performance.now();
  const past = (millis: number) => () => performance.now() - start > millis || stop();
  const search = look(net, win, view, o, past(o.millis), past(o.millis * 0.4));
  for (let slice = performance.now(); ; ) {
    const step = search.next();
    if (step.done) return step.value.ranked;
    if (performance.now() - slice > 10) {
      await new Promise((resolve) => setTimeout(resolve, 0));
      if (stop()) return [];
      slice = performance.now();
    }
  }
}
