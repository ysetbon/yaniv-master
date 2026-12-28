/** Shared by the tests that replay rounds dumped by training/deep/eval.cpp. */
import { type State, cardsFromMask, maskOf } from "../yaniv/engine";

export interface Dealt {
  scores: [number, number];
  leader: number;
  open: number;
  hands: [number[], number[]];
  stock: number[];
}

export function seeded(seed: number): () => number {
  let word = seed >>> 0;
  return () => (word = (Math.imul(word, 1664525) + 1013904223) >>> 0) / 4294967296;
}

/** The start of a dumped round. Its cards are ranks; any suits will do. */
export function stateOf(round: Dealt): State {
  const left = Array.from({ length: 14 }, (_, r) => (r < 13 ? [r, r + 13, r + 26, r + 39] : [52, 53]));
  const card = (rank: number) => left[rank].pop() as number;
  return {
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
}

/** The same position with other hidden cards: the opponent's unknown cards and the deck, shuffled together. */
export function otherHiddenCards(state: State, random: () => number): State {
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
