import type { Net } from "./net";
import { scoreActions } from "./net";
import { rankDeep } from "./deep";
import { lookAhead } from "./look-ahead";
import {
  type Action,
  type View,
  cardName,
  cardPoints,
  cardsFromMask,
  legalActions,
  maskPoints,
} from "../yaniv/engine";
import { actionFeatures, netActions, stateFeatures } from "../yaniv/features";

export interface ScoredAction {
  action: Action;
  q: number;
}

export function chooseAction(net: Net, view: View): ScoredAction[] {
  if (net.kind === "deep") return rankDeep(net, view);
  // Moves that differ only by suit (which 7 is thrown, which card stays up) are one move to the net.
  const actions = netActions(legalActions(view));
  if (!actions.length) return [];
  const state = stateFeatures(view);
  const rows = actions.map((action) => actionFeatures(view, action));
  const scores = scoreActions(net, state, rows);
  const ranked = actions.map((action, index) => ({ action, q: scores[index] }));
  ranked.sort((a, b) => b.q - a.q);
  return ranked;
}

/**
 * The move for the game: every move, best first, after looking ahead if the net can. `stop` ends the search when its
 * answer is no longer wanted.
 */
export async function decide(net: Net, view: View, stop?: () => boolean): Promise<ScoredAction[]> {
  return net.kind === "deep" && net.win ? lookAhead(net, net.win, view, {}, stop) : chooseAction(net, view);
}

export function describeAction(view: View, action: Action, ranked: ScoredAction[]): string {
  const mine = maskPoints(view.myHand);
  const call = ranked.find((item) => item.action.kind === "yaniv");
  const chosen = ranked.find(
    (item) =>
      item.action.kind === action.kind &&
      item.action.discardMask === action.discardMask &&
      item.action.top === action.top &&
      item.action.draw === action.draw,
  );
  if (action.kind === "yaniv") {
    const margin = chosen && ranked[1] ? "It likes calling more than any throw." : "It calls.";
    return `Calls Yaniv on ${mine}. ${margin}`;
  }
  const thrown = cardsFromMask(action.discardMask);
  const names = thrown.map(cardName).join(" ");
  const shed = thrown.reduce((sum, card) => sum + cardPoints(card), 0);
  const open = view.discard[view.discard.length - 1];
  const draw = action.draw === "open" ? `takes the ${cardName(open)}` : "draws from the deck";
  let line = `Throws ${names} (${shed} points) and ${draw}.`;
  if (call && chosen && chosen.q >= call.q) line += " Calling looked worse than playing on.";
  return line;
}
