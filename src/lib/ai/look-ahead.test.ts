/**
 * Checks the page's look-ahead against the C++ one: at the same positions both must find the same worth for each move,
 * up to the chance in their imagined deals. Also that it plays fair: other hidden cards never change its choice.
 *   training/deep/build/eval --dump 3 look:DIR,worlds=8192,guesses=16384,hope=-99 --seed 33 > src/lib/ai/look-ahead.fixtures.jsonl
 *   npx tsx src/lib/ai/look-ahead.test.ts [fixtures] [worlds]
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { applyAction, makeView } from "../yaniv/engine";
import { type Dealt, otherHiddenCards, seeded, stateOf } from "./deal.test-helper";
import { deepActionId, rankDeep } from "./deep";
import { LOOK, look } from "./look-ahead";
import { netFromJson } from "./net";

interface Round extends Dealt {
  moves: { legal: number[]; look: [number, number, number][]; act: number }[];
}

const fixture = new URL(process.argv[2] ?? "./look-ahead.fixtures.jsonl", import.meta.url);
const worlds = Number(process.argv[3] ?? 256);
const net = netFromJson(JSON.parse(readFileSync("public/model/yaniv-net-deep.json", "utf8")));
assert.ok(net.kind === "deep" && net.win, "the model file has no table of match chances");
const { win } = net;

let positions = 0;
let compared = 0;
let squares = 0;
let far = 0;
let changed = 0;
let millis = 0;
const swap = seeded(7);
for (const line of readFileSync(fixture, "utf8").trim().split("\n")) {
  const round = JSON.parse(line) as Round;
  const state = stateOf(round);
  for (const move of round.moves) {
    const view = makeView(state, state.turn);
    const run = (from: typeof view, n: number) => {
      const search = look(net, win, from, { ...LOOK, worlds: n, guesses: 2 * n, hope: -99, random: seeded(positions + 1) });
      for (;;) {
        const step = search.next();
        if (step.done) return step.value;
      }
    };
    if (move.look.length) {
      const start = performance.now();
      const mine = run(view, worlds);
      millis += performance.now() - start;
      positions += 1;
      changed += deepActionId(mine.ranked[0].action) !== mine.compared[0].id ? 1 : 0;
      const theirs = new Map(move.look.map(([id, gain, error]) => [id, { gain, error }]));
      assert.ok(theirs.has(mine.compared[0].id), "both start from the net's own choice");
      for (const { id, gain, error } of mine.compared.slice(1)) {
        const other = theirs.get(id);
        if (!other) continue; // dropped early there: no exact number to compare with
        const z = (gain - other.gain) / Math.hypot(error, other.error, 1e-3);
        compared += 1;
        squares += z * z;
        far = Math.max(far, Math.abs(z));
      }
      // The same imagined deals whatever the real hidden cards are.
      const small = run(view, 32);
      assert.deepEqual(run(makeView(otherHiddenCards(state, swap), state.turn), 32), small);
    }
    applyAction(state, rankDeep(net, view).find((item) => deepActionId(item.action) === move.act)!.action);
  }
}
// The error bars are about 1.5 times too small, since likely hands are imagined more than once.
const spread = Math.sqrt(squares / compared);
assert.ok(compared > 20 && far < 6 && spread < 2, `the page and the trainer disagree: ${far.toFixed(1)} standard errors at most, ${spread.toFixed(2)} on average`);
console.log(
  `look-ahead ok: ${positions} positions, ${compared} moves within ${far.toFixed(1)} standard errors of the C++ worth (spread ${spread.toFixed(2)}), ` +
    `${changed} choices changed, ${(millis / positions).toFixed(0)} ms each with ${worlds} deals`,
);
