/**
 * Whole matches between two model files, played by the page's own code (rules, inputs and nets).
 *   npx tsx src/lib/ai/arena.ts public/model/A.json public/model/B.json [matches] [seed]
 */
import { readFileSync } from "node:fs";
import { MATCH_LIMIT, MAX_PLIES, applyAction, makeView, newRound, resolveShowdown } from "../yaniv/engine";
import { chooseAction } from "./agent";
import { netFromJson } from "./net";

const [fileA, fileB, count = "400", seed = "1"] = process.argv.slice(2);
const nets = [fileA, fileB].map((file) => netFromJson(JSON.parse(readFileSync(file, "utf8"))));
let word = Number(seed) >>> 0;
const rng = {
  random() {
    word = (word + 0x6d2b79f5) >>> 0;
    let t = word;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  },
};

let wins = 0;
const matches = Number(count);
for (let match = 0; match < matches; match += 1) {
  let scores: [number, number] = [0, 0];
  let leader = match % 2;
  for (let round = 0; round < 200 && (Math.max(...scores) < MATCH_LIMIT || scores[0] === scores[1]); round += 1) {
    const state = newRound(scores, leader, rng);
    while (!state.terminal) {
      if (state.ply >= MAX_PLIES) resolveShowdown(state);
      else applyAction(state, chooseAction(nets[state.turn], makeView(state, state.turn))[0].action);
    }
    scores = state.scores;
    leader = 1 - leader;
  }
  wins += scores[0] < scores[1] ? 1 : scores[0] === scores[1] ? 0.5 : 0;
}
const rate = wins / matches;
console.log(`${fileA} v ${fileB}: ${wins} of ${matches} matches, ${(100 * rate).toFixed(1)}% +-${(196 * Math.sqrt((rate * (1 - rate)) / matches)).toFixed(1)}`);
