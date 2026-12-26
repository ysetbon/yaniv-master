// Whole matches from 0-0 between two players, half with each one leading first.
#pragma once
#include <atomic>
#include <thread>
#include "players.hpp"

struct Tally {
  double wins = 0;
  long matches = 0, rounds = 0, plies = 0;
  double margin = 0, margin_sq = 0;    // the opponent's added points minus the hero's, a round
  long calls[2] = {}, caught[2] = {}, round_wins[2] = {}, cuts[2] = {};
  void add(const Tally& o) {
    wins += o.wins, matches += o.matches, rounds += o.rounds, plies += o.plies, margin += o.margin, margin_sq += o.margin_sq;
    for (int i = 0; i < 2; i++) calls[i] += o.calls[i], caught[i] += o.caught[i], round_wins[i] += o.round_wins[i], cuts[i] += o.cuts[i];
  }
  double rate() const { return wins / std::max(1L, matches); }
  double err() const { return 1.96 * std::sqrt(rate() * (1 - rate()) / std::max(1L, matches)); }
};

inline Tally duel(const Player& hero, const Player& other, long matches, int threads, uint64_t seed) {
  std::vector<Tally> t(threads);
  std::vector<std::thread> pool;
  for (int w = 0; w < threads; w++)
    pool.emplace_back([&, w] {
      long quota = matches / threads + (w < matches % threads), started = 0;
      Rng rng(seed * 1000003 + w);
      std::unique_ptr<Player> pl[2] = {hero.copy(), other.copy()};
      const int N = 256;
      std::vector<State> s(N);
      std::vector<int> lead(N), extra(N, 0);  // seat 0 is always the hero
      std::vector<bool> live(N, false);
      auto start = [&](int i) {
        if ((live[i] = started < quota)) lead[i] = started++ & 1, extra[i] = 0, deal(s[i], 0, 0, lead[i], rng);
      };
      for (int i = 0; i < N; i++) start(i);
      std::vector<const State*> q;
      std::vector<int> who, a;
      for (bool any = true; any;) {
        any = false;
        for (int side = 0; side < 2; side++) {
          q.clear(), who.clear();
          for (int i = 0; i < N; i++) if (live[i] && s[i].turn == side) q.push_back(&s[i]), who.push_back(i);
          if (q.empty()) continue;
          any = true;
          a.resize(q.size());
          pl[side]->act(q.data(), (int)q.size(), a.data(), rng);
          for (size_t j = 0; j < q.size(); j++) {
            State& x = s[who[j]];
            const int before[2] = {x.score[0], x.score[1]};
            step(x, a[j]);
            if (!x.over) continue;
            Tally& r = t[w];
            double m = x.added[1] - x.added[0];
            r.rounds++, r.plies += x.ply, r.margin += m, r.margin_sq += m * m;
            if (x.caller >= 0) r.calls[x.caller]++, r.caught[x.caller] += x.assaf;
            for (int p = 0; p < 2; p++) r.cuts[p] += x.score[p] < before[p] + x.added[p];
            if (x.winner >= 0) r.round_wins[x.winner]++;
            int A = x.score[0], B = x.score[1], i = who[j];
            if (std::max(A, B) >= 100 && (A != B || extra[i]++ >= 3)) {
              r.matches++, r.wins += A < B ? 1 : A == B ? 0.5 : 0;
              start(i);
            } else {
              lead[i] = 1 - lead[i];
              if (std::max(A, B) >= 100) { r.matches++, r.wins += 0.5; start(i); }  // both over with a tie: all but never
              else deal(x, A, B, lead[i], rng);
            }
          }
        }
      }
    });
  for (auto& x : pool) x.join();
  Tally sum;
  for (auto& x : t) sum.add(x);
  return sum;
}
