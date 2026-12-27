// eval HERO OPPONENT... [--matches N] [--threads N] [--seed N] [--old DIR]     whole matches from 0-0
// eval --dump N PLAYER                                                         rounds for check_deep.py
#include <chrono>
#include "duel.hpp"

int main(int argc, char** argv) {
  std::vector<std::string> names;
  long matches = 20000, dump = 0;
  int threads = std::thread::hardware_concurrency();
  uint64_t seed = 1;
  std::string old = std::string(argv[0]).substr(0, std::string(argv[0]).rfind('/')) + "/old";
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--matches") matches = std::stol(argv[++i]);
    else if (a == "--threads") threads = std::stoi(argv[++i]);
    else if (a == "--seed") seed = std::stoull(argv[++i]);
    else if (a == "--old") old = argv[++i];
    else if (a == "--dump") dump = std::stol(argv[++i]);
    else names.push_back(a);
  }
  if (dump) {
    auto pl = make_player(names.at(0), old);
    auto* oldp = dynamic_cast<OldPlayer*>(pl.get());
    auto* deep = dynamic_cast<DeepPlayer*>(pl.get());
    Rng rng(seed);
    for (long g = 0; g < dump; g++) {
      State s;
      deal(s, rng.below(100), rng.below(100), rng.below(2), rng);
      std::printf("{\"scores\":[%d,%d],\"leader\":%d,\"open\":%d,\"hands\":[", s.score[0], s.score[1], s.turn, s.open);
      for (int p = 0; p < 2; p++) {
        std::printf("%s[", p ? "," : "");
        for (int r = 0, c = 0; r < RANKS; r++) for (int k = 0; k < s.hand[p][r]; k++) std::printf("%s%d", c++ ? "," : "", r);
        std::printf("]");
      }
      std::printf("],\"stock\":[");
      for (int i = 0; i < s.stock; i++) std::printf("%s%d", i ? "," : "", s.deck[i]);
      std::printf("],\"moves\":[");
      for (int m = 0; !s.over; m++) {
        const State* q = &s;
        int16_t la[64];
        int k = legal(s, la), a;
        pl->act(&q, 1, &a, rng);
        std::printf("%s{\"legal\":[", m ? "," : "");
        for (int j = 0; j < k; j++) std::printf("%s%d", j ? "," : "", la[j]);
        std::printf("],\"score\":[");
        for (int j = 0; j < k; j++) std::printf("%s%.7g", j ? "," : "", oldp ? oldp->score[j] : deep->p.out(0, pad16(ACTIONS))[la[j]]);
        if (deep) {
          std::printf("],\"on\":[");
          for (size_t j = 0; j < deep->x.on.size(); j++) std::printf("%s%d", j ? "," : "", deep->x.on[j]);
        }
        if (rng.below(4) == 0) a = la[rng.below(k)];  // some random moves, to reach odd positions
        std::printf("],\"act\":%d}", a);
        step(s, a);
      }
      std::printf("],\"end\":[%d,%d],\"added\":[%d,%d]}\n", s.score[0], s.score[1], s.added[0], s.added[1]);
    }
    return 0;
  }
  if (names.size() < 2) { std::fprintf(stderr, "eval HERO OPPONENT...\n"); return 1; }
  auto hero = make_player(names[0], old);
  for (size_t i = 1; i < names.size(); i++) {
    auto t0 = std::chrono::steady_clock::now();
    Tally t = duel(*hero, *make_player(names[i], old), matches, threads, seed);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double m = t.margin / t.rounds, se = std::sqrt((t.margin_sq / t.rounds - m * m) / t.rounds);
    std::printf("%s vs %s: matches %.2f%% +-%.2f of %ld | points a round %+.3f +-%.3f | rounds won %.1f%% | calls/round %.2f v %.2f, caught %.1f%% v %.1f%% | cuts a match %.2f v %.2f | %.1f throws a round | %.0fs\n",
                names[0].c_str(), names[i].c_str(), 100 * t.rate(), 100 * t.err(), t.matches, m, se, 100.0 * t.round_wins[0] / t.rounds,
                (double)t.calls[0] / t.rounds, (double)t.calls[1] / t.rounds, 100.0 * t.caught[0] / std::max(1L, t.calls[0]),
                100.0 * t.caught[1] / std::max(1L, t.calls[1]), (double)t.cuts[0] / t.matches, (double)t.cuts[1] / t.matches, (double)t.plies / t.rounds, sec);
    std::fflush(stdout);
  }
}
