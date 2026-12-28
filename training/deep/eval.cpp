// eval HERO OPPONENT... [--matches N] [--threads N] [--seed N] [--old DIR]     whole matches from 0-0
// a player: a net file, an old net's name, or look:DIR[,worlds=256,...] to look ahead (search.hpp)
// eval --gain look:DIR[,...]... [--matches N]                                   how much looking ahead adds
// eval --dump N PLAYER                                                         rounds for check_deep.py
#include <chrono>
#include "duel.hpp"
#include "search.hpp"

// How much looking ahead adds, measured inside matches the net plays against itself: wherever it changes a move, both
// moves are played out from the real position. Far less noisy than whole matches.
static void measure_gain(const std::string& name, const std::string& old, long matches, int threads, uint64_t seed) {
  struct Sum { double g = 0, g2 = 0; long changed = 0, better = 0, seen = 0; };
  std::vector<Sum> t(threads);
  std::vector<std::thread> pool;
  auto t0 = std::chrono::steady_clock::now();
  auto maker = make_any(name, old);
  for (int w = 0; w < threads; w++)
    pool.emplace_back([&, w] {
      auto copy = maker->copy();
      auto& look = dynamic_cast<SearchPlayer&>(*copy);
      Rng rng(seed * 7919 + w), side(seed * 104729 + w);  // side: so that every setting sees the same matches
      for (long g = 0; g < matches / threads; g++) {
        State s;
        int lead = g & 1, extra = 0;
        for (deal(s, 0, 0, lead, rng);;) {
          while (!s.over) {
            const State* q = &s;
            int a;
            look.x.clear(), look.push(s);
            forward(*look.net, look.x, nullptr, 1, false, look.p);
            std::vector<float> z(look.p.out(0, 0), look.p.out(0, 0) + pad16(ACTIONS));
            int16_t la[64];
            int k = legal(s, la);
            a = *std::max_element(la, la + k, [&](int i, int j) { return z[i] < z[j]; });
            int b = look.choose(*q, z.data(), side);
            t[w].seen++;
            if (b != a) {
              double v = look.gain(s, b, a, 48, side);
              t[w].g += v, t[w].g2 += v * v, t[w].changed++, t[w].better += v > 0;
            }
            step(s, a);
          }
          int A = s.score[0], B = s.score[1];
          if (std::max(A, B) >= 100 && (A != B || extra++ >= 3)) break;
          if (std::max(A, B) >= 100) break;
          deal(s, A, B, lead = 1 - lead, rng);
        }
      }
    });
  for (auto& x : pool) x.join();
  Sum a;
  for (auto& x : t) a.g += x.g, a.g2 += x.g2, a.changed += x.changed, a.better += x.better, a.seen += x.seen;
  double n = 2.0 * (matches / threads * threads), sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("%s: adds %+.2f +-%.2f points to the match win %% | changes %.1f%% of moves, each worth %+.2f%%, better %.0f%% of the time | %.1f ms a decision, %.0fs\n",
              name.c_str(), 100 * a.g / n, 196 * std::sqrt(a.g2) / n, 100.0 * a.changed / a.seen, 100 * a.g / std::max(1L, a.changed),
              100.0 * a.better / std::max(1L, a.changed), 1000 * sec * threads / a.seen, sec);
  std::fflush(stdout);
}

int main(int argc, char** argv) {
  std::vector<std::string> names;
  long matches = 20000, dump = 0;
  bool gain = false;
  int threads = std::thread::hardware_concurrency();
  uint64_t seed = 1;
  std::string old = std::string(argv[0]).substr(0, std::string(argv[0]).rfind('/')) + "/old";
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--matches") matches = std::stol(argv[++i]);
    else if (a == "--threads") threads = std::stoi(argv[++i]);
    else if (a == "--seed") seed = std::stoull(argv[++i]);
    else if (a == "--old") old = argv[++i];
    else if (a == "--gain") gain = true;
    else if (a == "--dump") dump = std::stol(argv[++i]);
    else names.push_back(a);
  }
  if (dump) {
    auto pl = make_any(names.at(0), old);
    auto* look = dynamic_cast<SearchPlayer*>(pl.get());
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
        if (look) {
          std::printf("],\"look\":[");
          for (size_t j = 0; j < look->last.size(); j++) std::printf("%s[%d,%.5f,%.5f]", j ? "," : "", look->last[j].id, look->last[j].gain, look->last[j].error);
        } else std::printf("],\"score\":[");
        for (int j = 0; j < k && !look; j++) std::printf("%s%.7g", j ? "," : "", oldp ? oldp->score[j] : deep->p.out(0, pad16(ACTIONS))[la[j]]);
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
  if (gain) { for (auto& n : names) measure_gain(n, old, matches, threads, seed); return 0; }
  if (names.size() < 2) { std::fprintf(stderr, "eval HERO OPPONENT...\n"); return 1; }
  auto hero = make_any(names[0], old);
  for (size_t i = 1; i < names.size(); i++) {
    auto t0 = std::chrono::steady_clock::now();
    Tally t = duel(*hero, *make_any(names[i], old), matches, threads, seed);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double m = t.margin / t.rounds, se = std::sqrt((t.margin_sq / t.rounds - m * m) / t.rounds);
    std::printf("%s vs %s: matches %.2f%% +-%.2f of %ld | points a round %+.3f +-%.3f | rounds won %.1f%% | calls/round %.2f v %.2f, caught %.1f%% v %.1f%% | cuts a match %.2f v %.2f | %.1f throws a round | %.0fs\n",
                names[0].c_str(), names[i].c_str(), 100 * t.rate(), 100 * t.err(), t.matches, m, se, 100.0 * t.round_wins[0] / t.rounds,
                (double)t.calls[0] / t.rounds, (double)t.calls[1] / t.rounds, 100.0 * t.caught[0] / std::max(1L, t.calls[0]),
                100.0 * t.caught[1] / std::max(1L, t.calls[1]), (double)t.cuts[0] / t.matches, (double)t.cuts[1] / t.matches, (double)t.plies / t.rounds, sec);
    if (looked_at) std::printf("    looked ahead at %.0f%% of %ld decisions, changed %.1f%%, %.1f ms a decision\n", 100.0 * looked_ahead / looked_at, looked_at.load(),
                               100.0 * looked_changed / looked_at, 1000 * sec * threads / looked_at);
    looked_at = looked_ahead = looked_changed = 0;
    std::fflush(stdout);
  }
}
