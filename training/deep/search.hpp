// Look-ahead player. Before each move it imagines hands the opponent may hold and orders of the deck, plays every
// promising move to the end of the round on the same imagined deals with the net in both seats, and keeps the move with
// the best chance of winning the match. It uses only what the player may know: nothing here reads the real hidden cards.
#pragma once
#include <array>
#include <atomic>
#include <map>
#include "players.hpp"
#include "win.hpp"

struct SearchOptions {
  int worlds = 512;     // most imagined deals per decision
  int guesses = 1024;   // hands drawn before weighing them by the opponent's past moves
  int moves = 4;        // most moves compared
  float least = 0.01f;  // a move the net gives less than this is not compared
  float doubt = 0.1f;   // share of the opponent's moves taken as unlike the net's
  float sure = 2;       // how many standard errors a move must beat the net's own choice by
  float hope = 0.3f;    // give up on a move that is not this many standard errors ahead of it after 128 deals
  float temp = 0;       // how freely the imagined rounds are played, 0 = always the net's favourite
};

inline std::atomic<long> looked_at{0}, looked_ahead{0}, looked_changed{0};  // for eval's report

struct SearchPlayer : Player {
  std::shared_ptr<const Net> net;
  std::shared_ptr<const WinTable> win;
  SearchOptions o;
  Rows x;
  Pass p;
  std::vector<State> roll;
  std::vector<int> live;
  std::vector<std::array<int8_t, RANKS>> guess;
  struct Compared { int id; double gain, error; };
  std::vector<Compared> last;  // the moves of the last decision that stayed in to the end

  SearchPlayer(std::shared_ptr<const Net> n, std::shared_ptr<const WinTable> w, SearchOptions opt) : net(n), win(w), o(opt) {}
  std::unique_ptr<Player> copy() const override { return std::make_unique<SearchPlayer>(net, win, o); }

  static void probs(const float* z, const int16_t* la, int k, float* q) {
    float top = -1e30f, sum = 0;
    for (int j = 0; j < k; j++) top = std::max(top, z[la[j]]);
    for (int j = 0; j < k; j++) sum += q[j] = std::exp(z[la[j]] - top);
    for (int j = 0; j < k; j++) q[j] /= sum;
  }
  void push(const State& s) {
    uint16_t f[MAX_ON];
    int k = features(s, s.turn, false, f);
    x.add(f, k, k);
  }

  // Hidden cards of the opponent, by rank: drawn from the unseen cards, then kept in proportion to how well they
  // explain every move the opponent has made this round.
  void believe(const State& s, int n, Rng& rng) {
    const int me = s.turn, op = 1 - me, turns = s.turns[op], hidden = s.size[op] - s.known_n[op];
    int8_t pool[RANKS], cards[54];
    int pn = 0;
    unseen(s, me, pool);
    for (int r = 0; r < RANKS; r++) for (int k = 0; k < pool[r]; k++) cards[pn++] = r;
    int N = turns ? o.guesses : n;
    guess.assign(N, {});
    for (auto& g : guess)
      for (int i = 0; i < hidden; i++) {
        std::swap(cards[i], cards[i + rng.below(pn - i)]);
        g[cards[i]]++;
      }
    if (!turns) return;

    // What was public before each of the opponent's turns.
    State pub{};
    pub.size[0] = pub.size[1] = HAND, pub.stock = 54 - 2 * HAND - 1;
    pub.score[0] = s.score[0], pub.score[1] = s.score[1];
    pub.turn = s.ply % 2 ? op : me;
    int first[RANKS] = {};
    for (int r = 0; r < RANKS; r++) first[r] = s.buried[r] + (s.open == r) - s.thrown[0][r] - s.thrown[1][r];
    for (int w = 0; w < 2; w++) for (int i = 0; i < s.turns[w]; i++) if (s.past[w][i].took >= 0) first[s.past[w][i].took]++;
    for (int r = 0; r < RANKS; r++) if (first[r]) pub.open = r;
    std::vector<State> before;
    std::vector<int> done;
    std::vector<std::array<int8_t, RANKS>> known_after;
    for (int i = 0; i < s.ply; i++) {
      int w = pub.turn;
      const Turn t = s.past[w][pub.turns[w]];
      int a = act_id(t.rank, t.count, t.took >= 0);
      if (w == op) before.push_back(pub), done.push_back(a);
      step(pub, a);
      if (w == op) known_after.push_back(std::to_array(pub.known[op]));
    }

    // Walk each hand back through the opponent's turns; a card drawn from the deck is any of those not known.
    x.clear();
    std::vector<std::array<int8_t, RANKS>> held(N * turns);
    for (int g = 0; g < N; g++) {
      std::array<int8_t, RANKS> h = guess[g];
      for (int r = 0; r < RANKS; r++) h[r] += s.known[op][r];
      for (int t = turns - 1; t >= 0; t--) {
        const Turn& mv = s.past[op][t];
        int drew = mv.took;
        if (drew < 0) {
          int c = 0;
          for (int r = 0; r < RANKS; r++) c += h[r] - known_after[t][r];
          c = rng.below(c);
          for (drew = 0; (c -= h[drew] - known_after[t][drew]) >= 0; drew++) {}
        }
        h[drew]--, h[mv.rank] += mv.count;
        held[g * turns + t] = h;
        State& b = before[t];
        std::memcpy(b.hand[op], h.data(), RANKS);
        b.pts[op] = 0;
        for (int r = 0; r < RANKS; r++) b.pts[op] += h[r] * PTS[r];
        push(b);
      }
    }
    forward(*net, x, nullptr, N * turns, false, p);
    std::vector<double> sum(N);
    double total = 0;
    for (int g = 0, row = 0; g < N; g++) {
      double like = 1;
      for (int t = turns - 1; t >= 0; t--, row++) {
        State& b = before[t];
        std::memcpy(b.hand[op], held[g * turns + t].data(), RANKS);
        b.pts[op] = 0;
        for (int r = 0; r < RANKS; r++) b.pts[op] += b.hand[op][r] * PTS[r];
        int16_t la[64];
        float q[64];
        int k = legal(b, la);
        probs(p.out(row, pad16(ACTIONS)), la, k, q);
        for (int j = 0; j < k; j++) if (la[j] == done[t]) like *= (1 - o.doubt) * q[j] + o.doubt / k;
      }
      sum[g] = total += like;
    }
    std::vector<std::array<int8_t, RANKS>> kept(n);
    double u = rng.unit();
    for (int i = 0, g = 0; i < n; i++) {
      while (g < N - 1 && sum[g] < (i + u) / n * total) g++;
      kept[i] = guess[g];
    }
    for (int i = n - 1; i > 0; i--) std::swap(kept[i], kept[rng.below(i + 1)]);
    guess.swap(kept);
  }

  void play_out(Rng& rng) {
    live.clear();
    for (int i = 0; i < (int)roll.size(); i++) if (!roll[i].over) live.push_back(i);
    while (!live.empty()) {
      x.clear();
      for (int i : live) push(roll[i]);
      forward(*net, x, nullptr, (int)live.size(), false, p);
      size_t m = 0;
      for (size_t i = 0; i < live.size(); i++) {
        State& s = roll[live[i]];
        const float* z = p.out((int)i, pad16(ACTIONS));
        int16_t la[64];
        int k = legal(s, la), best = la[0];
        float top = -1e30f;
        for (int j = 0; j < k; j++) {
          float v = z[la[j]];
          if (o.temp > 0) v = v / o.temp - std::log(-std::log(std::max(1e-9f, rng.unit())) + 1e-12f);
          if (v > top) top = v, best = la[j];
        }
        step(s, best);
        if (!s.over) live[m++] = live[i];
      }
      live.resize(m);
    }
  }

  int choose(const State& s, const float* z, Rng& rng) {
    int16_t la[64];
    float q[64];
    const int me = s.turn, op = 1 - me, k = legal(s, la);
    probs(z, la, k, q);
    std::vector<int> order(k);
    for (int j = 0; j < k; j++) order[j] = j;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return q[a] > q[b]; });
    std::vector<int> mv;
    for (int j : order) if (mv.empty() || ((int)mv.size() < o.moves && q[j] >= o.least)) mv.push_back(la[j]);
    last.clear();
    looked_at++;
    if (mv.size() == 1) return mv[0];
    looked_ahead++;
    believe(s, o.worlds, rng);
    int8_t pool[RANKS], cards[54];
    unseen(s, me, pool);
    const bool lead_next = s.ply % 2;  // the leader changes every round
    const int M = (int)mv.size();
    std::vector<bool> in(M, true);
    std::vector<double> d1(M, 0), d2(M, 0);  // sums of (move - the net's own choice) and its square
    int n = 0;
    const int CHUNK = 64;
    while (n < o.worlds) {
      int c = std::min(CHUNK, o.worlds - n);
      roll.clear();
      for (int i = 0; i < c; i++) {
        State w = s;
        const auto& g = guess[n + i];
        int m = 0;
        for (int r = 0; r < RANKS; r++) {
          w.hand[op][r] = s.known[op][r] + g[r];
          for (int e = 0; e < pool[r] - g[r]; e++) cards[m++] = r;
        }
        w.pts[op] = 0;
        for (int r = 0; r < RANKS; r++) w.pts[op] += w.hand[op][r] * PTS[r];
        for (int e = m - 1; e > 0; e--) std::swap(cards[e], cards[rng.below(e + 1)]);
        std::memcpy(w.deck, cards, m);
        for (int j = 0; j < M; j++) if (in[j]) roll.push_back(w), step(roll.back(), mv[j]);
      }
      play_out(rng);
      size_t at = 0;
      for (int i = 0; i < c; i++) {
        double base = 0;
        for (int j = 0; j < M; j++) if (in[j]) {
          const State& e = roll[at++];
          double v = win->at(e.score[me], e.score[op], lead_next);
          if (j == 0) base = v;
          d1[j] += v - base, d2[j] += (v - base) * (v - base);
        }
      }
      n += c;
      // Drop moves that are clearly behind the best one; the net's own choice stays as the yardstick.
      int best = 0, left = 0;
      for (int j = 0; j < M; j++) if (in[j] && d1[j] > d1[best]) best = j;
      for (int j = 1; j < M; j++) if (in[j] && j != best) {
        double se = std::sqrt((d2[j] + d2[best]) + 1e-9);
        if (d1[j] < d1[best] - 2.5 * se) in[j] = false; else left++;
      }
      if (n >= 128) {
        for (int j = 1; j < M; j++) if (in[j] && d1[j] < o.hope * std::sqrt(d2[j])) in[j] = false;
        left = 0;
        if (!in[best]) best = 0;
        for (int j = 1; j < M; j++) left += in[j] && j != best;
      }
      if (!left && std::abs(d1[best]) > 3 * std::sqrt(d2[best] + 1e-9)) break;
      if (!left && best == 0) break;
    }
    int best = 0;
    double top = 0;
    for (int j = 0; j < M; j++) if (in[j]) {
      double m = d1[j] / n, se = std::sqrt(std::max(1e-12, d2[j] / n - m * m) / n), v = m - o.sure * se;
      last.push_back({mv[j], m, se});
      if (!j) continue;
      if (v > top) top = v, best = j;
    }
    looked_changed += best != 0;
    return mv[best];
  }

  // How much better move a is than move b here, with the opponent's real hand: play both out on the same decks.
  double gain(const State& s, int a, int b, int decks, Rng& rng) {
    const int me = s.turn;
    roll.clear();
    for (int i = 0; i < decks; i++) {
      State w = s;
      for (int e = w.stock - 1; e > 0; e--) std::swap(w.deck[e], w.deck[rng.below(e + 1)]);
      for (int m : {a, b}) roll.push_back(w), step(roll.back(), m);
    }
    play_out(rng);
    double sum = 0;
    for (int i = 0; i < 2 * decks; i++) sum += (i % 2 ? -1 : 1) * win->at(roll[i].score[me], roll[i].score[1 - me], s.ply % 2);
    return sum / decks;
  }

  void act(const State* const* s, int n, int* out, Rng& rng) override {
    x.clear();
    for (int i = 0; i < n; i++) push(*s[i]);
    forward(*net, x, nullptr, n, false, p);
    std::vector<float> z((size_t)n * pad16(ACTIONS));
    std::memcpy(z.data(), p.h.back().p, z.size() * 4);
    for (int i = 0; i < n; i++) out[i] = choose(*s[i], z.data() + (size_t)i * pad16(ACTIONS), rng);
  }
};

// "look:DIR" or "look:DIR,worlds=256,sure=1": the net and win table in DIR, looking ahead. Else as make_player.
inline std::unique_ptr<Player> make_any(const std::string& name, const std::string& old_dir) {
  if (name.rfind("look:", 0)) return make_player(name, old_dir);
  size_t at = std::min(name.find(','), name.size());
  const std::string dir = name.substr(5, at - 5);
  SearchOptions o;
  while (at < name.size()) {
    size_t end = std::min(name.find(',', at + 1), name.size()), eq = name.find('=', at);
    std::string key = name.substr(at + 1, eq - at - 1);
    float v = std::stof(name.substr(eq + 1, end - eq - 1));
    if (key == "worlds") o.worlds = (int)v;
    else if (key == "guesses") o.guesses = (int)v;
    else if (key == "moves") o.moves = (int)v;
    else if (key == "least") o.least = v;
    else if (key == "doubt") o.doubt = v;
    else if (key == "sure") o.sure = v;
    else if (key == "hope") o.hope = v;
    else if (key == "temp") o.temp = v;
    else { std::fprintf(stderr, "no option %s\n", key.c_str()); std::exit(1); }
    at = end;
  }
  auto net = std::make_shared<Net>();
  auto win = std::make_shared<WinTable>();
  if (!net->load(dir + "/net.ydn") || net->d[0] != FEATURES || !win->net.load(dir + "/win.ydn")) {
    std::fprintf(stderr, "no net and win table in %s\n", dir.c_str());
    std::exit(1);
  }
  win->learn(0);
  return std::make_unique<SearchPlayer>(net, win, o);
}
