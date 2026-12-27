// Players: the new net, and the nets from public/model on their old 125-number inputs (converted by convert.py).
#pragma once
#include <memory>
#include "nn.hpp"

constexpr int OLD_IN = 125, OLD_STATE = 96;

inline double assaf_chance(const State& s, int me, const int8_t* pool, int pool_n, int known_pts) {
  int room = s.pts[me] - known_pts, need = s.size[1 - me] - s.known_n[1 - me];
  if (need <= 0) return room >= 0 ? 1 : 0;
  if (need > pool_n) return 1;
  if (room < 0) return 0;
  double ways[6][8] = {};
  ways[0][0] = 1;
  for (int r = 0; r < RANKS; r++)
    for (int c = 0; c < pool[r]; c++)
      for (int k = need; k > 0; k--)
        for (int t = room; t >= PTS[r]; t--) ways[k][t] += ways[k - 1][t - PTS[r]];
  double sum = 0, comb = 1;
  for (int t = 0; t <= room; t++) sum += ways[need][t];
  for (int i = 1; i <= need; i++) comb = comb * (pool_n - need + i) / i;
  return sum / comb;
}

inline void old_state(const State& s, int me, float* v) {
  static const double BETA[7] = {0.04, 0.09, 0.14, 0.18, 0.21, 0.24, 0.26};
  std::memset(v, 0, OLD_STATE * 4);
  int op = 1 - me;
  int8_t pool[RANKS];
  int pool_n = unseen(s, me, pool);
  double sum = 0, low = 0, lw = 0, lt = 0, beta = BETA[std::min(s.ply / 2, 6)];
  int kp = 0;
  for (int r = 0; r < RANKS; r++) {
    v[r] = s.hand[me][r] * 0.25f;
    v[14 + r] = s.buried[r] * 0.25f;
    v[42 + r] = s.known[op][r] * 0.25f;
    v[56 + r] = pool[r] * 0.25f;
    sum += pool[r] * PTS[r];
    if (PTS[r] <= 3) low += pool[r];
    double w = pool[r] * std::exp(-beta * PTS[r]);
    lw += w * PTS[r], lt += w;
    kp += s.known[op][r] * PTS[r];
  }
  v[28 + s.open] = 1;
  int need = s.size[op] - s.known_n[op], minimum = kp, keep = keep_points(s, me), pts = s.pts[me];
  if (need > 0 && need <= pool_n)
    for (int p = 0, left = need; p <= 10 && left; p++)
      for (int r = 0; r < RANKS; r++)
        if (PTS[r] == p) { int c = std::min<int>(left, pool[r]); minimum += c * p, left -= c; }
  bool call = pts <= YANIV_AT;
  double x[19] = {pts / 40., s.size[me] / 5., s.size[op] / 5., s.stock / 40., s.score[me] / 120., s.score[op] / 120.,
                  pool_n / 40., pool_n ? sum / pool_n / 10 : 0, pool_n ? low / pool_n : 0, call ? 1. : 0., s.ply / (double)MAX_PLIES,
                  keep / 40., (pts - keep) / 40., kp / 40., s.known_n[op] / 5., minimum / 40., call && pts < minimum ? 1. : 0.,
                  PTS[s.open] / 10., s.score[me] + pts == 50 || s.score[me] + pts == 100 ? 1. : 0.};
  for (int i = 0; i < 19; i++) v[70 + i] = (float)x[i];
  v[88 + s.size[op]] = 1;
  v[94] = (float)((kp + std::max(0, need) * (lt > 0 ? lw / lt : 0)) / 40);
  v[95] = call ? (float)assaf_chance(s, me, pool, pool_n, kp) : 0;
}

inline void old_action(const State& s, int me, int a, float* v) {
  std::memset(v, 0, (OLD_IN - OLD_STATE) * 4);
  if (a == YANIV) { v[17] = 1; return; }
  int d = a & 1, k = (a >> 1) % 4 + 1, r = (a >> 1) / 4, left = s.pts[me] - k * PTS[r];
  double incoming = 0, pairs = 0, callable = 0;
  bool kept = false;
  for (int q = 0; q < RANKS; q++) kept |= s.hand[me][q] - (q == r ? k : 0) >= 2;
  if (d) {
    incoming = PTS[s.open];
    pairs = s.hand[me][s.open] - (s.open == r ? k : 0) > 0;
    callable = left + PTS[s.open] <= YANIV_AT;
  } else {
    int8_t pool[RANKS];
    int n = unseen(s, me, pool), top = 0;
    double sum = 0;
    for (int q = 0; q < RANKS; q++) if (pool[q]) sum += pool[q] * PTS[q], top = std::max(top, PTS[q]);
    if (n) incoming = sum / n, callable = left + top <= YANIV_AT;
  }
  v[r] = 1;
  v[14] = k / 4.f;
  double x[14] = {d ? 0. : 1., d ? 1. : 0., 0, k * PTS[r] / 40., left / 40., (s.size[me] - k) / 5., PTS[r] / 10., incoming / 10, pairs,
                  k > 1 ? 1. : 0., k == 1 ? 1. : 0., kept ? 1. : 0., callable, PTS[r] <= 4 ? 1. : 0.};
  for (int i = 0; i < 14; i++) v[15 + i] = (float)x[i];
}

struct Player {
  virtual ~Player() {}
  virtual void act(const State* const* s, int n, int* out, Rng& rng) = 0;
  virtual std::unique_ptr<Player> copy() const = 0;  // one per thread
};

struct DeepPlayer : Player {
  std::shared_ptr<const Net> net;
  float temp;  // 0 = always its favourite move, 1 = plays its probabilities
  Rows x;
  Pass p;
  DeepPlayer(std::shared_ptr<const Net> n, float t) : net(n), temp(t) {}
  std::unique_ptr<Player> copy() const override { return std::make_unique<DeepPlayer>(net, temp); }
  void act(const State* const* s, int n, int* out, Rng& rng) override {
    x.clear();
    uint16_t f[MAX_ON];
    for (int i = 0; i < n; i++) { int k = features(*s[i], s[i]->turn, false, f); x.add(f, k, k); }
    forward(*net, x, nullptr, n, false, p);
    for (int i = 0; i < n; i++) {
      const float* o = p.out(i, pad16(ACTIONS));
      int16_t la[64];
      int k = legal(*s[i], la), best = 0;
      float top = -1e30f;
      for (int j = 0; j < k; j++) {
        float v = o[la[j]];
        if (temp > 0) v = v / temp - std::log(-std::log(std::max(1e-9f, rng.unit())) + 1e-12f);
        if (v > top) top = v, best = la[j];
      }
      out[i] = best;
    }
  }
};

struct OldPlayer : Player {  // a plain net, or a decider that mixes expert nets
  std::shared_ptr<const std::vector<Net>> nets;  // [net] or [decider, expert...]
  Buf x, g;
  Pass p, pg;
  std::vector<float> score;
  std::vector<int> at;
  std::vector<int16_t> acts;
  explicit OldPlayer(std::shared_ptr<const std::vector<Net>> n) : nets(n) {}
  std::unique_ptr<Player> copy() const override { return std::make_unique<OldPlayer>(nets); }
  void run(const Net& net, const float* in, int n, int stride, Pass& q) {
    q.h.resize(net.layers());
    int m = pad16(net.d[1]);
    q.h[0].need((size_t)n * m);
    for (int i = 0; i < n; i++) std::memcpy(q.h[0].p + (size_t)i * m, net.b[0].p, m * 4);
    gemm(in, stride, 1, n, net.d[0], net.w[0].p, m, m, q.h[0].p, m);
    if (net.layers() > 1) relu(q.h[0].p, (size_t)n * m);
    forward_dense(net, n, q, 1);
  }
  void scores(const State* const* s, int n) {
    const int stride = 128;
    at.assign(1, 0), acts.clear();
    for (int i = 0; i < n; i++) {
      int16_t la[64];
      int k = legal(*s[i], la);
      acts.insert(acts.end(), la, la + k);
      at.push_back((int)acts.size());
    }
    int rows = at[n];
    x.need((size_t)rows * stride), g.need((size_t)n * stride);
    for (int i = 0; i < n; i++) {
      float st[OLD_STATE];
      old_state(*s[i], s[i]->turn, st);
      std::memcpy(g.p + (size_t)i * stride, st, sizeof st);
      for (int j = at[i]; j < at[i + 1]; j++) {
        std::memcpy(x.p + (size_t)j * stride, st, sizeof st);
        old_action(*s[i], s[i]->turn, acts[j], x.p + (size_t)j * stride + OLD_STATE);
      }
    }
    score.assign(rows, 0);
    if (nets->size() == 1) {
      run((*nets)[0], x.p, rows, stride, p);
      for (int j = 0; j < rows; j++) score[j] = p.out(j, 16)[0];
      return;
    }
    run((*nets)[0], g.p, n, stride, pg);
    int e = (int)nets->size() - 1;
    for (int k = 0; k < e; k++) {
      run((*nets)[k + 1], x.p, rows, stride, p);
      for (int i = 0; i < n; i++) {
        const float* z = pg.out(i, pad16(e));
        float top = -1e30f, tot = 0;
        for (int q = 0; q < e; q++) top = std::max(top, z[q]);
        for (int q = 0; q < e; q++) tot += std::exp(z[q] - top);
        for (int j = at[i]; j < at[i + 1]; j++) score[j] += std::exp(z[k] - top) / tot * p.out(j, 16)[0];
      }
    }
  }
  void act(const State* const* s, int n, int* out, Rng&) override {
    scores(s, n);
    for (int i = 0; i < n; i++) out[i] = acts[std::max_element(score.begin() + at[i], score.begin() + at[i + 1]) - score.begin()];
  }
};

// "path.ydn" or "path.ydn@0.5" (temperature), or the name of an old net converted into build/ ("fable", "opus", ...).
inline std::unique_ptr<Player> make_player(std::string name, const std::string& old_dir) {
  float temp = 0;
  size_t c = name.rfind('@');
  if (c != std::string::npos) temp = std::stof(name.substr(c + 1)), name = name.substr(0, c);
  Net net;
  if (net.load(old_dir + "/" + name + ".0")) {
    auto nets = std::make_shared<std::vector<Net>>(1, net);
    for (int k = 1; net.load(old_dir + "/" + name + "." + std::to_string(k)); k++) nets->push_back(net);
    return std::make_unique<OldPlayer>(nets);
  }
  if (!net.load(name)) { std::fprintf(stderr, "no net at %s\n", name.c_str()); std::exit(1); }
  if (net.d[0] != FEATURES) { std::fprintf(stderr, "%s has %d inputs, need %d\n", name.c_str(), net.d[0], FEATURES); std::exit(1); }
  return std::make_unique<DeepPlayer>(std::make_shared<Net>(net), temp);
}
