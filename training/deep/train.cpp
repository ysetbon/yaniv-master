// Self-play training (PPO) for the full game of Yaniv.
//
// The policy net sees only what a player may know. The judge net, used in training only, also sees the other hand.
// A round is worth the change in the chance of winning the match; that chance is learned alongside (WinTable).
//
//   train --out runs/deep/a --minutes 30                       learn from scratch by self-play
//   train --out ... --start runs/deep/a                        go on from saved nets
//   train --out ... --against runs/deep/a/net.ydn@1            learn only to beat one fixed player (how beatable is it?)
//   train --out ... --teacher fable --teach-minutes 8          copy some of that player's moves at first
//   train --out ... --pool 0.2 --mix fable                     a share of games against older selves and other players
#include <omp.h>
#include <sys/stat.h>
#include <chrono>
#include <map>
#include "duel.hpp"

struct WinTable {  // chance of winning the match from (my score, their score, do I lead the next round)
  static constexpr int IN = 101 + 101 + 40 + 1;
  float v[100][100][2];
  Net net;
  Adam opt;
  Rows x;
  std::vector<float> y;
  Pass p;
  Grad g;
  std::vector<Buf> wt;
  Buf d;
  WinTable() : net({IN, 96, 64, 1}, 77) {
    opt.init(net), g.init(net);
    for (int a = 0; a < 100; a++) for (int b = 0; b < 100; b++) v[a][b][0] = v[a][b][1] = 0.5f + (b - a) * 0.004f;
  }
  static void add(Rows& r, int a, int b, int lead) {
    uint16_t f[64];
    int n = 0;
    f[n++] = a, f[n++] = 101 + b;
    for (int i = 0; i < 20; i++) { if (a > i * 5) f[n++] = 202 + i; if (b > i * 5) f[n++] = 222 + i; }
    if (lead) f[n++] = 242;
    r.add(f, n, n);
  }
  float at(int a, int b, int lead) const { return a >= 100 || b >= 100 ? (a < b ? 1.f : a > b ? 0.f : 0.5f) : v[a][b][lead]; }
  void see(int a, int b, int lead, float won) { add(x, a, b, lead), y.push_back(won); }
  void learn(float lr) {
    std::vector<int> idx(x.n());
    for (int i = 0; i < x.n(); i++) idx[i] = i;
    static Rng rng(5);
    for (int i = x.n() - 1; i > 0; i--) std::swap(idx[i], idx[rng.below(i + 1)]);
    for (int at = 0; at + 1024 <= x.n(); at += 1024) {
      forward(net, x, &idx[at], 1024, false, p);
      transpose(net, wt), g.zero();
      d.need(1024 * 16), d.zero();
      for (int i = 0; i < 1024; i++) d[i * 16] = (p.out(i, 16)[0] - y[idx[at + i]]) / 1024;
      backward(net, wt, x, &idx[at], 1024, false, p, d, g);
      opt.apply(net, g, lr, 1);
    }
    x.clear(), y.clear();
    Rows all;
    for (int a = 0; a < 100; a++) for (int b = 0; b < 100; b++) for (int l = 0; l < 2; l++) add(all, a, b, l);
    forward(net, all, nullptr, all.n(), false, p);
    auto raw = [&](int a, int b, int l) { return p.out((a * 100 + b) * 2 + l, 16)[0]; };
    for (int a = 0; a < 100; a++) for (int b = 0; b < 100; b++) for (int l = 0; l < 2; l++)
      v[a][b][l] = std::min(1.f, std::max(0.f, 0.5f * (raw(a, b, l) + 1 - raw(b, a, 1 - l))));
  }
};

struct Step {
  int feat, feat_n, pub, legal, legal_n;
  int16_t act;
  int8_t who, mode;  // mode: 0 self-play, 1 the learner in a game with a fixed player, 2 the fixed player
  float logp, value;
  int16_t teach = -1;
};
struct Batch {  // finished rounds, ready to learn from
  Rows x;
  std::vector<int16_t> legal;
  std::vector<int> lat{0};
  std::vector<int16_t> act;
  std::vector<float> logp, adv, ret, value;
  std::vector<int8_t> mode;
  std::vector<int16_t> teach;  // the teacher's move, -1 if it was not asked
  long rounds = 0, plies = 0, calls = 0, caught = 0;
  double seen_wins = 0, seen_n = 0;
  void clear() { *this = Batch(); }
};
struct Seen { int a, b, lead; float won; };

struct Table {  // one running game
  State s;
  int lead, rival, seat;  // rival: -1 self-play, else index of the fixed player; seat: the learner's seat then
  std::vector<uint16_t> feat;
  std::vector<int16_t> legal;
  std::vector<Step> steps;
};

struct Actor {  // one thread's games
  std::vector<Table> t;
  Rng rng{1};
  Batch out;
  std::vector<Seen> seen;
  Rows x;
  Pass pp, pv;
  std::vector<std::unique_ptr<Player>> rivals;
  std::unique_ptr<Player> teacher;
};

struct Options {
  std::string out = "runs/deep/run", start, against, mix, old, teacher;
  double minutes = 10, pool = 0, teach_minutes = 8;
  int threads = 4, games = 256, batch = 200000, mini = 8192, epochs = 2, width = 256, depth = 2, judge = 256;
  float lr = 5e-4f, lr_end = 5e-5f, ent = 0.02f, ent_end = 0.002f, floor = 0.02f, floor_end = 0.001f, teach = 0.5f, teach_share = 0.2f, lambda = 0.95f, clip = 0.2f, scale = 5;
  int eval_every = 60, eval_matches = 4000;
  uint64_t seed = 1;
};

// A net from before some inputs were added: old inputs keep their weights, new ones start at zero.
// New public inputs go right after the old public ones, new judge-only inputs at the end.
void grow(Net& net, int old_public, int inputs) {
  if (net.d[0] == inputs) return;
  int m = pad16(net.d[1]);
  Buf w((size_t)inputs * m);
  for (int i = 0; i < net.d[0]; i++) std::memcpy(w.p + (size_t)(i < old_public ? i : i + FEATURES - old_public) * m, net.w[0].p + (size_t)i * m, m * 4);
  net.w[0] = w, net.d[0] = inputs;
}

int main(int argc, char** argv) {
  Options o;
  o.old = std::string(argv[0]).substr(0, std::string(argv[0]).rfind('/')) + "/old";
  std::map<std::string, std::string> kv;
  for (int i = 1; i + 1 < argc; i += 2) kv[argv[i]] = argv[i + 1];
  auto S = [&](const char* k, std::string& v) { if (kv.count(k)) v = kv[k], kv.erase(k); };
  auto D = [&](const char* k, auto& v) { if (kv.count(k)) v = std::stod(kv[k]), kv.erase(k); };
  S("--out", o.out), S("--start", o.start), S("--against", o.against), S("--mix", o.mix), S("--teacher", o.teacher);
  D("--minutes", o.minutes), D("--pool", o.pool), D("--threads", o.threads), D("--games", o.games), D("--batch", o.batch);
  D("--mini", o.mini), D("--epochs", o.epochs), D("--width", o.width), D("--depth", o.depth), D("--judge", o.judge);
  D("--lr", o.lr), D("--lr-end", o.lr_end), D("--ent", o.ent), D("--ent-end", o.ent_end), D("--lambda", o.lambda);
  D("--floor", o.floor), D("--floor-end", o.floor_end), D("--teach", o.teach), D("--teach-share", o.teach_share), D("--teach-minutes", o.teach_minutes);
  D("--clip", o.clip), D("--eval-every", o.eval_every), D("--eval-matches", o.eval_matches), D("--seed", o.seed);
  if (!kv.empty()) { std::fprintf(stderr, "unknown option %s\n", kv.begin()->first.c_str()); return 1; }
  for (size_t i = 1; i <= o.out.size(); i++) if (i == o.out.size() || o.out[i] == '/') mkdir(o.out.substr(0, i).c_str(), 0755);
  omp_set_num_threads(o.threads);

  auto dims = [](int in, int width, int depth, int outs) { std::vector<int> d{in}; for (int i = 0; i < depth; i++) d.push_back(width); d.push_back(outs); return d; };
  Net pi(dims(FEATURES, o.width, o.depth, ACTIONS), o.seed), vf(dims(JUDGE_FEATURES, o.judge, 2, 1), o.seed + 1);
  auto win = std::make_unique<WinTable>();
  if (!o.start.empty()) {
    if (!pi.load(o.start + "/net.ydn")) { std::fprintf(stderr, "no net in %s\n", o.start.c_str()); return 1; }
    vf.load(o.start + "/judge.ydn");
    int old_public = pi.d[0];
    grow(pi, old_public, FEATURES), grow(vf, old_public, JUDGE_FEATURES);
    win->net.load(o.start + "/win.ydn");
    win->learn(0);
  }
  Net avg = pi;
  Adam opt_p, opt_v;
  opt_p.init(pi), opt_v.init(vf);

  // Fixed players: the one to beat, or the mix; then up to 8 older selves.
  std::vector<std::unique_ptr<Player>> fixed;
  if (!o.against.empty()) fixed.push_back(make_player(o.against, o.old));
  for (size_t a = 0; a < o.mix.size();) {
    size_t b = std::min(o.mix.find(',', a), o.mix.size());
    fixed.push_back(make_player(o.mix.substr(a, b - a), o.old));
    a = b + 1;
  }
  const size_t base = fixed.size();
  auto fable = make_player(o.against.empty() ? "fable" : o.against, o.old);

  std::vector<Actor> actors(o.threads);
  auto deal_table = [&](Table& t, Rng& rng, bool fresh) {
    int a = t.s.score[0], b = t.s.score[1];
    if (fresh || std::max(a, b) >= 100) {
      bool even = rng.below(2);
      a = even ? 0 : rng.below(100), b = even ? 0 : rng.below(100), t.lead = rng.below(2);
      t.rival = -1, t.seat = rng.below(2);
      if (!o.against.empty()) t.rival = 0;
      else if (!fixed.empty() && rng.unit() < o.pool) t.rival = rng.below((int)fixed.size());
    } else t.lead = 1 - t.lead;
    deal(t.s, a, b, t.lead, rng);
    t.steps.clear(), t.feat.clear(), t.legal.clear();
  };
  for (int w = 0; w < o.threads; w++) {
    actors[w].rng = Rng(o.seed * 7919 + w);
    actors[w].t.resize(o.games);
    for (auto& f : fixed) actors[w].rivals.push_back(f->copy());
    if (!o.teacher.empty()) actors[w].teacher = make_player(o.teacher, o.old);
    for (auto& t : actors[w].t) deal_table(t, actors[w].rng, true);
  }

  FILE* log = std::fopen((o.out + "/log.txt").c_str(), "a");
  auto say = [&](const std::string& s) { std::printf("%s\n", s.c_str()), std::fflush(stdout), std::fprintf(log, "%s\n", s.c_str()), std::fflush(log); };
  char line[600];
  std::string cmd;
  for (int i = 1; i < argc; i++) cmd += std::string(" ") + argv[i];
  say("train" + cmd);
  std::snprintf(line, sizeof line, "policy %zu weights, judge %zu, %d inputs", pi.params(), vf.params(), FEATURES), say(line);

  auto t0 = std::chrono::steady_clock::now();
  auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  double next_eval = 0, spread = 1, eval_time = 0;
  long total = 0, total_rounds = 0;
  int snaps = 0;
  const int OUT = pad16(ACTIONS);
  auto save = [&] { avg.save(o.out + "/net.ydn"), vf.save(o.out + "/judge.ydn"), win->net.save(o.out + "/win.ydn"); };

  for (int it = 1;; it++) {
    double done = secs() / (o.minutes * 60);
    bool last = done >= 1;
    if (secs() >= next_eval || last) {
      double e0 = secs();
      save();
      DeepPlayer me(std::make_shared<Net>(avg), 0);
      Tally t = duel(me, *fable, last ? o.eval_matches * 4 : o.eval_matches, o.threads, 4242 + it);
      std::snprintf(line, sizeof line, "== %5.1f min  %6.1fM moves  %5.2fM rounds | matches vs %s %.1f%% +-%.1f | points a round %+.2f | cuts a match %.2f v %.2f | calls %.2f v %.2f caught %.0f%% v %.0f%%",
                    secs() / 60, total / 1e6, total_rounds / 1e6, o.against.empty() ? "fable" : o.against.c_str(), 100 * t.rate(), 100 * t.err(), t.margin / t.rounds, (double)t.cuts[0] / t.matches, (double)t.cuts[1] / t.matches,
                    (double)t.calls[0] / t.rounds, (double)t.calls[1] / t.rounds, 100.0 * t.caught[0] / std::max(1L, t.calls[0]), 100.0 * t.caught[1] / std::max(1L, t.calls[1]));
      say(line);
      if (last) break;
      if (o.pool > 0) {  // an older self joins the pool
        auto snap = std::make_unique<DeepPlayer>(std::make_shared<Net>(avg), 1.f);
        if (fixed.size() < base + 8) {
          for (auto& a : actors) a.rivals.push_back(snap->copy());
          fixed.push_back(std::move(snap));
        } else {
          size_t k = base + snaps % 8;
          for (auto& a : actors) a.rivals[k] = snap->copy();
          fixed[k] = std::move(snap);
        }
        snaps++;
      }
      eval_time += secs() - e0;
      next_eval = secs() + o.eval_every;
    }
    float left = 1 - (float)done, lr = o.lr_end + (o.lr - o.lr_end) * left, ent = o.ent_end * std::pow(o.ent / o.ent_end, left),
          low = o.floor > 0 ? o.floor_end * std::pow(o.floor / o.floor_end, left) : 0,
          teach = o.teacher.empty() ? 0 : o.teach * std::max(0.f, 1 - (float)(secs() / 60 / o.teach_minutes));

    // ---- play ----
    double p0 = secs();
#pragma omp parallel
    {
      int w = omp_get_thread_num();
      Actor& A = actors[w];
      A.out.clear(), A.seen.clear();
      int quota = o.batch / o.threads;
      std::vector<const State*> q;
      std::vector<int> who, pick;
      while (A.out.x.n() < quota) {
        A.x.clear();
        for (auto& t : A.t) {
          uint16_t f[MAX_ON];
          int me = t.s.turn, mode = t.rival < 0 ? 0 : me == t.seat ? 1 : 2;
          int k = features(t.s, me, true, f), pub = k;
          while (f[pub - 1] >= F_SECRET) pub--;
          f[k++] = F_MODE + mode;
          A.x.add(f, k, pub);
          int16_t la[64];
          int n = legal(t.s, la);
          t.steps.push_back({(int)t.feat.size(), k, pub, (int)t.legal.size(), n, 0, (int8_t)me, (int8_t)mode, 0, 0, -1});
          t.feat.insert(t.feat.end(), f, f + k), t.legal.insert(t.legal.end(), la, la + n);
        }
        int N = (int)A.t.size();
        forward(pi, A.x, nullptr, N, false, A.pp);
        forward(vf, A.x, nullptr, N, true, A.pv);
        for (int i = 0; i < N; i++) {
          Table& t = A.t[i];
          Step& st = t.steps.back();
          st.value = A.pv.out(i, 16)[0];
          if (st.mode == 2) continue;
          const float* z = A.pp.out(i, OUT);
          const int16_t* la = &t.legal[st.legal];
          float top = -1e30f, sum = 0, e[64];
          for (int j = 0; j < st.legal_n; j++) top = std::max(top, z[la[j]]);
          for (int j = 0; j < st.legal_n; j++) sum += e[j] = std::exp(z[la[j]] - top);
          float u = A.rng.unit() * sum;
          int j = 0;
          while (j + 1 < st.legal_n && (u -= e[j]) >= 0) j++;
          st.act = la[j], st.logp = std::log(std::max(1e-20f, e[j] / sum));
        }
        for (size_t r = 0; r < A.rivals.size(); r++) {
          q.clear(), who.clear();
          for (int i = 0; i < N; i++) if (A.t[i].rival == (int)r && A.t[i].steps.back().mode == 2) q.push_back(&A.t[i].s), who.push_back(i);
          if (q.empty()) continue;
          pick.resize(q.size());
          A.rivals[r]->act(q.data(), (int)q.size(), pick.data(), A.rng);
          for (size_t j = 0; j < q.size(); j++) A.t[who[j]].steps.back().act = pick[j];
        }
        if (teach > 0) {
          q.clear(), who.clear();
          for (int i = 0; i < N; i++) if (A.t[i].steps.back().mode != 2 && A.rng.unit() < o.teach_share) q.push_back(&A.t[i].s), who.push_back(i);
          pick.resize(q.size());
          if (!q.empty()) A.teacher->act(q.data(), (int)q.size(), pick.data(), A.rng);
          for (size_t j = 0; j < q.size(); j++) A.t[who[j]].steps.back().teach = pick[j];
        }
        for (auto& t : A.t) {
          int a0 = t.s.score[0], b0 = t.s.score[1];
          step(t.s, t.steps.back().act);
          if (!t.s.over) continue;
          int a1 = t.s.score[0], b1 = t.s.score[1], nl = 1 - t.lead;  // who leads the next round
          float w0 = win->at(a0, b0, t.lead == 0), w1 = win->at(a1, b1, nl == 0);
          if (t.rival < 0 || !o.against.empty()) A.seen.push_back({a0, b0, t.lead == 0, w1});
          float gain = o.scale * 2 * (w1 - w0);  // for seat 0
          Batch& B = A.out;
          B.rounds++, B.plies += t.s.ply, B.calls += t.s.caller >= 0, B.caught += t.s.assaf;
          float next = 0, adv = 0;
          int K = (int)t.steps.size();
          std::vector<float> ad(K);
          for (int i = K - 1; i >= 0; i--) {
            const Step& st = t.steps[i];
            float delta = i == K - 1 ? (st.who == 0 ? gain : -gain) - st.value : -next - st.value;
            adv = delta - (i == K - 1 ? 0 : o.lambda * adv);
            ad[i] = adv, next = st.value;
          }
          for (int i = 0; i < K; i++) {
            const Step& st = t.steps[i];
            B.x.add(&t.feat[st.feat], st.feat_n, st.pub);
            B.legal.insert(B.legal.end(), &t.legal[st.legal], &t.legal[st.legal] + st.legal_n);
            B.lat.push_back((int)B.legal.size());
            B.act.push_back(st.act), B.logp.push_back(st.logp), B.adv.push_back(ad[i]), B.ret.push_back(ad[i] + st.value);
            B.value.push_back(st.value), B.mode.push_back(st.mode), B.teach.push_back(st.teach);
          }
          deal_table(t, A.rng, false);
        }
      }
    }
    double p1 = secs();

    // ---- the match-win table ----
    for (auto& A : actors) for (auto& r : A.seen) {
      win->see(r.a, r.b, r.lead, r.won);
      if (o.against.empty()) win->see(r.b, r.a, 1 - r.lead, 1 - r.won);
    }
    win->learn(1e-3f * std::max(0.05f, left));

    // ---- learn ----
    double sq = 0, ev_r = 0, ev_r2 = 0, ev_e = 0;
    long n = 0, plies = 0, rounds = 0, calls = 0, caught = 0;
    std::vector<std::pair<int, int>> all;
    for (int w = 0; w < o.threads; w++) {
      Batch& B = actors[w].out;
      rounds += B.rounds, plies += B.plies, calls += B.calls, caught += B.caught;
      for (int i = 0; i < B.x.n(); i++) sq += B.adv[i] * B.adv[i], ev_r += B.ret[i], ev_r2 += B.ret[i] * B.ret[i], ev_e += B.adv[i] * B.adv[i];
      n += B.x.n();
    }
    total += n, total_rounds += rounds;
    double now = std::sqrt(sq / n);
    spread = it == 1 ? now : 0.9 * spread + 0.1 * now;
    static std::vector<Grad> gp(o.threads), gv(o.threads);
    static std::vector<Pass> pp(o.threads), pv(o.threads);
    static std::vector<Buf> dp(o.threads), dv(o.threads), wtp, wtv;
    if (gp[0].w.empty()) for (int w = 0; w < o.threads; w++) gp[w].init(pi), gv[w].init(vf);
    // Each thread learns from its own games' rows, so every minibatch is one piece per thread.
    std::vector<std::vector<int>> idx(o.threads);
    int piece = o.mini / o.threads, rows = 1 << 30;
    for (int w = 0; w < o.threads; w++) rows = std::min(rows, actors[w].out.x.n());
    double H = 0, KL = 0, clipped = 0, cnt = 0, copied = 0, asked = 0;
    for (int ep = 0; ep < o.epochs; ep++) {
#pragma omp parallel reduction(+ : H, KL, clipped, cnt, copied, asked)
      {
        int w = omp_get_thread_num();
        Batch& B = actors[w].out;
        auto& id = idx[w];
        id.resize(B.x.n());
        for (int i = 0; i < (int)id.size(); i++) id[i] = i;
        for (int i = (int)id.size() - 1; i > 0; i--) std::swap(id[i], id[actors[w].rng.below(i + 1)]);
        for (int at = 0; at + piece <= rows; at += piece) {
#pragma omp single
          { transpose(pi, wtp), transpose(vf, wtv); }
          const int CH = 256;
          gp[w].zero(), gv[w].zero();
          dp[w].need((size_t)CH * OUT), dv[w].need(CH * 16);
          for (int c = at; c < at + piece; c += CH) {
            int m = std::min(CH, at + piece - c);
            const int* row = &id[c];
            forward(pi, B.x, row, m, false, pp[w]);
            forward(vf, B.x, row, m, true, pv[w]);
            std::memset(dp[w].p, 0, (size_t)m * OUT * 4), std::memset(dv[w].p, 0, m * 16 * 4);
            for (int i = 0; i < m; i++) {
              int r = row[i];
              float inv = 1.0f / o.mini;
              dv[w][i * 16] = (pv[w].out(i, 16)[0] - B.ret[r]) * inv;
              if (B.mode[r] == 2) continue;
              const float* z = pp[w].out(i, OUT);
              const int16_t* la = &B.legal[B.lat[r]];
              int k = B.lat[r + 1] - B.lat[r];
              float top = -1e30f, sum = 0, e[64], lg[64], ls, h = 0, mine = 0;
              for (int j = 0; j < k; j++) top = std::max(top, z[la[j]]);
              for (int j = 0; j < k; j++) sum += e[j] = std::exp(z[la[j]] - top);
              ls = std::log(sum);
              for (int j = 0; j < k; j++) {
                lg[j] = z[la[j]] - top - ls, e[j] /= sum, h -= e[j] * lg[j];
                if (la[j] == B.act[r]) mine = lg[j];
              }
              float a = std::max(-25.f, std::min(25.f, B.adv[r] / (float)spread)), ratio = std::exp(std::min(5.f, mine - B.logp[r]));
              bool stop = a > 0 ? ratio > 1 + o.clip : ratio < 1 - o.clip;
              float push = stop ? 0 : a * ratio;
              float* out = dp[w].p + (size_t)i * OUT;
              for (int j = 0; j < k; j++) out[la[j]] = inv * (push * (e[j] - (la[j] == B.act[r])) + ent * e[j] * (lg[j] + h)
                                                       + low * (e[j] - 1.f / k)  // keeps every legal move a little likely
                                                       + (B.teach[r] >= 0 ? teach / o.teach_share * (e[j] - (la[j] == B.teach[r])) : 0.f));
              if (B.teach[r] >= 0) copied += e[std::find(la, la + k, B.teach[r]) - la], asked++;
              H += h, KL += B.logp[r] - mine, clipped += stop, cnt++;
            }
            backward(pi, wtp, B.x, row, m, false, pp[w], dp[w], gp[w]);
            backward(vf, wtv, B.x, row, m, true, pv[w], dv[w], gv[w]);
          }
#pragma omp barrier
          // Sum the threads' gradients: each thread takes a slice of every matrix.
          auto merge = [&](std::vector<Grad>& g) {
            auto go = [&](auto get) {
              size_t N = get(g[0]).n, lo = N * w / o.threads, hi = N * (w + 1) / o.threads;
              float* d = get(g[0]).p;
              for (int t = 1; t < o.threads; t++) { const float* s = get(g[t]).p; for (size_t i = lo; i < hi; i++) d[i] += s[i]; }
            };
            for (size_t l = 0; l < g[0].w.size(); l++) go([&](Grad& x) -> Buf& { return x.w[l]; }), go([&](Grad& x) -> Buf& { return x.b[l]; });
          };
          merge(gp), merge(gv);
#pragma omp barrier
#pragma omp sections
          {
#pragma omp section
            opt_p.apply(pi, gp[0], lr, 0.5f);
#pragma omp section
            opt_v.apply(vf, gv[0], lr, 5);
          }
        }
      }
    }
    avg.blend(pi, it < 50 ? 0.8f : 0.98f);
    if (it % 20 == 1 || it < 4) {
      double var = ev_r2 / n - (ev_r / n) * (ev_r / n);
      std::snprintf(line, sizeof line, "%5d %5.1fm %6.1fM moves, %.0fk/s (play %.1fs, learn %.1fs) | choice spread %.2f | shift %.4f clip %.2f | judge explains %.0f%% | %.1f throws a round, caught %.0f%%, no call %.1f%% | win from 0-0 leading %.3f, 20-60 %.2f",
                    it, secs() / 60, total / 1e6, total / 1e3 / (secs() - eval_time), p1 - p0, secs() - p1, H / cnt, KL / cnt, clipped / cnt, 100 * (1 - ev_e / n / var),
                    (double)plies / rounds, 100.0 * caught / std::max(1L, calls), 100.0 * (rounds - calls) / rounds, win->at(0, 0, 1), win->at(20, 60, 1));
      say(line);
      if (asked > 0) std::snprintf(line, sizeof line, "      plays the teacher's move %.0f%% of the time", 100 * copied / asked), say(line);
    }
  }
  save();
}
