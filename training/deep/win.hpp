// The chance of winning the match from any score, learned while training (win.ydn).
#pragma once
#include "nn.hpp"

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
