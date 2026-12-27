// A small neural net library: on/off inputs, ReLU layers, one linear output layer, Adam. Compile with -march=native.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "game.hpp"

typedef float v16 __attribute__((vector_size(64), aligned(4), may_alias));
inline int pad16(int n) { return (n + 15) & ~15; }

struct Buf {  // 64-byte aligned floats
  float* p = nullptr;
  size_t n = 0;
  Buf() {}
  explicit Buf(size_t m) { resize(m); }
  Buf(const Buf& o) { *this = o; }
  Buf& operator=(const Buf& o) {
    if (this != &o) { resize(o.n); if (n) std::memcpy(p, o.p, n * 4); }
    return *this;
  }
  ~Buf() { std::free(p); }
  void resize(size_t m) {
    if (m == n) return;
    std::free(p);
    p = (float*)std::aligned_alloc(64, (m * 4 + 63) / 64 * 64 + 64);
    n = m;
    zero();
  }
  void need(size_t m) { if (m > n) resize(m); }
  void zero() { if (n) std::memset(p, 0, n * 4); }
  float& operator[](size_t i) { return p[i]; }
  float operator[](size_t i) const { return p[i]; }
};

// C[rows x M] += A * B, A[i][k] = a[i * rs + k * cs], B and C have padded row strides; M is a multiple of 16.
template <int R, int V>
inline void kernel(const float* a, int rs, int cs, int K, const float* b, int bs, float* c, int cs2) {
  v16 acc[R][V];
  for (int i = 0; i < R; i++)
    for (int v = 0; v < V; v++) acc[i][v] = *(const v16*)(c + i * cs2 + v * 16);
  for (int k = 0; k < K; k++) {
    const float* bk = b + (size_t)k * bs;
    for (int i = 0; i < R; i++) {
      float x = a[(size_t)i * rs + (size_t)k * cs];
      for (int v = 0; v < V; v++) acc[i][v] += x * *(const v16*)(bk + v * 16);
    }
  }
  for (int i = 0; i < R; i++)
    for (int v = 0; v < V; v++) *(v16*)(c + i * cs2 + v * 16) = acc[i][v];
}
template <int V>
inline void rows_loop(const float* a, int rs, int cs, int rows, int K, const float* b, int bs, float* c, int cs2) {
  int i = 0;
  for (; i + 6 <= rows; i += 6) kernel<6, V>(a + (size_t)i * rs, rs, cs, K, b, bs, c + (size_t)i * cs2, cs2);
  for (; i + 2 <= rows; i += 2) kernel<2, V>(a + (size_t)i * rs, rs, cs, K, b, bs, c + (size_t)i * cs2, cs2);
  for (; i < rows; i++) kernel<1, V>(a + (size_t)i * rs, rs, cs, K, b, bs, c + (size_t)i * cs2, cs2);
}
inline void gemm(const float* a, int rs, int cs, int rows, int K, const float* b, int bs, int M, float* c, int cs2) {
  for (int k0 = 0; k0 < K; k0 += 256) {
    int kn = std::min(256, K - k0), m = 0;
    const float *a0 = a + (size_t)k0 * cs, *b0 = b + (size_t)k0 * bs;
    for (; m + 64 <= M; m += 64) rows_loop<4>(a0, rs, cs, rows, kn, b0 + m, bs, c + m, cs2);
    for (; m + 16 <= M; m += 16) rows_loop<1>(a0, rs, cs, rows, kn, b0 + m, bs, c + m, cs2);
  }
}

struct Rows {  // a batch of on/off inputs; row i is on[at[i] .. at[i + 1]), its first pub[i] are the public ones
  std::vector<uint16_t> on;
  std::vector<int> at{0}, pub;
  int n() const { return (int)pub.size(); }
  void clear() { on.clear(), at.assign(1, 0), pub.clear(); }
  int from(int i) const { return at[i]; }
  int to(int i, bool judge) const { return judge ? at[i + 1] : at[i] + pub[i]; }
  void add(const uint16_t* f, int k, int open) { on.insert(on.end(), f, f + k), at.push_back((int)on.size()), pub.push_back(open); }
};

struct Net {
  std::vector<int> d;  // inputs, hidden..., outputs
  std::vector<Buf> w, b;
  Net() {}
  Net(std::vector<int> dims, uint64_t seed) : d(dims) {
    Rng rng(seed);
    for (size_t l = 0; l + 1 < d.size(); l++) {
      int m = pad16(d[l + 1]);
      w.emplace_back((size_t)d[l] * m);
      b.emplace_back(m);
      float sd = l == 0 ? 0.12f : l + 2 == d.size() ? 0.01f / std::sqrt((float)d[l]) : std::sqrt(2.0f / d[l]);
      for (int i = 0; i < d[l]; i++)
        for (int j = 0; j < d[l + 1]; j++) {
          float u = std::max(1e-7f, rng.unit()), v = rng.unit();
          w[l][(size_t)i * m + j] = sd * std::sqrt(-2 * std::log(u)) * std::cos(6.2831853f * v);
        }
    }
  }
  int layers() const { return (int)w.size(); }
  size_t params() const { size_t n = 0; for (auto& x : w) n += x.n; for (auto& x : b) n += x.n; return n; }
  void blend(const Net& o, float keep) {  // this = keep * this + (1 - keep) * o
    auto go = [&](Buf& x, const Buf& y) { for (size_t i = 0; i < x.n; i++) x[i] = keep * x[i] + (1 - keep) * y[i]; };
    for (int l = 0; l < layers(); l++) go(w[l], o.w[l]), go(b[l], o.b[l]);
  }
  bool save(const std::string& path) const {
    FILE* f = std::fopen((path + ".tmp").c_str(), "wb");
    if (!f) return false;
    int n = (int)d.size();
    std::fwrite("YDN1", 1, 4, f), std::fwrite(&n, 4, 1, f), std::fwrite(d.data(), 4, n, f);
    for (int l = 0; l < layers(); l++) {
      int m = pad16(d[l + 1]);
      for (int i = 0; i < d[l]; i++) std::fwrite(w[l].p + (size_t)i * m, 4, d[l + 1], f);
      std::fwrite(b[l].p, 4, d[l + 1], f);
    }
    std::fclose(f);
    return std::rename((path + ".tmp").c_str(), path.c_str()) == 0;
  }
  bool load(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char tag[4];
    int n = 0;
    bool ok = std::fread(tag, 1, 4, f) == 4 && !std::memcmp(tag, "YDN1", 4) && std::fread(&n, 4, 1, f) == 1 && n > 1 && n < 32;
    if (ok) {
      d.resize(n), w.clear(), b.clear();
      ok = std::fread(d.data(), 4, n, f) == (size_t)n;
      for (int l = 0; ok && l + 1 < n; l++) {
        int m = pad16(d[l + 1]);
        w.emplace_back((size_t)d[l] * m), b.emplace_back(m);
        for (int i = 0; i < d[l]; i++) ok = ok && std::fread(w[l].p + (size_t)i * m, 4, d[l + 1], f) == (size_t)d[l + 1];
        ok = ok && std::fread(b[l].p, 4, d[l + 1], f) == (size_t)d[l + 1];
      }
    }
    std::fclose(f);
    return ok;
  }
};

struct Pass {  // activations of one batch
  std::vector<Buf> h;
  const float* out(int i, int stride) const { return h.back().p + (size_t)i * stride; }
};

inline void relu(float* x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = x[i] > 0 ? x[i] : 0; }

// Layers from `from` on, given h[from] filled in.
inline void forward_dense(const Net& net, int n, Pass& p, int from) {
  for (int l = from; l < net.layers(); l++) {
    int in = pad16(net.d[l]), m = pad16(net.d[l + 1]);
    p.h[l].need((size_t)n * m);
    for (int i = 0; i < n; i++) std::memcpy(p.h[l].p + (size_t)i * m, net.b[l].p, m * 4);
    gemm(p.h[l - 1].p, in, 1, n, net.d[l], net.w[l].p, m, m, p.h[l].p, m);
    if (l + 1 < net.layers()) relu(p.h[l].p, (size_t)n * m);
  }
}

// Rows idx[0..n) of the batch (0..n if idx is null), all inputs or only the public ones.
inline void forward(const Net& net, const Rows& x, const int* idx, int n, bool judge, Pass& p) {
  int m = pad16(net.d[1]);
  p.h.resize(net.layers());
  p.h[0].need((size_t)n * m);
  for (int i = 0; i < n; i++) {
    float* o = p.h[0].p + (size_t)i * m;
    std::memcpy(o, net.b[0].p, m * 4);
    const uint16_t* f = x.on.data();
    int row = idx ? idx[i] : i, e = x.to(row, judge), k = x.from(row);
    const float* W = net.w[0].p;
    for (; k + 4 <= e; k += 4) {
      const float *a = W + (size_t)f[k] * m, *b = W + (size_t)f[k + 1] * m, *c = W + (size_t)f[k + 2] * m, *d = W + (size_t)f[k + 3] * m;
      for (int j = 0; j < m; j++) o[j] += a[j] + b[j] + c[j] + d[j];
    }
    for (; k < e; k++) {
      const float* a = W + (size_t)f[k] * m;
      for (int j = 0; j < m; j++) o[j] += a[j];
    }
  }
  if (net.layers() > 1) relu(p.h[0].p, (size_t)n * m);
  forward_dense(net, n, p, 1);
}

struct Grad {
  std::vector<Buf> w, b;
  std::vector<Buf> scratch;
  void init(const Net& n) { w = n.w, b = n.b; zero(); }
  void zero() { for (auto& x : w) x.zero(); for (auto& x : b) x.zero(); }
};

// dout: gradient of the loss by the outputs, n x pad16(outputs). Adds to g. wt[l] is w[l] transposed.
inline void backward(const Net& net, const std::vector<Buf>& wt, const Rows& x, const int* idx, int n, bool judge, const Pass& p, Buf& dout, Grad& g) {
  g.scratch.resize(net.layers());
  float* dl = dout.p;
  for (int l = net.layers() - 1; l >= 0; l--) {
    int m = pad16(net.d[l + 1]);
    for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) g.b[l][j] += dl[(size_t)i * m + j];
    if (l == 0) {
      for (int i = 0; i < n; i++) {
        const float* s = dl + (size_t)i * m;
        for (int row = idx ? idx[i] : i, k = x.from(row), e = x.to(row, judge); k < e; k++) {
          float* t = g.w[0].p + (size_t)x.on[k] * m;
          for (int j = 0; j < m; j++) t[j] += s[j];
        }
      }
      break;
    }
    int in = pad16(net.d[l]);
    gemm(p.h[l - 1].p, 1, in, net.d[l], n, dl, m, m, g.w[l].p, m);  // W grad = H^T D
    Buf& up = g.scratch[l];
    up.need((size_t)n * in);
    std::memset(up.p, 0, (size_t)n * in * 4);
    gemm(dl, m, 1, n, net.d[l + 1], wt[l].p, in, in, up.p, in);
    const float* h = p.h[l - 1].p;
    for (size_t i = 0; i < (size_t)n * in; i++) up[i] = h[i] > 0 ? up[i] : 0;
    dl = up.p;
  }
}

inline void transpose(const Net& net, std::vector<Buf>& wt) {
  wt.resize(net.layers());
  for (int l = 1; l < net.layers(); l++) {
    int in = pad16(net.d[l]), m = pad16(net.d[l + 1]);
    wt[l].resize((size_t)net.d[l + 1] * in);
    for (int i = 0; i < net.d[l]; i++) for (int j = 0; j < net.d[l + 1]; j++) wt[l][(size_t)j * in + i] = net.w[l][(size_t)i * m + j];
  }
}

struct Adam {
  Grad m, v;
  long t = 0;
  void init(const Net& n) { m.init(n), v.init(n); t = 0; }
  void apply(Net& net, Grad& g, float lr, float clip) {
    double sq = 0;
    for (auto& x : g.w) { float s = 0; for (size_t i = 0; i < x.n; i++) s += x[i] * x[i]; sq += s; }
    for (auto& x : g.b) { float s = 0; for (size_t i = 0; i < x.n; i++) s += x[i] * x[i]; sq += s; }
    float k = std::min(1.0, clip / (std::sqrt(sq) + 1e-8));
    t++;
    float c1 = 1 / (1 - std::pow(0.9, t)), c2 = 1 / (1 - std::pow(0.999, t));
    auto go = [&](Buf& w, Buf& gr, Buf& mm, Buf& vv) {
      for (size_t i = 0; i < w.n; i++) {
        float x = gr[i] * k;
        mm[i] = 0.9f * mm[i] + 0.1f * x;
        vv[i] = 0.999f * vv[i] + 0.001f * x * x;
        w[i] -= lr * c1 * mm[i] / (std::sqrt(vv[i] * c2) + 1e-5f);
      }
    };
    for (int l = 0; l < net.layers(); l++) go(net.w[l], g.w[l], m.w[l], v.w[l]), go(net.b[l], g.b[l], m.b[l], v.b[l]);
  }
};
