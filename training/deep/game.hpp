// Two-player Yaniv, by rank only (no rule looks at suits). Same rules as training/yaniv/engine.py.
// Ranks: 0 = Ace ... 12 = King, 13 = joker. Checked against the Python engine by check_deep.py.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

constexpr int RANKS = 14, HAND = 5, YANIV_AT = 7, ASSAF = 30, MAX_PLIES = 48;
constexpr int PTS[RANKS] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 0};
constexpr int COPIES[RANKS] = {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 2};
// A throw is (rank, how many, draw): (rank * 4 + count - 1) * 2 + draw, draw 0 = deck, 1 = open card.
constexpr int YANIV = 112, ACTIONS = 113;
inline int act_id(int r, int k, int d) { return (r * 4 + k - 1) * 2 + d; }

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed = 1) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  int below(int n) { return int((unsigned __int128)next() * n >> 64); }
  float unit() { return (next() >> 40) * (1.0f / 16777216.0f); }
};

struct Turn {  // one past turn, public information
  int8_t rank = -1, count = 0, took = -1;  // took: rank of the open card taken, -1 if from the deck
};

struct State {  // always made by deal(), which starts from all zeros
  int8_t hand[2][RANKS], known[2][RANKS];
  int8_t thrown[2][RANKS];  // how many of each rank this player has thrown this round
  int8_t buried[RANKS];     // in the discard pile, under the open card
  int8_t deck[54];          // deck[0..stock-1] is the stock, the last one is drawn next
  Turn past[2][MAX_PLIES / 2 + 1];
  int8_t turns[2], size[2], pts[2], known_n[2];
  int8_t stock, open, turn, ply;
  int16_t score[2];
  bool over;
  int8_t caller, winner;  // -1 = none
  bool assaf;
  int16_t added[2];
};

inline int cut(int t) { return t == 50 ? 0 : t == 100 ? 50 : t; }

inline void deal(State& s, int a, int b, int leader, Rng& rng) {
  s = State{};
  int8_t d[54];
  int n = 0;
  for (int r = 0; r < RANKS; r++)
    for (int c = 0; c < COPIES[r]; c++) d[n++] = r;
  for (int i = 53; i > 0; i--) std::swap(d[i], d[rng.below(i + 1)]);
  for (int i = 0; i < 2 * HAND; i++) s.hand[i % 2][d[i]]++, s.pts[i % 2] += PTS[d[i]];
  s.open = d[2 * HAND];
  s.stock = 54 - 2 * HAND - 1;
  std::memcpy(s.deck, d + 2 * HAND + 1, s.stock);
  s.size[0] = s.size[1] = HAND;
  s.score[0] = a, s.score[1] = b;
  s.turn = leader;
  s.caller = s.winner = -1;
}

inline void finish(State& s, int a0, int a1, int winner) {
  s.over = true;
  s.added[0] = a0, s.added[1] = a1;
  s.winner = winner;
  s.score[0] = cut(s.score[0] + a0), s.score[1] = cut(s.score[1] + a1);
}

inline void showdown(State& s) {
  int a = s.pts[0], b = s.pts[1];
  if (a < b) finish(s, 0, b, 0);
  else if (b < a) finish(s, a, 0, 1);
  else finish(s, a, b, -1);
}

inline int legal(const State& s, int16_t* out) {
  int n = 0, me = s.turn;
  for (int r = 0; r < RANKS; r++)
    for (int k = 1; k <= s.hand[me][r]; k++) {
      if (s.stock) out[n++] = act_id(r, k, 0);
      out[n++] = act_id(r, k, 1);
    }
  if (s.pts[me] <= YANIV_AT) out[n++] = YANIV;
  return n;
}

inline void step(State& s, int a) {
  int me = s.turn, op = 1 - me;
  if (a == YANIV) {
    s.caller = me;
    s.assaf = s.pts[me] >= s.pts[op];
    int add[2] = {0, 0};
    if (s.assaf) add[me] = s.pts[me] + ASSAF;
    else add[op] = s.pts[op];
    finish(s, add[0], add[1], s.assaf ? op : me);
    return;
  }
  int d = a & 1, k = (a >> 1) % 4 + 1, r = (a >> 1) / 4;
  s.hand[me][r] -= k;
  // Of one rank, cards the opponent already knows about go first.
  int kn = std::min<int>(k, s.known[me][r]);
  s.known[me][r] -= kn, s.known_n[me] -= kn;
  s.thrown[me][r] += k;
  int card;
  Turn& t = s.past[me][s.turns[me]++];
  t.rank = r, t.count = k;
  if (d) {
    card = s.open;
    s.known[me][card]++, s.known_n[me]++;
    t.took = card;
  } else {
    card = s.deck[--s.stock];
    s.buried[s.open]++;
    t.took = -1;
  }
  s.hand[me][card]++;
  s.buried[r] += k - 1;
  s.open = r;
  s.size[me] += 1 - k;
  s.pts[me] += PTS[card] - k * PTS[r];
  s.ply++;
  s.turn = op;
  if (s.ply >= MAX_PLIES) showdown(s);
}

inline int unseen(const State& s, int me, int8_t* pool) {  // cards I cannot place: deck + hidden cards
  int n = 0;
  for (int r = 0; r < RANKS; r++) {
    pool[r] = COPIES[r] - s.hand[me][r] - s.buried[r] - (s.open == r) - s.known[1 - me][r];
    n += pool[r];
  }
  return n;
}

inline int keep_points(const State& s, int me) {
  int best = 0;
  for (int r = 0; r < RANKS; r++) best = std::max(best, s.hand[me][r] * PTS[r]);
  return s.pts[me] - best;
}

// ---- Inputs of the new net: a list of the on/off inputs that are on. Only what the player may know. ----
constexpr int PAST_OPP = 4, PAST_ME = 3, TURN_IN = RANKS + 3 + RANKS + 1;
constexpr int F_HAND = 0, F_MYKNOWN = F_HAND + 56, F_OPKNOWN = F_MYKNOWN + 56, F_OPEN = F_OPKNOWN + 56,
              F_POOL = F_OPEN + 14, F_OPTHROWN = F_POOL + 56, F_MYTHROWN = F_OPTHROWN + 56,
              F_OPPAST = F_MYTHROWN + 56, F_MYPAST = F_OPPAST + PAST_OPP * TURN_IN,
              F_SIZES = F_MYPAST + PAST_ME * TURN_IN, F_HIDDEN = F_SIZES + 10, F_PLY = F_HIDDEN + 6,
              F_STOCK = F_PLY + 49, F_PTS = F_STOCK + 44, F_KEEP = F_PTS + 51, F_OPPTS = F_KEEP + 41,
              F_SCORE = F_OPPTS + 51, F_STEPS = F_SCORE + 202, F_NEAR = F_STEPS + 40, F_LEAD = F_NEAR + 84,
              F_FAR = F_LEAD + 1, F_NEED = F_FAR + 4 * 61, F_LAND = F_NEED + 56 * 11, F_REST = F_LAND + 56,
              FEATURES = F_REST + 56 * 11;
// The judge used in training also sees the other hand.
// and which kind of game it is: self-play, learner to move, or a fixed opponent to move (added by train.cpp).
constexpr int F_SECRET = FEATURES, F_MODE = F_SECRET + 56 + 51, F_OPLAND = F_MODE + 3,
              JUDGE_FEATURES = F_OPLAND + 122;
constexpr int MAX_ON = 320;

inline int features(const State& s, int me, bool judge, uint16_t* f) {
  int n = 0, op = 1 - me;
  auto counts = [&](int at, const int8_t* c) {
    for (int r = 0; r < RANKS; r++)
      for (int k = 0; k < c[r] && k < 4; k++) f[n++] = at + r * 4 + k;
  };
  counts(F_HAND, s.hand[me]);
  counts(F_MYKNOWN, s.known[me]);
  counts(F_OPKNOWN, s.known[op]);
  f[n++] = F_OPEN + s.open;
  int8_t pool[RANKS];
  unseen(s, me, pool);
  counts(F_POOL, pool);
  counts(F_OPTHROWN, s.thrown[op]);
  counts(F_MYTHROWN, s.thrown[me]);
  auto past = [&](int at, int who, int depth) {
    for (int i = 0; i < depth && i < s.turns[who]; i++) {
      const Turn& t = s.past[who][s.turns[who] - 1 - i];
      int b = at + i * TURN_IN;
      f[n++] = b + t.rank;
      for (int k = 1; k < t.count; k++) f[n++] = b + RANKS + k - 1;
      f[n++] = t.took >= 0 ? b + RANKS + 3 + t.took : b + RANKS + 3 + RANKS;
    }
  };
  past(F_OPPAST, op, PAST_OPP);
  past(F_MYPAST, me, PAST_ME);
  f[n++] = F_SIZES + s.size[me] - 1;
  f[n++] = F_SIZES + 5 + s.size[op] - 1;
  f[n++] = F_HIDDEN + s.size[op] - s.known_n[op];
  f[n++] = F_PLY + s.ply;
  f[n++] = F_STOCK + s.stock;
  f[n++] = F_PTS + s.pts[me];
  f[n++] = F_KEEP + std::min(40, keep_points(s, me));
  int kp = 0;
  for (int r = 0; r < RANKS; r++) kp += s.known[op][r] * PTS[r];
  f[n++] = F_OPPTS + kp;
  int a = s.score[me], b = s.score[op];
  f[n++] = F_SCORE + a, f[n++] = F_SCORE + 101 + b;
  for (int i = 0; i < 20; i++) {
    if (a > i * 5) f[n++] = F_STEPS + i;
    if (b > i * 5) f[n++] = F_STEPS + 20 + i;
  }
  // Where a lost round would leave each player, around the 50 and 100 cuts (mine exact, the other from its known cards).
  auto near = [&](int at, int total) {
    if (std::abs(total - 50) <= 10) f[n++] = at + total - 40;
    if (std::abs(total - 100) <= 10) f[n++] = at + 21 + total - 90;
  };
  near(F_NEAR, a + s.pts[me]);
  near(F_NEAR + 42, b + kp);
  if (s.ply % 2 == 0) f[n++] = F_LEAD;
  // The same over a wider range.
  auto far = [&](int at, int total) {
    if (std::abs(total - 50) <= 30) f[n++] = at + total - 20;
    if (std::abs(total - 100) <= 30) f[n++] = at + 61 + total - 70;
  };
  far(F_FAR, a + s.pts[me]);
  far(F_FAR + 122, b + kp);
  // For every throw: the points a drawn card needs for a lost round to land on a cut, whether the open card has
  // them, and the points left in hand before the draw when that is 10 or less.
  for (int r = 0; r < RANKS; r++)
    for (int k = 1; k <= s.hand[me][r]; k++) {
      int t = r * 4 + k - 1, rest = s.pts[me] - k * PTS[r], total = a + rest;
      for (int c = 50; c <= 100; c += 50)
        if (c - total >= 0 && c - total <= 10) {
          f[n++] = F_NEED + t * 11 + c - total;
          if (c - total == PTS[s.open]) f[n++] = F_LAND + t;
        }
      if (rest <= 10) f[n++] = F_REST + t * 11 + rest;
    }
  if (judge) {
    counts(F_SECRET, s.hand[op]);
    f[n++] = F_SECRET + 56 + s.pts[op];
    far(F_OPLAND, b + s.pts[op]);
  }
  return n;
}
