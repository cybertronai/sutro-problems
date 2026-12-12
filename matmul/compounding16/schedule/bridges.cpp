// Simultaneously reorder definitions and final reads of long-lived values.
// Their joint tiers must fit throughout the unchanged middle.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main deadline_solver_main
#include "deadlines.cpp"
#undef main
#pragma GCC diagnostic pop

constexpr int MAX_ARITY = 6;
struct Endpoints {
  int a, b, c, d, gain;
  bool left, right;
  int ids[MAX_ARITY], old[MAX_ARITY], next[MAX_ARITY];
  Slots delta{};
};
struct Menu {
  Program &p;
  const Config &cfg;
  mt19937 rng;
  int width, radius, minimum, span, family, sample, maxloss, jitter, arity, drift = 0;
  int64_t total = 0;
  vector<int> pool;
  vector<Endpoints> offers;
  Endpoints q{};
  Menu(Program &p, const Config &cfg) : p(p), cfg(cfg), rng(cfg.seed) {}
  int padding(int extent) {
    int left = width - 1 - extent;
    return jitter ? int(rng() % (left + 1)) : left / 2;
  }
  bool fits(int a, int b) const {
    for (int t = a; t <= b; ++t) {
      auto free = p.rmq[0][t];
      for (int j = 0; j < arity; ++j) {
        int v = q.ids[j];
        if (v < t && p.v[v].death >= t) {
          ++free[q.old[j]];
          --free[q.next[j]];
        }
      }
      for (int j = 0; j < arity; ++j)
        if (free[q.next[j]] < 0)
          return false;
    }
    return true;
  }
  void submit(int x, int y, int s, int t, int gain) {
    if (gain < -maxloss)
      return;
    q.gain = gain;
    ++total;
    size_t slot = offers.size();
    if (sample > 0 && int(slot) >= sample) {
      slot = rng() % total;
      if (int64_t(slot) >= sample)
        return;
    }
    q.left = fits(x + 1, drift ? q.b : y);
    q.right = fits(drift ? q.c : s + 1, t);
    if (slot < offers.size())
      offers[slot] = q;
    else
      offers.push_back(q);
  }
  void shift(int x, int y, int s, int t, int depth, int gain, int moved) {
    if (depth == arity) {
      if (moved == drift)
        submit(x, y, s, t, gain);
      return;
    }
    int old = q.old[depth];
    for (int k = max(1, old - radius); k <= min(cfg.top, old + radius); k++) {
      if (k == old)
        continue;
      int now = moved + (q.delta[k] <= 0);
      if (now > drift || now + arity - (depth + 1) < drift)
        continue;
      if (p.slack(k, q.b, q.c) + q.delta[k] <= 0)
        continue;
      q.next[depth] = k;
      --q.delta[k];
      shift(x, y, s, t, depth + 1, gain + (old - k) * int(p.refs[q.ids[depth]].size()), now);
      ++q.delta[k];
    }
  }
  void complete(int x, int y, int s, int t, int traits) {
    int kind = traits == 3 ? 4 : traits;
    if (!(family & kind))
      return;
    q.a = max(512, x - padding(y - x));
    q.b = q.a + width;
    q.c = max(q.b, s - padding(t - s));
    q.d = min(p.n, q.c + width);
    if (q.c > s)
      return;
    if (drift) {
      for (int j = 0; j < arity; ++j)
        ++q.delta[q.old[j]];
      shift(x, y, s, t, 0, 0, 0);
      for (int j = 0; j < arity; ++j)
        --q.delta[q.old[j]];
      return;
    }
    copy(q.old, q.old + arity, q.next);
    for (int j = 1; j < arity; ++j)
      for (int k = j; k > 0 && q.next[k] < q.next[k - 1]; --k)
        swap(q.next[k], q.next[k - 1]);
    do {
      int gain = 0;
      bool valid = true;
      for (int j = 0; j < arity; ++j) {
        int dz = q.old[j] - q.next[j];
        if (dz == 0 || abs(dz) > radius) {
          valid = false;
          break;
        }
        gain += dz * int(p.refs[q.ids[j]].size());
      }
      if (valid)
        submit(x, y, s, t, gain);
    } while (next_permutation(q.next, q.next + arity));
  }
  void grow(int begin, int depth, int x, int s, int t, int traits) {
    if (depth >= MAX_ARITY)
      throw logic_error("bridge nesting");
    for (int i = begin; i < (int)pool.size(); i++) {
      int y = pool[i];
      if (depth && y - x >= width)
        break;
      const auto &o = p.v[y];
      int lo = depth ? min(s, o.death) : o.death;
      int hi = depth ? max(t, o.death) : o.death;
      if (hi - lo >= width || lo <= y)
        continue;
      q.ids[depth] = y;
      q.old[depth] = o.z;
      int mix = traits | (o.arithmetic() ? 2 : 1);
      if (depth + 1 == arity)
        complete(depth ? x : y, y, lo, hi, mix);
      else
        grow(i + 1, depth + 1, depth ? x : y, lo, hi, mix);
    }
  }
  void generate() {
    for (int i = 512; i < p.n; ++i) {
      const auto &o = p.v[i];
      if (o.z > cfg.top || o.death == p.n || o.death - i < span)
        continue;
      if (!(family & 4) && !(family & (o.arithmetic() ? 2 : 1)))
        continue;
      pool.push_back(i);
    }
    grow(0, 0, 0, 0, 0, 0);
    shuffle(offers.begin(), offers.end(), rng);
  }
};
int recovered(const Window &w, bool unchanged) {
  int answer = w.accepted < 0 ? -100000 : w.allowance - w.mem.nodes[w.accepted].cost;
  return unchanged ? max(0, answer) : answer;
}
void emit_end(const Window &w, int id, bool unchanged) {
  if (w.accepted >= 0 && (!unchanged || recovered(w, false) > 0)) {
    w.emit(id);
    return;
  }
  cout << id << " " << w.l << " " << w.r << " " << w.before << " 0 0 " << w.before << " "
       << w.r - w.l << "\n";
  for (int j = w.l; j < w.r; j++) {
    const auto &o = w.p.v[j];
    cout << j << " " << o.code << " " << o.a << " " << o.b << " " << o.z << "\n";
  }
}
#ifndef SCHEDULE_LIBRARY
int main() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  Program p;
  Config cfg{};
  cin >> cfg.limit >> cfg.band >> cfg.scratch >> cfg.top >> cfg.mode >> cfg.eager >> cfg.seed >>
      cfg.extra;
  Menu menu(p, cfg);
  cin >> menu.width >> menu.radius >> menu.minimum >> menu.span >> menu.family >> menu.sample >>
      menu.maxloss >> menu.jitter >> menu.arity >> menu.drift;
  if (!cin || cfg.limit < 1 || cfg.band < 0 || cfg.scratch < 1 || cfg.scratch > 4 || cfg.top >= K ||
      ((cfg.mode & 12288) && (cfg.mode & 1792)) || ((cfg.mode & 96) && cfg.top > 7) ||
      menu.width > 63 || menu.width < 2 || menu.arity < 1 || menu.arity > MAX_ARITY ||
      menu.drift < 0 || menu.drift > menu.arity || menu.arity + menu.drift < 2)
    throw runtime_error("settings");
  menu.generate();
  const int minimum = menu.minimum;
  Arena left(cfg), right(cfg);
  int tried = 0, truncated = 0, found = 0;
  int64_t expanded = 0;
  for (auto &q : menu.offers) {
    for (int j = 0; j < menu.arity; j++)
      p.v[q.ids[j]].z = q.next[j];
    // The middle split prevents either flank from modifying the other
    // one's exterior assignment. Every exchanged life crosses the split.
    int mid = (q.b + q.c) / 2;
    Window first(p, cfg, left, q.a, q.b, 0, mid, {}, q.delta),
        second(p, cfg, right, q.c, q.d, mid, p.n + 1, q.delta, {});
    auto test = [&](Window &w, bool valid, int required) {
      if (w.allowance < required)
        return -100000;
      if (required <= 0 && valid && w.allowance == 0)
        return 0;
      w.cutoff = min(w.cutoff, w.allowance - required + 1);
      w.run();
      ++tried;
      truncated += w.mem.full();
      expanded += w.expanded;
      return recovered(w, valid);
    };
    bool swap_order = q.left && !q.right;
    auto &one = swap_order ? second : first;
    auto &two = swap_order ? first : second;
    int gain = test(one, swap_order ? q.right : q.left, minimum - q.gain - two.allowance);
    if (gain >= -cfg.extra) {
      int other = test(two, swap_order ? q.left : q.right, minimum - q.gain - gain);
      if (q.gain + gain + other >= minimum) {
        cout << found;
        for (int j = 0; j < menu.arity; j++)
          cout << " " << q.ids[j] << " " << q.next[j];
        cout << " " << q.gain + gain + other << "\n";
        emit_end(first, found * 2, q.left);
        emit_end(second, found * 2 + 1, q.right);
        ++found;
      }
    }
    for (int j = 0; j < menu.arity; j++)
      p.v[q.ids[j]].z = q.old[j];
  }
  cerr << menu.offers.size() << " " << tried << " " << expanded << " " << truncated << " " << found
       << "\n";
}
#endif
