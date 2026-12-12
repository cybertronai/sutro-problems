// Choose a cheaper tier or trade two occupants, then locate all cuts which
// lost capacity. Search independent local repairs covering the bad cuts.
#include <memory>
#ifndef SCHEDULE_LIBRARY
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main deadline_solver_main
#include "deadlines.cpp"
#undef main
#pragma GCC diagnostic pop
#endif

constexpr int MAX_WINDOWS = 3;
struct Repair {
  int l, r;
};
struct Proposal {
  int v[2], z[2], dest[2], gain, n;
  int lo = 0, hi = 0, old_end[2]{}, new_end[2]{};
  Repair windows[MAX_WINDOWS];
};
struct Pressure {
  Program &p;
  const Config &cfg;
  mt19937 rng;
  int width, radius, minimum, span, family, sample, maxloss, jitter, arity, maxwindows, reach,
      route;
  int64_t total = 0;
  vector<Proposal> offers;
  Proposal q{};
  Pressure(Program &p, const Config &cfg) : p(p), cfg(cfg), rng(cfg.seed) {}
  int birth(int v) const { return max(512, v + 1); }
  int death(int v) const { return p.v[v].death; }

  // Before padding, w holds the inclusive span of blocked cuts. A region
  // of width W can repair W-1 cuts strictly inside it. Starting each region
  // at its earliest uncovered cut minimizes the number needed.
  bool cover(int a, int b, int k, int need = 1, int other = 0, int extra = 0) {
    auto blocked = [&](int x, int y) {
      return (need > 0 && p.slack(k, x, y) < need) || (extra > 0 && p.slack(other, x, y) < extra);
    };
    while (a <= b && blocked(a, b)) {
      int lo = a, hi = b;
      while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (blocked(a, mid))
          hi = mid;
        else
          lo = mid + 1;
      }
      if (lo <= 512 || lo >= p.n)
        return false;
      if (q.n == 0 || lo > q.windows[q.n - 1].l + width - 2) {
        if (q.n == maxwindows)
          return false;
        q.windows[q.n++] = {lo, lo};
      }
      auto &w = q.windows[q.n - 1];
      hi = min(b, w.l + width - 2);
      a = hi + 1;
      if (hi >= p.n && blocked(p.n, p.n))
        return false;
      while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (blocked(mid, a - 1))
          lo = mid;
        else
          hi = mid - 1;
      }
      w.r = lo;
    }
    return true;
  }
  void submit() {
    if (q.gain < -maxloss || (!q.n && (!route || q.gain < minimum)))
      return;
    int prior = 512;
    for (int i = 0; i < q.n; i++) {
      auto &w = q.windows[i];
      int pad = width - 2 - (w.r - w.l);
      int next = i + 1 < q.n ? q.windows[i + 1].l - 1 : p.n;
      int start = max(prior, w.l - 1 - (jitter ? int(rng() % (pad + 1)) : pad / 2));
      if (start + width > next)
        start = max(prior, next - width);
      int end = min(next, start + width);
      if (start >= w.l || end <= w.r)
        return;
      w = {start, end};
      prior = end;
    }
    ++total;
    size_t slot = offers.size();
    if (sample > 0 && int(slot) >= sample) {
      slot = rng() % total;
      if (int64_t(slot) >= sample)
        return;
    }
    if (slot < offers.size())
      offers[slot] = q;
    else
      offers.push_back(q);
  }
  void single(int i) {
    q.v[0] = i;
    int old = q.z[0] = p.v[i].z;
    for (int k = max(1, old - radius); k <= min(reach, old + radius); k++) {
      if (k == old)
        continue;
      q.dest[0] = k;
      q.gain = (old - k) * int(p.refs[i].size());
      q.n = 0;
      if (q.gain >= -maxloss && cover(birth(i), death(i), k))
        submit();
    }
  }
  void pair_move(int i, int j) {
    int z = p.v[i].z, k = p.v[j].z;
    if (z == k || abs(z - k) > radius)
      return;
    q.gain = (z - k) * (int(p.refs[i].size()) - int(p.refs[j].size()));
    if (q.gain < -maxloss)
      return;
    q.v[0] = i;
    q.v[1] = j;
    q.z[0] = z;
    q.z[1] = k;
    q.dest[0] = k;
    q.dest[1] = z;
    q.n = 0;
    // The intersection is exactly balanced. Only the two complements
    // need to be checked, in chronological order.
    if (!cover(birth(i), min(death(i), birth(j) - 1), k))
      return;
    if (death(i) > death(j)) {
      if (!cover(death(j) + 1, death(i), k))
        return;
    } else if (!cover(max(birth(j), death(i) + 1), death(j), z))
      return;
    submit();
  }
  // Redirect a contiguous group of requests between two live copies.
  // Reprice both copies and find the exact capacity deficits induced by
  // changing their lifetimes and their tiers together.
  void transfer(int i, int j) {
    int z = p.v[i].z, h = p.v[j].z;
    q.v[0] = i;
    q.v[1] = j;
    q.z[0] = z;
    q.z[1] = h;
    q.old_end[0] = death(i);
    q.old_end[1] = death(j);
    int a = birth(i), b = birth(j);
    const auto &reads = p.refs[i];
    int n = reads.size(), m = p.refs[j].size();
    for (int x = 0; x < n; x++) {
      if (reads[x] <= j)
        continue; // would introduce a cycle
      for (int y = x; y < n && y - x < route; y++) {
        int moved = y + 1 - x;
        if (moved == n)
          continue; // leave deletion to the copy-tree pass
        q.lo = reads[x];
        q.hi = reads[y];
        q.new_end[0] = y + 1 == n ? reads[x - 1] : q.old_end[0];
        q.new_end[1] = max(q.hi, q.old_end[1]);
        int events[] = {
            a, b, q.new_end[0] + 1, q.new_end[1] + 1, q.old_end[0] + 1, q.old_end[1] + 1};
        sort(events, events + 6);
        for (int k = max(1, z - radius); k <= min(reach, z + radius); k++)
          for (int t = max(1, h - radius); t <= min(reach, h + radius); t++) {
            q.gain = n * z + m * h - (n - moved) * k - (m + moved) * t;
            if (q.gain < -maxloss)
              continue;
            q.dest[0] = k;
            q.dest[1] = t;
            q.n = 0;
            bool ok = true;
            for (int e = 0; e < 5; e++) {
              int start = events[e], end = events[e + 1] - 1;
              if (start > end)
                continue;
              Slots needed{};
              for (int u = 0; u < 2; u++)
                if (birth(q.v[u]) <= start) {
                  if (start <= q.old_end[u])
                    --needed[q.z[u]];
                  if (start <= q.new_end[u])
                    ++needed[q.dest[u]];
                }
              if (!cover(start, end, k, needed[k], t, needed[t])) {
                ok = false;
                break;
              }
            }
            if (ok)
              submit();
          }
      }
    }
  }
  void generate() {
    vector<int> pool;
    for (int i = 0; i < p.n; ++i) {
      const auto &o = p.v[i];
      if (o.z > reach || o.death - birth(i) + 1 < span)
        continue;
      if (!(family & 4) && !(family & (o.arithmetic() ? 2 : 1)))
        continue;
      pool.push_back(i);
    }
    for (int i : pool) {
      if (route) {
        if (p.v[i].arithmetic() || p.refs[i].size() < 2)
          continue;
        for (int j : p.copies[p.v[i].root])
          if (i != j && p.v[j].z <= reach && j < death(i))
            transfer(i, j);
        continue;
      }
      if (arity == 1) {
        single(i);
        continue;
      }
      for (int j : pool) {
        if (j <= i)
          continue;
        int kind = p.v[i].arithmetic() != p.v[j].arithmetic() ? 4 : p.v[i].arithmetic() ? 2 : 1;
        if (family & kind)
          pair_move(i, j);
      }
    }
    shuffle(offers.begin(), offers.end(), rng);
  }
  unique_ptr<Window> make(const Proposal &u, int j, Arena &mem) {
    auto [a, b] = u.windows[j];
    int earliest = j ? (u.windows[j - 1].r + a) / 2 : 0;
    int latest = j + 1 < u.n ? (b + u.windows[j + 1].l) / 2 : p.n + 1;
    Slots before{}, after{};
    for (int t = 0; t < arity; t++) {
      int v = u.v[t];
      int start = birth(v);
      // Within each rematching range the capacity shift is constant.
      // Exclude the changed variables themselves from rematching.
      auto account = [&](int end, int k, int sign) {
        if (end < a)
          earliest = max(earliest, end);
        else if (start <= a) {
          earliest = max(earliest, start);
          before[k] += sign;
        }
        if (start > b)
          latest = min(latest, start);
        else if (end >= b) {
          latest = min(latest, end);
          after[k] += sign;
        }
      };
      account(route ? u.old_end[t] : death(v), u.z[t], 1);
      account(death(v), u.dest[t], -1);
    }
    return make_unique<Window>(p, cfg, mem, a, b, earliest, latest, before, after);
  }
};
struct Reroute {
  Program &p;
  const Proposal &q;
  vector<int> saved[2];
  vector<int *> changed;
  Reroute(Program &p, const Proposal &q) : p(p), q(q) {
    if (!q.lo)
      return;
    for (int t = 0; t < 2; t++)
      saved[t] = p.refs[q.v[t]];
    auto &src = p.refs[q.v[0]];
    auto &dst = p.refs[q.v[1]];
    src.clear();
    for (int x : saved[0]) {
      if (x < q.lo || x > q.hi) {
        src.push_back(x);
        continue;
      }
      dst.push_back(x);
      auto &o = p.v[x];
      int *wire = o.a == q.v[0] ? &o.a : &o.b;
      if (*wire != q.v[0])
        throw logic_error("lost consumer");
      changed.push_back(wire);
      *wire = q.v[1];
    }
    sort(dst.begin(), dst.end());
    for (int t = 0; t < 2; t++)
      p.v[q.v[t]].death = q.new_end[t];
  }
  ~Reroute() {
    if (!q.lo)
      return;
    for (auto *wire : changed)
      *wire = q.v[0];
    for (int t = 0; t < 2; t++) {
      p.v[q.v[t]].death = q.old_end[t];
      p.refs[q.v[t]] = move(saved[t]);
    }
  }
};
#ifndef SCHEDULE_LIBRARY
int main() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  Program p;
  Config cfg{};
  cin >> cfg.limit >> cfg.band >> cfg.scratch >> cfg.top >> cfg.mode >> cfg.eager >> cfg.seed >>
      cfg.extra;
  Pressure menu(p, cfg);
  cin >> menu.width >> menu.radius >> menu.minimum >> menu.span >> menu.family >> menu.sample >>
      menu.maxloss >> menu.jitter >> menu.arity >> menu.maxwindows >> menu.reach >> menu.route;
  if (!cin || cfg.limit < 1 || cfg.band < 0 || cfg.scratch < 1 || cfg.scratch > 4 || cfg.top >= K ||
      ((cfg.mode & 12288) && (cfg.mode & 1792)) || ((cfg.mode & 96) && cfg.top > 7) ||
      menu.width > 63 || menu.width < 2 || menu.arity < 1 || menu.arity > 2 ||
      menu.maxwindows < 1 || menu.maxwindows > MAX_WINDOWS || menu.reach < 1 || menu.reach >= K ||
      menu.route < 0 || (menu.route && menu.arity != 2))
    throw runtime_error("settings");
  menu.generate();
  array<Arena, MAX_WINDOWS> mem{cfg, cfg, cfg};
  int tried = 0, truncated = 0, found = 0;
  int64_t expanded = 0;
  for (const auto &q : menu.offers) {
    Reroute edit(p, q);
    for (int j = 0; j < menu.arity; j++)
      p.v[q.v[j]].z = q.dest[j];
    array<unique_ptr<Window>, MAX_WINDOWS> windows;
    int gain = q.gain;
    bool accepted = true;
    for (int j = 0; j < q.n; j++) {
      windows[j] = menu.make(q, j, mem[j]);
      auto &w = *windows[j];
      if (j + 1 == q.n)
        w.cutoff = min(w.cutoff, w.allowance + gain - menu.minimum + 1);
      if (w.cutoff <= 0) {
        accepted = false;
        break;
      }
      w.run();
      ++tried;
      truncated += w.mem.full();
      expanded += w.expanded;
      if (w.accepted < 0) {
        accepted = false;
        break;
      }
      gain += w.allowance - w.mem.nodes[w.accepted].cost;
    }
    if (accepted && gain >= menu.minimum) {
      cout << found << " " << q.n;
      if (menu.route)
        cout << " " << q.lo << " " << q.hi;
      for (int j = 0; j < menu.arity; j++)
        cout << " " << q.v[j] << " " << q.dest[j];
      cout << " " << gain << "\n";
      for (int j = 0; j < q.n; j++)
        windows[j]->emit(found * MAX_WINDOWS + j);
      ++found;
    }
    for (int j = 0; j < menu.arity; j++)
      p.v[q.v[j]].z = q.z[j];
  }
  cerr << menu.offers.size() << " " << tried << " " << expanded << " " << truncated << " " << found
       << "\n";
}
#endif
