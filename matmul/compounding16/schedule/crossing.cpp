// Lift one or two value placements through the edges of a synthesized window.
// All events outside the window retain their order. A move must fit exactly
// on every exterior cut, and each exterior use pays its new tariff.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main window_solver_main
#include "../windows/search.cpp"
#undef main
#pragma GCC diagnostic pop

struct Certificate {
  Program &p;
  vector<vector<int>> refs;
  vector<array<int, MAXT>> blocked;
  Certificate(Program &p) : p(p), refs(p.n), blocked(p.n + 2) {
    array<int, MAXT> terminal{};
    for (int k = 1; k < MAXT; k++)
      terminal[k] = 2 * k - 1;
    for (int j = 0; j < p.n; j++) {
      auto &q = p.values[j];
      if (q.death == p.n) {
        refs[j].push_back(p.n);
        terminal[q.tier]--;
      }
      if (j >= 512) {
        refs[q.a].push_back(j);
        if (q.b >= 0)
          refs[q.b].push_back(j);
      }
    }
    for (int t = 512; t <= p.n; t++) {
      auto &remain = t < p.n ? p.available[t] : terminal;
      for (int k = 1; k < MAXT; k++) {
        if (remain[k] < 0)
          throw runtime_error("invalid input occupancy");
        blocked[t + 1][k] = blocked[t][k] + int(remain[k] == 0);
      }
    }
  }
  bool fits(int k, int a, int b) const { return a > b || blocked[b + 1][k] == blocked[a][k]; }
  int start(int v) const { return max(v + 1, 512); }
  int end(int v) const { return p.values[v].death; }
  // For a swap, the old occupant of the new tier provides a slot on
  // the intersection. Check each remainder separately.
  bool outside(int v, int k, int peer, int l, int r) const {
    auto room = [&](int a, int b) {
      if (peer < 0)
        return fits(k, a, b);
      return fits(k, a, min(b, start(peer) - 1)) && fits(k, max(a, end(peer) + 1), b);
    };
    return room(start(v), min(l, end(v))) && room(max(start(v), r), end(v));
  }
  int extra(int v, int k, int l, int r) const {
    int n = 0;
    for (int j : refs[v])
      n += j < l || j >= r;
    return (k - p.values[v].tier) * n;
  }
  void assign(int v, int z, int l) {
    if (v < l) {
      p.available[l][p.values[v].tier]++;
      p.available[l][z]--;
    }
    p.values[v].tier = z;
  }
};

int main() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  Program P;
  Params cfg{};
  int count, radius, mode, limit, kmax;
  cin >> cfg.budget >> cfg.extra >> cfg.scratch >> cfg.jitter >> cfg.salt >> count >> radius >>
      mode >> limit >> kmax;
  if (!cin || cfg.budget < 1 || cfg.scratch >= MAXT || radius < 1 || kmax >= MAXT)
    throw runtime_error("settings");
  if (auto text = getenv("SUTRO_WINDOW_POLICY")) {
    auto &q = cfg.policy;
    if (sscanf(text, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d", &q.frontier, &q.eager, &q.weight, &q.stage,
               &q.span, &q.beam, &q.guide, &q.pressure, &q.block, &q.fixed) < 4 ||
        q.frontier < 0 || q.eager < 0 || q.weight < 0 || q.weight > 2000 || q.stage < 0 ||
        q.span < 0 || q.beam < 0 || q.guide < 0 || q.guide > 2000 || q.pressure < 0 ||
        q.block < 0 || q.fixed < 0 || (q.block && q.fixed))
      throw runtime_error("invalid window policy");
  }
  Memory memory(cfg.budget);
  Certificate c(P);
  int tried = 0, truncated = 0, found = 0;
  long long expanded = 0;
  mt19937 gen(cfg.salt);
  for (int i = 0; i < count; ++i) {
    int l, r;
    cin >> l >> r;
    if (!cin || l < 512 || l >= r || r > P.n)
      throw runtime_error("invalid window");
    vector<int> crossing;
    int original = 0;
    auto add = [&](int v) {
      if (v < 0 || P.values[v].tier > kmax)
        return;
      if (v >= l && P.values[v].death < r)
        return;
      if (find(crossing.begin(), crossing.end(), v) == crossing.end())
        crossing.push_back(v);
    };
    for (int j = l; j < r; ++j) {
      auto &q = P.values[j];
      original += P.values[q.a].tier + (q.b >= 0 ? P.values[q.b].tier : 0);
      add(q.a);
      add(q.b);
      add(j);
    }
    int best = original + cfg.extra + 1;
    int attempts = 0;
    auto test = [&](int x, int k, int y, int h) {
      if (limit > 0 && attempts >= limit)
        return;
      int z = P.values[x].tier, w = y >= 0 ? P.values[y].tier : -1;
      // A pair can supply a slot to its partner only where the
      // partner's target tier equals the old home of this value.
      if (k == h || !c.outside(x, k, k == w ? y : -1, l, r) ||
          (y >= 0 && !c.outside(y, h, h == z ? x : -1, l, r)))
        return;
      int extra = c.extra(x, k, l, r) + (y >= 0 ? c.extra(y, h, l, r) : 0);
      if (extra > 3)
        return;
      c.assign(x, k, l);
      if (y >= 0)
        c.assign(y, h, l);
      Segment s(P, l, r, memory, cfg);
      s.best = best - extra;
      s.run();
      if (s.supported) {
        ++attempts;
        ++tried;
        truncated += int(memory.nodes.size() >= size_t(cfg.budget));
        expanded += s.expansions;
      }
      if (s.chosen >= 0) {
        best = s.best + extra;
        cout << x << " " << k << " " << y << " " << h << " " << original - best << " ";
        s.emit(found++);
      }
      c.assign(x, z, l);
      if (y >= 0)
        c.assign(y, w, l);
    };
    shuffle(crossing.begin(), crossing.end(), gen);
    vector<int> through;
    if (mode & 12) {
      for (int j = 0; j < l; ++j) {
        if (P.values[j].death < r || P.values[j].tier > kmax)
          continue;
        if (find(crossing.begin(), crossing.end(), j) == crossing.end())
          through.push_back(j);
      }
      shuffle(through.begin(), through.end(), gen);
    }
    if (mode & 4)
      for (int x : through) {
        int z = P.values[x].tier;
        for (int d = 1; d <= radius && z + d <= kmax; d++)
          test(x, z + d, -1, 0);
      }
    if (mode & 8)
      for (int x : crossing)
        for (int y : through) {
          int z = P.values[x].tier, w = P.values[y].tier;
          if (z == w || abs(z - w) > radius)
            continue;
          test(x, w, y, z);
        }
    if (mode & 16)
      for (int x : crossing)
        for (int y : crossing)
          if (y != x) {
            int z = P.values[x].tier, w = P.values[y].tier;
            if (z == w || abs(z - w) > radius)
              continue;
            for (int h = max(1, w - 1); h <= min(kmax, w + 1); h++) {
              if (h != z && h != w)
                test(x, w, y, h);
            }
          }
    if (mode & 1)
      for (int x : crossing) {
        int z = P.values[x].tier;
        for (int d = 1; d <= radius; ++d) {
          if (z > d)
            test(x, z - d, -1, 0);
          if (z + d <= kmax)
            test(x, z + d, -1, 0);
        }
      }
    if (mode & 2)
      for (int x : crossing)
        for (int y : crossing)
          if (y > x) {
            int z = P.values[x].tier, w = P.values[y].tier;
            if (z == w || abs(z - w) > radius)
              continue;
            test(x, w, y, z);
          }
  }
  cerr << tried << " " << expanded << " " << truncated << " " << found << "\n";
}
