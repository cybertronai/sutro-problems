// Deliberately relax a tier only in the proposal generator. The global
// model restores the real capacities before any program leaves the solver.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main window_solver_main
#include "../windows/search.cpp"
#undef main
#pragma GCC diagnostic pop
int main(int argc, char **argv) {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  Program P;
  Params cfg{};
  int count;
  cin >> cfg.budget >> cfg.extra >> cfg.scratch >> cfg.jitter >> cfg.salt >> count;
  if (cfg.budget < 1 || cfg.scratch >= MAXT || cfg.extra < 0)
    throw runtime_error("invalid search parameters");
  Memory memory(cfg.budget);
  int k = argc > 1 ? stoi(argv[1]) : 1;
  for (int i = 0; i < count; ++i) {
    int l, r;
    cin >> l >> r;
    if (!cin || l < 512 || l >= r || r > P.n)
      throw runtime_error("invalid window");
    // Negative choices swap two incoming or two outgoing values.
    int a = -1, b = -1;
    if (k < 0) {
      vector<int> pool;
      auto add = [&](int v) {
        if (v < 0 || find(pool.begin(), pool.end(), v) != pool.end())
          return;
        if ((k == -1 && v < l) || (k == -2 && v >= l && P.values[v].death >= r) ||
            (k == -3 && v < l && P.values[v].death < r))
          pool.push_back(v);
      };
      for (int j = l; j < r; ++j) {
        add(P.values[j].a);
        add(P.values[j].b);
        add(j);
      }
      mt19937 gen(cfg.salt + l * 199u + r * 157u);
      shuffle(pool.begin(), pool.end(), gen);
      int best = 99;
      for (int v : pool)
        for (int w : pool) {
          int d = abs(P.values[v].tier - P.values[w].tier);
          if (d > 0 && d < best) {
            best = d;
            a = v;
            b = w;
          }
        }
      if (a >= 0)
        swap(P.values[a].tier, P.values[b].tier);
    }
    Segment s(P, l, r, memory, cfg);
    if (k > 0 && k < MAXT)
      s.capacity[k]++;
    s.run();
    s.emit(i);
    if (a >= 0)
      swap(P.values[a].tier, P.values[b].tier);
  }
}
