// Compare the assignment dual with every possible residual assignment
// of small synthetic frontiers. Weights decrease while prices increase.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main deadline_solver_main
#include "deadlines.cpp"
#undef main
#pragma GCC diagnostic pop

constexpr int INF = 100000;
int exhaustive(const Matching &m, Mask slots, Mask need) {
  if (!need)
    return 0;
  int i = first(need), best = INF;
  for (Mask ok = slots & m.eligible[i]; ok; ok &= ok - 1) {
    int k = first(ok);
    int cost = m.weight[i] * m.tier[k] + exhaustive(m, slots ^ bit(k), need ^ bit(i));
    best = min(best, cost);
  }
  return best;
}
int main() {
  mt19937 rng(3907);
  int residuals = 0;
  for (int trial = 0; trial < 100; trial++) {
    Matching m;
    m.n = 1 + rng() % 5;
    int n = m.n + rng() % 3;
    m.tokens = bit(n) - 1;
    m.flexible = true;
    m.uniform = false;
    int jobs[5], slots[7];
    for (int i = 0; i < m.n; i++)
      jobs[i] = i;
    for (int j = 0; j < n; j++) {
      slots[j] = j;
      m.tier[j] = 1 + j / 2;
    }
    shuffle(jobs, jobs + m.n, rng);
    shuffle(slots, slots + n, rng);
    for (int i = 0; i < m.n; i++) {
      int job = jobs[i], cap = i + 1 + rng() % (n - i);
      m.weight[job] = 7 - job;
      for (int j = 0; j < cap; j++)
        m.eligible[job] |= bit(slots[j]);
    }
    m.dual();
    for (Mask free = 0; free <= m.tokens; free++)
      for (Mask need = 0; need < bit(m.n); need++) {
        int exact = exhaustive(m, free, need);
        int lower = m.cheapest(free, need);
        assert((exact == INF) == (lower == INF));
        assert(lower <= exact);
        if (free == m.tokens && need == bit(m.n) - 1)
          assert(lower == exact);
        residuals++;
      }
  }
  cout << residuals << "\n";
}
