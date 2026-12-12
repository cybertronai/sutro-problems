// Reschedule a fixed DAG and permute the tiers of every eligible incoming and
// outgoing partial sum. Outside capacity reduces to nested eligibility sets.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
using namespace std;
using Mask = uint64_t;
using Byte = uint8_t;
constexpr int K = 32;
using Slots = array<int8_t, K>;
inline Mask bit(int i) { return Mask(1) << i; }
inline int count(Mask x) { return __builtin_popcountll(x); }
inline int first(Mask x) { return __builtin_ctzll(x); }
inline int last(Mask x) { return 63 - __builtin_clzll(x); }

struct Op {
  int code, a, b, z, death = -1, root = -1, dot = -1;
  bool arithmetic() const { return code > 0; }
};
struct Program {
  int n;
  vector<Op> v;
  vector<int> copies[512];
  vector<vector<int>> refs;
  vector<vector<Slots>> rmq;
  Program() {
    cin >> n;
    if (!cin || n < 512)
      throw runtime_error("program");
    v.resize(n);
    refs.resize(n);
    for (int i = 0; i < n; ++i) {
      auto &o = v[i];
      cin >> o.code >> o.a >> o.b >> o.z;
      if (o.z <= 0 || o.z >= K)
        throw runtime_error("tier");
      if (i < 512)
        o.root = i;
      else if (o.code == 0)
        o.root = v.at(o.a).root;
      if (o.root >= 0)
        copies[o.root].push_back(i);
      for (int x : {o.a, o.b})
        if (x >= 0) {
          if (x >= i || (v[x].arithmetic() && v[x].death >= 0))
            throw runtime_error("not a reduction tree");
          v[x].death = i;
          refs[x].push_back(i);
        }
    }
    for (int i = 0, x; i < 256; ++i) {
      cin >> x;
      if (!v.at(x).arithmetic() || v[x].death >= 0)
        throw runtime_error("output");
      v[x].death = n;
      v[x].dot = i;
      refs[x].push_back(n);
    }
    for (int i = n - 1; i >= 512; --i) {
      const auto &o = v[i];
      if (o.arithmetic() && o.dot < 0)
        throw runtime_error("unowned partial");
      if (o.code == 2)
        v[o.a].dot = v[o.b].dot = o.dot;
    }
    rmq.emplace_back(n + 2);
    auto &free = rmq[0];
    for (int k = 1; k < K; ++k)
      free[0][k] = 2 * k - 1;
    for (int i = 0; i < n; ++i) {
      if (v[i].death <= i)
        throw runtime_error("dead");
      free[i + 1][v[i].z]--;
      free[v[i].death + 1][v[i].z]++;
    }
    for (int t = 1; t <= n; ++t)
      for (int k = 1; k < K; k++) {
        free[t][k] += free[t - 1][k];
        if (free[t][k] < 0)
          throw runtime_error("occupancy");
      }
    for (int m = 1; 2 * m <= n + 1; m *= 2) {
      rmq.emplace_back(n + 2);
      const auto &prior = rmq[rmq.size() - 2];
      for (int t = 0; t + 2 * m <= n + 1; ++t)
        for (int k = 1; k < K; ++k)
          rmq.back()[t][k] = min(prior[t][k], prior[t + m][k]);
    }
  }
  int slack(int k, int a, int b) const {
    if (a > b)
      return 100;
    int i = 31 - __builtin_clz(unsigned(b - a + 1));
    return min(rmq[i][a][k], rmq[i][b + 1 - (1 << i)][k]);
  }
};

struct Config {
  int limit, band, scratch, top, mode, eager, seed, extra;
};

struct Matching {
  int n = 0, original = 0;
  bool flexible = false;
  Mask tokens = 0;
  Slots released{};
  bool uniform = true;
  int weight[64]{}, rank[64]{};
  int row[64]{}, col[64]{};
  Mask eligible[64]{}, earlier[64]{}, priced = 0;
  void dual() {
    // Feasible slot sets are nested. Keep their order for Hall checks,
    // with a deterministic tie break on identical sets.
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        if (eligible[i] == eligible[j] ? j <= i : !(eligible[j] & ~eligible[i]))
          earlier[i] |= bit(j);
    if (uniform && !flexible)
      return;
    // Rectangular assignment dual. When a demand or slot is committed,
    // restricting this dual still bounds the remaining optimum.
    int m = count(tokens), unit[65]{}, match[65]{}, prev[65]{}, u[65]{}, v[65]{};
    int j = 0;
    for (Mask t = tokens; t; t &= t - 1)
      unit[++j] = first(t);
    const int inf = 100000;
    for (int i = 1; i <= n; ++i) {
      match[0] = i;
      int current = 0, dist[65];
      fill(dist, dist + m + 1, inf);
      bool seen[65]{};
      do {
        seen[current] = true;
        int a = match[current], delta = inf, next = -1;
        for (int h = 1; h <= m; ++h)
          if (!seen[h]) {
            int k = unit[h];
            if (eligible[a - 1] & bit(k)) {
              int fee = weight[a - 1] * tier[k] - u[a] - v[h];
              if (fee < dist[h]) {
                dist[h] = fee;
                prev[h] = current;
              }
            }
            if (dist[h] < delta) {
              delta = dist[h];
              next = h;
            }
          }
        if (next < 0 || delta >= inf / 2)
          throw runtime_error("assignment failed");
        for (int h = 0; h <= m; ++h) {
          if (seen[h]) {
            u[match[h]] += delta;
            v[h] -= delta;
          } else
            dist[h] -= delta;
        }
        current = next;
      } while (match[current]);
      do {
        int h = prev[current];
        match[current] = match[h];
        current = h;
      } while (current);
    }
    for (int i = 1; i <= n; ++i)
      row[i - 1] = u[i];
    for (int i = 1; i <= m; ++i)
      if (v[i]) {
        col[unit[i]] = v[i];
        priced |= bit(unit[i]);
      }
  }
  int cheapest(Mask available, Mask need) const {
    int rearranged = 0, dual = 0;
    if (count(available) < count(need))
      return 100000;
    Mask slots = available;
    for (Mask t = need; t; t &= t - 1) {
      int i = first(t);
      if (count(available & eligible[i]) < count(need & earlier[i]))
        return 100000;
      rearranged += weight[i] * tier[first(slots)];
      dual += row[i];
      slots &= slots - 1;
    }
    for (Mask t = available & priced; t; t &= t - 1)
      dual += col[first(t)];
    return max(rearranged, dual);
  }
  int charge(Mask open, Mask required, int slot, int item) const {
    int j = rank[item];
    return weight[j] * tier[slot] + cheapest(open ^ bit(slot), required ^ bit(j)) -
           cheapest(open, required);
  }
  array<Mask, K> tier_mask{};
  array<Byte, 64> tier{};
  Mask allowed[64]{};
  // Each released slot is a token. For a terminal which survives up to t,
  // a token can host it if its ordinal is no larger than the minimum free
  // capacity through t after the old terminals have been removed.
  void prepare(const Program &p, vector<pair<int, int>> items, bool incoming, int cut, int top,
               bool dynamic, const Slots &offset = {}) {
    flexible = dynamic;
    n = items.size();
    if (n >= 64)
      throw length_error("frontier too large");
    if (!n)
      return;
    sort(items.begin(), items.end(),
         [&](auto a, auto b) { return p.refs[a.first].size() > p.refs[b.first].size(); });
    for (int j = 0; j < n; ++j) {
      rank[items[j].second] = j;
      int v = items[j].first;
      weight[j] = p.refs[v].size();
      original += weight[j] * p.v[v].z;
      uniform &= weight[j] == 1;
    }
    auto edge = [&](int v) { return incoming ? max(512, v + 1) : p.v[v].death; };
    sort(items.begin(), items.end(), [&](auto a, auto b) {
      return incoming ? edge(a.first) > edge(b.first) : edge(a.first) < edge(b.first);
    });
    int slot = 0;
    for (int k = 1; k <= top; ++k) {
      int remaining = 0;
      for (auto [v, j] : items)
        remaining += p.v[v].z == k;
      released[k] = remaining;
      int cap = remaining + (flexible ? p.rmq[0][cut][k] + offset[k] : 0);
      if (!cap)
        continue;
      if (slot + cap >= 64)
        throw length_error("too many exterior slots");
      tier_mask[k] = ((bit(cap) - 1) << slot);
      for (int j = 0; j < cap; j++)
        tier[slot + j] = k;
      int prev = cut;
      for (auto [v, j] : items) {
        int t = edge(v);
        int extra = (incoming ? p.slack(k, t, prev) : p.slack(k, prev, t)) + offset[k];
        cap = min(cap, remaining + extra);
        allowed[j] |= (bit(cap) - 1) << slot;
        remaining -= p.v[v].z == k;
        prev = t + (incoming ? -1 : 1);
      }
      slot += count(tier_mask[k]);
    }
    for (auto [v, j] : items) {
      tokens |= allowed[j];
      eligible[rank[j]] = allowed[j];
    }
    if (count(tokens) < n)
      throw runtime_error("old assignment not feasible");
    dual();
  }
};

struct Key {
  Mask done, in, out, waiting, cache, live[4];
  bool operator==(const Key &b) const { return !memcmp(this, &b, sizeof(Key)); }
  uint64_t hash() const {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (auto x : {done, in, out, waiting, cache, live[0], live[1], live[2], live[3]})
      h = (h ^ (x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2))) * 0xbf58476d1ce4e5b9ull;
    h ^= h >> 30;
    h *= 0x94d049bb133111ebull;
    return h ^ (h >> 31);
  }
};
struct Action {
  int idx, z, a, b, u, v;
};
struct Node {
  Key s;
  Slots free;
  int parent, cost;
  Mask need_in, need_out;
  Action action;
};
struct Priority {
  int score, order, index;
  bool operator<(const Priority &b) const {
    return tie(score, order, index) > tie(b.score, b.order, b.index);
  }
};
struct Arena {
  vector<int> table, ages;
  vector<Node> nodes;
  vector<Priority> agenda;
  int generation = 0, limit;
  mt19937 gen;
  Arena(const Config &c) : limit(c.limit), gen(c.seed) {
    int n = 64;
    while (n < limit * 3)
      n *= 2;
    table.resize(n);
    ages.resize(n);
    nodes.reserve(limit);
    agenda.reserve(limit);
  }
  void reset() {
    generation++;
    nodes.clear();
    agenda.clear();
  }
  int pos(const Key &s) const {
    int mask = int(table.size()) - 1;
    int j = s.hash() & mask;
    while (ages[j] == generation && !(nodes[table[j]].s == s))
      j = (j + 1) & mask;
    return j;
  }
  bool full() const { return int(nodes.size()) >= limit; }
  void push(const Node &a) {
    if (full())
      return;
    int j = pos(a.s);
    if (ages[j] == generation && nodes[table[j]].cost <= a.cost)
      return;
    int idx = nodes.size();
    table[j] = idx;
    ages[j] = generation;
    nodes.push_back(a);
    agenda.push_back({a.cost * 512 - 4 * count(a.s.done), int(gen() & 65535), idx});
    push_heap(agenda.begin(), agenda.end());
  }
  int pop() {
    pop_heap(agenda.begin(), agenda.end());
    int j = agenda.back().index;
    agenda.pop_back();
    return j;
  }
};
struct Source {
  Mask reads = 0;
  int v = -1;
  int incoming = -1;
};
struct Alias {
  int id;
  Mask open, consumers;
};
struct Step {
  Mask dep = 0;
  vector<Alias> choices[2];
  int minimum[2]{}, eligible[2]{-1, -1};
  Source src[2];
  int paired = -1;
  bool ext = false, flex = false;
  int weight = 0, floor = 1;
};
struct Temporary {
  int id, z;
  Mask requests = 0;
  int lower(int n, int cached = 0) const { return min(n * (cached ? cached : z), n + z); }
};
struct Dot {
  Mask internal = 0, adds = 0, incoming = 0;
};
struct Window {
  const Program &p;
  const Config &c;
  Arena &mem;
  int l, r;
  Mask all;
  Step ops[64]{};
  Matching in, out;
  Dot dots[256]{};
  Source ingress[64]{};
  int n_ingress = 0;
  bool tree = false;
  vector<Temporary> temps;
  int before = 0, allowance = 0, cutoff = 0, expanded = 0;
  int accepted = -1;
  Slots initial, tail_delta;
  int first_id, last_cut;
  Window(const Program &p, const Config &c, Arena &m, int l, int r, int earliest = 0,
         int latest = 1000000, const Slots &before_delta = {}, const Slots &after_delta = {})
      : p(p), c(c), mem(m), l(l), r(r), all(bit(r - l) - 1), initial(p.rmq[0][l]),
        tail_delta(after_delta), first_id(earliest), last_cut(min(latest, p.n + 1)) {
    mem.reset();
    for (int k = 1; k < K; k++)
      initial[k] += before_delta[k];
    tree = c.mode & 128;
    vector<pair<int, int>> inputs, outputs;
    Mask previous[256]{};
    for (int x = l; x < r; ++x) {
      int i = x - l;
      const auto &o = p.v[x];
      auto &step = ops[i];
      for (int j = 0; j < 2; ++j) {
        int v = j ? o.b : o.a;
        if (v < 0)
          continue;
        const auto &u = p.v[v];
        Source &src = step.src[j];
        src.v = v;
        before += u.z;
        if (v >= l)
          step.dep |= bit(v - l);
        if (u.arithmetic()) {
          if (v < l && v >= earliest && u.z <= c.top && (c.mode & 1)) {
            src.incoming = inputs.size();
            inputs.emplace_back(v, src.incoming);
          }
          if (tree && v < l) {
            if (n_ingress >= 63)
              throw length_error("incoming sums");
            dots[u.dot].incoming |= bit(n_ingress);
            ingress[n_ingress++] = src;
          }
        } else if (u.death < r) {
          for (int t = l; t < r; t++)
            if (p.v[t].a == v || p.v[t].b == v)
              src.reads |= bit(t - l);
        }
      }
      if (c.mode & 4096)
        for (auto &src : step.src)
          if (src.v >= earliest && src.v < l && src.reads && p.v[src.v].z <= c.top &&
              (!(c.mode & 16384) || p.refs[src.v].size() == 1)) {
            int id = 0;
            while (id < (int)inputs.size() && inputs[id].first != src.v)
              id++;
            if (id == (int)inputs.size())
              inputs.emplace_back(src.v, id);
            src.incoming = id;
          }
      if (o.code == 0 && o.death < r && o.z <= c.scratch && (c.mode & (o.root < 256 ? 4 : 8))) {
        for (int u = x + 1; u <= o.death; ++u)
          step.weight += int(p.v[u].a == x) + int(p.v[u].b == x);
        step.flex = !(c.mode & 16) || step.weight == 1;
      }
      if (o.code == 2) {
        if (tree) {
          dots[o.dot].adds |= bit(i);
          // Internal add labels are interchangeable. Final adds
          // retain their actual identities at the outgoing cut.
          step.dep = 0;
          if (o.death < r) {
            step.dep = previous[o.dot];
            previous[o.dot] = bit(i);
          }
        } else {
          int inside = (o.a >= l) + (o.b >= l);
          allowance -= inside == 2 ? 3 : inside;
        }
      }
      if (o.arithmetic() && o.death < r) {
        allowance += o.z;
        if (tree)
          dots[o.dot].internal |= bit(i);
        const auto &consumer = p.v[o.death];
        if (consumer.code != 2)
          throw runtime_error("non-add consumer");
        int peer = consumer.a == x ? consumer.b : consumer.a;
        if (peer >= l)
          step.paired = peer - l;
      } else if (o.z <= c.top && o.death >= r && o.death < latest &&
                 (o.arithmetic()
                      ? (c.mode & 2)
                      : (c.mode & 8192) && (!(c.mode & 16384) || p.refs[x].size() == 1))) {
        outputs.emplace_back(x, i);
        step.ext = true;
      }
    }
    if (tree)
      for (auto &d : dots) {
        allowance -= count(d.internal) + max(0, count(d.adds) - count(d.incoming));
      }
    // An operand used with a fixed tier-one partner must itself occupy
    // a different tier. This is especially helpful in one-sided sweeps.
    for (int x = l; x < r; ++x)
      if (ops[x - l].flex) {
        auto &step = ops[x - l];
        const auto &o = p.v[x];
        for (int u = x + 1; u <= o.death; u++) {
          const auto &f = p.v[u];
          if (f.code != 1 || (f.a != x && f.b != x))
            continue;
          int peer = f.a == x ? f.b : f.a;
          bool variable_partner = (peer < l ? ops[u - l].src[f.a == x ? 1 : 0].incoming >= 0
                                            : ops[peer - l].flex || ops[peer - l].ext);
          if (p.v[peer].z == 1 && !variable_partner)
            step.floor = 2;
        }
        allowance += (o.z - step.floor) * step.weight;
      }
    if (c.mode & 1024)
      prepare_caches();
    if (c.mode & 768)
      prepare_aliases();
    in.prepare(p, inputs, true, l, c.top, c.mode & 32, before_delta);
    out.prepare(p, outputs, false, r, c.top, c.mode & 64, after_delta);
    allowance += in.original - in.cheapest(in.tokens, bit(in.n) - 1);
    allowance += out.original - out.cheapest(out.tokens, bit(out.n) - 1);
    cutoff = allowance + c.extra + 1;
  }
  bool variable(int v) const { return v >= l && v < r && ops[v - l].flex; }
  int floor_price(int v) const { return variable(v) ? ops[v - l].floor : p.v[v].z; }
  int live_price(const Key &s, int v) const {
    if (!variable(v))
      return p.v[v].z;
    for (int k = 0; k < 4; k++)
      if (s.live[k] & bit(v - l))
        return k + 1;
    throw runtime_error("inactive copy");
  }
  void prepare_caches() {
    for (int i = 0; i < r - l; ++i)
      for (int j = 0; j < 2; j++) {
        auto &step = ops[i];
        int v = step.src[j].v;
        if (v < 0 || p.v[v].arithmetic() || variable(v) || p.v[v].z < 3)
          continue;
        int k = 0;
        while (k < (int)temps.size() && temps[k].id != v)
          k++;
        if (k == (int)temps.size())
          temps.push_back({v, p.v[v].z});
        temps[k].requests |= bit(i);
        step.eligible[j] = k;
      }
    for (const auto &t : temps) {
      int n = count(t.requests);
      allowance += n * t.z - t.lower(n);
    }
  }
  void raw_cost(Node &z, int i) {
    const auto &pre = mem.nodes[z.parent].s;
    for (int j = 0; j < 2; j++) {
      int u = ops[i].eligible[j];
      if (u < 0)
        continue;
      const auto &t = temps[u];
      int m = count(t.requests & ~pre.done);
      int k = pre.cache && int(pre.cache / K) == u ? int(pre.cache % K) : 0;
      z.cost += (k ? k : t.z) + t.lower(m - 1, k) - t.lower(m, k);
      if (k) {
        (j ? z.action.v : z.action.u) = -2;
        if (m == 1) {
          ++z.free[k];
          z.s.cache = 0;
        }
      }
    }
  }
  void consider_cache(int id, Mask candidates) {
    const auto &a = mem.nodes[id];
    if (a.s.cache) {
      int u = a.s.cache / K, k = a.s.cache % K;
      auto &t = temps[u];
      int n = count(t.requests & ~a.s.done);
      Node z = a;
      z.cost += t.lower(n) - t.lower(n, k);
      if (z.cost >= cutoff)
        return;
      z.parent = id;
      z.s.cache = 0;
      ++z.free[k];
      z.action = {-2, k, 0, 0, t.id, -1};
      mem.push(z);
      return;
    }
    for (int u = 0; u < (int)temps.size(); u++) {
      const auto &t = temps[u];
      Mask todo = t.requests & ~a.s.done;
      if (!(todo & candidates) || count(todo) < 2)
        continue;
      if (t.id >= l && !(a.s.done & bit(t.id - l)))
        continue;
      bool ready = false;
      for (Mask i = todo & candidates; i; i &= i - 1)
        ready |= !(ops[first(i)].dep & ~a.s.done);
      if (!ready && !(c.mode & 2048))
        continue;
      int n = count(todo);
      for (int k = 1; k < t.z && k <= c.scratch; k++) {
        if (n * t.z <= t.z + n * k)
          break;
        if (!a.free[k])
          continue;
        Node z = a;
        z.cost += t.z + t.lower(n, k) - t.lower(n);
        if (z.cost >= cutoff)
          break;
        z.parent = id;
        z.s.cache = u * K + k;
        --z.free[k];
        z.action = {-1, k, 0, 0, t.id, -1};
        reserve(z);
      }
    }
  }
  void prepare_aliases() {
    for (int x = l; x < r; ++x) {
      const auto &o = p.v[x];
      if (!(o.code == 0 ? (c.mode & 256) : o.code == 1 ? (c.mode & 512) : false))
        continue;
      Step &step = ops[x - l];
      for (int j = 0; j < 2; j++) {
        int v = step.src[j].v;
        if (v < 0 || step.eligible[j] >= 0)
          continue;
        int low = floor_price(v);
        int ceiling = variable(v) ? c.scratch : low;
        if (ceiling <= 1)
          continue;
        for (int u : p.copies[p.v[v].root]) {
          if (u == v || u == x || u >= r || p.v[u].death < l || floor_price(u) >= ceiling)
            continue;
          // A descendant of this copy cannot be its source.
          if (o.code == 0 && u > x) {
            int a = u;
            while (a > x)
              a = p.v[a].a;
            if (a == x)
              continue;
          }
          Mask consumers = 0;
          if (p.v[u].death < r) {
            for (int t = l; t < r; t++)
              if (p.v[t].a == u || p.v[t].b == u)
                consumers |= bit(t - l);
          }
          step.choices[j].push_back({u, u >= l ? bit(u - l) : 0, consumers});
          low = min(low, floor_price(u));
        }
        if (step.choices[j].empty())
          continue;
        // The old interval remains reserved until its last planned
        // reader, even if an earlier read can take a cheaper alias.
        // Charge this read on execution, not at the source's birth.
        if (variable(v))
          --ops[v - l].weight;
        allowance += floor_price(v) - low;
        step.minimum[j] = low;
      }
    }
  }
  void substitute(Node &z, int i) {
    const auto &state = mem.nodes[z.parent].s;
    const auto &step = ops[i];
    for (int j = 0; j < 2; j++)
      if (step.minimum[j]) {
        auto &name = j ? z.action.v : z.action.u;
        int price = live_price(state, name);
        for (auto a : step.choices[j]) {
          if ((a.open & ~state.done) || (a.consumers && !(a.consumers & ~state.done)))
            continue;
          int fee = live_price(state, a.id);
          if (fee < price) {
            price = fee;
            name = a.id;
          }
        }
        z.cost += price - step.minimum[j];
      }
  }
  void reserve(Node &z) {
    int k = z.action.z;
    Mask options = z.s.in & in.tier_mask[k];
    if (in.flexible && count(options) > z.free[k]) {
      // Bookkeeping excludes unassigned inputs from actual occupancy.
      // Every new occupancy maximum destroys one still-reservable
      // token. No later release can restore a historically used slot.
      if (count(z.s.in) <= count(z.need_in))
        return;
      Mask lose = bit(last(options));
      int delta = in.cheapest(z.s.in ^ lose, z.need_in) - in.cheapest(z.s.in, z.need_in);
      if (z.cost + delta >= cutoff)
        return;
      z.s.in ^= lose;
      z.cost += delta;
      mem.push(z);
      z.s.in |= lose;
      z.cost -= delta;
    } else
      mem.push(z);
  }

  int deficit(const Key &s, const Dot &d) const {
    // Each addition must read at least one operand priced at least two.
    // Incoming operands and live expensive values can cover this need
    // without further charges on newly generated internal values.
    int needs = count(d.adds & ~s.done);
    int covered =
        count(d.incoming & s.waiting) + count(d.internal & (s.live[1] | s.live[2] | s.live[3]));
    return max(0, needs - covered);
  }
  void record(Node &z) {
    const auto &o = p.v[l + z.action.idx];
    if (!tree || !o.arithmetic()) {
      reserve(z);
      return;
    }
    const Dot &d = dots[o.dot];
    int delta = deficit(z.s, d) - deficit(mem.nodes[z.parent].s, d);
    if (o.death < r)
      delta += z.action.z - 1;
    if (delta < 0)
      throw runtime_error("invalid addition bound");
    if (z.cost + delta >= cutoff)
      return;
    z.cost += delta;
    reserve(z);
    z.cost -= delta;
  }
  void place(Node &z, int i) {
    const auto &o = p.v[l + i];
    const auto &step = ops[i];
    if (step.flex) {
      int base = z.cost;
      for (int k = step.floor; k <= c.scratch; ++k) {
        if (z.free[k] <= 0)
          continue;
        z.cost = base + (k - step.floor) * step.weight;
        if (z.cost >= cutoff)
          break;
        z.action.z = k;
        --z.free[k];
        z.s.live[k - 1] |= bit(i);
        record(z);
        z.s.live[k - 1] ^= bit(i);
        ++z.free[k];
      }
      z.cost = base;
    } else if (o.arithmetic() && o.death < r) {
      int threshold = 1;
      if (step.paired >= 0) {
        auto m = bit(step.paired);
        if (!(z.s.done & m) || (z.s.live[0] & m))
          threshold = 2;
      }
      int base = z.cost;
      for (int k = 1; k <= c.scratch; k++) {
        if (z.free[k] <= 0)
          continue;
        z.cost = base + (tree ? 0 : max(0, k - threshold));
        if (z.cost >= cutoff)
          break;
        z.action.z = k;
        --z.free[k];
        z.s.live[k - 1] |= bit(i);
        record(z);
        z.s.live[k - 1] ^= bit(i);
        ++z.free[k];
      }
      z.cost = base;
    } else if (step.ext) {
      for (Mask a = z.s.out & out.allowed[i]; a;) {
        int b = last(a), k = out.tier[b];
        a &= ~out.tier_mask[k];
        if (z.free[k] <= 0)
          continue;
        int delta = out.charge(z.s.out, z.need_out, b, i);
        if (z.cost + delta >= cutoff)
          continue;
        z.action.z = k;
        --z.free[k];
        z.s.out ^= bit(b);
        z.cost += delta;
        z.need_out ^= bit(out.rank[i]);
        record(z);
        z.cost -= delta;
        z.need_out |= bit(out.rank[i]);
        z.s.out |= bit(b);
        ++z.free[k];
      }
    } else if (z.free[o.z] > 0) {
      z.action.z = o.z;
      --z.free[o.z];
      record(z);
      ++z.free[o.z];
    }
  }
  void release(Node &z, int i, int j, const Source *pair) {
    if (j >= 2 || pair[j].v < 0) {
      place(z, i);
      return;
    }
    const auto &src = pair[j];
    int v = src.v;
    if (src.incoming >= 0 && !(src.reads & ~z.s.done)) {
      // The least flexible eligible token leaves every more flexible
      // token for another operand at the same price tier.
      for (Mask a = z.s.in & in.allowed[src.incoming]; a;) {
        int b = last(a), k = in.tier[b];
        a &= ~in.tier_mask[k];
        int delta = in.charge(z.s.in, z.need_in, b, src.incoming);
        if (z.cost + delta >= cutoff)
          continue;
        (j ? z.action.b : z.action.a) = k;
        if (!in.flexible)
          ++z.free[k];
        z.s.in ^= bit(b);
        z.cost += delta;
        z.need_in ^= bit(in.rank[src.incoming]);
        release(z, i, j + 1, pair);
        z.s.in |= bit(b);
        z.cost -= delta;
        z.need_in |= bit(in.rank[src.incoming]);
        if (!in.flexible)
          --z.free[k];
      }
    } else if (v >= l && (p.v[v].arithmetic() || (ops[v - l].flex && !(src.reads & ~z.s.done)))) {
      Mask m = bit(v - l);
      int k = 1;
      while (k <= 4 && !(z.s.live[k - 1] & m))
        k++;
      if (k > 4)
        throw runtime_error("dead arithmetic operand");
      ++z.free[k];
      z.s.live[k - 1] ^= m;
      release(z, i, j + 1, pair);
      z.s.live[k - 1] |= m;
      --z.free[k];
    } else {
      int k = p.v[v].z;
      bool free = p.v[v].arithmetic() || (src.reads && !(src.reads & ~z.s.done));
      if (free)
        ++z.free[k];
      release(z, i, j + 1, pair);
      if (free)
        --z.free[k];
    }
  }
  void sum(Node &z, int i) {
    const auto &d = dots[p.v[l + i].dot];
    Source available[68];
    int size = 0;
    for (Mask live = z.s.waiting & d.incoming; live; live &= live - 1)
      available[size++] = ingress[first(live)];
    for (int k = 0; k < 4; k++) {
      // Two representatives suffice to describe every tier pair.
      Mask live = d.internal & z.s.live[k];
      for (int j = 0; j < 2 && live; j++, live &= live - 1)
        available[size++] = {0, l + first(live), -1};
    }
    for (int a = 0; a < size; ++a)
      for (int b = a + 1; b < size; ++b) {
        Source pair[] = {available[a], available[b]};
        Mask saved = z.s.waiting;
        for (auto &v : pair)
          if (v.v < l) {
            for (Mask m = z.s.waiting & d.incoming; m; m &= m - 1)
              if (ingress[first(m)].v == v.v) {
                z.s.waiting ^= bit(first(m));
                break;
              }
          }
        z.action = {i, 0, 0, 0, pair[0].v, pair[1].v};
        release(z, i, 0, pair);
        z.s.waiting = saved;
      }
  }
  void run() {
    if (cutoff <= 0)
      return;
    Node root{};
    root.s.in = in.tokens;
    root.s.out = out.tokens;
    root.need_in = bit(in.n) - 1;
    root.need_out = bit(out.n) - 1;
    root.s.waiting = bit(n_ingress) - 1;
    root.free = initial;
    root.parent = -1;
    if (in.flexible)
      for (int k = 1; k < K; ++k)
        root.free[k] += in.released[k];
    mem.push(root);
    while (!mem.agenda.empty()) {
      int u = mem.pop();
      const auto &a = mem.nodes[u];
      if (a.s.done == all) {
        accepted = u;
        return;
      }
      if (mem.full())
        continue;
      if (mem.table[mem.pos(a.s)] != u)
        continue;
      ++expanded;
      Mask remain = all ^ a.s.done;
      int latest = min(r - l - 1, first(remain) + c.band);
      remain &= bit(latest + 1) - 1;
      if (c.mode & 1024)
        consider_cache(u, remain);
      for (int group = 0; group < 2; ++group) {
        bool pushed = false;
        for (Mask it = remain; it; it &= it - 1) {
          int i = first(it);
          if ((p.v[l + i].code == 2) != (group == 0) || (ops[i].dep & ~a.s.done))
            continue;
          Node z = a;
          z.parent = u;
          z.s.done |= bit(i);
          z.action = {i, 0, 0, 0, p.v[l + i].a, p.v[l + i].b};
          if (c.mode & 1024)
            raw_cost(z, i);
          if (c.mode & 768)
            substitute(z, i);
          if (z.cost >= cutoff)
            continue;
          size_t n0 = mem.nodes.size();
          if (tree && p.v[l + i].code == 2)
            sum(z, i);
          else
            release(z, i, 0, ops[i].src);
          pushed |= mem.nodes.size() != n0;
          if (mem.full())
            break;
        }
        if (c.eager && pushed)
          break;
      }
    }
  }
  void emit(int seq) const {
    if (accepted < 0)
      return;
    vector<Action> chain;
    vector<pair<int, int>> changes;
    int saved = allowance - mem.nodes[accepted].cost;
    int outside = 0;
    for (int i = accepted; mem.nodes[i].parent >= 0; i = mem.nodes[i].parent) {
      const auto &a = mem.nodes[i].action;
      if (a.idx < 0) {
        if (a.idx == -1)
          chain.push_back(a);
        continue;
      }
      const auto &o = p.v[l + a.idx];
      chain.push_back(a);
      auto change = [&](int v, int k) {
        if (!k || k == p.v[v].z)
          return;
        changes.emplace_back(v, k);
        for (int t : p.refs[v])
          if (t < l || t >= r)
            outside += k - p.v[v].z;
      };
      change(a.u, a.a);
      change(a.v, a.b);
      if (o.death >= r)
        change(l + a.idx, a.z);
    }
    reverse(chain.begin(), chain.end());
    cout << seq << " " << l << " " << r << " " << before << " " << saved << " " << changes.size()
         << " " << before - saved - outside << " " << chain.size() << "\n";
    for (auto [v, k] : changes)
      cout << v << " " << k << "\n";
    int temporary = p.n - 1;
    for (auto a : chain) {
      if (a.idx == -1) {
        cout << ++temporary << " 0 " << a.u << " -1 " << a.z << "\n";
        continue;
      }
      if (a.u == -2)
        a.u = temporary;
      if (a.v == -2)
        a.v = temporary;
      int v = l + a.idx;
      const auto &o = p.v[v];
      cout << v << " " << o.code << " " << a.u << " " << a.v << " " << a.z << "\n";
    }
  }
};
int main() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  Program p;
  Config c{};
  int n;
  cin >> c.limit >> c.band >> c.scratch >> c.top >> c.mode >> c.eager >> c.seed >> c.extra >> n;
  if (!cin || c.limit < 1 || c.band < 0 || c.scratch < 1 || c.scratch > 4 || c.top >= K ||
      ((c.mode & 96) && c.top > 7))
    throw runtime_error("settings");
  if ((c.mode & 12288) && (c.mode & 1792))
    throw runtime_error("raw matching requires fixed read routes");
  Arena mem(c);
  int tried = 0, truncated = 0, found = 0;
  int64_t expanded = 0;
  for (int i = 0, l, r; i < n; i++) {
    cin >> l >> r;
    if (!cin || l < 512 || r > p.n || l >= r || r - l > 63)
      throw runtime_error("window");
    Window w(p, c, mem, l, r);
    if (w.cutoff <= 0)
      continue;
    ++tried;
    w.run();
    expanded += w.expanded;
    truncated += mem.full();
    if (w.accepted >= 0)
      w.emit(found++);
  }
  cerr << tried << " " << expanded << " " << truncated << " " << found << "\n";
}
