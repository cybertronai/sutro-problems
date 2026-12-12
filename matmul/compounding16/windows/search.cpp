// Short-trace synthesis for a classical matrix product. A state records pending
// products and copy obligations, mobile input replicas, and the tier multiset
// of each partial sum. Two histories can therefore share their optimal
// continuation.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace std;
#ifdef SUTRO_WIDE
using Mask = uint64_t;
#else
using Mask = uint32_t;
#endif
using Byte = uint8_t;
constexpr int MAXT = 32, NA = sizeof(Mask) * 8, NP = NA;
const bool original_bound =
    std::getenv("SUTRO_WINDOW_ORIGINAL_BOUND") != nullptr;
// Optional frontier policy, useful for wider windows. These are restrictions
// on the search family. A failed bounded search is never a proof.
struct Policy {
  int frontier = 0, eager = 0, weight = 0, stage = 0, span = 0, beam = 0,
      guide = 0, pressure = 0, block = 0, fixed = 0, flank = 0, cross = 0,
      forest = 0, slots = 0, speed = 0, incoming = 0, spare = 0, exchange = 0,
      entry = 0, lift = 0, toll = 0, boundary = 0, reach = 0;
};
int card(Mask x) { return __builtin_popcountll(x); }
int bit(Mask x) { return __builtin_ctzll(x); }

struct Value {
  int op, a, b, tier, root = -1, death = -1;
};
struct Program {
  int n = 0;
  vector<Value> values;
  vector<int> sink;
  vector<vector<int>> reads;
  vector<array<int, MAXT>> available;
  vector<array<int, MAXT>> last_full, next_full;
  void map_slack() {
    last_full.resize(n + 1);
    next_full.resize(n + 1);
    for (int k = 1; k < MAXT; ++k) {
      int prev = -1;
      for (int t = 0; t <= n; ++t) {
        if (!available[t][k])
          prev = t;
        last_full[t][k] = prev;
      }
      int next = n + 1;
      for (int t = n; t >= 0; --t) {
        if (!available[t][k])
          next = t;
        next_full[t][k] = next;
      }
    }
  }
  explicit Program(const int *packed = nullptr) {
    auto read = [&]() {
      if (packed)
        return *packed++;
      int value;
      if (!(cin >> value))
        throw runtime_error("invalid input packet");
      return value;
    };
    n = read();
    if (n < 512)
      throw runtime_error("missing matrix inputs");
    values.resize(n);
    reads.resize(n);
    array<int, MAXT> free{};
    for (int k = 1; k < MAXT; ++k)
      free[k] = 2 * k - 1;
    for (int i = 0; i < n; ++i) {
      Value &v = values[i];
      v.op = read();
      v.a = read();
      v.b = read();
      v.tier = read();
      if (v.tier < 1 || v.tier >= MAXT)
        throw runtime_error("tier out of range");
      if (i < 512)
        v.root = i;
      else if (v.op == 0) {
        v.root = values.at(v.a).root;
        // A unary arithmetic copy has the same output identity and
        // single-use requirement as its predecessor.
      } else if (v.op == 1) {
        if (values.at(v.a).root < 0 || values.at(v.b).root < 0)
          throw runtime_error("non-classical multiplication");
      } else if (v.op == 2) {
        if (values.at(v.a).root >= 0 || values.at(v.b).root >= 0)
          throw runtime_error("non-classical addition");
      } else
        throw runtime_error("unrecognized operation");
      for (int x : {v.a, v.b})
        if (x >= 0) {
          if (x >= i || (values[x].root < 0 && values[x].death >= 0))
            throw runtime_error("trace requires single-use arithmetic values");
          values[x].death = i;
          reads[x].push_back(i);
        }
    }
    for (int j = 0, x; j < 256; ++j) {
      x = read();
      if (values.at(x).death >= 0 || values[x].root >= 0)
        throw runtime_error("invalid output identity");
      values[x].death = n;
    }
    sink.assign(n, -1);
    for (int i = n - 1; i >= 512; --i)
      if (values[i].root < 0)
        sink[i] = values[i].death == n ? i : sink.at(values[i].death);
    available.assign(n + 1, array<int, MAXT>{});
    for (int i = 0; i < n; ++i) {
      Value v = values[i];
      if (v.death <= i)
        throw runtime_error("dead value");
      --available[i + 1][v.tier];
      if (v.death < n)
        ++available[v.death + 1][v.tier];
    }
    for (auto &row : available) {
      for (int k = 1; k < MAXT; k++)
        row[k] = (free[k] += row[k]);
    }
  }
};

struct Raw {
  int id, through = -1, mobile = -1;
  Mask requests = 0, writes = 0, left = 0;
  int unit = 0;
};
struct Product {
  int x, y, group, id;
};
struct End {
  int x, tier, id;
};
struct Group {
  int terminal, tier, lo, size = 0;
  Mask products = 0;
  vector<int> inputs;
  int unit = 0;
  Mask targets = 0;
};
struct State {
  Mask mul = 0, copy = 0;
  uint64_t targets = 0;
  Byte raw[NA]{}, part[NP]{};
  bool operator==(const State &b) const {
    return memcmp(this, &b, sizeof(State)) == 0;
  }
  uint64_t hash() const {
#if defined(__x86_64__) && defined(__SSE4_2__) &&                              \
    (defined(__GNUC__) || defined(__clang__))
    // Independent CRC streams avoid one long dependency chain across all
    // tier arrays. A bucket hit is always checked by full state equality.
    constexpr size_t n = sizeof(State) / sizeof(uint64_t);
    uint64_t words[n];
    memcpy(words, this, sizeof(words));
    uint64_t a = 0, b = 0, c = 0;
    size_t i = 0;
    for (; i + 2 < n; i += 3) {
      a = __builtin_ia32_crc32di(a, words[i]);
      b = __builtin_ia32_crc32di(b, words[i + 1]);
      c = __builtin_ia32_crc32di(c, words[i + 2]);
    }
    for (; i < n; ++i)
      a = __builtin_ia32_crc32di(a, words[i]);
    return (a * 0x9e3779b97f4a7c15ull) ^ (b * 0xbf58476d1ce4e5b9ull) ^
           (c * 0x94d049bb133111ebull);
#else
    uint64_t f = 0;
    for (size_t t = 0; t < sizeof(State); t += 8) {
      uint64_t x;
      memcpy(&x, reinterpret_cast<const char *>(this) + t, 8);
      x *= 0x9e3779b97f4a7c15ull;
      f = (f ^ (x >> 27) ^ x) * 0xbf58476d1ce4e5b9ull;
    }
    return f ^ (f >> 38);
#endif
  }
};
static_assert(sizeof(State) % 8 == 0);
enum Type : Byte { Start, Mul, Add, Write, Stage, Drop, Bridge };
struct Move {
  Type type;
  Byte id, u, v, tier, outlet = 255;
  Byte changed = 0;
};
struct Node {
  State state;
  int parent;
  int cost, bound, depth;
  Move move;
  int reserved = 0;
  int slot = -1;
};
struct Pending {
  int bound, rem, tie, idx;
  bool operator<(const Pending &b) const {
    return tie_fields() > b.tie_fields();
  }
  tuple<int, int, int> tie_fields() const { return {bound, rem, tie}; }
};
struct Params {
  int budget, extra, scratch, jitter, salt;
  Policy policy;
};

struct InputSummary {
  Mask left = 0, right = 0, capped = 0;
  int16_t base = 0, raised = 0, locked = 0;
};
struct FixedSummary {
  Mask scarce = 0;
  int16_t known = 0, unknown = 0, high = 0;
  int8_t needed = 0, locked = 0;
};
// Optional integer-priority queue. A linked stack for each priority
// replaces the heap on runs where tie-breaking by recency is acceptable.
struct Bins {
  vector<int> first, next, touched;
  int low = 0, count = 0;
  void reset() {
    for (int i : touched)
      first[i] = -1;
    touched.clear();
    next.clear();
    count = 0;
  }
  void put(int key, int index) {
    if (key >= int(first.size()))
      first.resize(max(2 * int(first.size()), key + 1024), -1);
    if (!count || key < low)
      low = key;
    if (first[key] < 0)
      touched.push_back(key);
    assert(index == int(next.size()));
    next.push_back(first[key]);
    first[key] = index;
    count++;
  }
  int pop() {
    if (!count)
      return -1;
    while (first[low] < 0)
      ++low;
    int i = first[low];
    first[low] = next[i];
    count--;
    return i;
  }
};
struct Memory {
  vector<Node> nodes;
  vector<FixedSummary> summaries;
  vector<InputSummary> charges;
  Bins bins;
  vector<int> table, ages;
  int generation = 0;
  vector<Pending> heap;
  Memory(int max_nodes) {
    size_t size = 4096;
    while (size < max_nodes * 3u)
      size *= 2;
    table.resize(size);
    ages.resize(size);
    nodes.reserve(max_nodes + 512);
    heap.reserve(max_nodes + 512);
    summaries.reserve(max_nodes + 512);
    charges.reserve(max_nodes + 512);
    bins.next.reserve(max_nodes + 512);
  }
  void reset() {
    nodes.clear();
    summaries.clear();
    charges.clear();
    bins.reset();
    heap.clear();
    generation++;
  }
  int slot(const State &s) {
    size_t mask = table.size() - 1;
    int idx = s.hash() & mask;
    while (ages[idx] == generation && !(nodes[table[idx]].state == s))
      idx = (idx + 1) & mask;
    return idx;
  }
};

// With the original copy graph fixed, a single pending bit per copy
// determines availability. Products may move and reduce in a new order,
// and the entire input bill is constant. Each alias can then be released
// immediately before the destination of its last read is allocated.
struct Alias {
  int id, tier;
  bool exit;
  Mask producer = 0, mul = 0, copy = 0;
  bool needed(const State &s) const {
    return exit || (s.mul & mul) || (s.copy & copy);
  }
  int release(const State &s) const { return needed(s) ? 0 : tier; }
};
struct Segment {
  const Program &P;
  const vector<Value> &V;
  int l, r;
  vector<Raw> raw;
  vector<Product> products;
  vector<End> ends;
  vector<Group> groups;
  Mask broadcasts = 0, bundles = 0, tails = 0, pairs[128]{};
  int kpair[NP]{};
  vector<Alias> aliases;
  int copy_src[NP]{}, lhs[NP]{}, rhs[NP]{};
  Mask tier_one_products = 0, tier_one_end = 0;
  int fixed_cost = 0;
  bool incremental = false;
  vector<Mask> possible_releases;
  Mask locked_raw = 0, locked_copy = 0;
  bool all_fixed = false;
  bool pinned(int x) const { return (locked_raw >> x) & 1; }
  // Estimate the cost opportunity per original input independently. Some
  // modes allow the placement of only those aliases to change, keeping the
  // other copy dependencies exact but still permitting arbitrary retiming.
  void select_inputs() {
    int spend[NA]{};
    for (int i = l; i < r; ++i)
      for (int j : {V[i].a, V[i].b})
        if (j >= 0 && V[j].root >= 0)
          spend[ids[V[j].root]] += tier(j);
    all_fixed = true;
    int winner = -1, largest = -1;
    for (int i = 0; i < (int)raw.size(); ++i) {
      auto &a = raw[i];
      int c = min(tier(a.mobile), tier(a.through)), next = c;
      int n = card(a.requests), q = 0;
      for (Mask t = a.writes; t; t &= t - 1) {
        const auto &e = ends[bit(t)];
        if (V[e.id].death >= r) {
          ++q;
          next = min(next, e.tier);
        }
      }
      int slack = spend[i] - min(c + (n + q - 1) * next, c + n + q);
      bool lock = true;
      switch (cfg.policy.fixed) {
      case 3:
        lock = slack == 0;
        break;
      case 4:
        lock = a.id < 256;
        break;
      case 5:
        lock = a.id >= 256;
        break;
      case 6: {
        int key = slack * 100 + int(rng() % 100);
        if (n + q > 1 && key > largest)
          winner = i, largest = key;
        break;
      }
      case 7:
        lock = n + q < 3;
        break;
      case 8:
        lock = n == 1 && q == 1 && c >= 5;
        break;
      case 9:
        lock = slack == 0 || n + q < 3;
        break;
      default:
        break;
      }
      if (lock)
        locked_raw |= Mask(1) << i;
      else
        all_fixed = false;
    }
    if (winner >= 0) {
      all_fixed = false;
      locked_raw &= ~(Mask(1) << winner);
    }
    for (int i = 0; i < (int)raw.size(); ++i) {
      raw[i].writes = 0;
      if (pinned(i))
        initial.raw[i] = 0;
    }
    initial.copy = 0;
    int count = 0;
    for (auto e : ends) {
      if (!pinned(e.x) && V[e.id].death < r)
        continue;
      Mask b = Mask(1) << count;
      if (pinned(e.x))
        locked_copy |= b;
      raw[e.x].writes |= b;
      initial.copy |= b;
      ends[count++] = e;
    }
    ends.resize(count);
  }
  void capture_inputs() {
    auto bind = [&](int id) {
      for (int i = 0; i < (int)aliases.size(); ++i)
        if (aliases[i].id == id)
          return i;
      aliases.push_back({id, tier(id), V[id].death >= r});
      return int(aliases.size()) - 1;
    };
    for (int i = 0; i < (int)ends.size(); ++i) {
      const auto &p = ends[i];
      if (!pinned(p.x))
        continue;
      int src = copy_src[i] = bind(V[p.id].a), dest = bind(p.id);
      aliases[src].copy |= Mask(1) << i;
      aliases[dest].producer = Mask(1) << i;
      if (p.tier == 1 && aliases[dest].exit)
        tier_one_end |= Mask(1) << i;
      fixed_cost += aliases[src].tier;
    }
    for (int i = 0; i < (int)products.size(); ++i) {
      const auto &v = V[products[i].id];
      auto input = [&](int x, int id) {
        if (!pinned(x))
          return -1;
        int a = bind(id);
        aliases[a].mul |= Mask(1) << i;
        if (aliases[a].tier == 1)
          tier_one_products |= Mask(1) << i;
        fixed_cost += aliases[a].tier;
        return a;
      };
      lhs[i] = input(products[i].x, v.a);
      rhs[i] = input(products[i].y, v.b);
    }
  }
  // Two editable flanks can exchange operations across an untouched
  // sequence of tiered reads and writes. The middle executes atomically
  // in the queue, with each read and capacity transition checked here.
  struct Middle {
    Mask mul = 0, copy = 0, pred = 0;
    Mask left_mul = 0, left_copy = 0, right_mul = 0, right_copy = 0;
    int charge = 0;
    int sums[NP]{}, fees[NP]{}, incoming[NP]{};
    vector<int> group;
    vector<Move> ops;
    bool pending(const State &s) const {
      return (mul & s.mul) || (copy & s.copy);
    }
  } middle;
  bool prepare_middle() {
    int a = l + cfg.policy.flank, b = r - cfg.policy.flank;
    if (b <= a)
      return false;
    auto &m = middle;
    m.ops.resize(b - a);
    for (int i = 0; i < (int)ends.size(); ++i) {
      auto &e = ends[i];
      if (e.id < a)
        m.left_copy |= Mask(1) << i;
      else if (e.id >= b)
        m.right_copy |= Mask(1) << i;
      else {
        m.copy |= Mask(1) << i;
        m.pred |= aliases[copy_src[i]].producer;
        m.ops[e.id - a] = {Write, Byte(i), 0, 0, Byte(e.tier)};
      }
    }
    for (int i = 0; i < (int)products.size(); ++i) {
      auto &p = products[i];
      if (p.id < a)
        m.left_mul |= Mask(1) << i;
      else if (p.id >= b)
        m.right_mul |= Mask(1) << i;
      else {
        m.mul |= Mask(1) << i;
        m.pred |= aliases[lhs[i]].producer | aliases[rhs[i]].producer;
        m.ops[p.id - a] = {Mul, Byte(i), 0, 0, Byte(tier(p.id))};
      }
    }
    m.pred &= ~m.copy;
    for (int i = a; i < b; ++i) {
      auto &v = V[i];
      if (v.op != 2)
        continue;
      int g = m.group[i - l];
      m.sums[g]++;
      m.incoming[g] += (v.a < a) + (v.b < a);
      m.fees[g] += tier(v.a) + tier(v.b);
      m.charge += tier(v.a) + tier(v.b);
      m.ops[i - a] = {Add, Byte(g), Byte(tier(v.a)), Byte(tier(v.b)),
                      Byte(v.tier)};
    }
    return m.copy || m.mul;
  }
  bool pass_middle(State &u, array<int, MAXT> free, int start,
                   vector<int> *trace = nullptr) {
    if (u.copy & middle.pred)
      return false;
    for (int i = 0; i < (int)groups.size(); ++i) {
      int n = middle.incoming[i];
      if (n && !u.part[groups[i].lo + n - 1])
        return false;
    }
    int prev = start;
    for (auto mv : middle.ops) {
      int gi = -1;
      if (mv.type == Write) {
        u.copy ^= Mask(1) << mv.id;
        ++free[aliases[copy_src[mv.id]].release(u)];
      } else if (mv.type == Mul) {
        u.mul ^= Mask(1) << mv.id;
        ++free[aliases[lhs[mv.id]].release(u)];
        ++free[aliases[rhs[mv.id]].release(u)];
        gi = products[mv.id].group;
      } else {
        gi = mv.id;
        const auto &g = groups[gi];
        auto first = u.part + g.lo, end = first + g.size;
        for (auto k : {mv.u, mv.v}) {
          auto it = find(first, end, k);
          if (it == end)
            return false;
          move(it + 1, end, it);
          end[-1] = 0;
          ++free[k];
        }
      }
      if (--free[mv.tier] < 0)
        return false;
      if (gi >= 0) {
        const auto &g = groups[gi];
        auto first = u.part + g.lo, end = first + g.size;
        if (!*first && !(g.products & u.mul)) {
          if (mv.tier != g.tier)
            return false;
        } else {
          auto empty = find(first, end, 0);
          if (empty == end)
            return false;
          auto put = lower_bound(first, empty, mv.tier);
          move_backward(put, empty, empty + 1);
          *put = mv.tier;
        }
      }
      if (trace) {
        int now = mem.nodes.size();
        mem.nodes.push_back({u, prev, 0, 0, 0, mv});
        trace->push_back(now);
        prev = now;
      }
    }
    return true;
  }
  // If two terminal partials later flow to the same output through plain
  // addition, their combined multiset of products is the required invariant.
  // Choose which partial to finish and which leaves to assign to each.
  struct Target {
    int id, tier;
  };
  vector<Target> targets;
  Mask one_target = 0;
  // Outgoing arithmetic terms each have one later read. Their tier
  // multiset therefore fixes the total outside bill. Match each term
  // to a tier that can hold it until its particular external read.
  Mask assignable = 0, candidates[NP]{}, later[NP]{};
  int exterior_fee = 0;
  vector<int> deadlines, factors;
  int write_job[NP]{}, write_id[NP]{}, weight[NP]{}, cheapest[NP]{};
  Mask reserve_write = 0;
  // Arithmetic jobs have one later read. The job for an outgoing copy
  // pays its tier for each exterior use. Unused bytes after the input
  // vector remember the chosen tiers of those new permanent replicas.
  int identity(int j) const {
    return j < int(groups.size()) ? groups[j].terminal : ends[write_id[j]].id;
  }
  int write_pos(int j) const { return NA - 1 - (j - int(groups.size())); }
  int copy_tier(const State &s, int id) const {
    if (!(reserve_write & (Mask(1) << id)))
      return ends[id].tier;
    int j = write_job[id];
    return (s.copy & (Mask(1) << id)) ? cheapest[j] : s.raw[write_pos(j)];
  }
  // Match longer-lived jobs first. Every shorter-lived job can use all
  // slots available to a longer-lived one. A cheapest feasible choice
  // therefore preserves a minimum-cost matching by exchange.
  // Split weights into unit layers and relax agreement on slot choices
  // across layers. This gives a lower estimate for multi-read aliases.
  // The actual terminal move pays for all later uses in one chosen tier.
  int minimum_fee(const State &s) const {
    int fee = 0, prev = 0;
    for (int level : factors) {
      Mask vacancies = s.targets;
      for (int id : deadlines) {
        if (weight[id] < level)
          continue;
        if (id < int(groups.size())) {
          const auto &g = groups[id];
          if (!s.part[g.lo] && !(s.mul & g.products))
            continue;
        } else if (!(s.copy & (Mask(1) << write_id[id])))
          continue;
        Mask choices = vacancies & candidates[id];
        if (!choices)
          return 1000000;
        int winner = bit(choices);
        for (Mask t = choices & (choices - 1); t; t &= t - 1)
          if (targets[bit(t)].tier < targets[winner].tier)
            winner = bit(t);
        fee += targets[winner].tier * (level - prev);
        vacancies ^= Mask(1) << winner;
      }
      prev = level;
    }
    return fee;
  }
  bool plan_slots() {
    struct Vacancy {
      int tier, until;
    };
    vector<Vacancy> vacancies;
    int jobs = groups.size();
    fill(begin(weight), end(weight), 1);
    fill(begin(cheapest), end(cheapest), 99);
    if (cfg.policy.exchange) {
      for (Mask t = initial.copy & ~locked_copy; t; t &= t - 1) {
        int id = bit(t);
        const auto &v = ends[id];
        if (v.tier > cfg.policy.slots || jobs >= NP ||
            write_pos(jobs) < int(raw.size()))
          continue;
        const auto &refs = P.reads[v.id];
        int degree = refs.end() - lower_bound(refs.begin(), refs.end(), r);
        if (!degree || (cfg.policy.exchange == 1 && degree > 1) ||
            (cfg.policy.exchange == 3 && degree == 1))
          continue;
        reserve_write |= Mask(1) << id;
        write_job[id] = jobs;
        write_id[jobs] = id;
        weight[jobs++] = degree;
      }
    }
    int space = NP - jobs;
    int earliest = P.n;
    if (cfg.policy.spare) {
      for (int i = 0; i < jobs; ++i) {
        int v = identity(i);
        if (tier(v) <= cfg.policy.slots) {
          deadlines.push_back(i);
          factors.push_back(weight[i]);
          earliest = min(earliest, V[v].death);
          exterior_fee += weight[i] * tier(v);
        }
      }
      sort(factors.begin(), factors.end());
      factors.erase(unique(factors.begin(), factors.end()), factors.end());
      sort(deadlines.begin(), deadlines.end(), [&](int a, int b) {
        return V[identity(a)].death > V[identity(b)].death;
      });
      if (deadlines.empty())
        return false;
    }
    for (int k = 1; k <= cfg.policy.slots; ++k) {
      vector<int> ends;
      for (int gi = 0; gi < jobs; ++gi) {
        int v = identity(gi);
        if (tier(v) != k)
          continue;
        assignable |= Mask(1) << gi;
        ends.push_back(V[v].death);
      }
      int additional = min({cfg.policy.spare, space, slack(r, k)});
      if (ends.empty() && !additional)
        continue;
      sort(ends.begin(), ends.end());
      int count = int(ends.size()) + additional, cursor = 0;
      int before = vacancies.size();
      // Slot j expires immediately before the first cut at which the
      // tier could no longer hold j of these live values together.
      for (int t = r; count && t <= P.n; ++t) {
        while (cursor < (int)ends.size() && ends[cursor] < t)
          ++cursor;
        int available = slack(t, k) + int(ends.size()) - cursor;
        while (count > available) {
          if (!cfg.policy.spare || t - 1 >= earliest)
            vacancies.push_back({k, t - 1});
          --count;
        }
      }
      while (count-- > 0)
        vacancies.push_back({k, P.n});
      space -= int(vacancies.size()) - before - int(ends.size());
    }
    sort(vacancies.begin(), vacancies.end(), [](auto a, auto b) {
      return tie(a.until, a.tier) < tie(b.until, b.tier);
    });
    for (int i = 0; i < (int)vacancies.size(); ++i) {
      const auto &v = vacancies[i];
      targets.push_back({-1, v.tier});
      initial.targets |= Mask(1) << i;
      if (v.tier == 1)
        one_target |= Mask(1) << i;
    }
    bool multiple = false;
    for (Mask t = assignable; t; t &= t - 1) {
      int gi = bit(t), deadline = V[identity(gi)].death;
      for (int i = 0; i < (int)vacancies.size(); ++i)
        if (vacancies[i].until >= deadline) {
          candidates[gi] |= Mask(1) << i;
          cheapest[gi] = min(cheapest[gi], vacancies[i].tier);
          multiple |= vacancies[i].tier != tier(identity(gi));
        }
      for (Mask u = assignable; u; u &= u - 1)
        if (V[identity(bit(u))].death >= deadline)
          later[gi] |= Mask(1) << bit(u);
    }
    return multiple;
  }
  bool matchable(Mask remaining, Mask vacancies) const {
    // All acceptable slot sets are nested by lifetime. Hall's condition
    // needs just one test per remaining lifetime.
    for (Mask t = remaining; t; t &= t - 1) {
      int i = bit(t);
      if (card(remaining & later[i]) > card(vacancies & candidates[i]))
        return false;
    }
    return true;
  }
  bool merge_partials() {
    vector<Group> merged;
    auto attach = [&](Group &g, const Group &v) {
      Mask b = Mask(1) << targets.size();
      targets.push_back({v.terminal, v.tier});
      g.targets |= b;
      initial.targets |= b;
      if (v.tier == 1)
        one_target |= b;
    };
    for (auto &g : groups) {
      int id = P.sink[g.terminal];
      auto same = find_if(merged.begin(), merged.end(), [&](const auto &v) {
        return P.sink[v.terminal] == id;
      });
      if (same == merged.end()) {
        merged.push_back(move(g));
        continue;
      }
      auto &v = *same;
      if (!v.targets)
        attach(v, v);
      attach(v, g);
      v.inputs.insert(v.inputs.end(), g.inputs.begin(), g.inputs.end());
      v.products |= g.products;
      v.size += g.size;
      v.unit = max(v.unit, g.unit);
    }
    groups.swap(merged);
    fill(begin(initial.part), end(initial.part), 0);
    int m = 0;
    for (int i = 0; i < (int)groups.size(); ++i) {
      auto &g = groups[i];
      g.lo = m;
      sort(g.inputs.begin(), g.inputs.end(),
           [&](int a, int b) { return tier(a) < tier(b); });
      for (int j = 0; j < (int)g.inputs.size(); ++j)
        initial.part[m + j] = tier(g.inputs[j]);
      m += g.size;
      for (Mask t = g.products; t; t &= t - 1)
        products[bit(t)].group = i;
    }
    return cfg.policy.forest == 2 || !targets.empty();
  }
  int need_targets(const Group &g, const State &s) const {
    return g.targets ? card(g.targets & s.targets) : 1;
  }
  // For incoming arithmetic terms the corresponding exterior problem
  // runs backward. Enumerate tier assignments in order of definition,
  // always taking the least flexible feasible slot of the chosen tier.
  struct Reprice {
    int id, pos, tier;
  };
  vector<vector<Reprice>> alternatives;
  int prior_fee = 0, earlier_reads[NA]{};
  // Include incoming input aliases that die in the window. Their earlier
  // reads have already happened, so repricing one also changes the cost of
  // that prefix. An alternative stores raw positions starting at NP and
  // arithmetic positions below NP.
  void plan_incoming() {
    struct Demand {
      int id, pos;
    };
    struct Vacant {
      int start, tier;
    };
    vector<Demand> inputs;
    vector<Vacant> slots;
    for (const auto &g : groups)
      for (int j = 0; j < int(g.inputs.size()); ++j) {
        int id = g.inputs[j];
        if (tier(id) <= cfg.policy.incoming)
          inputs.push_back({id, g.lo + j});
      }
    if (cfg.policy.entry) {
      for (int i = 0; i < int(raw.size()) && int(inputs.size()) < NP; ++i) {
        const auto &a = raw[i];
        if (pinned(i) || a.mobile < 0 || tier(a.mobile) > cfg.policy.incoming)
          continue;
        const auto &refs = P.reads[a.mobile];
        int degree = lower_bound(refs.begin(), refs.end(), l) - refs.begin();
        if ((cfg.policy.entry == 1 && degree) ||
            (cfg.policy.entry == 3 && !degree))
          continue;
        earlier_reads[i] = degree;
        prior_fee += degree * tier(a.mobile);
        inputs.push_back({a.mobile, NP + i});
      }
    }
    if (inputs.empty() || (inputs.size() < 2 && !cfg.policy.spare))
      return;
    int space = NP - int(inputs.size());
    sort(inputs.begin(), inputs.end(),
         [](auto a, auto b) { return a.id < b.id; });
    for (int k = 1; k <= cfg.policy.incoming; ++k) {
      vector<int> starts;
      for (auto v : inputs)
        if (tier(v.id) == k)
          starts.push_back(v.id + 1);
      int additional = min({cfg.policy.spare, space, slack(l, k)});
      if (starts.empty() && !additional)
        continue;
      int live = starts.size(), count = live + additional;
      int before = slots.size();
      for (int t = l; count && t >= inputs.front().id + 1; --t) {
        while (live && starts[live - 1] > t)
          --live;
        int available = slack(t, k) + live;
        while (count > available) {
          if (t <= inputs.back().id)
            slots.push_back({t + 1, k});
          --count;
        }
      }
      while (count-- > 0)
        slots.push_back({0, k});
      space -= int(slots.size()) - before - int(starts.size());
    }
    sort(slots.begin(), slots.end(), [](auto a, auto b) {
      return tie(a.start, a.tier) > tie(b.start, b.tier);
    });
    vector<Reprice> changes;
    auto visit = [&](auto &self, int i, Mask used) -> void {
      if (i == int(inputs.size())) {
        if (!changes.empty())
          alternatives.push_back(changes);
        return;
      }
      if (alternatives.size() >= 128)
        return;
      const auto &v = inputs[i];
      uint32_t tried = 0;
      for (int pass = cfg.policy.entry ? 0 : 1; pass < 2; ++pass)
        for (int j = 0; j < int(slots.size()); ++j) {
          Mask m = Mask(1) << j;
          const auto &z = slots[j];
          if ((used & m) || z.start > v.id + 1 || (tried & (1u << z.tier)))
            continue;
          bool change = tier(v.id) != z.tier;
          if (cfg.policy.entry && change != bool(pass))
            continue;
          tried |= 1u << z.tier;
          if (change)
            changes.push_back({v.id, v.pos, z.tier});
          self(self, i + 1, used | m);
          if (change)
            changes.pop_back();
        }
    };
    visit(visit, 0, 0);
  }
  State initial{};
  array<int, MAXT> capacity;
  array<int, 512> ids;
  int original = 0;
  bool supported = false;
  mt19937 rng;
  Memory &mem;
  Params cfg;
  int expansions = 0, best, chosen = -1;
  int level[512]{};

  int moved = -1, new_tier = 0;
  int tier(int x) const {
    return x < 0 ? 99 : (x == moved ? new_tier : V[x].tier);
  }
  int slack(int t, int k) const {
    int available = P.available[t][k];
    if (moved >= 0 && t > moved && t <= V[moved].death)
      available += (k == V[moved].tier) - (k == new_tier);
    return available;
  }
  // Reprice a value spanning both boundaries. The replacement tier must
  // have room from the value's birth through the window entrance and
  // again from the exit to its last read. A conflict confined to the
  // open interior can be repaired while synthesizing the new schedule.
  bool plan_lift() {
    int best_key = 1000000000, degree = 0;
    for (int i = 0; i < l; ++i) {
      const auto &v = V[i];
      if (v.death < r || v.tier > max(8, cfg.policy.slots))
        continue;
      for (int k = max(1, v.tier - cfg.policy.lift);
           k <= min(MAXT - 1, v.tier + cfg.policy.lift); ++k) {
        if (k == v.tier || P.last_full[l][k] > i ||
            P.next_full[r][k] <= v.death)
          continue;
        if (P.next_full[l][k] >= r && k > v.tier && v.tier > 4)
          continue;
        const auto &refs = P.reads[i];
        int out = (lower_bound(refs.begin(), refs.end(), l) - refs.begin()) +
                  (refs.end() - lower_bound(refs.begin(), refs.end(), r)) +
                  (v.death == P.n);
        int delta = (k - v.tier) * out;
        if (delta > cfg.policy.toll)
          continue;
        int key = 10000 * delta + int(rng() % 10000);
        if (key < best_key) {
          moved = i;
          new_tier = k;
          best_key = key;
          degree = out;
        }
      }
    }
    if (moved < 0)
      return false;
    ++capacity[V[moved].tier];
    --capacity[new_tier];
    prior_fee += V[moved].tier * degree;
    fixed_cost += new_tier * degree;
    return true;
  }
  int owner(int x) {
    int root = V[x].root;
    if (root < 0)
      throw runtime_error("non-input leaf");
    if (ids[root] < 0) {
      if (raw.size() >= NA)
        throw length_error("too many inputs");
      ids[root] = raw.size();
      raw.push_back({root});
    }
    return ids[root];
  }
  void walk(int v, int gi) {
    Group &g = groups[gi];
    if (cfg.policy.flank && v >= l)
      middle.group[v - l] = gi;
    if (v >= l && v != g.terminal)
      g.unit += tier(v);
    if (v < l) {
      g.inputs.push_back(v);
      ++g.size;
    } else if (V[v].op == 1) {
      int x = owner(V[v].a), y = owner(V[v].b);
      if (products.size() >= NP)
        throw length_error("too many products");
      Mask b = Mask(1) << products.size();
      products.push_back({x, y, gi, v});
      g.products |= b;
      ++g.size;
      raw[x].requests |= b;
      raw[x].left |= b;
      raw[y].requests |= b;
      initial.mul |= b;
    } else {
      if (V[v].op != 2)
        throw runtime_error("non-addition");
      walk(V[v].a, gi);
      walk(V[v].b, gi);
    }
  }
  Segment(const Program &prog, int lo, int hi, Memory &memory, Params params)
      : P(prog), V(prog.values), l(lo), r(hi),
        rng(params.salt + lo * 1877u + hi * 3169u), mem(memory), cfg(params) {
    mem.reset();
    // Cross-boundary arithmetic transfers act like any other partial.
    // The Rust fragment solver handles windows containing the transfer
    // itself. This local queue has no unary action for an arithmetic sum.
    for (int i = l; i < r; ++i)
      if (V[i].op == 0 && V[i].root < 0)
        return;
    capacity = P.available[l];
    if (cfg.policy.lift && !plan_lift())
      return;
    if (cfg.policy.flank)
      middle.group.resize(r - l);
    ids.fill(-1);
    try {
      int m = 0;
      for (int i = l; i < r; ++i) {
        const auto &v = V[i];
        original += V[v.a].tier + (v.b < 0 ? 0 : V[v.b].tier);
        if (v.death >= r || (cfg.policy.fixed && v.op == 0)) {
          if (v.op == 0) {
            int x = owner(i);
            if (ends.size() >= NP)
              return;
            Mask b = Mask(1) << ends.size();
            raw[x].writes |= b;
            initial.copy |= b;
            ends.push_back({x, v.tier, i});
          } else {
            int gi = groups.size();
            groups.push_back({i, v.tier, m, 0, 0, {}});
            walk(i, gi);
            Group &g = groups.back();
            if (m + g.size > NP)
              return;
            sort(g.inputs.begin(), g.inputs.end(),
                 [&](int a, int b) { return tier(a) < tier(b); });
            for (size_t j = 0; j < g.inputs.size(); j++)
              initial.part[m + j] = tier(g.inputs[j]);
            int internal = g.size + card(g.products) - 2;
            if (internal > 0)
              g.unit = 100 * g.unit / internal;
            m += g.size;
          }
        }
      }
    } catch (const length_error &) {
      return;
    }
    for (int i = 0; i < l; ++i) {
      const auto &v = V[i];
      if (v.death < l)
        continue;
      if (v.death < r)
        ++capacity[v.tier];
      if (v.root < 0 || ids[v.root] < 0)
        continue;
      int x = ids[v.root];
      auto &a = raw[x];
      if (v.death >= r) {
        if (tier(a.through) > tier(i))
          a.through = i;
      } else if (tier(a.mobile) > v.tier)
        a.mobile = i;
    }
    for (size_t x = 0; x < raw.size(); ++x) {
      auto &a = raw[x];
      if (tier(a.mobile) < tier(a.through))
        initial.raw[x] = tier(a.mobile);
      else if (a.through < 0)
        throw runtime_error("missing raw");
    }
    if (cfg.policy.fixed) {
      select_inputs();
      capture_inputs();
    }
    if (cfg.policy.guide && !all_fixed) {
      // Split the parent's input costs into the unavoidable initial read
      // and the average charge per additional use, including any staging.
      for (int i = l; i < r; ++i) {
        for (int j : {V[i].a, V[i].b})
          if (j >= 0 && V[j].root >= 0)
            raw.at(ids[V[j].root]).unit += tier(j);
      }
      for (auto &a : raw) {
        int uses = card(a.requests) + card(a.writes);
        int start = min(tier(a.mobile), tier(a.through));
        a.unit = uses <= 1 ? 0 : 100 * (a.unit - start) / (uses - 1);
      }
    }
    if (cfg.policy.block) {
      for (int i = 0; i < (int)products.size(); ++i) {
        const auto &p = products[i];
        const auto &a = raw[p.x], &b = raw[p.y];
        if (a.id >= 256 || b.id < 256)
          throw runtime_error("broadcast mode requires A then B");
        int idx = ((b.id - 256) / 32) * 16 + (b.id % 16);
        kpair[i] = idx;
        pairs[idx] |= Mask(1) << i;
        if (tier(V[p.id].b) == 1 && card(b.requests) > 1)
          broadcasts |= Mask(1) << p.y;
        if (card(a.requests) == 1 && card(a.writes) == 1 &&
            ends[bit(a.writes)].tier >= 3 && price(initial, p.x) >= 5) {
          bundles |= Mask(1) << p.x;
          tails |= Mask(1) << i;
        }
      }
    }
    if (cfg.policy.forest && !merge_partials())
      return;
    if (cfg.policy.incoming)
      plan_incoming();
    bool can_move = cfg.policy.slots && plan_slots();
    if ((cfg.policy.slots || cfg.policy.incoming) && alternatives.empty() &&
        !can_move && moved < 0)
      return;
    if (cfg.policy.flank && !prepare_middle())
      return;
    if ((cfg.policy.speed & 4) && !cfg.policy.guide && !cfg.policy.pressure &&
        !cfg.policy.flank && !original_bound) {
      incremental = true;
      for (const auto &a : aliases)
        if (a.tier == 1 && !a.exit && a.mul)
          possible_releases.push_back(a.mul);
    }
    supported = true;
    best = original + exterior_fee + prior_fee + cfg.extra + 1;
  }
  // Only the roots named by the last move can change their solo price.
  // Fully discounted roots have no binding matching capacity. Reconstruct
  // the smaller set of partial discounts on demand.
  struct Solo {
    int base = 0, raised = 0;
    bool locked = false;
  };
  Solo solo(const State &s, int i) const {
    const auto &a = raw[i];
    int n = card(s.mul & a.requests), q = card(s.copy & a.writes);
    if (!n && !q)
      return {};
    int c = min(tier(a.through), s.raw[i] ? int(s.raw[i]) : 99), low = 99;
    bool locked = false;
    for (Mask t = a.writes; t; t &= t - 1) {
      int k = copy_tier(s, bit(t));
      if (s.copy & (Mask(1) << bit(t)))
        low = min(low, k);
      else {
        c = min(c, k);
        locked |= k == 1;
      }
    }
    int next = min(c, low);
    int base = min(c + (n + q - 1) * next, c + n + q);
    int direct = q ? c + (q - 1) * next + n * max(2, next) : n * max(2, c);
    int raised = min(direct, c + 2 * n + q);
    return {base, raised, locked};
  }
  void add_input(InputSummary &h, const State &s, int i, int sign) const {
    const auto &a = raw[i];
    auto z = solo(s, i);
    h.base += sign * z.base;
    h.raised += sign * z.raised;
    h.locked += sign * z.locked;
    if (int gain = z.raised - z.base) {
      Mask t = s.mul & a.requests;
      h.left ^= t & a.left;
      h.right ^= t & ~a.left;
      if (gain < card(t))
        h.capped ^= Mask(1) << i;
    }
  }
  int input_bound(const State &s, int parent, Move m, InputSummary &h) const {
    if (parent < 0) {
      for (int i = 0; i < (int)raw.size(); ++i)
        if (!pinned(i))
          add_input(h, s, i, 1);
    } else {
      h = mem.charges[parent];
      auto change = [&](int i) {
        if (pinned(i))
          return;
        add_input(h, mem.nodes[parent].state, i, -1);
        add_input(h, s, i, 1);
      };
      if (m.type == Mul) {
        change(products[m.id].x);
        change(products[m.id].y);
      } else if (m.type == Write)
        change(ends[m.id].x);
      else if (m.type == Stage || m.type == Drop)
        change(m.id);
    }
    Mask both = h.left & h.right;
    int matching = card(both);
    if (both && h.capped) {
      Byte gain[NA];
      memset(gain, 127, sizeof(gain));
      for (Mask t = h.capped; t; t &= t - 1) {
        int i = bit(t);
        if (both & raw[i].requests) {
          auto z = solo(s, i);
          gain[i] = z.raised - z.base;
        }
      }
      matching = 0;
      for (Mask t = both; t; t &= t - 1) {
        auto &p = products[bit(t)];
        if (gain[p.x] && gain[p.y]) {
          --gain[p.x];
          --gain[p.y];
          ++matching;
        }
      }
    }
    return max(h.base + matching, h.raised - card(s.mul & ~tier_one_products));
  }
  void add_group(FixedSummary &h, const State &s, const Group &g,
                 int sign) const {
    Mask pending = s.mul & g.products;
    int n = card(pending), live = 0, expensive = 0, known = 0;
    for (int j = g.lo; j < g.lo + g.size && s.part[j]; ++j) {
      ++live;
      expensive += s.part[j] > 1;
      known += s.part[j];
    }
    if (!live && !n) {
      h.locked += sign * (!cfg.policy.slots && g.tier == 1);
      return;
    }
    int adds = n + live - need_targets(g, s);
    h.known += sign * known;
    h.unknown += sign * (2 * adds - live);
    h.high += sign * max(0, adds - expensive);
    if (!g.targets && adds && n && live == expensive &&
        !(pending & ~tier_one_products)) {
      h.needed += sign;
      h.scarce ^= pending;
    }
  }
  int incremental_lower(const State &s, int parent, Move m, FixedSummary &h,
                        bool raw_locked) const {
    if (parent < 0) {
      for (const auto &g : groups)
        add_group(h, s, g, 1);
    } else {
      h = mem.summaries[parent];
      if (m.type == Add || m.type == Mul) {
        const auto &g = groups[m.type == Add ? m.id : products[m.id].group];
        add_group(h, mem.nodes[parent].state, g, -1);
        add_group(h, s, g, 1);
      }
    }
    if (raw_locked || h.locked || capacity[1] == 0 ||
        (tier_one_end & ~s.copy) || (one_target & ~s.targets))
      return h.known + 2 * h.unknown;
    int needed = h.needed;
    if (needed)
      for (Mask t : possible_releases)
        needed -= bool(t & h.scarce);
    return h.known + h.unknown + h.high + max(0, needed);
  }
  int fixed_lower(const State &s, int &hint) const {
    bool locked = capacity[1] == 0 || (tier_one_end & ~s.copy) ||
                  (one_target & ~s.targets);
    int known = 0, unknown = 0, high = 0, needed = 0;
    Mask scarce = 0;
    int anchored = 0;
    bool before = middle.pending(s);
    for (const auto &g : groups) {
      int prior = known;
      Mask pending = s.mul & g.products;
      int n = card(pending), live = 0, expensive = 0;
      for (int j = g.lo; j < g.lo + g.size && s.part[j]; ++j) {
        ++live;
        expensive += s.part[j] > 1;
        known += s.part[j];
      }
      if (!live && !n) {
        locked |= !cfg.policy.slots && g.tier == 1;
        continue;
      }
      int adds = n + live - need_targets(g, s);
      int count = 2 * adds - live;
      if (before) {
        int gi = &g - groups.data();
        int extra = adds - middle.sums[gi];
        if (extra < 0)
          return 1000000;
        anchored += max(known - prior + count + max(0, adds - expensive),
                        middle.fees[gi] + 3 * extra);
      }
      unknown += count;
      high += max(0, adds - expensive);
      if (!g.targets && adds && n && live == expensive &&
          !(pending & ~tier_one_products)) {
        // At least one product must write tier one to attain this bound.
        // If each product reads that tier, only the final use of each
        // physical alias can supply such a write.
        needed++;
        scarce |= pending;
      }
      hint += count * g.unit;
    }
    hint += 100 * known;
    if (locked)
      return known + 2 * unknown;
    if (needed)
      for (const auto &a : aliases)
        if (a.tier == 1 && !a.exit && (scarce & a.mul))
          --needed;
    return max(anchored, known + unknown + high + max(0, needed));
  }
  // Input bound evaluates two prices on reads from tier one. With unit
  // surcharge on multiplications we may subtract at most one per product.
  int lower(const State &s, int &hint) const {
    int z0 = 0, z1 = 0, out = 0;
    Byte gain[NA]{};
    Mask hot = 0, covered = 0, full = 0;
    int forced = 0, all = 0, no_scratch_one = 0;
    bool locked = capacity[1] == 0 || (tier_one_end & ~s.copy) ||
                  (one_target & ~s.targets);
    for (size_t i = 0; i < raw.size(); ++i) {
      if (pinned(i))
        continue;
      const Raw &a = raw[i];
      Mask todo = s.copy & a.writes;
      int n = card(s.mul & a.requests), q = card(todo);
      if (n + q == 0)
        continue;
      int c = min(tier(a.through), s.raw[i] ? int(s.raw[i]) : 99), low = 99;
      for (Mask t = a.writes; t; t &= t - 1) {
        int k = copy_tier(s, bit(t));
        if (todo & (Mask(1) << bit(t)))
          low = min(low, k);
        else {
          c = min(c, k);
          locked |= k == 1;
        }
      }
      int next = min(c, low);
      int base = min(c + (n + q - 1) * next, c + n + q);
      int direct = q ? c + (q - 1) * next + n * max(2, next) : n * max(2, c);
      int raised = min(direct, c + 2 * n + q);
      if (cfg.policy.guide)
        hint += 100 * c + (n + q - 1) * min(100 * c, a.unit);
      z0 += base;
      z1 += raised;
      gain[i] = raised - base;
      if (cfg.policy.pressure) {
        no_scratch_one += min(c + (n + q - 1) * next, c + 2 * (n + q));
        // A product that reads a tier-one input again later cannot write
        // a result there. Allow one final read per input as an exception.
        // Further runs at tier one must pay to stage the input again.
        if (gain[i] >= 2) {
          forced += gain[i] - 1;
          covered |= s.mul & a.requests;
          if (gain[i] == n) {
            all += gain[i] - 1;
            full |= s.mul & a.requests;
          }
        }
      }
      if (gain[i])
        hot |= Mask(1) << i;
    }
    // Each selected product is charged one more on both inputs at tier 1.
    // At most one input can occupy tier 1, so a greedy b-matching yields
    // a valid net increase of one per selected edge. Vertex capacities
    // are the savings from using tier 1 instead of paying the surcharge.
    int matching = 0;
    if (hot & (hot - 1))
      for (Mask m = s.mul; m; m &= m - 1) {
        auto &p = products[bit(m)];
        if (gain[p.x] && gain[p.y]) {
          --gain[p.x];
          --gain[p.y];
          ++matching;
        }
      }
    int unknown = 0, low = 0, needed = 0;
    Mask scarce = 0;
    for (const auto &g : groups) {
      int n = card(s.mul & g.products), live = 0, high = 0;
      for (int j = g.lo; j < g.lo + g.size && s.part[j]; ++j) {
        ++live;
        high += s.part[j] > 1;
        out += s.part[j];
      }
      if (live + n == 0) {
        locked |= !cfg.policy.slots && g.tier == 1;
        continue;
      }
      int adds = live + n - need_targets(g, s);
      // With no tier-one partial, at least one product must write tier
      // one to attain the addition bound. A group whose products all lie
      // in the selected set creates one more demand on that set.
      if (!g.targets && tier_one_products && adds && n && live == high &&
          !(g.products & s.mul & ~tier_one_products)) {
        needed++;
        scarce |= g.products & s.mul;
      }
      if (!g.targets && cfg.policy.pressure && adds && n && live == high) {
        forced += !(g.products & s.mul & ~covered);
        all += !(g.products & s.mul & ~full);
      }
      if (cfg.policy.guide)
        hint += (2 * adds - live) * g.unit;
      unknown += 2 * adds - live;
      low += max(0, adds - high);
    }
    hint += 100 * out;
    if (original_bound)
      return max(z0, z1 - card(s.mul)) + out + unknown + low;
    if (cfg.policy.pressure) {
      if (locked)
        return no_scratch_one + out + 2 * unknown;
      matching = max({matching, forced - card(covered), all - card(full)});
    }
    if (needed)
      for (const auto &a : aliases)
        if (a.tier == 1 && !a.exit && (scarce & a.mul))
          --needed;
    return max(z0 + matching, z1 - card(s.mul & ~tier_one_products)) + out +
           unknown + (locked ? unknown : low + max(0, needed));
  }

  // An equal-cost solution can change a distant use of the same symbol.
  // Keep searching past the first solution when that boundary is required.
  // This is a diversity heuristic. A cheaper history still takes precedence.
  bool interesting(int id) const {
    const auto &v = V[id];
    if (!(cfg.policy.boundary & (v.root >= 0 ? 1 : 2)))
      return false;
    if (!cfg.policy.reach)
      return true;
    if (v.death >= r && v.death - r >= cfg.policy.reach)
      return true;
    if (id >= 512 && l - id >= cfg.policy.reach)
      return true;
    return !P.reads[id].empty() && l - P.reads[id].front() >= cfg.policy.reach;
  }
  bool changed_boundary(const State &s, int parent, Move m) const {
    if (parent < 0) {
      if (moved >= 0 && interesting(moved))
        return true;
      if (m.id)
        for (auto v : alternatives[m.id - 1])
          if (interesting(v.id))
            return true;
      return false;
    }
    if (mem.nodes[parent].move.changed)
      return true;
    if (m.type == Write) {
      auto v = ends[m.id];
      return m.tier != v.tier && interesting(v.id);
    }
    if (m.type != Mul && m.type != Add)
      return false;
    int gi = m.type == Mul ? products[m.id].group : m.id;
    const auto &g = groups[gi];
    return !g.targets && !s.part[g.lo] && !(s.mul & g.products) &&
           m.tier != g.tier && interesting(g.terminal);
  }
  void push(const State &s, int parent, int cost, Move m) {
    if (cost >= best)
      return;
    int depth = parent < 0 ? 0 : mem.nodes[parent].depth + 1;
    if (depth >= 512 || (cfg.policy.beam && level[depth] >= cfg.policy.beam))
      return;
    if (cfg.policy.boundary)
      m.changed = changed_boundary(s, parent, m);
    auto dominated = [&](int h) {
      if (mem.ages[h] != mem.generation)
        return false;
      const auto &v = mem.nodes[mem.table[h]];
      return v.cost < cost || (v.cost == cost && v.move.changed >= m.changed);
    };
    int h = -1;
    if (cfg.policy.speed & 8) {
      h = mem.slot(s);
      if (dominated(h))
        return;
    }
    int hint = 0;
    FixedSummary summary;
    InputSummary charge;
    int lb;
    if (incremental) {
      int raw_fee = all_fixed ? 0 : input_bound(s, parent, m, charge);
      lb = raw_fee + incremental_lower(s, parent, m, summary, charge.locked);
    } else {
      lb = all_fixed ? fixed_lower(s, hint) : lower(s, hint);
    }
#ifdef SUTRO_CHECK_INCREMENTAL
    if (incremental &&
        lb != (all_fixed ? fixed_lower(s, hint) : lower(s, hint)))
      throw runtime_error("cached lower estimate diverged");
#endif
    int reserved = 0;
    if (exterior_fee) {
      reserved = parent >= 0 && s.targets == mem.nodes[parent].state.targets
                     ? mem.nodes[parent].reserved
                     : minimum_fee(s);
      lb += reserved;
    }
    int score = cost + lb;
    if (score >= best)
      return;
    if (h < 0) {
      h = mem.slot(s);
      if (dominated(h))
        return;
    }
    int idx = mem.nodes.size();
    mem.ages[h] = mem.generation;
    mem.table[h] = idx;
    if (incremental) {
      mem.summaries.push_back(summary);
      if (!all_fixed)
        mem.charges.push_back(charge);
    }
    mem.nodes.push_back({s, parent, cost, score, depth, m, reserved, h});
    int noise = cfg.jitter ? int(rng() % (cfg.jitter + 1)) : 0;
    if (cfg.policy.boundary && !m.changed)
      noise += 2;
    int priority =
        score + noise + int((long long)cfg.policy.weight * lb / 1000);
    if (cfg.policy.guide) {
      // Queue preference only. The parent's observed tiers do not bound
      // what a different order might cost.
      priority = (score + noise) * 100 + cfg.policy.weight * lb / 10 +
                 cfg.policy.guide * max(0, hint - 100 * lb) / 1000;
    }
    int mode = cfg.policy.speed & 3;
    if (mode) {
      if (cfg.policy.guide)
        priority /= 100;
      if (mode == 2)
        priority = priority * 32 + min(31, lb / 4);
      if (mode == 3)
        priority = priority * 256 + min(255, lb);
      mem.bins.put(priority, idx);
    } else {
      mem.heap.push_back({priority, lb, int(rng()), idx});
      push_heap(mem.heap.begin(), mem.heap.end());
    }
  }
  int mobile(const State &s, int x) const {
    return s.raw[x] ? int(s.raw[x]) : 99;
  }
  int permanent(const State &s, int x) const {
    int k = tier(raw[x].through);
    for (Mask m = raw[x].writes & ~s.copy; m; m &= m - 1)
      k = min(k, copy_tier(s, bit(m)));
    return k;
  }
  int price(const State &s, int x) const {
    return min(mobile(s, x), permanent(s, x));
  }
  bool done(const State &s, int x) const {
    return !(s.mul & raw[x].requests) && !(s.copy & raw[x].writes);
  }
  // The repeated strip schedule often broadcasts B[k,j] to several rows
  // at tier one, then streams one A operand and one future A replica at a
  // time. These optional restrictions target that pattern, and can fail
  // when the best schedule leaves a broadcast or a streamed row unfinished.
  void restrict_blocks(const State &s, Mask &mul, Mask &copy,
                       int &latest) const {
    int flags = cfg.policy.block;
    if ((flags & 1) && s.mul)
      for (Mask t = broadcasts; t; t &= t - 1) {
        int y = bit(t);
        if ((raw[y].requests & s.mul) && price(s, y) == 1) {
          mul &= raw[y].requests;
          break;
        }
      }
    if ((flags & 8) && s.mul) {
      int first = bit(s.mul);
      for (Mask t = s.mul; t; t &= t - 1)
        if (products[bit(t)].id < products[first].id)
          first = bit(t);
      mul &= pairs[kpair[first]];
    }
    if (flags & 4)
      for (const auto &g : groups) {
        if (!(g.products & tails & ~s.mul))
          continue;
        if ((g.products & s.mul & tails) ||
            (!(g.products & s.mul) && s.part[g.lo])) {
          mul &= g.products;
          break;
        }
      }
    if (flags & 2) {
      // Only offer the first copy of a streamed A once one of its
      // products is eligible. Finish the copy and product together.
      for (Mask t = bundles; t; t &= t - 1) {
        int x = bit(t);
        const auto &a = raw[x];
        if (!(s.mul & a.requests) && !(s.copy & a.writes))
          continue;
        if (s.raw[x] && s.raw[x] <= 2) {
          mul &= a.requests;
          copy &= a.writes;
          latest = r;
          break;
        }
        if (s.mul & a.requests)
          copy &= ~a.writes;
      }
    }
  }
  void expand(int idx) {
    Node node = mem.nodes[idx];
    const State &s = node.state;
    int cost = node.cost;
    array<int, MAXT> free = capacity;
    if (cfg.policy.fixed) {
      for (const auto &a : aliases)
        if (!(a.producer & s.copy) && (a.producer || !a.exit) && a.needed(s))
          --free[a.tier];
    }
    if (!all_fixed) {
      for (size_t i = 0; i < raw.size(); ++i)
        if (s.raw[i])
          --free[s.raw[i]];
      for (Mask t = initial.copy & ~locked_copy & ~s.copy & ~reserve_write; t;
           t &= t - 1)
        --free[ends[bit(t)].tier];
    }
    for (Mask t = initial.targets & ~s.targets; t; t &= t - 1)
      --free[targets[bit(t)].tier];
    Mask unfinished = 0;
    for (Mask t = s.copy & reserve_write; t; t &= t - 1)
      unfinished |= Mask(1) << write_job[bit(t)];
    int active = 0;
    Mask open = 0;
    for (int gi = 0; gi < (int)groups.size(); gi++) {
      const auto &g = groups[gi];
      int n = 0;
      while (n < g.size && s.part[g.lo + n])
        --free[s.part[g.lo + n++]];
      if (!n && !(g.products & s.mul)) {
        if (!g.targets && !(assignable & (Mask(1) << gi)))
          --free[g.tier];
        else if (s.targets & g.targets)
          return;
      } else {
        active++;
        unfinished |= Mask(1) << gi;
        if ((g.products & ~s.mul) || n < (int)g.inputs.size())
          open |= Mask(1) << gi;
      }
    }
    bool limited = cfg.policy.frontier && card(open) >= cfg.policy.frontier;
    if (!active && !s.copy && !s.mul) {
      if (cfg.policy.boundary && !node.move.changed &&
          cost >= original + exterior_fee + prior_fee)
        return;
      if (cost < best) {
        best = cost;
        chosen = idx;
      }
      return;
    }
    bool before = middle.pending(s);
    if (before &&
        (!cfg.policy.cross ||
         card(s.mul & middle.left_mul) + card(s.copy & middle.left_copy) <=
             cfg.policy.cross)) {
      State u = s;
      if (pass_middle(u, free, idx))
        push(u, idx, cost + middle.charge, {Bridge, 0, 0, 0, 0});
    }
    auto release = [&](State &a, int x) {
      if (a.raw[x] && (done(a, x) || permanent(a, x) <= a.raw[x])) {
        int k = a.raw[x];
        a.raw[x] = 0;
        return k;
      }
      return 0;
    };
    auto emit_write = [&](int id) {
      auto &p = ends[id];
      int x = p.x, k = p.tier;
      if (reserve_write & (Mask(1) << id)) {
        int gi = write_job[id];
        Mask others = unfinished & assignable & ~(Mask(1) << gi);
        uint32_t tried = 0;
        for (Mask m = s.targets & candidates[gi]; m; m &= m - 1) {
          int slot = bit(m), q = targets[slot].tier;
          if (tried & (1u << q))
            continue;
          tried |= 1u << q;
          State a = s;
          a.copy ^= Mask(1) << id;
          a.targets ^= Mask(1) << slot;
          a.raw[write_pos(gi)] = q;
          int old = release(a, x);
          if (free[q] + (old == q) <= 0 || !matchable(others, a.targets))
            continue;
          push(a, idx, cost + price(s, x) + q * weight[gi],
               {Write, Byte(id), 0, 0, Byte(q)});
        }
        return;
      }
      State a = s;
      a.copy ^= Mask(1) << id;
      int old = release(a, x);
      if (free[k] + (old == k) <= 0)
        return;
      push(a, idx, cost + price(s, x), {Write, Byte(id), 0, 0, Byte(k)});
    };
    auto emit_arith = [&](State &a, int gi, int n, int fee, Move move) {
      const Group &g = groups[gi];
      if (g.targets) {
        Mask todo = a.targets & g.targets;
        int remaining = card(todo), mul = card(a.mul & g.products);
        // Existing live terms must be consumed by an addition. Producing
        // q terminal values thus needs at least 2q live-or-future units,
        // counting an unissued multiplication twice.
        if ((remaining == 1 && n + mul == 0) ||
            (remaining > 1 && n + 2 * mul >= 2 * (remaining - 1))) {
          uint32_t tried = 0;
          for (Mask t = todo; t; t &= t - 1) {
            int id = bit(t), k = targets[id].tier;
            if (free[k] <= 0 || (tried & (1u << k)))
              continue;
            tried |= 1u << k;
            move.outlet = Byte(id);
            move.tier = Byte(k);
            a.targets ^= Mask(1) << id;
            push(a, idx, cost + fee, move);
            a.targets ^= Mask(1) << id;
          }
        }
        if (!remaining || n + 1 + 2 * mul < 2 * remaining)
          return;
        move.outlet = 255;
      } else if (n == 0 && !(a.mul & g.products)) {
        if (assignable & (Mask(1) << gi)) {
          Mask others = unfinished & assignable & ~(Mask(1) << gi);
          uint32_t tried = 0;
          for (Mask t = a.targets & candidates[gi]; t; t &= t - 1) {
            int id = bit(t), k = targets[id].tier;
            if (free[k] <= 0 || (tried & (1u << k)))
              continue;
            // Keep later-expiring slots when an earlier one suffices.
            tried |= 1u << k;
            a.targets ^= Mask(1) << id;
            if (matchable(others, a.targets)) {
              move.tier = k;
              push(a, idx, cost + fee + (exterior_fee ? k : 0), move);
            }
            a.targets ^= Mask(1) << id;
          }
          return;
        }
        if (free[g.tier] <= 0)
          return;
        move.tier = g.tier;
        push(a, idx, cost + fee, move);
        return;
      }
      for (int k = 1; k < MAXT; ++k) {
        if (free[k] <= 0)
          continue;
        int j = n;
        while (j > 0 && a.part[g.lo + j - 1] > k) {
          a.part[g.lo + j] = a.part[g.lo + j - 1];
          --j;
        }
        move.tier = k;
        a.part[g.lo + j] = k;
        push(a, idx, cost + fee, move);
        while (j < n) {
          a.part[g.lo + j] = a.part[g.lo + j + 1];
          ++j;
        }
        a.part[g.lo + n] = 0;
        if (k >= cfg.scratch || (cfg.policy.stage >= 4 && free[k] >= 2))
          break;
      }
    };
    // An eager reduction can unblock the scarce scratch tiers. Preserve
    // full branching by default since its terminal slot could also be used
    // by a different reduction before its last read.
    if (cfg.policy.eager)
      for (int gi = 0; gi < (int)groups.size(); ++gi) {
        const auto &g = groups[gi];
        bool flexible = assignable & (Mask(1) << gi);
        int cutoff =
            (cfg.policy.eager >= 3 && cfg.policy.eager != 4) ? 1 : cfg.scratch;
        if ((flexible && cfg.policy.eager == 1) || g.targets ||
            (before && middle.sums[gi]) || g.tier <= cutoff || g.size < 2 ||
            !s.part[g.lo + 1] || (g.size > 2 && s.part[g.lo + 2]) ||
            (s.mul & g.products))
          continue;
        int k = s.part[g.lo], h = s.part[g.lo + 1];
        if (flexible) {
          State a = s;
          a.part[g.lo] = a.part[g.lo + 1] = 0;
          ++free[k];
          ++free[h];
          auto n = mem.nodes.size();
          emit_arith(a, gi, 0, k + h, {Add, Byte(gi), Byte(k), Byte(h), 0});
          --free[k];
          --free[h];
          if (mem.nodes.size() > n)
            return;
          continue;
        }
        if (free[g.tier] <= 0 && k != g.tier && h != g.tier)
          continue;
        State a = s;
        a.part[g.lo] = a.part[g.lo + 1] = 0;
        push(a, idx, cost + k + h,
             {Add, Byte(gi), Byte(k), Byte(h), Byte(g.tier)});
        return;
      }
    // Focus the product and fixed-write choices on a moving band of IR.
    // Sum reassociations and cheap releases remain available outside the band.
    int latest = r;
    if (cfg.policy.span) {
      int first = r;
      for (Mask t = s.mul; t; t &= t - 1)
        first = min(first, products[bit(t)].id);
      for (Mask t = s.copy; t; t &= t - 1)
        first = min(first, ends[bit(t)].id);
      latest = first + cfg.policy.span;
    }
    // Just-in-time staging is a heuristic. A new copy should normally
    // be used before unrelated operations. Allow a second input to be
    // staged first if the same multiplication will consume both.
    Mask eligible_mul = s.mul & ~middle.mul,
         eligible_copy = s.copy & ~middle.copy;
    if (before && cfg.policy.cross &&
        card(~s.mul & middle.right_mul) + card(~s.copy & middle.right_copy) >=
            cfg.policy.cross) {
      eligible_mul &= ~middle.right_mul;
      eligible_copy &= ~middle.right_copy;
    }
    if (cfg.policy.block)
      restrict_blocks(s, eligible_mul, eligible_copy, latest);
    if (cfg.policy.fixed) {
      for (Mask t = eligible_copy & locked_copy; t; t &= t - 1) {
        int id = bit(t);
        const auto &src = aliases[copy_src[id]];
        const auto &p = ends[id];
        if ((s.copy & src.producer) || p.id > latest)
          continue;
        State a = s;
        a.copy ^= Mask(1) << id;
        if (free[p.tier] + (src.release(a) == p.tier) <= 0)
          continue;
        push(a, idx, cost, {Write, Byte(id), 0, 0, Byte(p.tier)});
        if (cfg.policy.fixed == 2 && p.tier > cfg.scratch &&
            src.tier <= cfg.scratch && src.release(a))
          return;
      }
      eligible_copy &= ~locked_copy;
    }
    // Optionally settle the final high-tier copy of a cheap replica
    // before unrelated work. This trades reordering freedom for speed.
    if (cfg.policy.eager >= 4) {
      for (Mask t = eligible_copy; t; t &= t - 1) {
        int id = bit(t);
        const auto &p = ends[id];
        int x = p.x;
        if (p.id > latest || p.tier <= cfg.scratch || !s.raw[x] ||
            s.raw[x] > cfg.scratch || (s.mul & raw[x].requests) ||
            card(s.copy & raw[x].writes) != 1)
          continue;
        auto n = mem.nodes.size();
        emit_write(id);
        if (mem.nodes.size() > n)
          return;
      }
    }
    bool staged = false;
    if (cfg.policy.stage >= 3)
      for (int j = idx; j >= 0 && mem.nodes[j].move.type == Stage;
           j = mem.nodes[j].parent) {
        const auto &a = raw[mem.nodes[j].move.id];
        eligible_mul &= a.requests;
        eligible_copy &= a.writes;
        staged = true;
      }
    Mask prospective = 0, writes = 0;
    for (Mask t = eligible_mul; t; t &= t - 1) {
      int id = bit(t);
      const auto &p = products[id];
      int x = p.x, y = p.y, gi = p.group;
      if (p.id > latest)
        continue;
      if (limited && !(open & (Mask(1) << gi)))
        continue;
      prospective |= Mask(1) << id;
      if ((cfg.policy.block & 2) && (bundles & (Mask(1) << x)) &&
          (s.copy & raw[x].writes)) {
        int target = ends[bit(raw[x].writes)].tier;
        if (price(s, x) > 2 || free[target] > 0)
          continue;
      }
      State a = s;
      a.mul ^= Mask(1) << id;
      int k1, k2, fee = 0;
      if (pinned(x)) {
        const auto &u = aliases[lhs[id]];
        if (s.copy & u.producer)
          continue;
        k1 = u.release(a);
      } else {
        k1 = release(a, x);
        fee += price(s, x);
      }
      if (pinned(y)) {
        const auto &v = aliases[rhs[id]];
        if (s.copy & v.producer)
          continue;
        k2 = v.release(a);
      } else {
        k2 = release(a, y);
        fee += price(s, y);
      }
      ++free[k1];
      ++free[k2];
      int n = 0;
      const auto &g = groups[gi];
      while (n < g.size && a.part[g.lo + n])
        ++n;
      if (cfg.policy.stage < 5 || n < 2)
        emit_arith(a, gi, n, fee, {Mul, Byte(id), 0, 0, 0});
      --free[k1];
      --free[k2];
    }
    if (!staged)
      for (int gi = 0; gi < (int)groups.size(); gi++) {
        const auto &g = groups[gi];
        if (limited && !(open & (Mask(1) << gi)))
          continue;
        int n = 0;
        while (n < g.size && s.part[g.lo + n])
          ++n;
        if (before && n + card(g.products & s.mul) - 1 <= middle.sums[gi])
          continue;
        for (int i = 0; i < n; ++i)
          for (int j = i + 1; j < n; ++j) {
            int k = s.part[g.lo + i], h = s.part[g.lo + j];
            if (i && k == s.part[g.lo + i - 1])
              continue;
            if (j > i + 1 && h == s.part[g.lo + j - 1])
              continue;
            State a = s;
            for (int u = 0, v = 0; u < n; ++u)
              if (u != i && u != j)
                a.part[g.lo + v++] = s.part[g.lo + u];
            a.part[g.lo + n - 1] = a.part[g.lo + n - 2] = 0;
            ++free[k];
            ++free[h];
            emit_arith(a, gi, n - 2, k + h,
                       {Add, Byte(gi), Byte(k), Byte(h), 0});
            --free[k];
            --free[h];
          }
      }
    if (all_fixed)
      return;
    for (Mask t = eligible_copy; t; t &= t - 1) {
      int id = bit(t);
      const auto &p = ends[id];
      if (p.id > latest)
        continue;
      writes |= Mask(1) << id;
      emit_write(id);
    }
    for (int x = 0; x < (int)raw.size(); x++) {
      if (pinned(x))
        continue;
      const Raw &a = raw[x];
      const int d = card(s.mul & a.requests) + card(s.copy & a.writes);
      if (d == 0)
        continue;
      if (!staged && s.raw[x] && permanent(s, x) < 99) {
        State u = s;
        u.raw[x] = 0;
        push(u, idx, cost, {Drop, Byte(x), 0, 0, 0});
      }
      if (d < 2)
        continue;
      if (cfg.policy.stage && !(prospective & a.requests) &&
          !(writes & a.writes))
        continue;
      int c = price(s, x);
      for (int k = 1; k <= cfg.scratch && k < c; ++k) {
        if (free[k] <= 0)
          continue;
        if (cfg.policy.stage && !s.raw[x] && d * (c - k) < c)
          continue;
        if (cfg.policy.stage == 2 && d * (c - k) <= c)
          continue;
        State u = s;
        u.raw[x] = k;
        push(u, idx, cost + c, {Stage, Byte(x), 0, 0, Byte(k)});
      }
    }
  }
  void run() {
    if (!supported)
      return;
    push(initial, -1, fixed_cost + prior_fee, {Start, 0, 0, 0, 0});
    for (int i = 0; i < int(alternatives.size()); ++i) {
      State v = initial;
      int charge = prior_fee;
      for (auto x : alternatives[i]) {
        if (x.pos < NP)
          v.part[x.pos] = x.tier;
        else {
          int id = x.pos - NP;
          v.raw[id] = x.tier < tier(raw[id].through) ? x.tier : 0;
          charge += earlier_reads[id] * (x.tier - tier(x.id));
        }
      }
      for (const auto &g : groups)
        sort(v.part + g.lo, v.part + g.lo + g.inputs.size());
      push(v, -1, fixed_cost + charge, {Start, Byte(i + 1), 0, 0, 0});
    }
    while ((int)mem.nodes.size() < cfg.budget) {
      int idx;
      if (cfg.policy.speed & 3) {
        idx = mem.bins.pop();
        if (idx < 0)
          break;
      } else {
        if (mem.heap.empty())
          break;
        idx = mem.heap.front().idx;
        pop_heap(mem.heap.begin(), mem.heap.end());
        mem.heap.pop_back();
      }
      const auto &node = mem.nodes[idx];
      // The table never moves during a search. A cheaper history for
      // the same state replaces this bucket's index in place.
      if (node.bound >= best || mem.table[node.slot] != idx)
        continue;
      if (cfg.policy.beam && level[node.depth]++ >= cfg.policy.beam)
        continue;
      ++expansions;
      expand(idx);
      if (chosen >= 0)
        break;
    }
  }
  vector<array<int, 5>> replay(int index) {
    if (chosen < 0)
      return {};
    vector<int> path;
    int root = chosen;
    for (; mem.nodes[root].parent >= 0; root = mem.nodes[root].parent)
      path.push_back(root);
    int alternative = mem.nodes[root].move.id;
    reverse(path.begin(), path.end());
    if (cfg.policy.flank) {
      vector<int> expanded;
      for (int i : path) {
        if (mem.nodes[i].move.type != Bridge) {
          expanded.push_back(i);
          continue;
        }
        array<int, MAXT> free;
        free.fill(100000);
        int start = mem.nodes[i].parent;
        State u = mem.nodes[start].state;
        if (!pass_middle(u, free, start, &expanded) ||
            !(u == mem.nodes[i].state))
          throw runtime_error("internal gap replay mismatch");
      }
      path.swap(expanded);
    }
    vector<int> temp, perm;
    for (const auto &a : raw) {
      temp.push_back(a.mobile);
      perm.push_back(a.through);
    }
    vector<array<int, 5>> ops;
    // The local objective includes the price of each matched later
    // read when slot counts can change. Return that original surcharge
    // separately so callers can compare all patches on one scale.
    if (exterior_fee || prior_fee)
      ops.push_back({-1, 4, -1, -1, exterior_fee + prior_fee});
    if (moved >= 0)
      ops.push_back({moved, 3, -1, -1, new_tier});
    if (alternative)
      for (auto x : alternatives[alternative - 1])
        ops.push_back({x.id, 3, -1, -1, x.tier});
    vector<vector<pair<int, int>>> parts;
    for (auto &g : groups) {
      parts.emplace_back();
      for (int i : g.inputs) {
        int k = tier(i);
        if (alternative)
          for (auto x : alternatives[alternative - 1])
            if (x.id == i)
              k = x.tier;
        parts.back().emplace_back(k, i);
      }
    }
    int next = P.n + index * 512;
    auto get = [&](int x, const State &s) {
      if (mobile(s, x) < permanent(s, x))
        return temp[x];
      return perm[x];
    };
    for (int i : path) {
      const auto &node = mem.nodes[i];
      auto m = node.move;
      const auto &s = mem.nodes[node.parent].state;
      if (m.type == Drop) {
        temp[m.id] = -1;
        continue;
      }
      if (m.type == Write || m.type == Stage) {
        int x = m.type == Write ? ends[m.id].x : m.id;
        int id = m.type == Write ? ends[m.id].id : next++;
        if (pinned(x)) {
          ops.push_back({id, 0, V[id].a, -1, m.tier});
          continue;
        }
        ops.push_back({id, 0, get(x, s), -1, m.tier});
        if (m.type == Stage)
          temp[x] = id;
        else if (m.tier < permanent(s, x))
          perm[x] = id;
      } else {
        int a, b, gi;
        if (m.type == Mul) {
          const auto &p = products[m.id];
          a = pinned(p.x) ? V[p.id].a : get(p.x, s);
          b = pinned(p.y) ? V[p.id].b : get(p.y, s);
          gi = p.group;
        } else {
          gi = m.id;
          auto remove = [&](int k) {
            auto &part = parts[gi];
            auto it = find_if(part.begin(), part.end(),
                              [&](auto &v) { return v.first == k; });
            if (it == part.end())
              throw runtime_error("part replay mismatch");
            int result = it->second;
            part.erase(it);
            return result;
          };
          a = remove(m.u);
          b = remove(m.v);
        }
        bool term =
            groups[gi].targets
                ? m.outlet != 255
                : parts[gi].empty() && !(groups[gi].products & node.state.mul);
        int id = !term             ? next++
                 : m.outlet == 255 ? groups[gi].terminal
                                   : targets[m.outlet].id;
        ops.push_back({id, m.type == Mul ? 1 : 2, a, b, m.tier});
        if (!term)
          parts[gi].emplace_back(m.tier, id);
      }
    }
    assert(next < P.n + (index + 1) * 512);
    return ops;
  }
  void emit(int index) {
    cout << index << " " << l << " " << r << " " << original << " "
         << mem.nodes.size() << " " << expansions << " " << (supported ? 1 : 0)
         << " ";
    auto ops = replay(index);
    cout << (chosen < 0 ? -1 : best) << " " << ops.size() << "\n";
    for (auto &op : ops)
      cout << op[0] << " " << op[1] << " " << op[2] << " " << op[3] << " "
           << op[4] << "\n";
  }
};
void configure_window(Params &cfg, const char *text) {
  if (cfg.budget < 1 || cfg.scratch <= 0 || cfg.scratch >= MAXT ||
      cfg.extra < -100000 || cfg.extra > 100000 || cfg.jitter < 0)
    throw runtime_error("invalid search parameters");
  if (text) {
    auto &q = cfg.policy;
    int *fields[] = {&q.frontier, &q.eager,    &q.weight,   &q.stage, &q.span,
                     &q.beam,     &q.guide,    &q.pressure, &q.block, &q.fixed,
                     &q.flank,    &q.cross,    &q.forest,   &q.slots, &q.speed,
                     &q.incoming, &q.spare,    &q.exchange, &q.entry, &q.lift,
                     &q.toll,     &q.boundary, &q.reach};
    int used = 0;
    for (;;) {
      if (used == int(size(fields)))
        throw runtime_error("too many policy fields");
      char *end = nullptr;
      long value = strtol(text, &end, 10);
      if (end == text || value < 0 || value > 100000000)
        throw runtime_error("invalid policy field");
      *fields[used++] = int(value);
      if (!*end)
        break;
      if (*end != ',')
        throw runtime_error("invalid policy delimiter");
      text = end + 1;
    }
    if (used < 4 || q.lift >= MAXT || (q.toll && !q.lift) || q.entry > 3 ||
        q.boundary > 3 || (q.reach && !q.boundary) ||
        (q.entry && !q.incoming) || q.exchange > 3 ||
        (q.exchange && (!q.spare || !q.slots)) || q.spare > NP ||
        (q.spare && !q.slots && !q.incoming) || q.incoming >= MAXT ||
        (q.incoming && q.flank) || q.frontier < 0 || q.eager < 0 ||
        q.weight < 0 || q.weight > 2000 || q.stage < 0 || q.span < 0 ||
        q.beam < 0 || q.guide < 0 || q.guide > 2000 || q.pressure < 0 ||
        q.block < 0 || q.fixed < 0 || q.fixed > 9 || (q.block && q.fixed) ||
        q.flank < 0 || q.cross < 0 || (q.flank && (q.fixed != 1 || q.forest)) ||
        q.forest < 0 || q.forest > 2 || q.slots < 0 || q.slots >= MAXT ||
        (q.slots && (q.flank || q.forest)) || q.speed < 0 || q.speed > 15)
      throw runtime_error("invalid window policy");
  }
}
template <class Engine> int run_windows() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  Program P;
  Params cfg{};
  int count;
  cin >> cfg.budget >> cfg.extra >> cfg.scratch >> cfg.jitter >> cfg.salt >>
      count;
  configure_window(cfg, getenv("SUTRO_WINDOW_POLICY"));
  if (cfg.policy.lift)
    P.map_slack();
  Memory memory(cfg.budget);
  for (int i = 0; i < count; ++i) {
    int l, r;
    cin >> l >> r;
    if (!cin || l < 512 || l >= r || r > P.n)
      throw runtime_error("invalid window");
    Engine s(P, l, r, memory, cfg);
    s.run();
    s.emit(i);
  }
  return 0;
}
#ifndef SUTRO_NO_MAIN
int main() { return run_windows<Segment>(); }
#endif
