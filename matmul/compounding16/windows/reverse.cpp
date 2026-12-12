// Reverse scheduling with either a fixed or a flexible input graph. Every
// arithmetic outlet is an obligation to produce an expression in a particular
// tier. Undoing a sum replaces the obligation with its two sources. Each source
// can be an original incoming partial or a new operation still to schedule.
#define SUTRO_NO_MAIN
#include "search.cpp"

struct Reverse : Segment {
  struct Input {
    int id, tier;
  };
  vector<Input> inputs;
  Mask incoming[NP]{}, high = 0, tier_one = 0;
  vector<Mask> final_reads;
  int locked_alias = -1;
  int copy_dest[NP]{};
  bool flexible = false;
  Mask mutable_copies = 0;
  int degrees[NP]{}, minimum[NP]{};

  static Params fixed(Params q) {
    auto &f = q.policy;
    if (f.fixed > 6 || f.lift || f.slots || f.incoming || f.forest || f.flank ||
        f.block)
      throw runtime_error(
          "reverse search requires fixed input and output slots");
    f.fixed = f.fixed == 6 ? 0 : 1;
    return q;
  }
  Reverse(const Program &prog, int lo, int hi, Memory &memory, Params params)
      : Segment(prog, lo, hi, memory, fixed(params)) {
    if (!supported)
      return;
    flexible = params.policy.fixed == 6;
    if (flexible)
      fill(begin(initial.raw), end(initial.raw), 0);
    fill(begin(initial.part), end(initial.part), 0);
    for (int i = 0; i < int(groups.size()); ++i) {
      const auto &g = groups[i];
      initial.part[g.lo] = g.tier;
      for (int id : g.inputs) {
        Mask b = Mask(1) << inputs.size();
        incoming[i] |= b;
        initial.targets |= b;
        if (tier(id) == 1)
          tier_one |= b;
        else
          high |= b;
        inputs.push_back({id, tier(id)});
      }
    }
    for (int i = 0; i < int(aliases.size()); ++i) {
      auto &a = aliases[i];
      if (a.producer) {
        int id = bit(a.producer);
        copy_dest[id] = i;
        degrees[id] = card(a.mul) + card(a.copy);
        int mode = params.policy.fixed;
        if (!a.exit && (mode == 2 || (mode == 3 && a.tier >= 2) ||
                        (mode == 4 && degrees[id] >= 3) ||
                        (mode == 5 && degrees[id] <= 2))) {
          mutable_copies |= a.producer;
          if (a.tier == 1)
            tier_one_products &= ~a.mul;
          continue;
        }
      }
      if (a.tier != 1)
        continue;
      if (!a.producer)
        locked_alias = i;
      if (!a.exit && a.mul)
        final_reads.push_back(a.mul);
    }
    for (Mask t = mutable_copies; t; t &= t - 1) {
      int id = bit(t);
      auto &a = aliases[copy_dest[id]];
      minimum[id] = 1 + bool(a.mul & tier_one_products);
      fixed_cost -= degrees[id] * (a.tier - minimum[id]);
    }
  }

  bool live(const State &s, int i) const {
    const auto &a = aliases[i];
    return (!a.producer || (a.producer & s.copy)) &&
           (a.exit || (a.mul & ~s.mul) || (a.copy & ~s.copy));
  }
  int obligations(const State &s, const Group &g) const {
    int n = 0;
    while (n < g.size && s.part[g.lo + n])
      ++n;
    return n;
  }
  // Recover the lower price of the input obligations as viewed from the
  // original entrance. A still outstanding scratch value that does not
  // match an available input adds one copy obligation of the given tier.
  int raw_bound(const State &s) const {
    int z0 = 0, z1 = 0, both = 0;
    Byte gain[NA];
    for (int i = 0; i < int(raw.size()); ++i) {
      const auto &a = raw[i];
      int k = s.raw[i];
      int c = min(tier(a.through), tier(a.mobile));
      int n = card(a.requests & s.mul);
      int q = k && k != tier(a.mobile);
      int low = q ? k : 99;
      for (Mask t = s.copy & a.writes; t; t &= t - 1) {
        ++q;
        low = min(low, ends[bit(t)].tier);
      }
      if (!n && !q) {
        gain[i] = 0;
        continue;
      }
      int next = min(c, low);
      int base = min(c + (n + q - 1) * next, c + n + q);
      int direct = q ? c + (q - 1) * next + n * max(2, next) : n * max(2, c);
      int raised = min(direct, c + 2 * n + q);
      gain[i] = raised - base;
      z0 += base;
      z1 += raised;
    }
    for (Mask t = s.mul; t; t &= t - 1) {
      auto &p = products[bit(t)];
      if (gain[p.x] && gain[p.y]) {
        ++both;
        --gain[p.x];
        --gain[p.y];
      }
    }
    return max(z0 + both, z1 - card(s.mul));
  }

  int backing(const State &s, int i) const {
    int ref = raw[i].through;
    for (Mask t = s.copy & raw[i].writes; t; t &= t - 1) {
      int id = ends[bit(t)].id;
      if (tier(id) < tier(ref))
        ref = id;
    }
    return ref;
  }
  // An input needed by a reversed action can use an existing replica,
  // activate a dying input from the left boundary or launch a new scratch
  // obligation. The latter is fulfilled by a copy before completing.
  template <class Callback>
  void read(State &u, int i, array<int, MAXT> &free, int stage, Callback then) {
    auto &a = raw[i];
    int price = tier(backing(u, i));
    if (u.raw[i])
      price = min(price, int(u.raw[i]));
    if (price < 99)
      then(price);
    if (u.raw[i])
      return;
    auto reserve = [&](int k) {
      --free[k];
      u.raw[i] = k;
      then(k);
      u.raw[i] = 0;
      ++free[k];
    };
    int left = tier(a.mobile);
    if (left < price && left < MAXT && free[left] > 0 && left != stage)
      reserve(left);
    // Without another use a new temporary costs more than reading its
    // producer directly. Prefer single, profitable staging chains.
    if (cfg.policy.stage && done(u, i))
      return;
    for (int k = 1; k < price && k < MAXT; ++k) {
      if (free[k] <= 0 || k == left || k == stage ||
          (cfg.policy.stage && k < stage))
        continue;
      reserve(k);
      if (k >= cfg.scratch || (cfg.policy.stage >= 2 && free[k] >= 2))
        break;
    }
  }

  int estimate(const State &s) const {
    int known = 0, unknown = 0, extra = 0, need_one = 0;
    Mask scarce = 0;
    for (Mask t = s.targets; t; t &= t - 1)
      known += inputs[bit(t)].tier;
    for (int i = 0; i < int(groups.size()); ++i) {
      const auto &g = groups[i];
      Mask m = s.mul & g.products;
      Mask a = s.targets & incoming[i];
      int due = obligations(s, g);
      int adds = card(m) + card(a) - due;
      if (!adds)
        continue;
      unknown += 2 * adds - card(a);
      extra += max(0, adds - card(a & high));
      if (due == 1 && m && !(m & ~tier_one_products) && !(a & tier_one)) {
        ++need_one;
        scarce |= m;
      }
    }
    if (!capacity[1] || (tier_one & ~s.targets) ||
        (locked_alias >= 0 && live(s, locked_alias)))
      return known + 2 * unknown;
    if (need_one)
      for (auto m : final_reads)
        need_one -= bool(m & scarce);
    return known + unknown + extra + max(0, need_one);
  }
  void put(const State &s, int parent, int cost, Move m) {
    if (cost >= best)
      return;
    int depth = parent < 0 ? 0 : mem.nodes[parent].depth + 1;
    if (depth >= 512)
      return;
    if (cfg.policy.beam && level[depth] >= cfg.policy.beam)
      return;
    int key = mem.slot(s);
    if (mem.ages[key] == mem.generation &&
        mem.nodes[mem.table[key]].cost <= cost)
      return;
    int lb = estimate(s) + (flexible ? raw_bound(s) : 0), score = cost + lb;
    if (score >= best)
      return;
    int idx = mem.nodes.size();
    mem.ages[key] = mem.generation;
    mem.table[key] = idx;
    mem.nodes.push_back({s, parent, cost, score, depth, m, 0, key});
    int priority = score + cfg.policy.weight * lb / 1000;
    if (cfg.jitter)
      priority += rng() % (cfg.jitter + 1);
    mem.bins.put(priority * 256 + min(255, lb), idx);
  }

  static void remove(State &s, const Group &g, int n, int i) {
    auto a = s.part + g.lo;
    move(a + i + 1, a + n, a + i);
    a[n - 1] = 0;
  }
  static void insert(State &s, const Group &g, int n, int k) {
    auto a = s.part + g.lo;
    auto b = lower_bound(a, a + n, k);
    move_backward(b, a + n, a + n + 1);
    *b = k;
  }
  int alias_tier(const State &s, int i) const {
    const auto &a = aliases[i];
    return (a.producer & mutable_copies) ? s.raw[bit(a.producer)] : a.tier;
  }
  // The first encounter in reverse is the last read in forward order.
  // Choose an internal copy's tier at this point and pay for all uses.
  // The original tier is still required on both exterior boundaries.
  template <class Callback>
  void activate(const State &s, State &u, int i, array<int, MAXT> &free,
                Callback then) {
    if (live(s, i)) {
      then(0);
      return;
    }
    const auto &a = aliases[i];
    if (!(a.producer & mutable_copies)) {
      if (free[a.tier] > 0) {
        --free[a.tier];
        then(0);
        ++free[a.tier];
      }
      return;
    }
    int id = bit(a.producer);
    for (int k = minimum[id]; k < MAXT; ++k) {
      if (free[k] <= 0)
        continue;
      --free[k];
      u.raw[id] = k;
      then(degrees[id] * (k - minimum[id]));
      u.raw[id] = 0;
      ++free[k];
      if (k >= cfg.scratch || (cfg.policy.stage >= 2 && free[k] >= 2))
        break;
    }
  }
  bool expand_reverse(int idx) {
    const Node node = mem.nodes[idx];
    const auto &s = node.state;
    auto free = capacity;
    for (int i = 0; i < (int)aliases.size(); ++i) {
      auto &a = aliases[i];
      if ((a.producer || !a.exit) && live(s, i))
        --free[alias_tier(s, i)];
    }
    for (Mask t = initial.targets & ~s.targets; t; t &= t - 1)
      --free[inputs[bit(t)].tier];
    int levels[NP]{}, count = 0;
    if (flexible) {
      for (Mask t = s.copy; t; t &= t - 1)
        --free[ends[bit(t)].tier];
      for (int i = 0; i < int(raw.size()); ++i) {
        if (!s.raw[i])
          continue;
        --free[s.raw[i]];
        count += s.raw[i] != tier(raw[i].mobile);
      }
    }
    for (int gi = 0; gi < int(groups.size()); ++gi) {
      const auto &g = groups[gi];
      int n = levels[gi] = obligations(s, g);
      count += n;
      for (int j = 0; j < n; ++j)
        --free[s.part[g.lo + j]];
    }
    if (!s.copy && !s.mul && !s.targets && !count) {
      best = node.cost;
      chosen = idx;
      return true;
    }
    int threshold = l;
    if (cfg.policy.span) {
      for (Mask t = s.copy; t; t &= t - 1)
        threshold = max(threshold, ends[bit(t)].id - cfg.policy.span);
      for (Mask t = s.mul; t; t &= t - 1)
        threshold = max(threshold, products[bit(t)].id - cfg.policy.span);
    }
    if (flexible) {
      for (int i = 0; i < int(raw.size()); ++i) {
        int k = s.raw[i];
        if (!k || (done(s, i) && k == tier(raw[i].mobile)))
          continue;
        State u = s;
        u.raw[i] = 0;
        ++free[k];
        read(u, i, free, k, [&](int x) {
          put(u, idx, node.cost + x, {Stage, Byte(i), Byte(x), 0, Byte(k)});
        });
        --free[k];
      }
      for (Mask t = s.copy; t; t &= t - 1) {
        int id = bit(t);
        const auto &p = ends[id];
        if (p.id < threshold)
          continue;
        State u = s;
        u.copy ^= Mask(1) << id;
        ++free[p.tier];
        read(u, p.x, free, 0, [&](int x) {
          put(u, idx, node.cost + x,
              {Write, Byte(id), Byte(x), 0, Byte(p.tier)});
        });
        --free[p.tier];
      }
    } else
      for (Mask t = s.copy; t; t &= t - 1) {
        int id = bit(t), src = copy_src[id];
        auto &p = ends[id];
        if (p.id < threshold)
          continue;
        auto &a = aliases[copy_dest[id]];
        if ((s.mul & a.mul) || (s.copy & a.copy))
          continue;
        bool held = live(s, src);
        int k = alias_tier(s, copy_dest[id]);
        State u = s;
        u.copy ^= Mask(1) << id;
        u.raw[id] = 0;
        ++free[k];
        activate(s, u, src, free, [&](int extra) {
          put(u, idx, node.cost + extra, {Write, Byte(id), 0, 0, Byte(k)});
        });
        --free[k];
        if (held && cfg.policy.stage)
          return false;
      }
    for (Mask t = s.mul; t; t &= t - 1) {
      int id = bit(t);
      auto &p = products[id];
      if (p.id < threshold)
        continue;
      const auto &g = groups[p.group];
      int n = levels[p.group];
      if (n == 1 &&
          ((s.targets & incoming[p.group]) || card(s.mul & g.products) != 1))
        continue;
      for (int j = 0; j < n; ++j) {
        int k = s.part[g.lo + j];
        if (j && s.part[g.lo + j - 1] == k)
          continue;
        State u = s;
        u.mul ^= Mask(1) << id;
        remove(u, g, n, j);
        ++free[k];
        if (flexible) {
          read(u, p.x, free, 0, [&](int x) {
            read(u, p.y, free, 0, [&](int y) {
              put(u, idx, node.cost + x + y,
                  {Mul, Byte(id), Byte(x), Byte(y), Byte(k)});
            });
          });
        } else
          activate(s, u, lhs[id], free, [&](int x) {
            activate(s, u, rhs[id], free, [&](int y) {
              put(u, idx, node.cost + x + y, {Mul, Byte(id), 0, 0, Byte(k)});
            });
          });
        --free[k];
        if (!flexible && n == 1 && cfg.policy.eager && live(s, lhs[id]) &&
            live(s, rhs[id]))
          return false;
      }
    }
    struct Option {
      int k, index;
    };
    for (int gi = 0; gi < int(groups.size()); ++gi) {
      const auto &g = groups[gi];
      if (g.terminal < threshold)
        continue;
      int n = levels[gi];
      Mask a = s.targets & incoming[gi];
      int mul = card(s.mul & g.products), old = card(a), adds = mul + old - n;
      if (!n || !adds)
        continue;
      for (int j = 0; j < n; ++j) {
        int k = s.part[g.lo + j];
        if (j && s.part[g.lo + j - 1] == k)
          continue;
        ++free[k];
        Option offers[NP + MAXT];
        int choices = 0;
        for (Mask t = a; t; t &= t - 1) {
          int id = bit(t);
          if (free[inputs[id].tier] > 0)
            offers[choices++] = {inputs[id].tier, id};
        }
        if (adds > 1 || mul)
          for (int z = 1; z < MAXT; ++z) {
            if (free[z] <= 0)
              continue;
            offers[choices++] = {z, -1};
            if (z >= cfg.scratch || (cfg.policy.stage >= 2 && free[z] >= 2))
              break;
          }
        for (int u = 0; u < choices; ++u)
          for (int v = u; v < choices; ++v) {
            auto x = offers[u], y = offers[v];
            if (u == v && x.index >= 0)
              continue;
            if (x.k == y.k && free[x.k] < 2)
              continue;
            int used = (x.index >= 0) + (y.index >= 0);
            int future = n + 1 - used;
            if (2 * future > 2 * mul + old - used ||
                (!future && mul + old > used))
              continue;
            if (node.cost + x.k + y.k >= best)
              continue;
            State b = s;
            remove(b, g, n, j);
            int size = n - 1;
            auto encode = [&](Option t) -> Byte {
              if (t.index >= 0) {
                b.targets ^= Mask(1) << t.index;
                return Byte(MAXT + t.index);
              }
              insert(b, g, size++, t.k);
              return Byte(t.k);
            };
            Byte first = encode(x), second = encode(y);
            put(b, idx, node.cost + x.k + y.k,
                {Add, Byte(gi), first, second, Byte(k)});
          }
        --free[k];
      }
    }
    return false;
  }
  void run() {
    if (!supported)
      return;
    put(initial, -1, fixed_cost, {Start, 0, 0, 0, 0});
    while ((int)mem.nodes.size() < cfg.budget) {
      int idx = mem.bins.pop();
      if (idx < 0)
        break;
      const auto &node = mem.nodes[idx];
      if (mem.table[node.slot] != idx)
        continue;
      if (cfg.policy.beam && level[node.depth]++ >= cfg.policy.beam)
        continue;
      ++expansions;
      if (expand_reverse(idx))
        break;
    }
  }

  void emit(int index) {
    cout << index << " " << l << " " << r << " " << original << " "
         << mem.nodes.size() << " " << expansions << " " << int(supported)
         << " ";
    if (chosen < 0) {
      cout << "-1 0\n";
      return;
    }
    vector<int> path;
    for (int i = chosen; mem.nodes[i].parent >= 0; i = mem.nodes[i].parent)
      path.push_back(i);
    reverse(path.begin(), path.end());
    vector<vector<pair<int, int>>> due;
    for (auto &g : groups)
      due.push_back({{g.tier, g.terminal}});
    int next = P.n + index * 512;
    vector<array<int, 5>> ops;
    struct Capture {
      int dest = -1, a = -1, b = -1;
    };
    vector<Capture> captures(path.size());
    if (flexible) {
      int scratch[NA]{};
      for (int x = 0; x < int(raw.size()); ++x)
        scratch[x] = raw[x].mobile;
      for (int t = int(path.size()) - 1; t >= 0; --t) {
        const auto &node = mem.nodes[path[t]];
        auto m = node.move;
        auto &c = captures[t];
        auto source = [&](int i, int k) {
          if (node.state.raw[i] == k && scratch[i] >= 0)
            return scratch[i];
          int v = backing(node.state, i);
          if (tier(v) != k)
            throw runtime_error("unfilled reverse input");
          return v;
        };
        if (m.type == Stage) {
          c.a = source(m.id, m.u);
          c.dest = scratch[m.id] = next++;
        } else if (m.type == Write) {
          c.a = source(ends[m.id].x, m.u);
          c.dest = ends[m.id].id;
        } else if (m.type == Mul) {
          const auto &p = products[m.id];
          c.a = source(p.x, m.u);
          c.b = source(p.y, m.v);
        }
      }
    }
    int t = -1;
    for (int i : path) {
      auto m = mem.nodes[i].move;
      const auto &cap = captures[++t];
      if (flexible && (m.type == Stage || m.type == Write)) {
        ops.push_back({cap.dest, 0, cap.a, -1, m.tier});
        continue;
      }
      if (m.type == Write) {
        int dest = ends[m.id].id;
        ops.push_back({dest, 0, V[dest].a, -1, m.tier});
        continue;
      }
      int gi = m.type == Add ? m.id : products[m.id].group;
      auto &d = due[gi];
      auto it = find_if(d.begin(), d.end(),
                        [&](const auto &v) { return v.first == m.tier; });
      if (it == d.end())
        throw runtime_error("reverse obligation mismatch");
      int dest = it->second;
      d.erase(it);
      if (m.type == Mul) {
        auto &z = V[products[m.id].id];
        ops.push_back(
            {dest, 1, flexible ? cap.a : z.a, flexible ? cap.b : z.b, m.tier});
      } else {
        auto source = [&](int flag) {
          if (flag >= MAXT)
            return inputs[flag - MAXT].id;
          d.emplace_back(flag, next);
          return next++;
        };
        int a = source(m.u), b = source(m.v);
        ops.push_back({dest, 2, a, b, m.tier});
      }
    }
    for (auto &d : due)
      if (!d.empty())
        throw runtime_error("unfilled reverse terms");
    reverse(ops.begin(), ops.end());
    cout << best << " " << ops.size() << "\n";
    for (auto &op : ops)
      cout << op[0] << " " << op[1] << " " << op[2] << " " << op[3] << " "
           << op[4] << "\n";
  }
};
int main() { return run_windows<Reverse>(); }
