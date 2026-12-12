// At each end of a proposed tier exchange choose between two solvers.
// The deadline engine may match outside slots. The independent tree
// engine can synthesize scratch copies and regroup products and sums.
#include <cstdio>
#include <cstdlib>
#include <memory>
#define SCHEDULE_LIBRARY
#include "bridges.cpp"
#include "pressure.cpp"
#define SUTRO_WIDE
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
namespace FreeTree {
#define main local_solver_main
#include "../windows/search.cpp"
#undef main
} // namespace FreeTree
#pragma GCC diagnostic pop

constexpr int MISSING = -1000000;
struct Counters {
  int tried = 0, truncated = 0, forest_trials = 0, forest_used = 0, found = 0;
  int64_t expanded = 0;
};

struct Workspace {
  Arena deadline;
  FreeTree::Memory forest;
  Workspace(const Config &c, const FreeTree::Params &h) : deadline(c), forest(h.budget) {}
};

struct Choice {
  unique_ptr<Window> fixed;
  unique_ptr<FreeTree::Segment> open;
  bool valid, use_tree = false;
  int gain, offset = 0;
  Choice(unique_ptr<Window> w, bool unchanged, Workspace &mem, FreeTree::Program &p,
         const FreeTree::Params &h, bool flexible, bool split)
      : fixed(move(w)), valid(unchanged), gain(valid ? 0 : MISSING) {
    if (!flexible)
      return;
    // With split rematching each endpoint owns an adjacent range.
    // Never reassign the values connecting two regions here.
    auto old = p.available[fixed->l];
    for (int k = 1; k < K; k++)
      p.available[fixed->l][k] = fixed->initial[k];
    if (split) {
      // Preserve all slots crossing the cut. Build the unchanged
      // operation graph first. Only the exterior planner sees these
      // protected identifiers as above the allowed matching tiers.
      auto basic = h;
      basic.policy.slots = basic.policy.incoming = basic.policy.spare = 0;
      basic.policy.entry = basic.policy.exchange = 0;
      open = make_unique<FreeTree::Segment>(p, fixed->l, fixed->r, mem.forest, basic);
      if (open->supported) {
        vector<pair<int, int>> hidden;
        auto hide = [&](int id) {
          auto &tier = p.values[id].tier;
          if (tier <= max(h.policy.slots, h.policy.incoming)) {
            hidden.emplace_back(id, tier);
            tier = FreeTree::MAXT;
          }
        };
        auto locks = open->locked_copy;
        const int lo = fixed->first_id, hi = fixed->last_cut;
        for (int i = fixed->l; i < fixed->r; i++)
          if (p.values[i].death >= hi)
            hide(i);
        for (size_t j = 0; j < open->ends.size(); j++)
          if (p.values[open->ends[j].id].death >= hi)
            open->locked_copy |= FreeTree::Mask(1) << j;
        for (const auto &g : open->groups)
          for (int id : g.inputs)
            if (id < lo)
              hide(id);
        for (const auto &a : open->raw)
          if (a.mobile >= 0 && a.mobile < lo)
            hide(a.mobile);
        // Between the adjacent endpoints or changed definitions
        // the occupancy change is constant. Include the same
        // shift in the exterior deadline table used by both DPs.
        auto slack = [&](int direction) {
          for (int k = 1; k < K; k++) {
            int left = direction * (fixed->initial[k] - old[k]);
            int right = direction * fixed->tail_delta[k];
            if (left)
              for (int t = lo + 1; t < fixed->l; t++)
                p.available[t][k] += left;
            if (right)
              for (int t = fixed->r; t < hi; t++)
                p.available[t][k] += right;
          }
        };
        slack(1);
        open->cfg.policy = h.policy;
        if (h.policy.incoming)
          open->plan_incoming();
        if (h.policy.slots)
          open->plan_slots();
        slack(-1);
        open->locked_copy = locks;
        for (auto [id, tier] : hidden)
          p.values[id].tier = tier;
        open->best += open->prior_fee + open->exterior_fee;
      }
    } else
      open = make_unique<FreeTree::Segment>(p, fixed->l, fixed->r, mem.forest, h);
    if (!open->supported && (h.policy.slots || h.policy.incoming)) {
      auto plain = h;
      plain.policy.slots = plain.policy.incoming = plain.policy.spare = 0;
      plain.policy.entry = plain.policy.exchange = 0;
      open = make_unique<FreeTree::Segment>(p, fixed->l, fixed->r, mem.forest, plain);
    }
    p.available[fixed->l] = old;
    if (open->supported)
      offset = open->exterior_fee + open->prior_fee;
    if (!open->supported)
      open.reset();
    else if (open->original != fixed->before)
      throw logic_error("inconsistent read charge");
  }
  void test(int required, int policy, Counters &stats) {
    if (!open || !(policy & 8)) {
      fixed->cutoff = min(fixed->cutoff, fixed->allowance - max(required, gain + 1) + 1);
      if (fixed->cutoff > 0) {
        fixed->run();
        ++stats.tried;
        stats.truncated += fixed->mem.full();
        stats.expanded += fixed->expanded;
        gain = max(gain, recovered(*fixed, false));
      }
    }
    if (!open || ((policy & 16) && gain >= required))
      return;
    open->best = min(open->best, open->original + offset - max(required, gain + 1) + 1);
    open->run();
    ++stats.tried;
    ++stats.forest_trials;
    stats.truncated += int(open->mem.nodes.size()) >= open->cfg.budget;
    stats.expanded += open->expansions;
    if (open->chosen >= 0) {
      int saved = open->original + offset - open->best;
      if (saved > gain) {
        use_tree = true;
        gain = saved;
      }
    }
  }
  void emit_terms(int index) const {
    // Translate the window kernel's exterior annotations into the
    // local-charge format of the deadline solver. Include changed
    // outgoing tiers so disjoint packing also owns their final reads.
    const auto &p = open->P;
    auto ops = open->replay(index);
    vector<pair<int, int>> changes;
    int outside = 0, credit = 0;
    auto change = [&](int id, int z) {
      const auto &q = p.values.at(id);
      if (q.tier == z)
        return;
      changes.emplace_back(id, z);
      int uses = q.death == p.n;
      for (int t : p.reads[id])
        uses += t < open->l || t >= open->r;
      outside += uses * (z - q.tier);
    };
    int nops = 0;
    for (auto [id, type, a, b, z] : ops) {
      if (type == 4) {
        credit += z;
        continue;
      }
      if (type == 3) {
        change(id, z);
        continue;
      }
      ++nops;
      if (id < p.n && p.values[id].death >= open->r)
        change(id, z);
    }
    if (credit != offset)
      throw logic_error("inconsistent exterior charge");
    const int bill = open->original - gain - outside;
    cout << index << " " << open->l << " " << open->r << " " << open->original << " " << gain << " "
         << changes.size() << " " << bill << " " << nops << "\n";
    for (auto [id, z] : changes)
      cout << id << " " << z << "\n";
    for (auto [id, type, a, b, z] : ops)
      if (type < 3)
        cout << id << " " << type << " " << a << " " << b << " " << z << "\n";
  }
  void emit(int index, Counters &stats) const {
    if (use_tree) {
      if (open->cfg.policy.incoming || open->cfg.policy.slots)
        emit_terms(index);
      else
        open->emit(index);
      ++stats.forest_used;
    } else
      emit_end(*fixed, index, valid);
  }
};
struct Both {
  Program p;
  FreeTree::Program native;
  Config cfg{};
  FreeTree::Params h{};
  Counters stats{};
  int mask, minimum;
  vector<unique_ptr<Workspace>> mem;
  vector<unique_ptr<Choice>> targets;
  void read() {
    // The driver packs twice so both parsers independently validate
    // the input structure before any local changes are requested.
    if (p.n != native.n)
      throw runtime_error("different programs");
    cin >> cfg.limit >> cfg.band >> cfg.scratch >> cfg.top >> cfg.mode >> cfg.eager >> cfg.seed >>
        cfg.extra;
    cin >> mask >> h.budget >> h.policy.span >> h.policy.weight >> h.policy.stage >>
        h.policy.fixed >> h.policy.forest >> h.policy.speed;
    h.scratch = cfg.scratch;
    h.salt = cfg.seed;
    h.extra = cfg.extra;
    h.policy.eager = cfg.eager;
    if (!cin || cfg.limit < 1 || cfg.band < 0 || cfg.scratch < 1 || cfg.scratch > 4 ||
        cfg.top >= K || ((cfg.mode & 12288) && (cfg.mode & 1792)) ||
        ((cfg.mode & 96) && cfg.top > 7) || mask < 1 || h.budget < 1)
      throw runtime_error("settings");
    for (int i = 0; i < MAX_WINDOWS; i++)
      mem.push_back(make_unique<Workspace>(cfg, h));
  }
  void add(unique_ptr<Window> w, bool valid, int outer = 0) {
    int j = targets.size();
    auto options = h;
    auto &q = options.policy;
    const bool split = (mask & 1024) && !q.forest;
    if (!q.forest && (outer < 0 || split) && (mask & 64))
      q.incoming = cfg.top;
    if (!q.forest && (outer > 0 || split) && (mask & 128))
      q.slots = cfg.top;
    if (q.incoming || q.slots) {
      if (mask & 256) {
        if (q.slots)
          q.exchange = 2;
        if (q.incoming)
          q.entry = 2;
        q.spare = 1;
      }
      if (mask & 512)
        q.spare = 1;
    }
    targets.push_back(
        make_unique<Choice>(move(w), valid, *mem.at(j), native, options, mask & bit(j), split));
  }
  int solve(int gain) {
    vector<int> order;
    for (int i = 0; i < int(targets.size()); i++)
      order.push_back(i);
    stable_sort(order.begin(), order.end(),
                [&](int a, int b) { return targets[a]->valid < targets[b]->valid; });
    if (mask & 32)
      reverse(order.begin(), order.end());
    int optimistic = 0;
    for (auto &t : targets)
      optimistic += max(t->fixed->allowance, t->open ? 2 : 0);
    for (int j : order) {
      auto &t = *targets[j];
      optimistic -= max(t.fixed->allowance, t.open ? 2 : 0);
      t.test(minimum - gain - optimistic, mask, stats);
      if (t.gain < -cfg.extra)
        return MISSING;
      gain += t.gain;
    }
    return gain;
  }
  void emit() {
    for (int i = 0; i < int(targets.size()); i++)
      targets[i]->emit(stats.found * MAX_WINDOWS + i, stats);
    ++stats.found;
  }
  void exchange(Menu &menu) {
    cin >> menu.drift;
    if (!cin || menu.arity < 1 || menu.arity > MAX_ARITY || menu.drift < 0 ||
        menu.drift > menu.arity || menu.arity + menu.drift < 2)
      throw runtime_error("exchange settings");
    menu.generate();
    for (const auto &q : menu.offers) {
      for (int j = 0; j < menu.arity; j++)
        native.values[q.ids[j]].tier = p.v[q.ids[j]].z = q.next[j];
      int mid = (q.b + q.c) / 2;
      add(make_unique<Window>(p, cfg, mem[0]->deadline, q.a, q.b, 0, mid, Slots{}, q.delta), q.left,
          -1);
      add(make_unique<Window>(p, cfg, mem[1]->deadline, q.c, q.d, mid, p.n + 1, q.delta, Slots{}),
          q.right, 1);
      int gain = solve(q.gain);
      if (gain >= minimum) {
        cout << stats.found << " 2";
        for (int j = 0; j < menu.arity; j++)
          cout << " " << q.ids[j] << " " << q.next[j];
        cout << " " << gain << "\n";
        emit();
      }
      targets.clear();
      for (int j = 0; j < menu.arity; j++)
        native.values[q.ids[j]].tier = p.v[q.ids[j]].z = q.old[j];
    }
    report(menu.offers.size());
  }
  void mirror(const Proposal &q, int arity) {
    auto copy = [&](int x) {
      auto &u = native.values[x];
      u.a = p.v[x].a;
      u.b = p.v[x].b;
      u.death = p.v[x].death;
      u.tier = p.v[x].z;
    };
    for (int t = 0; t < arity; t++) {
      copy(q.v[t]);
      if (q.lo)
        native.reads[q.v[t]] = p.refs[q.v[t]];
    }
    if (q.lo)
      for (int x = q.lo; x <= q.hi; x++)
        copy(x);
  }
  void congested(Pressure &menu) {
    cin >> menu.reach >> menu.route;
    if (!cin || menu.arity < 1 || menu.arity > 2 || menu.maxwindows < 1 ||
        menu.maxwindows > MAX_WINDOWS || menu.reach < 1 || menu.reach >= K || menu.route < 0 ||
        (menu.route && menu.arity != 2))
      throw runtime_error("pressure settings");
    menu.generate();
    for (const auto &q : menu.offers) {
      {
        Reroute edit(p, q);
        for (int j = 0; j < menu.arity; j++)
          p.v[q.v[j]].z = q.dest[j];
        mirror(q, menu.arity);
        for (int j = 0; j < q.n; j++)
          add(menu.make(q, j, mem[j]->deadline), false);
        int gain = solve(q.gain);
        if (gain >= minimum) {
          cout << stats.found << " " << q.n;
          if (menu.route)
            cout << " " << q.lo << " " << q.hi;
          for (int j = 0; j < menu.arity; j++)
            cout << " " << q.v[j] << " " << q.dest[j];
          cout << " " << gain << "\n";
          emit();
        }
        targets.clear();
        for (int j = 0; j < menu.arity; j++)
          p.v[q.v[j]].z = q.z[j];
      }
      mirror(q, menu.arity);
    }
    report(menu.offers.size());
  }
  void report(size_t tried) {
    cerr << tried << " " << stats.tried << " " << stats.expanded << " " << stats.truncated << " "
         << stats.found << " " << stats.forest_trials << " " << stats.forest_used << "\n";
  }
  template <class T> void options(T &menu) {
    cin >> menu.width >> menu.radius >> menu.minimum >> menu.span >> menu.family >> menu.sample >>
        menu.maxloss >> menu.jitter >> menu.arity;
    if (!cin || menu.width < 2 || menu.width > 63)
      throw runtime_error("width");
    minimum = menu.minimum;
  }
  void run() {
    read();
    int pressure;
    cin >> pressure;
    if (pressure) {
      Pressure menu(p, cfg);
      menu.maxwindows = pressure;
      options(menu);
      congested(menu);
    } else {
      Menu menu(p, cfg);
      options(menu);
      exchange(menu);
    }
  }
};
int main() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  Both trial;
  trial.run();
}
