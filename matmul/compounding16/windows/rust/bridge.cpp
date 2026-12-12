// A batch call shares the C++ state arena across independent intervals.
// Data passes through caller-owned buffers. No process or text protocol
// is involved. Each Rust worker owns a separate Program and Memory.
#define SUTRO_WIDE
#define SUTRO_NO_MAIN
#include "../search.cpp"
#include <limits>
#include <memory>

extern "C" size_t sutro_windows(const int *ir, size_t words, const int *config,
                                const char *policy, const int *intervals,
                                size_t count, int *output, size_t cap,
                                char *error, size_t error_cap) noexcept {
  try {
    static_assert(sizeof(int) == 4);
    if (!ir || !words || ir[0] < 512 || words != 4 * size_t(ir[0]) + 257 ||
        count > size_t(numeric_limits<int>::max() / 512))
      throw runtime_error("invalid normalized SSA length");
    Params cfg{config[0], config[1], config[2], config[3], config[4], {}};
    configure_window(cfg, policy);
    Program p(ir);
    if (cfg.policy.lift)
      p.map_slack();
    // Rust may send many related copy-tree variants to the same worker.
    // Reuse the hash table and bump its generation between intervals.
    static thread_local std::unique_ptr<Memory> arena;
    static thread_local int allocated = 0;
    if (cfg.budget > allocated) {
      arena = std::make_unique<Memory>(cfg.budget);
      allocated = cfg.budget;
    }
    Memory &mem = *arena;
    size_t cursor = 0;
    for (size_t i = 0; i < count; ++i) {
      int l = intervals[2 * i], r = intervals[2 * i + 1];
      if (l < 512 || l >= r || r > p.n)
        throw runtime_error("invalid native interval");
      Segment window(p, l, r, mem, cfg);
      window.run();
      int nodes = int(mem.nodes.size());
      auto ops = window.replay(int(i));
      if (cursor + 6 + 5 * ops.size() > cap)
        throw runtime_error("native output buffer exhausted");
      int header[] = {window.original,
                      nodes,
                      window.expansions,
                      int(window.supported),
                      window.chosen < 0 ? -1 : window.best,
                      int(ops.size())};
      copy(begin(header), end(header), output + cursor);
      cursor += 6;
      for (const auto &op : ops) {
        copy(op.begin(), op.end(), output + cursor);
        cursor += op.size();
      }
    }
    return cursor;
  } catch (const std::exception &e) {
    std::snprintf(error, error_cap, "%s", e.what());
  } catch (...) {
    std::snprintf(error, error_cap, "unhandled C++ exception in window search");
  }
  return 0;
}
