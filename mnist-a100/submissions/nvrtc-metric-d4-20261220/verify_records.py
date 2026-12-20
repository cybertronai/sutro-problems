"""Offline CPU verifier: checks source, readable->submission regeneration, mnist.judge, energy & README parity."""
import hashlib, json, pathlib, re, statistics, subprocess, sys, tempfile
from decimal import Decimal, ROUND_HALF_UP

HERE = pathlib.Path(__file__).resolve().parent
for cand in (HERE.parent.parent, pathlib.Path.cwd()):
    if (cand / "mnist.py").exists():
        sys.path.insert(0, str(cand))
        break
import mnist

FN = "mega_d4"
DIFF = 4
BAND = mnist.band_bp(DIFF)
CUT = mnist.required_correct(110000, BAND)

def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def q(val, p="0.001", comma=False):
    d = Decimal(str(val)).quantize(Decimal(p), rounding=ROUND_HALF_UP)
    return f"{d:,}" if comma else str(d)

src = (HERE / "submission.py").read_bytes()
sha = hashlib.sha256(src).hexdigest()
with tempfile.TemporaryDirectory() as td:
    regen = pathlib.Path(td) / "submission.py"
    subprocess.check_call([sys.executable, str(HERE / "minify.py"), str(HERE / "readable.py"), str(regen)], stdout=subprocess.DEVNULL)
    require(regen.read_bytes() == src, "minify.py readable.py did not reproduce submission.py byte-for-byte")
mnist.check_source(src, FN, "submission.py")
readme = (HERE / "README.md").read_text(encoding="utf-8")
require(sha in readme, "README missing exact source SHA-256")
require(f"{len(src):,} bytes" in readme, "README missing exact byte count")

ms_list, mj_list, uuids, pooled_cor = [], [], set(), 0
for i in (1, 2, 3):
    raw = json.loads((HERE / f"evidence/official/run-{i}.json").read_text(encoding="utf-8"))
    require(raw["returncode"] == 0, f"run-{i} non-zero returncode")
    rec = raw["record"]
    require(rec["function"] == FN and rec["band_bp"] == BAND and rec["file"] == "submission.py", f"run-{i} metadata mismatch")
    require(rec["source_sha256"] == sha and rec["sandboxed"] is True, f"run-{i} sha/sandbox mismatch")
    require(rec["problems"] == [] and rec["energy"]["problems"] == [], f"run-{i} recorded problems")
    calls = [mnist.Call(**c) for c in rec["calls"]]
    mc = [c for c in calls if c.dataset == "mnist"]
    require(len(calls) == 15 and len(mc) == 11, f"run-{i} unexpected call counts: {len(calls)}/{len(mc)}")
    problems, ranked_ms, summary = mnist.judge(calls, BAND)
    require(problems == [], f"run-{i} judge problems: {problems}")
    require(abs(ranked_ms - rec["ranked_ms"]) < 1e-6, f"run-{i} ranked_ms mismatch")
    require(summary == rec["summary"], f"run-{i} summary mismatch")
    mnist_med = statistics.median([c.ms for c in mc])
    es = mnist.energy_summary(rec["energy"]["windows"], rec["energy"]["device"], BAND, mnist_med)
    require(es["problems"] == [], f"run-{i} energy_summary problems: {es['problems']}")
    require(abs(es["mj_per_call"] - rec["energy"]["mj_per_call"]) < 1e-6, f"run-{i} energy_summary mj_per_call mismatch")
    cor = sum(c.correct for c in mc)
    pooled_cor += cor
    err = (1.0 - cor / 110000.0) * 100.0
    wdraw = max((1.0 - c.correct / c.total) * 100.0 for c in mc)
    m_ho = re.search(r"hold-out \(([a-z]+)\) ([0-9.]+%)", summary)
    require(m_ho is not None, f"run-{i} missing hold-out summary")
    ho_str = f"{m_ho.group(1)} {m_ho.group(2)}"
    expected_row = f"| [run-{i}](evidence/official/run-{i}.json) | {rec['device']} | {cor:,} | {cor-CUT:+d} | {q(err)}% | {q(wdraw,'0.01')}% | {ho_str} | {q(ranked_ms)} | {q(es['mj_per_call'], comma=True)} |"
    require(expected_row in readme, f"README row mismatch for run-{i}:\nExpected: {expected_row}")
    ms_list.append(ranked_ms)
    mj_list.append(es["mj_per_call"])
    uuids.add(rec["energy"]["device"]["uuid"])

require(len(uuids) == 3, f"Expected 3 distinct GPUs, got {len(uuids)}")
med_ms, med_mj = statistics.median(ms_list), statistics.median(mj_list)
pooled_err = (1.0 - pooled_cor / 330000.0) * 100.0
require(f"**{q(med_ms)} ms/call**" in readme and f"**{q(med_mj,'0.1',comma=True)} mJ/call**" in readme, "README median summary mismatch")
require(f"**{pooled_cor:,} / 330,000** ({q(pooled_err)}% error" in readme, "README pooled accuracy mismatch")
print(f"VERIFIED {HERE.name}/submission.py:{FN} ({len(src)} B, sha={sha[:12]}): 3/3 mnist.judge + mnist.energy_summary + README table parity PASS, median {med_ms:.3f} ms, energy {med_mj:.1f} mJ")
