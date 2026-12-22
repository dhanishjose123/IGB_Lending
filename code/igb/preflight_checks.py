"""Pre-flight checks for run_u5m.py (ADDED 2026-12-11, user: "whenever I run all stages there should be checks based on the reviews, seed
selection methods to be used in each stage").  Design and rules: manuscript\\SRS\\git\\docs\\EXPERIMENT_DESIGN.md.
FAIL stops the run (override with --force); WARN is printed and the run goes on.
Checks: 1 seed plan (fresh, disjoint, only the declared pairings), 2 run counts, 3 settings of the final rule, 4 rate limits and acceptance threshold,
5 Algorithm 1 trace test, 6 statistical-power notes from the review, 7 manuscript wording rules, 8 machine state."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "rl_move" / "results"
TEX = ROOT / "manuscript" / "UTS_2" / "manuscript_UTS.tex"

# stage -> (first seed, last seed, purpose, seed rule).  The same table is in docs\EXPERIMENT_DESIGN.md.
SEED_PLAN = {
    "0bA": (50001, 50030, "method selection, no shock", "PAIRED reuse: the seeds of the Anchored-UCB and FH-UCB runs (so the methods meet the same markets)"),
    "0bAs": (59901, 59910, "method selection, Stage 1 cells (SRS, GP-UCB, FH-UCB, IGB)", "PAIRED reuse: the seeds of the bandit benchmark (run_bandit_benchmark.py)"),
    "0bB": (59001, 59010, "score and floor offset", "FRESH"),
    "1a": (59101, 59130, "interest-rate comparison", "FRESH"),
    "1b": (59401, 59410, "policy replacement", "FRESH"),
    "1c": (59201, 59230, "entry and exit", "FRESH"),
    "1d": (59301, 59310, "robustness grid", "FRESH"),
    "1e": (59501, 59505, "sensitivity", "FRESH"),
    "1d-sens": (59601, 59605, "sensitivity on the robustness grid (q00-q12)", "FRESH"),
    "fo": (33001, 33010, "full objective (not in the default sequence)", "PAIRED reuse: the seeds of the earlier UCB full-objective runs"),
}
PAIRED = {frozenset(("0bA", "0bAs"))}                      # stage pairs allowed to share seeds
OWN_PREFIXES = ("u5m", "q0", "q1", "u5b", "u5w", "u5t")  # run-name prefixes of this procedure
EXPECTED_RUNS = {"0bA": 90, "0bAs": 480, "0bB": 540, "1a": 360, "1b": 240, "1c": 30, "1d": 600, "1e": 780}
EXPECTED_VERSION = dict(CB11_SEARCH="golden", CB11_MIN_UTIL="0.5", CB11_STRICT_UTIL="1", RL_BE_NOLOAN_FALL="0.5", RL_BE_FALL_UTIL="0.05",
                        CB11_OPEN_RATE="15", CB11_OPEN_ZERO_WAIT="20", CB11_HELD_SMOOTH="10", CB11_HELD_TOL="0.05")
UCB_WORDS = re.compile(r"anchor|fullmem|fh-?ucb|utilbandit", re.I)


class Report:
    def __init__(self):
        self.fail, self.warn = 0, 0

    def ok(self, msg): print(f"  [ok]   {msg}")
    def info(self, msg): print(f"  [info] {msg}")

    def bad(self, msg):
        self.fail += 1; print(f"  [FAIL] {msg}")

    def note(self, msg):
        self.warn += 1; print(f"  [WARN] {msg}")


def check_seeds(r, steps, stage_seeds):
    print("1. Seed plan")
    rng = {s: set(range(a, b + 1)) for s, (a, b, _, _) in SEED_PLAN.items()}
    for s in steps:
        if s in stage_seeds and set(stage_seeds[s]) != rng[s]:
            r.bad(f"stage {s}: the runner uses seeds {min(stage_seeds[s])}-{max(stage_seeds[s])}, the design says {SEED_PLAN[s][0]}-{SEED_PLAN[s][1]}")
    names = [s for s in SEED_PLAN if s in steps or s == "1d-sens"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = rng[a] & rng[b]
            if both and frozenset((a, b)) not in PAIRED:
                r.bad(f"stages {a} and {b} share {len(both)} seeds ({min(both)}-{max(both)}); only declared pairings may share seeds")
    if not r.fail:
        r.ok("seed sets of the planned stages are disjoint apart from the declared pairings (0bA/0bAs)")
    # fresh stages: no run folder of another experiment may already use these seeds
    used = {}
    for d in RES.iterdir() if RES.is_dir() else []:
        m = re.search(r"_s(\d{5})$", d.name)
        if m and d.is_dir():
            used.setdefault(int(m.group(1)), set()).add(d.name.split("_")[0])
    for s in names:
        if SEED_PLAN[s][3] != "FRESH":
            continue
        clash = {seed: p for seed, p in used.items() if seed in rng[s] and not any(x.startswith(OWN_PREFIXES) for x in p)}
        if clash:
            r.bad(f"stage {s} is FRESH but seeds {sorted(clash)[:5]}... already have runs from other experiments: {sorted(set().union(*clash.values()))}")
        else:
            r.ok(f"stage {s}: seeds {SEED_PLAN[s][0]}-{SEED_PLAN[s][1]} unused by any other experiment ({SEED_PLAN[s][2]}; {SEED_PLAN[s][3]})")
    for s in ("0bA", "0bAs"):
        if s in steps:
            r.info(f"stage {s}: {SEED_PLAN[s][3]}")


def check_counts(r, steps, counts):
    print("2. Run counts")
    for s in steps:
        if s in counts and s in EXPECTED_RUNS and counts[s] != EXPECTED_RUNS[s]:
            r.bad(f"stage {s}: {counts[s]} runs planned, design says {EXPECTED_RUNS[s]}")
    main = sum(EXPECTED_RUNS[s] for s in ("0bA", "0bB", "1a", "1b", "1c", "1d", "1e"))
    if all(s in steps for s in ("0bA", "0bB", "1a", "1b", "1c", "1d", "1e")):
        r.ok(f"main sequence = {main} runs" if main == 2640 else "")
        if main != 2640:
            r.bad(f"main sequence is {main} runs, expected 2,640")
    if any(UCB_WORDS.search(s) for s in steps):
        r.bad("a UCB method appears in the steps: after method selection only SRS variants are compared (decision 2026-12-11)")
    else:
        r.ok("no UCB method in the steps (UCB methods are used in method selection only)")


def check_settings(r, version):
    print("3. Settings of the final rule (u5m)")
    diff = {k: (version.get(k), v) for k, v in EXPECTED_VERSION.items() if version.get(k) != v}
    if diff:
        r.bad(f"settings differ from the documented final rule: {diff}")
    else:
        r.ok("golden section, strict 50% rule, 15% opening with 20-day wait, floor fall 0.5 below 5%, 10-day held-rate mean, 5% tolerance")
    print("4. Rate limits and acceptance threshold (review: 3-30%, documented ceiling)")
    try:
        sys.path.insert(0, str(ROOT / "rl_move"))
        import cb10
        if (float(cb10.APR_MIN), float(cb10.APR_MAX)) == (3.0, 30.0):
            r.ok("offered APR limits are 3-30%")
        else:
            r.bad(f"offered APR limits are {cb10.APR_MIN}-{cb10.APR_MAX}, the manuscript says 3-30")
    except Exception as e:  # noqa: BLE001
        r.note(f"could not read the APR limits from cb10 ({e})")
    p = ROOT / "run_cb3_ceilgrid_common.py"
    src = p.read_text(encoding="utf-8", errors="ignore") if p.is_file() else ""
    if "FIXED_ACCEPTANCE_THRESHOLD=0.01" in src:
        r.ok("acceptance threshold 1% (flat-cost ceiling, documented in the manuscript)")
    else:
        r.bad("acceptance threshold FIXED_ACCEPTANCE_THRESHOLD=0.01 not found in run_cb3_ceilgrid_common.py")


def check_trace(r, skip):
    print("5. Algorithm 1 against cb11.py (trace test)")
    t = ROOT / "rl_move" / "test_algorithm1_trace.py"
    if skip or not t.is_file():
        r.note("trace test skipped" if skip else "test_algorithm1_trace.py is missing")
        return
    d = subprocess.run([sys.executable, "-B", str(t)], capture_output=True, text=True, cwd=ROOT)
    out = (d.stdout + d.stderr).strip().splitlines()
    (r.ok if d.returncode == 0 else r.bad)("trace test: " + (out[-1] if out else f"exit {d.returncode}"))


def check_power(r, steps):
    print("6. Statistical-design notes from the reviews")
    n1e = SEED_PLAN["1e"][1] - SEED_PLAN["1e"][0] + 1
    if "1e" in steps and n1e < 6:
        r.note(f"1e has {n1e} seeds: the smallest possible Wilcoxon p is {2 / 2 ** n1e:.4f}, so no condition can reach p<0.05; "
               "any change the sensitivity suggests must be confirmed on NEW seeds (1d-sens) before it is adopted")
    r.info("every comparison is paired by seed; report the interval, the number of seeds above the base and the loss runs, not only the mean")
    r.info("a setting is changed only after a confirmation run on new seeds; never choose a setting on the seeds that report it")
    r.info("results of a stage are summarised only for that stage's own seeds (the summary scripts filter by the seed range)")


def check_manuscript(r):
    print("7. Manuscript wording rules (review)")
    if not TEX.is_file():
        r.note("manuscript not found"); return
    tex = TEX.read_text(encoding="utf-8", errors="ignore")
    body = re.sub(r"(?m)(?<!\\)%.*$", "", tex)
    for pat, msg in ((r"\bUTR\b", "internal label 'UTR'"), (r"\ba interest", "'a interest'"), (r"\bu5o\b", "name or details of the previous SRS version"),
                     (r"3--36|3-36", "old 3-36% limit"), (r"calibrated to auction", "'calibrated to auction data'"),
                     (r"Stage 0b|Stage 1e", "internal stage label in a heading")):
        n = len(re.findall(pat, body))
        (r.note if n else r.ok)(f"{msg}: {n} found" if n else f"no {msg}")
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S)
    if m:
        words = len(re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?|[{}$]", " ", m.group(1)).split())
        (r.ok if words <= 250 else r.note)(f"abstract about {words} words (review: 200-250)")


def check_machine(r):
    print("8. Machine state")
    free = shutil.disk_usage(ROOT).free / 1e9
    (r.ok if free > 20 else r.note)(f"free disk {free:.0f} GB")
    try:
        d = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-Process python -ErrorAction SilentlyContinue | Measure-Object).Count"],
                           capture_output=True, text=True, timeout=20)
        n = int(d.stdout.strip() or 0)
        (r.note if n > 6 else r.ok)(f"{n} python processes running" + (": another simulation may be running, a second one would compete for the workers" if n > 6 else ""))
    except Exception:  # noqa: BLE001
        r.info("could not count running python processes")


def run_all(steps, stage_seeds, counts, version, skip_tests=False):
    """Returns the number of FAILs."""
    print("\n===== pre-flight checks (docs\\EXPERIMENT_DESIGN.md) =====")
    r = Report()
    check_seeds(r, steps, stage_seeds)
    check_counts(r, steps, counts)
    check_settings(r, version)
    check_trace(r, skip_tests)
    check_power(r, steps)
    check_manuscript(r)
    check_machine(r)
    print(f"===== checks: {r.fail} FAIL, {r.warn} WARN =====\n", flush=True)
    return r.fail


if __name__ == "__main__":
    import run_u5m as R
    sys.exit(1 if run_all(R.STEPS, {**R.SEEDS_1, "0bA": R.SEEDS_A, "0bB": R.SEEDS_B}, {}, R.VERSION, "--skip-tests" in sys.argv) else 0)
