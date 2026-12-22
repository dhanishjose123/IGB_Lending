"""Stage 0a CEILING GRID (user 2026-12-07): fix the acceptance ceiling and the tenor through net margin and threshold, fix the lender lineup per cell, then change demand load (3 levels) and the loss index (4 levels incl. 0).
python make_stage0a_ceilgrid.py
Cells: net margin (margin - threshold) 3 / 5 / 10 % x tenor 10-30 / 60-90 / 100-150 days (threshold 1 %, so margin 4 / 6 / 11 %).  Ceiling = net margin x 365 / tenor mean (APR %).
Lineup per cell: n integer fixed APRs spread evenly from 3 to floor(ceiling), n rising linearly from 4 (lowest ceiling) to 9 (highest ceiling) + SimpleUtil 3-top (every fixed lender is able to lend).
Demand load = wholesalers x mean loan x tenor mean / interval mean / (capital x (n + 1)): levels 0.5 / 1.5 / 3.3 (targets about 30 / 55 / 80 % utilisation, provisional: measured only at margin 10, so check with one seed first).  Capital is solved from the load with one
wholesaler / loan size / interval mix per cell (first mix of the menu whose capital is 2.5-130M at all three loads).
Loss index = probability x shock^0.5: 0 (shock 0, default share 3 %), 2.32 (3 %, 0.60), 4.66 (4 %, 1.36), 7.00 (5 %, 1.96).  9 cells x 3 loads x 4 loss levels = 108 runs per seed.  Fresh seeds 30101 30102 30103 (one-seed pass: -Seeds "30101").
Writes utilbandit\\stage0a_ceilgrid_cells.csv, one points file utilbandit\\stage0a_ceilgrid_<cell>_points.csv and one script utilbandit\\run_stage0a_ceilgrid_<cell>.ps1 per cell (work folder C:\\egt_cg_<cell>) and the driver utilbandit\\run_stage0a_ceilgrid_all.ps1."""
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
U = ROOT / "utilbandit"
CAL = "calib" in sys.argv[1:]      # python make_stage0a_ceilgrid.py calib -> calibration pass: shock 0 only, 5 loads per cell, work folders C:\egt_cgcal_<cell>
COMMON = "common" in sys.argv[1:]    # python make_stage0a_ceilgrid.py [calib] common -> ONE COMMON LINEUP in every cell (user 2026-12-07: "keep separate net margin and tenor cells but keep common lenders"): fixed rates LADDER and SimpleUtil 3-182 everywhere; work folders C:\egt_cgc[al]_<cell>, files ..._common_...
LADDER = [3, 5, 7, 10, 14, 20, 29]      # design APR range 3-30 (user 2026-12-07: "since design is from 3-30 can I limit the robustness up to here only"): common fixed rates up to 29 and SimpleUtil 3-30, and only the cells whose ceiling is 30 or below (n3t125, n3t75, n5t125, n5t75, n10t125)
SU_TOP = 30
PRE = ("cgcal" if CAL else "cg") + ("c" if COMMON else ""); SUF = ("_cal" if CAL else "") + ("_common" if COMMON else "")
THR = 1
NETS = (3, 5, 10)
TENORS = ("10-30", "60-90", "100-150")
TARGETS = {30: "low", 55: "med", 80: "high"}     # utilisation levels (%); the demand load is only the dial that reaches them
LOADS = {0.3: "c1", 0.7: "c2", 1.5: "c3", 3.0: "c4", 6.0: "c5"} if CAL else {0.5: "low", 1.5: "med", 3.3: "high"}      # provisional; the main grid uses utilbandit\stage0a_ceilgrid_loads.csv (written by analyze_stage0a_ceilgrid.py calib) when it exists
LOSS = [(0, 0.0, 3.0)] if CAL else [(0, 0.0, 3.0), (1, 0.60, 3.0), (2, 1.36, 4.0), (3, 1.96, 5.0)]      # (level, shock size, probability %) ; level 0 = no shock, default share 3 %
LF = U / ("stage0a_ceilgrid_common_loads.csv" if COMMON else "stage0a_ceilgrid_loads.csv")
LOADMAP = {}
if not CAL and LF.exists():
    d_ = pd.read_csv(LF); LOADMAP = {c_: {float(r.load): r.level for r in g.itertuples()} for c_, g in d_.groupby("cell")}
    print("loads per cell taken from", LF.name)
MENU = [(50, 0.5, 1.5), (25, 0.5, 1.5), (25, 0.5, 3.5), (25, 0.5, 5.0), (25, 0.3, 5.0), (25, 0.3, 3.5), (10, 0.5, 5.0), (10, 0.3, 5.0)]
IVS = {1.5: "1-2", 3.5: "3-4", 5.0: "5-5"}
if COMMON:
    MENU = [m_ for m_ in MENU if abs(m_[1] - 0.5) < 1e-9]      # the UTS run keeps the default loan size (250-750k)
rh = lambda x: int(math.floor(x + 0.5))
mean_of = lambda s: sum(float(x) for x in s.split("-")) / 2

cells = []
for net in NETS:
    for ten in TENORS:
        tm = mean_of(ten); cells.append(dict(net=net, tenor=ten, tm=tm, ceiling=net * 365 / tm))
if COMMON:
    cells = [c for c in cells if c["ceiling"] <= 30 + 1e-9]
cmin = min(c["ceiling"] for c in cells); cmax = max(c["ceiling"] for c in cells)
for c in cells:
    c["n"] = rh(4 + 5 * (c["ceiling"] - cmin) / max(cmax - cmin, 1e-9)); top = int(math.floor(c["ceiling"]))
    rates = [rh(3 + i * (top - 3) / (c["n"] - 1)) for i in range(c["n"])]
    assert all(b > a for a, b in zip(rates, rates[1:])), (c, rates)
    if COMMON:
        rates = list(LADDER); top = SU_TOP; c["n"] = len(rates)      # the same lenders in every cell
    c["rates"] = rates; c["top"] = top; c["id"] = f"n{c['net']}t{c['tm']:g}"
    c["able"] = (sum(1 for r_ in rates if r_ <= c["ceiling"] + 1e-9) if COMMON else c["n"]) + 1; c["loads"] = LOADMAP.get(c["id"], LOADS)
    for wh, lotm, im in MENU:
        caps = [round(wh * lotm * c["tm"] / im / (L * c["able"]), 1) for L in c["loads"]]
        if all(2.5 <= x <= 130 for x in caps): c["mix"] = (wh, lotm, im); break
    else:
        raise SystemExit(f"no mix with capital 2.5-130M for cell {c['id']}")
pd.DataFrame([dict(cell=c["id"], net_margin=c["net"], margin=c["net"] + THR, tenor=c["tenor"], tenor_mean=c["tm"], ceiling=round(c["ceiling"], 2), fixed_n=c["n"], rates=",".join(map(str, c["rates"])),
                   wholesalers=c["mix"][0], mean_loan_M=c["mix"][1], interval=IVS[c["mix"][2]]) for c in cells]).to_csv(U / ("stage0a_ceilgrid_common_cells.csv" if COMMON else "stage0a_ceilgrid_cells.csv"), index=False)

BASE = (U / "run_stage0a_market_grid_ext.ps1").read_text(encoding="utf-8-sig")
a0 = BASE.index("# ---- run names: ask the launcher once per capital x shock ----")
b0 = BASE.index("$results = Join-Path $WorkDir")
BLOCK = r'''# ---- CEILING GRID cell @ID@ (made by make_stage0a_ceilgrid.py): the runs come from utilbandit\@PTS@ ----
$pts = @(Import-Csv -LiteralPath (Join-Path $here "@PTS@")); $seedList = Split-Values $Seeds
$sourceLauncher = Join-Path $here "run_compare_design_cap50m_noshock_300d.ps1"
$template = @{}
foreach ($g in ($pts | Group-Object { "$($_.capital)|$($_.shock)" })) {
    $cap = $g.Group[0].capital; $sh = $g.Group[0].shock
    $a = $base + @("-Capital", $cap, "-Shock", $sh, "-Seed", "999999", "-TagSuffix", "zz")
    $t = (& powershell -NoProfile -ExecutionPolicy Bypass -File $sourceLauncher @a -PrintTag 1 | Select-Object -Last 1).ToString().Trim()
    if ($t -notmatch "_s999999_" -or $t -notmatch "_slopen5_zz_") { throw "unexpected run name from the launcher: $t" }
    $template[$g.Name] = $t
}
$jobs = foreach ($seed in $seedList) { foreach ($p in $pts) {
    $suffix = "lhs$($p.id)"
    $pf = ([double]$p.prob / 100.0).ToString($inv); $mf = ([double]$p.margin / 100.0).ToString($inv)
    $spec = "0,0.50,0,$pf,$pf,$pf,$mf,25,55,$($p.shock),$($p.shock),$($p.shock)"
    [pscustomobject]@{ capital = $p.capital; shock = $p.shock; margin = $p.margin; prob = $p.prob; threshold = $p.threshold; tenor = $p.tenor; lot = $p.lot; count = $p.count; interval = $p.interval; risk = "het"; curve = $p.curve
        seed = $seed; suffix = $suffix; spec = $spec; mf = $mf; thf = ([double]$p.threshold / 100.0).ToString($inv)
        tag = $template["$($p.capital)|$($p.shock)"].Replace("_s999999_", "_s${seed}_").Replace("_slopen5_zz_", "_slopen5_${suffix}_") } } }
$jobs = @($jobs)
if (@($jobs.tag | Select-Object -Unique).Count -ne $jobs.Count) { throw "run names are not unique" }
if ($Test) { $jobs = @($jobs | Select-Object -First 1) }
'''
allrows = []
for c in cells:
    wh, lotm, im = c["mix"]
    lot = f"{int(round(lotm * 1e6 * 0.5 / 1000) * 1000)}-{int(round(lotm * 1e6 * 1.5 / 1000) * 1000)}"
    rows = []
    for L, ll in c["loads"].items():
        cap = round(wh * lotm * c["tm"] / im / (L * c["able"]), 1)
        for lv, sh, pr in LOSS:
            rows.append(dict(id=f"{c['id']}_{len(rows) + 1:02d}", arm=f"{c['id']}|{ll}|{L}|loss{lv}", capital=cap, shock=sh, margin=c["net"] + THR, threshold=THR, prob=pr, curve=12.1062, tenor=c["tenor"], lot=lot, count=wh, interval=IVS[im]))
    pts = pd.DataFrame(rows); PTS = f"stage0a_ceilgrid{SUF}_{c['id']}_points.csv"; PS1 = f"run_stage0a_ceilgrid{SUF}_{c['id']}.ps1"; pts.to_csv(U / PTS, index=False); allrows += rows
    FIXED = ",".join(map(str, c["rates"])); SU = str(c["top"]); NFIX = c["n"]
    src = BASE[:a0] + BLOCK.replace("@ID@", c["id"]).replace("@PTS@", PTS) + BASE[b0:]
    src = src.replace('[string]$WorkDir = "C:\\egt_market_response"', f'[string]$WorkDir = "C:\\egt_{PRE}_{c["id"]}"')
    cc = src.index('Write-Host "Runs: $($jobs.Count)'); dd = src.index("\n", cc)
    src = src[:cc] + 'Write-Host "Runs: $($jobs.Count) | already done: $(@($jobs | Where-Object { Test-Done $_ }).Count) | seeds $Seeds | workers $Workers | folder $WorkDir$(if ($Test) { \'  [TEST]\' })"' + src[dd:]
    src = src.replace("# EXTENSION made 2026-12-06", f"# CEILING GRID cell {c['id']} (net margin {c['net']} %, tenor {c['tenor']}, ceiling {c['ceiling']:.1f} %, fixed {FIXED}, SimpleUtil 3-{SU}), made 2026-12-07 by make_stage0a_ceilgrid.py. EXTENSION made 2026-12-06", 1)
    src = src.replace('[string]$Seeds = "789",', ('[string]$Seeds = "30101",' if CAL else '[string]$Seeds = "30101 30102 30103",'), 1)

    def rp(old, new_):
        global src
        assert src.count(old) == 1, (old[:70], src.count(old))
        src = src.replace(old, new_)

    rp('"-FixedRates","3,6,9,12,15,18,21,24,27,30"', '"-FixedRates","' + FIXED + '"')
    rp('"-AprMin","3","-AprMax","30"', '"-AprMin","3","-AprMax","' + (str(SU_TOP) if COMMON else "200") + '"')
    rp('    Copy-Item -LiteralPath $staged -Destination (Join-Path $WorkDir "adaptive_extras.py") -Force\n',
       '    Copy-Item -LiteralPath $staged -Destination (Join-Path $WorkDir "adaptive_extras.py") -Force\n    python (Join-Path $root "patch_lhs_workcopy_mg.py") $WorkDir "' + SU + '"; if ($LASTEXITCODE -ne 0) { throw "patch_lhs_workcopy_mg.py failed" }\n')
    rp('$env:REGIME_BE_TRACK = "0"; $env:TYPE_SCALE_TO_TARGET = "1"', '$env:REGIME_BE_TRACK = "0"; $env:TYPE_SCALE_TO_TARGET = "1"; $env:SIMPLEUTIL_LINES = "' + SU + '"')
    rp("if ($fixed.Count -ne 10 -or -not $profit.ContainsKey('Fin_SimpleUtil') -or", "if ($fixed.Count -ne " + str(NFIX) + " -or -not $profit.ContainsKey('Fin_SimpleUtil_" + SU + "') -or")
    rp("expected SimpleUtil + 10 fixed, no step rule", "expected SimpleUtil (3-" + SU + ") + " + str(NFIX) + " fixed, no step rule")
    rp("foreach ($f in (@('Fin_SimpleUtil') + @(", "foreach ($f in (@('Fin_SimpleUtil_" + SU + "') + @(")
    (U / PS1).write_text(src, encoding="utf-8-sig")
    print(f"{c['id']:>8}: ceiling {c['ceiling']:6.1f}  fixed {FIXED:<40} SimpleUtil 3-{SU:<4} mix {wh} wholesalers, loan {lot}, interval {IVS[im]}; capitals {[r['capital'] for r in rows[::4]]}")
pd.DataFrame(allrows).to_csv(U / f"stage0a_ceilgrid{SUF}_points.csv", index=False)
drv = r'''# Runs the nine ceiling-grid cells one after the other (made by make_stage0a_ceilgrid.py).   powershell -NoProfile -ExecutionPolicy Bypass -File utilbandit\run_stage0a_ceilgrid''' + SUF + r'''_all.ps1 -Workers 30 -Seeds "30101"
param([int]$Workers = 30, [string]$Seeds = "''' + ("30101" if CAL else "30101 30102 30103") + r'''")
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
foreach ($s in @(''' + ",".join(f'"run_stage0a_ceilgrid{SUF}_{c["id"]}.ps1"' for c in cells) + r''')) {
    Write-Host "=== $s ==="
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $here $s) -Workers $Workers -Seeds $Seeds
}
'''
(U / f"run_stage0a_ceilgrid{SUF}_all.ps1").write_text(drv, encoding="utf-8-sig")
print(f"{len(allrows)} runs per seed over {len(cells)} cells -> run_stage0a_ceilgrid{SUF}_all.ps1 (work folders C:\\egt_{PRE}_<cell>)")
