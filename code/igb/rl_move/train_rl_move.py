#!/usr/bin/env python
"""Train the rate-move Q-learner (lender Fin_RLMove) on 50M, 365 days (added 2026-11-29).

One EPISODE = one 365-day simulation. The Q table is saved after each episode and loaded by the next one.
Market: the Stage 1 market of utilbandit/run_compare_design_cap50m_noshock_300d.ps1 (type model, fixed acceptance,
APR 3-30), no screening, with SimpleUtil and fixed-rate lenders 3..21 as the other lenders.
Training seeds are 20001, 20002, ...  Test seeds are 30001-30003: the learner is frozen there (no exploring, no updates).
Neither set overlaps design_config.HELD_OUT_SEEDS or CONFIRMATORY_SEEDS.

Use (from the finance_EGT folder):
  python rl_move/train_rl_move.py --episodes 50          # train up to 50 episodes (running again continues)
  python rl_move/train_rl_move.py --show                 # show how it learned (also works while training runs)
Results: rl_move/results/<name>/  episodes.csv, decisions.csv, daily.csv, q_table.json, console.log
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import runpy
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import rate_move_learner as learner  # noqa: E402

LENDER = "Fin_RLMove"
STRATEGY = "rl_rate_move"     # no branch in Financier.update_apr uses it, so only the daily process below changes its rate
TRAIN_SEED_BASE = 20000
TEST_SEEDS = (30001, 30002, 30003)
FIXED_RATES = ("3", "6", "9", "12", "15", "18", "21")

DECISION_COLUMNS = ["mode", "episode", "seed", "decision_day", "state", "move", "chosen_by", "rate_before", "util_before",
                    "score_before", "rate_after", "util_after", "score_after", "days_at_rate_after", "reward", "next_state",
                    "q_before", "q_after", "visits"]
DAILY_COLUMNS = ["mode", "episode", "seed", "day", "rate", "utilisation", "score"]
EPISODE_COLUMNS = ["mode", "episode", "seed", "epsilon", "total_profit", "rank", "lenders", "simpleutil_profit",
                   "best_fixed_lender", "best_fixed_profit", "mean_rate", "mean_util", "mean_score", "decisions",
                   "mean_reward", "states_seen", "state_moves_tried"]


def settings(args) -> dict:
    """Saved with the Q table: training cannot continue with other values."""
    return {"capital_m": args.capital, "days": args.days, "shock": args.shock, "block": args.block, "warmup": args.warmup,
            "start_rate": args.start, "apr_min": args.apr_min, "apr_max": args.apr_max, "alpha": args.alpha,
            "gamma": args.gamma, "eps_start": args.eps_start, "eps_end": args.eps_end,
            "eps_episodes": args.eps_episodes, "use_rate": args.use_rate}


def append_rows(path: Path, columns: list, rows: list) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(columns)
        writer.writerows([[round(v, 6) if isinstance(v, float) else v for v in (row[c] for c in columns)] for row in rows])


def read_rows(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def make_daily_process(table, args, mode: str, episode: int, epsilon: float, decisions: list, daily: list):
    """A simulator process: reads utilisation once a day and decides at the end of every block."""
    training = mode == "train"
    rng = random.Random(args.seed * 1009 + episode)     # private generator: the market's random stream is untouched
    util_reward_weight = getattr(args, "util_reward_weight", 0.0)

    def process(env, financiers, borrowers, days, seed):
        me = next(f for f in financiers if f.name == LENDER)
        first_day = args.warmup - 2 * args.block + 1    # the last two blocks of the warm-up give the first state
        readings, previous, pending = [], None, None
        settle_tolerance = getattr(args, "settle_util_tolerance", None)
        settled = settle_tolerance is None
        while True:
            yield env.timeout(1)
            day = int(env.now)
            if day >= days:                             # the run then only drains open loans; stop so that it can end
                return
            rate = float(me.base_apr)
            util = min(1.0, max(0.0, 1.0 - me.wallet / max(1.0, me.capital)))
            daily.append({"mode": mode, "episode": episode, "seed": seed, "day": day, "rate": rate,
                          "utilisation": util, "score": rate * util})
            if day < first_day:
                continue
            readings.append((util, rate * util))
            if len(readings) < args.block:
                continue
            block = {"rate": rate, "util": sum(r[0] for r in readings) / len(readings),
                     "score": sum(r[1] for r in readings) / len(readings), "days": len(readings)}
            readings = []
            if previous is None or day < args.warmup:   # warm-up: record only, hold the start rate
                previous = block
                continue
            if not settled:
                if min(previous["util"], block["util"]) == 0 or abs(block["util"] - previous["util"]) > settle_tolerance:
                    previous = block
                    continue
                settled = True
                print(f"Utilisation settled on day {day}: {previous['util']:.2%} -> {block['util']:.2%}; APR {rate:g}%", flush=True)
            state = learner.make_state(previous, block, args.use_rate)
            allowed = learner.allowed_moves(rate, args.apr_min, args.apr_max)
            if pending is not None:                     # the last move's block is complete: reward it
                reward = block["score"] - pending["score_before"]
                reward += util_reward_weight * 100 * (block["util"] - pending["util_before"])
                move = pending.pop("move_index")
                before = after = table.row(pending["state"])[0][move]
                if training:
                    before, after = table.update(pending["state"], move, reward, state, allowed, args.alpha, args.gamma)
                pending.update(rate_after=block["rate"], util_after=block["util"], score_after=block["score"],
                               days_at_rate_after=block["days"], reward=reward, next_state=state, q_before=before,
                               q_after=after, visits=table.row(pending["state"])[1][move])
                decisions.append(pending)
            choice, how = table.choose(state, allowed, epsilon, rng, training)
            if choice is None:
                previous, pending = block, None
                continue
            me.base_apr = rate + learner.MOVES[choice]
            pending = {"mode": mode, "episode": episode, "seed": seed, "decision_day": day, "state": state,
                       "move": learner.MOVES[choice], "move_index": choice, "chosen_by": how, "rate_before": rate,
                       "util_before": block["util"], "score_before": block["score"]}
            previous = block

    return process


def run_episode(args, table=None) -> None:
    """Child process: one simulation. Logs and Q table are written only after the run finished."""
    for name in [n for n in os.environ if n.startswith(("UTIL_PROFIT_", "REGIME_", "PM_", "GJC_"))]:
        del os.environ[name]                             # settings left over in the shell must not change this market
    os.environ["EGT_RESUME_FROM_CHECKPOINT"] = "0"
    os.environ["APR_MIN_OVERRIDE"] = f"{args.apr_min:g}"
    market = getattr(args,"market","constant")
    if market != "constant":
        import regime_market
        os.environ.update(regime_market.environment(market))
    # ADDED 2026-12-04 (CB-3 stages, optional; unset = unchanged): extra environment settings KEY=VALUE for the market (margin, tenor, ...)
    for item in (getattr(args,"env",None) or []):
        key, _, value = item.partition("=")
        os.environ[key] = value
    os.chdir(ROOT)

    folder = Path(args.folder)
    mode, episode = args.child, args.episode
    if table is None:
        table = learner.QTable.load(folder / "q_table.json", settings(args))
    if mode == "train":
        share = min(1.0, (episode - 1) / max(1, args.eps_episodes - 1))
        epsilon = args.eps_start + (args.eps_end - args.eps_start) * share
    else:
        epsilon = 0.0
    decisions, daily, captured = [], [], {}

    import egt_apr_simulation as sim
    import run_exp

    original_main = run_exp.main

    def main_with_learner():
        # called by run_stage1_base_rate.py after it has set up the whole market: add the learner as one more lender
        if market != "constant":
            regime_market.configure_run(run_exp,market)
        sim.VALID_APR_STRATEGIES.add(STRATEGY)
        _pp = os.environ.get("RL_PREMIUM_POLICY", "none")   # ADDED 2026-12-09: "linucb_premium" gives the learner lender the premium bandit
        run_exp.BASE_FINANCIERS = [(LENDER, STRATEGY, _pp)] + list(run_exp.BASE_FINANCIERS)
        run_exp.FINANCIER_NAMES = [LENDER] + list(run_exp.FINANCIER_NAMES)
        run_exp.APR_STRATEGIES = [STRATEGY] + list(run_exp.APR_STRATEGIES)
        run_exp.WHOLESALER_POLICIES = [_pp] + list(run_exp.WHOLESALER_POLICIES)
        run_exp.BASE_APRS = [args.start] + list(run_exp.BASE_APRS)
        _fx = os.environ.get("RL_PREMIUM_ON_FIXED")      # ADDED 2026-12-09: e.g. Fin_9pct -> that fixed-rate lender (not the learner) carries the premium bandit
        if _fx:
            _fp = os.environ.get("RL_PREMIUM_FIXED_POLICY", "linucb_premium")   # ADDED 2026-12-10: e.g. borrower_breakeven
            _i = list(run_exp.FINANCIER_NAMES).index(_fx)
            run_exp.WHOLESALER_POLICIES = list(run_exp.WHOLESALER_POLICIES)
            run_exp.WHOLESALER_POLICIES[_i] = _fp
            _b = list(run_exp.BASE_FINANCIERS); _b[_i] = (_b[_i][0], _b[_i][1], _fp)
            run_exp.BASE_FINANCIERS = _b
        run_exp.REPORT_OUTPUT_PATH = folder / "last_report.txt"
        run_exp.SUMMARY_OUTPUT_PATH = folder / "last_summary.xlsx"
        if getattr(args,"learning",False):
            run_exp.FALLBACK_OUTPUT_DIR = folder / "checkpoint_fallback"
            run_exp.DETAILED_EXCEL_PREFIX = str(folder / "simulation_results")
        if sim.REGIME_HOOK is not None:
            raise SystemExit("REGIME_HOOK is already in use")
        sim.REGIME_HOOK = make_daily_process(table, args, mode, episode, epsilon, decisions, daily)
        if market != "constant":
            sim.REGIME_HOOK = regime_market.compose(sim.REGIME_HOOK,folder)
        original_run = run_exp.run_simulation

        def run_and_keep(**kwargs):
            frames = original_run(**kwargs)
            captured["summary"] = frames["Financier_Summary"]
            return frames

        run_exp.run_simulation = run_and_keep
        original_main()

    run_exp.main = main_with_learner
    fixed_rates = ("4","5","6","7","8","10","11","12") if market == "1e" else FIXED_RATES
    if getattr(args,"fixed_rates",None): fixed_rates = tuple(args.fixed_rates)   # ADDED 2026-12-04 (optional)
    if market == "1c":
        import design_config as design
    type_model = design.DEFAULT_BORROWER_TYPE_MODEL if market == "1c" else f"0,0.50,0,0.02,0.05,0.10,0.02,25,55,{args.shock},{args.shock},{args.shock}"
    if getattr(args,"type_model",None): type_model = args.type_model              # ADDED 2026-12-04 (optional)
    sys.argv = ["run_stage1_base_rate.py", "--no-adaptive", "--fixed-rates", *fixed_rates, "--fixed-acceptance",
                "--type-model", type_model,
                "--probability-only", "--apr-max", f"{args.apr_max:g}", "--capitals", f"{args.capital:g}",
                "--days", str(args.days), "--seed-list", str(args.seed), "--no-report", "--out-tag", "rl_move"]
    runpy.run_path(str(ROOT / "run_stage1_base_rate.py"), run_name="__main__")

    if "summary" not in captured or not daily:
        raise SystemExit("the simulation finished without the learner's results")
    if getattr(args,"learning",False):
        captured["summary"].to_csv(folder/"lender_summary.csv",index=False)
    # In regime markets initial_capital tracks contributed capital after flows.
    # Subtract it per lender so infusions are not counted as earned profit.
    profit = {str(r["financier"]): float(r["final_capital"]) - float(r["initial_capital"])
              for _, r in captured["summary"].iterrows()}
    mine = profit[LENDER]
    fixed = {k: v for k, v in profit.items() if k.endswith("pct")}
    best_fixed = max(fixed, key=fixed.get)
    row = {"mode": mode, "episode": episode, "seed": args.seed, "epsilon": epsilon, "total_profit": mine,
           "rank": 1 + sum(v > mine for v in profit.values()), "lenders": len(profit),
           "simpleutil_profit": next((v for k, v in profit.items() if "SimpleUtil" in k), ""),
           "best_fixed_lender": best_fixed, "best_fixed_profit": fixed[best_fixed],
           "mean_rate": sum(d["rate"] for d in daily) / len(daily),
           "mean_util": sum(d["utilisation"] for d in daily) / len(daily),
           "mean_score": sum(d["score"] for d in daily) / len(daily), "decisions": len(decisions),
           "mean_reward": sum(d["reward"] for d in decisions) / len(decisions) if decisions else 0.0,
           "states_seen": sum(1 for n in table.n.values() if sum(n) > 0),
           "state_moves_tried": sum(sum(1 for c in n if c > 0) for n in table.n.values())}
    append_rows(folder / "decisions.csv", DECISION_COLUMNS, decisions)
    append_rows(folder / "daily.csv", DAILY_COLUMNS, daily)
    append_rows(folder / "episodes.csv", EPISODE_COLUMNS, [row])
    if mode == "train":
        table.episodes_done = episode
        table.save(folder / "q_table.json")


def launch(folder: Path, mode: str, episode: int, seed: int, passthrough: list) -> None:
    command = [sys.executable, str(Path(__file__).resolve()), *passthrough, "--child", mode,
               "--episode", str(episode), "--seed", str(seed), "--folder", str(folder)]
    with open(folder / "console.log", "w", encoding="utf-8") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
    if code != 0:
        tail = (folder / "console.log").read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        raise SystemExit("\n".join(tail) + f"\n\n{mode} episode {episode}, seed {seed} failed. Full log: {folder / 'console.log'}")


def test_frozen(folder: Path, episode: int, passthrough: list) -> None:
    done = {(int(r["episode"]), int(r["seed"])) for r in read_rows(folder / "episodes.csv") if r["mode"] == "test"}
    for seed in TEST_SEEDS:
        if (episode, seed) not in done:
            print(f"  frozen test after {episode} episodes, seed {seed} ...", flush=True)
            launch(folder, "test", episode, seed, passthrough)


def show(folder: Path, args) -> None:
    rows = read_rows(folder / "episodes.csv")
    if not rows:
        print(f"No results yet in {folder}")
        return
    mean = lambda group, key: sum(float(r[key]) for r in group) / len(group)
    beat = lambda group, key: sum(float(r["total_profit"]) > float(r[key]) for r in group)

    print("\nFROZEN TEST (same 3 unseen seeds every time; no exploring, no learning).  Profit in Rs lakh.")
    print(f"{'trained':>7} {'RL profit':>10} {'SimpleUtil':>10} {'best fixed':>10} {'beats SU':>8} {'beats fixed':>11} "
          f"{'rank':>5} {'rate':>6} {'util':>6}")
    tests = [r for r in rows if r["mode"] == "test"]
    for k in sorted({int(r["episode"]) for r in tests}):
        g = [r for r in tests if int(r["episode"]) == k]
        print(f"{k:>7} {mean(g, 'total_profit') / 1e5:>10.2f} {mean(g, 'simpleutil_profit') / 1e5:>10.2f} "
              f"{mean(g, 'best_fixed_profit') / 1e5:>10.2f} {beat(g, 'simpleutil_profit'):>6}/{len(g)} "
              f"{beat(g, 'best_fixed_profit'):>9}/{len(g)} {mean(g, 'rank'):>5.1f} {mean(g, 'mean_rate'):>6.2f} "
              f"{100 * mean(g, 'mean_util'):>5.1f}%")
    print("'best fixed' = the best of the fixed-rate lenders in that same run, picked after the run.")
    print("The row 'trained 0' has learned nothing: it holds the start rate all year.")

    training = [r for r in rows if r["mode"] == "train"]
    if training:
        print("\nTRAINING in groups of 5 episodes (a different seed each episode, so some change is only the seed)")
        print(f"{'episodes':>9} {'explore':>7} {'RL - SimpleUtil':>15} {'RL - best fixed':>15} {'rank':>5} {'reward':>7} "
              f"{'rate':>6} {'util':>6} {'states':>6} {'tried':>6}")
        for i in range(0, len(training), 5):
            g = training[i:i + 5]
            print(f"{g[0]['episode'] + '-' + g[-1]['episode']:>9} {mean(g, 'epsilon'):>7.2f} "
                  f"{(mean(g, 'total_profit') - mean(g, 'simpleutil_profit')) / 1e5:>15.2f} "
                  f"{(mean(g, 'total_profit') - mean(g, 'best_fixed_profit')) / 1e5:>15.2f} {mean(g, 'rank'):>5.1f} "
                  f"{mean(g, 'mean_reward'):>7.3f} {mean(g, 'mean_rate'):>6.2f} {100 * mean(g, 'mean_util'):>5.1f}% "
                  f"{g[-1]['states_seen']:>6} {g[-1]['state_moves_tried']:>6}")

    table = learner.QTable.load(folder / "q_table.json", settings(args))
    print(f"\nWHAT IT LEARNED after {table.episodes_done} episodes: for each state the tried move with the highest Q")
    print(f"{'state':<66} {'move':>5} {'Q':>8} {'tries of move':>13} {'tries of state':>14}")
    for state in sorted(table.q, key=lambda s: -sum(table.n[s])):
        tried = [i for i, c in enumerate(table.n[state]) if c > 0]
        if not tried:
            continue
        best = max(tried, key=lambda i: (table.q[state][i], -abs(learner.MOVES[i])))
        print(f"{state:<66} {learner.MOVES[best]:>+5g} {table.q[state][best]:>8.3f} {table.n[state][best]:>13} "
              f"{sum(table.n[state]):>14}")
    print("A move with only a few tries is weak evidence.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=50, help="total training episodes wanted")
    p.add_argument("--name", default="m50", help="results folder name; use a new name for new settings")
    p.add_argument("--show", action="store_true", help="only print the results")
    p.add_argument("--test-every", type=int, default=10, help="frozen test every N episodes")
    p.add_argument("--capital", type=float, default=50, help="capital per lender, millions")
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--shock", type=float, default=0.0, help="price-fall volatility multiplier: 0 = no losses; 0.71 / 0.82 / 1.37")
    p.add_argument("--block", type=int, default=5, help="days each rate is held")
    p.add_argument("--warmup", type=int, default=30, help="days the start rate is held before the first move")
    p.add_argument("--start", type=float, default=9.0)
    p.add_argument("--apr-min", type=float, default=3.0)
    p.add_argument("--apr-max", type=float, default=30.0)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.8)
    p.add_argument("--eps-start", type=float, default=0.30)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-episodes", type=int, default=40, help="episodes over which exploring falls from start to end")
    p.add_argument("--use-rate", action="store_true", help="add the present rate (low / middle / high) to the state: 81 states")
    p.add_argument("--child", choices=["train", "test"], help=argparse.SUPPRESS)
    p.add_argument("--episode", type=int, help=argparse.SUPPRESS)
    p.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    p.add_argument("--folder", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.warmup < 2 * args.block:
        raise SystemExit("--warmup must be at least 2 x --block")
    if args.child:
        run_episode(args)
        return

    folder = HERE / "results" / args.name
    if args.show:
        saved = folder / "q_table.json"
        if saved.exists():                    # show with the settings the table was trained with
            import json
            config = json.loads(saved.read_text(encoding="utf-8"))["config"]
            for key, value in config.items():
                setattr(args, {"capital_m": "capital", "start_rate": "start"}.get(key, key), value)
        show(folder, args)
        return
    folder.mkdir(parents=True, exist_ok=True)
    done = learner.QTable.load(folder / "q_table.json", settings(args)).episodes_done
    passthrough = sys.argv[1:]
    print(f"Results: {folder}\nAlready trained: {done} episodes; target: {args.episodes}", flush=True)
    if done == 0:
        test_frozen(folder, 0, passthrough)
    elif done % args.test_every == 0:
        test_frozen(folder, done, passthrough)
    for episode in range(done + 1, args.episodes + 1):
        print(f"training episode {episode}/{args.episodes} (seed {TRAIN_SEED_BASE + episode}) ...", flush=True)
        launch(folder, "train", episode, TRAIN_SEED_BASE + episode, passthrough)
        last = read_rows(folder / "episodes.csv")[-1]
        print(f"  profit Rs {float(last['total_profit']) / 1e5:.2f} lakh, rank {last['rank']}/{last['lenders']}, "
              f"mean rate {float(last['mean_rate']):.2f}, mean util {100 * float(last['mean_util']):.1f}%", flush=True)
        if episode % args.test_every == 0 or episode == args.episodes:
            test_frozen(folder, episode, passthrough)
    show(folder, args)


if __name__ == "__main__":
    main()
