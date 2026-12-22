"""SRS and other searches competing in ONE market (TOGETHER = comma list of fhs,gps,cb4s,ucb1p,linp,linup; default fhs,gps).
SRS, FH-UCB and GP-UCB competing in ONE market, no fixed-rate lenders and no LUR (user 2026-12-20).

Each lender runs the benchmark rules (cb11.py with cb12's settings: 2-day decisions, breakeven + 1 floor, same opening); FH-UCB and
GP-UCB replace only the choice of the next rate, as in bench_ucb.py.  Each UCB lender gets its own copy of the UCB rule module with its
own settings.  Run from the benchmark work folder (its adaptive_extras.py is the UCB rule file).  Same command line as cb12.py;
needs BENCH_SETTINGS_DIR (bench_settings).  Fin_RLMove = SRS.
"""
import argparse
import copy
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('CB11_NAME', 'UTS_2')
os.environ.setdefault('CB11_FILE', 'cb12.py')
os.environ.setdefault('CB11_MIN_UTIL', '0')
os.environ.setdefault('CB11_OPEN', 'score')
sys.path[:0] = [str(HERE.parent), str(HERE)]

import cb11   # noqa: E402

OTHERS = {'fhs': ('Fin_FHUCB', 'fullmem'), 'gps': ('Fin_GPUCB', 'gpucb'), 'cb4s': ('Fin_CB4', 'cb4'),
          'ucb1p': ('Fin_UCB1', 'ucb1'), 'linp': ('Fin_LinUCB', 'linucb'), 'linup': ('Fin_LinUCBu', 'linucbu')}
EXTRA = dict(OTHERS[k] for k in os.environ.get('TOGETHER', 'fhs,gps').split(','))


def search_for(model):
    if model == 'fullmem' and os.environ.get('BENCH_FADE') == '1':
        import bench_fade
        return bench_fade.Search()
    if model in ('fullmem', 'gpucb'):
        return UCBSearch(model)
    if model == 'cb4':                          # CB-4 as in the benchmark: frozen table, BENCH_CB4_TABLE
        import bench_cb4
        return bench_cb4.Search()
    import bench_profit
    return bench_profit.Search(model=model)


def rule_module(model):
    """A private copy of the UCB rule file, its constants read with this model's settings."""
    settings = json.loads((Path(os.environ['BENCH_SETTINGS_DIR']) / f'{model}_every2.json').read_text(encoding='utf-8-sig'))
    added = {k: str(v) for k, v in settings.items()
             if k.startswith('UTIL_PROFIT_') and not k.endswith(('_LOG', '_DUMP')) and k != 'UTIL_PROFIT_ESTIMATOR'
             and not k.startswith('UTIL_PROFIT_LOCK_GJS_BE')}
    old = dict(os.environ)
    os.environ.update(added)
    spec = importlib.util.spec_from_file_location(f'rules_{model}', HERE.parent / 'adaptive_extras.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    os.environ.clear()
    os.environ.update(old)
    return module


class UCBSearch(cb11.Search):
    def __init__(self, model):
        super().__init__()
        self.model, self.ae = model, rule_module(model)
        self.me, self.last, self.lk = None, None, {'climb_done': 1}

    def attach(self, me):
        self.me = me

    def record(self, rate, util, score, day=None):
        super().record(rate, util, score, day)
        self.last = (rate, util, day)

    def next_rate(self, floor, rng):
        self.go_to = None
        rate, util, day = self.last
        self.ae._set_curve_fin(self.me)
        if os.environ.get('BENCH_FADE') == '1' and self.model == 'gpucb':
            from bench_fade import half_life
            self.ae.UTIL_PROFIT_LOCK_CURVE_DECAY = 0.5 ** ((day - self.lk.get('fade_day', day)) / half_life(self.me, day))
            self.lk['fade_day'] = day
        if self.model == 'gpucb':
            new, how = self.ae._curve_pick_core(self.lk, rate, rate * util, util, day, 'ok', None)
        else:
            new, how = self.ae._best6_pick_core(self.lk, rate, rate * util, util, day)
        new = min(self.apr_max, max(self.apr_min, float(new)))
        return max(new, floor), how


DAILY = {}                                      # lender -> its daily rows
single = cb11.make_process


def as_lender(name, process):
    """Run one search process for the lender `name` (the process looks its lender up before its first wait)."""
    def wrapped(env, financiers, borrowers, days, seed):
        gen = process(env, financiers, borrowers, days, seed)
        usual, cb11.base.LENDER = cb11.base.LENDER, name
        first = next(gen)
        cb11.base.LENDER = usual
        yield first
        yield from gen
    return wrapped


def make_together(table, args, mode, episode, epsilon, decisions, daily):
    import run_exp
    keep = [i for i, n in enumerate(run_exp.FINANCIER_NAMES) if n == 'Fin_RLMove']      # drops LUR and every fixed lender
    mine = keep[0]
    for attr in ('BASE_FINANCIERS', 'FINANCIER_NAMES', 'APR_STRATEGIES', 'WHOLESALER_POLICIES', 'BASE_APRS'):
        value = list(getattr(run_exp, attr))
        row = value[mine]
        extra = [(n, *row[1:]) if attr == 'BASE_FINANCIERS' else n if attr == 'FINANCIER_NAMES' else row for n in EXTRA]
        setattr(run_exp, attr, [row] + extra)

    DAILY['Fin_RLMove'] = daily
    processes = [single(table, args, mode, episode, epsilon, decisions, daily)]
    for name, model in EXTRA.items():
        holder, own = copy.copy(table), copy.copy(args)
        holder.search = search_for(model)
        own.folder = args.folder / name
        own.folder.mkdir(parents=True, exist_ok=True)
        DAILY[name] = []
        processes.append(as_lender(name, single(holder, own, mode, episode, epsilon, [], DAILY[name])))

    def together(env, financiers, borrowers, days, seed):
        for p in processes[1:]:
            env.process(p(env, financiers, borrowers, days, seed))
        return processes[0](env, financiers, borrowers, days, seed)
    return together


def main():
    cb11.make_process = make_together
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument('--name')
    folder = HERE / 'results' / peek.parse_known_args()[0].name
    try:
        cb11.main()
    except ValueError as error:                 # the usual end-of-run line "best fixed lender" has no fixed lender here
        if 'max()' not in str(error) or not (folder / 'lender_summary.csv').is_file():
            raise
    for name, rows in DAILY.items():
        keys = ('day', 'rate', 'utilisation')
        (folder / f'{name}_daily.csv').write_text(
            '\n'.join([','.join(keys)] + [','.join(str(r[k]) for k in keys) for r in rows]) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
