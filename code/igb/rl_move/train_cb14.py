"""Train and evaluate IGB (cb14.py, user 2026-12-11).

train: rounds of runs in parallel; every run of a round starts from the same table (CB14_SOURCE), learns with CB14_EPSILON, and the
       rounds' tables are merged (counts added, Q = count-weighted mean of the updates) before the next round.
eval:  the trained table frozen (CB14_LEARN=0, CB14_EPSILON=0) on fresh seeds, next to IGB-midpoint (always 'between') and UTS_2
       (cb12.py, 50 % rule, golden step), same seeds and capitals.

  python -B rl_move\\train_cb14.py train --tag t1 --seeds 61001-61030 --capitals 30 60 100 --rounds 3 --workers 30
  python -B rl_move\\train_cb14.py eval  --tag t1 --seeds 62001-62010 --capitals 30 60 100 --workers 30
Writes rl_move/results/igb_<tag>_table.json (and _round<k>.json), igb_<tag>_eval.csv.  No shock, 365 days, no breakeven floor.

Floor bandit (user 2026-12-11: BE+0/1/2 chosen with every rate decision, rate table kept as trained), shocks 0/0.5/1/1.5, floor on:
  python -B rl_move\\train_cb14.py trainfloor --tag f1 --rate-tag t1 --seeds 63001-63020 --rounds 3 --workers 30
  python -B rl_move\\train_cb14.py evalfloor  --tag f1 --rate-tag t1 --seeds 64001-64010 --workers 30
  (eval compares the trained floor table with fixed BE+0, BE+1, BE+2, same frozen rate table; writes igbfl_<tag>_eval.csv)
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
ARMS = ['below', 'between', 'above']


def seeds(spec):
    a, _, b = spec.partition('-')
    return list(range(int(a), int(b or a) + 1))


def run(script, name, capital, seed, env, days, shock=0., floor=False):
    folder = RES / name
    if (folder / 'status.json').exists():
        return folder
    e = dict(os.environ, PYTHONIOENCODING='utf-8')
    for k in ('RL_BE_FLOOR', 'RL_BE_OFFSET', 'CB14_FLOOR', 'CB14_SOURCE', 'CB14_FLOOR_SOURCE', 'CB14_LEARN', 'CB14_FLOOR_LEARN'):
        e.pop(k, None)                              # nothing leaks from the caller's shell (it may have RL_BE_OFFSET=2)
    if not floor:
        e['RL_BE_FLOOR'] = 'none'
    e.update(env)
    with open(RES / f'{name}.log', 'w', encoding='utf-8') as log:
        subprocess.run([sys.executable, '-B', str(HERE / script), '--capital', str(capital), '--shock', str(shock), '--days', str(days),
                        '--seed', str(seed), '--name', name], env=e, stdout=log, stderr=subprocess.STDOUT, cwd=HERE.parent)
    return folder


def profit(folder):
    for r in csv.DictReader(open(folder / 'lender_summary.csv', encoding='utf-8')):
        if r['financier'] == 'Fin_RLMove':
            return float(r['capital_change']) / 1e6, float(r['final_apr'])
    raise ValueError(folder)


def bandit(folder):
    return json.loads((folder / 'search.json').read_text(encoding='utf-8'))['bandit']


def merge(base, runs):
    """base and each run: (q, n) dicts.  Each run started from base; its update is n_run - n_base with sum n_run*q_run - n_base*q_base."""
    q0, n0 = base
    tot_n = {c: list(v) for c, v in n0.items()}
    tot_s = {c: [n0[c][i] * q0[c][i] for i in range(len(ARMS))] for c in n0}
    for q, n in runs:
        for c in n:
            bn, bq = n0.get(c, [0] * len(ARMS)), q0.get(c, [0.] * len(ARMS))
            tn, ts = tot_n.setdefault(c, [0] * len(ARMS)), tot_s.setdefault(c, [0.] * len(ARMS))
            for i in range(len(ARMS)):
                tn[i] += n[c][i] - bn[i]
                ts[i] += n[c][i] * q[c][i] - bn[i] * bq[i]
    q = {c: [tot_s[c][i] / tot_n[c][i] if tot_n[c][i] else 0. for i in range(len(ARMS))] for c in tot_n}
    return q, tot_n


def write_table(path, q, n, note):
    path.write_text(json.dumps(dict(bandit=dict(arms=ARMS, q=q, n=n), note=note), indent=1), encoding='utf-8')


def train(o):
    jobs = [(c, s) for s in seeds(o.seeds) for c in o.capitals]
    per = -(-len(jobs) // o.rounds)
    q, n, src = {}, {}, ''
    for k in range(o.rounds):
        batch = jobs[k * per:(k + 1) * per]
        env = dict(CB14_EPSILON=str(o.epsilon), CB14_LEARN='1', CB14_SOURCE=src)
        print(f'round {k + 1}/{o.rounds}: {len(batch)} runs', flush=True)
        with ThreadPoolExecutor(o.workers) as ex:
            folders = list(ex.map(lambda cs: run('cb14.py', f'igb_{o.tag}_r{k + 1}_c{cs[0]:g}_s{cs[1]}', cs[0], cs[1], env, o.days), batch))
        runs = []
        for f in folders:
            b = bandit(f)
            runs.append((b['q'], b['n']))
            p, apr = profit(f)
            print(f'  {f.name}: {p:.3f}M, final {apr:.2f}%', flush=True)
        q, n = merge((q, n), runs)
        out = RES / f'igb_{o.tag}_round{k + 1}.json'
        write_table(out, q, n, f'after round {k + 1}: {len(batch)} runs')
        src = str(out)
    final = RES / f'igb_{o.tag}_table.json'
    write_table(final, q, n, f'trained on seeds {o.seeds}, capitals {o.capitals}, {o.rounds} rounds, epsilon {o.epsilon}')
    print(f'table: {final}')
    for c in sorted(n):
        print(f'  {c:32s} n={n[c]}  Q={[round(v, 3) for v in q[c]]}')


def evaluate(o):
    table = RES / f'igb_{o.tag}_table.json'
    methods = {
        'IGB': ('cb14.py', dict(CB14_SOURCE=str(table), CB14_LEARN='0', CB14_EPSILON='0')),
        'IGB_mid': ('cb14.py', dict(CB14_POLICY='midpoint', CB14_LEARN='0', CB14_SOURCE='')),
        'UTS_2': ('cb12.py', dict(CB11_MIN_UTIL='0.5', CB11_SEARCH='golden')),
    }
    jobs = [(m, c, s) for m in methods for s in seeds(o.seeds) for c in o.capitals]

    def one(j):
        m, c, s = j
        script, env = methods[m]
        return j, run(script, f'igbev_{o.tag}_{m.lower()}_c{c:g}_s{s}', c, s, env, o.days)

    with ThreadPoolExecutor(o.workers) as ex:
        done = list(ex.map(one, jobs))
    rows = []
    for (m, c, s), f in done:
        p, apr = profit(f)
        rows.append(dict(method=m, capital=c, seed=s, profit_m=round(p, 4), final_apr=round(apr, 4)))
    out = RES / f'igb_{o.tag}_eval.csv'
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'eval: {out}')
    for m in methods:
        for c in o.capitals:
            v = [r['profit_m'] for r in rows if r['method'] == m and r['capital'] == c]
            print(f'  {m:8s} {c:>5g}M  mean {sum(v) / len(v):.3f}M  (n={len(v)})')
        v = [r['profit_m'] for r in rows if r['method'] == m]
        print(f'  {m:8s}   all  mean {sum(v) / len(v):.3f}M per run')


def cells(o):
    return [(c, sh, s) for s in seeds(o.seeds) for sh in o.shocks for c in o.capitals]


def cell_name(c, sh, s):
    return f'c{c:g}_sh{str(sh).replace(".", "p")}_s{s}'


def train_floor(o):
    """Floor bandit (BE+0/1/2 with every rate decision; user 2026-12-11).  The rate table is the trained one, frozen (the bounds work as
    trained); only the floor table learns.  Rounds and merging as in train()."""
    rate_table = str(RES / f'igb_{o.rate_tag}_table.json')
    jobs = cells(o)
    per = -(-len(jobs) // o.rounds)
    q, n, src = {}, {}, ''
    for k in range(o.rounds):
        batch = jobs[k * per:(k + 1) * per]
        env = dict(CB14_SOURCE=rate_table, CB14_LEARN='0', CB14_EPSILON='0', CB14_FLOOR='bandit', CB14_FLOOR_LEARN='1',
                   CB14_FLOOR_EPSILON=str(o.epsilon), CB14_FLOOR_SOURCE=src)
        print(f'round {k + 1}/{o.rounds}: {len(batch)} runs', flush=True)
        with ThreadPoolExecutor(o.workers) as ex:
            folders = list(ex.map(lambda j: run('cb14.py', f'igbfl_{o.tag}_r{k + 1}_{cell_name(*j)}', j[0], j[2], env, o.days,
                                                shock=j[1], floor=True), batch))
        runs = []
        for f in folders:
            fl = json.loads((f / 'search.json').read_text(encoding='utf-8'))['floor']
            runs.append((fl['q'], fl['n']))
            p, apr = profit(f)
            print(f'  {f.name}: {p:.3f}M, final {apr:.2f}%, floor decisions {len(fl["decisions"])}', flush=True)
        q, n = merge((q, n), runs)
        out = RES / f'igbfl_{o.tag}_round{k + 1}.json'
        out.write_text(json.dumps(dict(floor=dict(offsets=[0., 1., 2.], q=q, n=n), note=f'after round {k + 1}'), indent=1),
                       encoding='utf-8')
        src = str(out)
    final = RES / f'igbfl_{o.tag}_table.json'
    final.write_text(json.dumps(dict(floor=dict(offsets=[0., 1., 2.], q=q, n=n), rate_table=rate_table,
                                     note=f'seeds {o.seeds}, capitals {o.capitals}, shocks {o.shocks}, {o.rounds} rounds, '
                                          f'epsilon {o.epsilon}'), indent=1), encoding='utf-8')
    print(f'floor table: {final}')
    for c in sorted(n):
        print(f'  {c:36s} n={n[c]}  Q(BE+0,+1,+2)={[round(v, 4) for v in q[c]]}')


def eval_floor(o):
    rate_table = str(RES / f'igb_{o.rate_tag}_table.json')
    frozen = dict(CB14_SOURCE=rate_table, CB14_LEARN='0', CB14_EPSILON='0')
    methods = {'IGB_floor': dict(frozen, CB14_FLOOR='bandit', CB14_FLOOR_SOURCE=str(RES / f'igbfl_{o.tag}_table.json'),
                                 CB14_FLOOR_LEARN='0', CB14_FLOOR_EPSILON='0')}
    for k in (0, 1, 2):
        methods[f'IGB_BE{k}'] = dict(frozen, CB14_FLOOR='fixed', RL_BE_OFFSET=str(k))
    jobs = [(m, j) for m in methods for j in cells(o)]

    def one(job):
        m, (c, sh, s) = job
        return job, run('cb14.py', f'igbflev_{o.tag}_{m.lower()}_{cell_name(c, sh, s)}', c, s, methods[m], o.days, shock=sh, floor=True)

    with ThreadPoolExecutor(o.workers) as ex:
        done = list(ex.map(one, jobs))
    rows = []
    for (m, (c, sh, s)), f in done:
        p, apr = profit(f)
        rows.append(dict(method=m, capital=c, shock=sh, seed=s, profit_m=round(p, 4), final_apr=round(apr, 4)))
    out = RES / f'igbfl_{o.tag}_eval.csv'
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'eval: {out}')
    for sh in o.shocks:
        line = ', '.join(f'{m} {sum(r["profit_m"] for r in rows if r["method"] == m and r["shock"] == sh) / max(1, sum(1 for r in rows if r["method"] == m and r["shock"] == sh)):.3f}'
                         for m in methods)
        print(f'  shock {sh}: {line}  (M per run)')
    for m in methods:
        v = [r['profit_m'] for r in rows if r['method'] == m]
        print(f'  {m:10s} all  mean {sum(v) / len(v):.3f}M per run (n={len(v)})')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['train', 'eval', 'trainfloor', 'evalfloor'])
    p.add_argument('--tag', required=True)
    p.add_argument('--rate-tag', default='t1', help='floor modes: the trained rate table igb_<rate-tag>_table.json (kept frozen)')
    p.add_argument('--shocks', type=float, nargs='+', default=[0., 0.5, 1., 1.5], help='floor modes only')
    p.add_argument('--seeds', required=True)
    p.add_argument('--capitals', type=float, nargs='+', default=[30, 60, 100])
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--epsilon', type=float, default=0.2)
    p.add_argument('--workers', type=int, default=30)
    p.add_argument('--days', type=int, default=365)
    o = p.parse_args()
    RES.mkdir(exist_ok=True)
    dict(train=train, eval=evaluate, trainfloor=train_floor, evalfloor=eval_floor)[o.mode](o)


if __name__ == '__main__':
    main()
