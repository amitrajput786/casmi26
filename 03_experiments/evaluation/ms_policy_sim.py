# Offline policy sims on the dumped cell-B GLACIER scores (same z as the cell: (analog - ref) / std(list + analogs)).
# Policies: rank-2 insert (D, K analogs) and rank-1 replacement (analog to rank 1 when z vs rank 1 >= R; else rank-2 rule D=0.1).
import json, sys, math, numpy as np, pandas as pd, polars as pl
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
H = '/home/amit/casmi26'; GL = sys.argv[1] if len(sys.argv) > 1 else 'base'
K = {}
def ik(s):
    if s not in K:
        m = Chem.MolFromSmiles(s); K[s] = Chem.MolToInchiKey(m)[:14] if m else None
    return K[s]
def rr(L, t):
    for i, s in enumerate(L[:25]):
        if ik(s) == t: return 1 / (i + 1)
    return 0.0
sets = {}
d = json.load(open(f'{H}/exp_spine/s8/e160s8a_C.json')); sets['C'] = (d['final'], {m: m for m in d['final']})
gs = pl.read_parquet(f'{H}/exp_spine/B3_gl_scores.parquet').to_pandas()
FB = {m: g.sort_values('S0', ascending=False).smiles.tolist()[:25] for m, g in gs.groupby('molecule_id')}
qv = pl.read_parquet(f'{H}/runs/val_queries.parquet').to_pandas(); sets['B3'] = (FB, dict(zip(qv.molecule_id, qv.inchikey14)))
def policy(F, out, jobs, D=0.1, KK=1, R=None):
    NL = {}
    for m, L0 in F.items():
        L = list(L0); NL[m] = L
        if m not in jobs: continue
        Lj, an = jobs[m]; dd = out.get(m) or {}
        cands = list(dict.fromkeys(Lj + an))
        pool = np.array([dd[s] for s in cands if dd.get(s) is not None and math.isfinite(dd[s])], float)
        av = sorted([(s, dd[s]) for s in an if dd.get(s) is not None and math.isfinite(dd[s]) and s not in L], key=lambda x: -x[1])
        if pool.size < 3 or not av or dd.get(L[1]) is None: continue
        sd = float(pool.std()) or 1.0
        if R is not None and dd.get(L[0]) is not None and (av[0][1] - dd[L[0]]) / sd >= R:
            NL[m] = ([av[0][0]] + L)[:25]; continue
        ins = [s for s, v in av[:KK] if (v - dd[L[1]]) / sd >= D]
        if ins: NL[m] = ([L[0]] + ins + L[1:])[:25]
    return NL
for S in ('B3', 'C'):
    try: dmp = json.load(open(f'{H}/exp_icet/msdump_{S}_{GL}.json'))
    except FileNotFoundError: print(S, GL, 'no dump yet'); continue
    F, TR = sets[S]; out, jobs = dmp['out'], dmp['jobs']
    b0 = np.mean([rr(F[m], TR[m]) for m in F])
    rows = []
    for D in (0.25, 0.1, 0.0, -0.1):
        for KK in (1, 2, 3):
            rows.append((f'rank2 D={D} K={KK}', dict(D=D, KK=KK)))
    for R in (1.5, 1.0, 0.75, 0.5, 0.25, 0.0):
        rows.append((f'rank1 R={R} (+rank2 D=0.1)', dict(D=0.1, KK=1, R=R)))
        rows.append((f'rank1 R={R} (+rank2 D=0.0)', dict(D=0.0, KK=1, R=R)))
    for name, kw in rows:
        NL = policy(F, out, jobs, **kw)
        r = {m: (rr(F[m], TR[m]), rr(NL[m], TR[m])) for m in F}
        dm = np.mean([b - a for a, b in r.values()])
        r1w = sum(a < 1 and b == 1 for a, b in r.values()); r1l = sum(a == 1 and b < 1 for a, b in r.values())
        print(f'{S} {GL} {name:28s} dMRR {dm:+.4f} | better {sum(b > a for a, b in r.values()):3d} worse {sum(b < a for a, b in r.values()):3d} | r1 wins {r1w} losses {r1l}', flush=True)
    print(f'{S} {GL} base MRR {b0:.4f} lists {len(F)} jobs {len(jobs)}')
