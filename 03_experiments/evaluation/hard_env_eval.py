# Control (audit 2611.28096 style): are our engines still strong when the decoys are NEAR-ISOMERS like the real test lists?
# ENV reserve lists -> keep truth + the K most Tanimoto-similar decoys; top-1 / MRR and margin-precision per judge.
import json, numpy as np, pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')
items = {it['mid']: it for it in json.load(open('env_val_items.json'))}
T = pd.read_csv('env_val_truth.csv', dtype=str); truth = dict(zip(T.molecule_id, T.smiles))
S = {'ICE base': json.load(open('gate_base_env.json')), 'GL base': json.load(open('glgate_base_env.json')),
     'ICE-T B': json.load(open('gate_a4B_env.json')), 'GL-T': json.load(open('glgate_g1best_env.json'))}
FP = {}
def fp(s):
    if s not in FP:
        m = Chem.MolFromSmiles(s); FP[s] = AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m is not None else None
    return FP[s]
def ik(s):
    m = Chem.MolFromSmiles(s); return Chem.MolToInchiKey(m)[:14] if m is not None else s
lists = {}
for m, it in items.items():
    if m not in truth: continue
    t = ik(truth[m]); C = it['cands']; ti = [c for c in C if ik(c) == t]
    if not ti or fp(ti[0]) is None: continue
    dec = [(DataStructs.TanimotoSimilarity(fp(ti[0]), fp(c)), c) for c in C if c != ti[0] and fp(c) is not None]
    lists[m] = (ti[0], sorted(dec, reverse=True))
sims = [d[0][0] for _, d in lists.values() if d]
print(f'lists {len(lists)} | median Tanimoto of the CLOSEST decoy to the truth: {np.median(sims):.2f} | median of ALL decoys: '
      f'{np.median([x for _, d in lists.values() for x, _ in d]):.2f}')
def run(K, judges):
    rr, conf = [], []
    for m, (t, dec) in lists.items():
        C = [t] + [c for _, c in dec[:K]]; tot = np.zeros(len(C)); ok = True
        for j in judges:
            v = np.array([(S[j].get(m) or {}).get(c) for c in C], dtype=float)
            if not np.isfinite(v).all(): ok = False; break
            sd = v.std(); tot += (v - v.mean()) / (sd if sd > 1e-9 else 1.0)
        if not ok: continue
        r = 1 + int((tot > tot[0]).sum()); rr.append(r)
        o = np.sort(tot)[::-1]; conf.append((o[0] - o[1], r == 1))
    rr = np.array(rr); return len(rr), np.mean(1 / rr), np.mean(rr == 1), conf
for K, lab in ((4, 'truth + 4 NEAREST decoys (test-like)'), (99, 'truth + ALL decoys (our gate)')):
    print(f'\n== {lab}')
    for name, js in (('ICE base', ['ICE base']), ('GL base', ['GL base']), ('ICE-T B', ['ICE-T B']), ('GL-T', ['GL-T']), ('GL-T + ICE-T B', ['GL-T', 'ICE-T B'])):
        n, mrr, t1, conf = run(K, js)
        line = f'  {name:15s} n {n:3d}  MRR {mrr:.3f}  top1 {t1:.3f}'
        if K == 4:
            for mm in (0.5, 1.0, 1.5):
                sel = [ok for d, ok in conf if d >= mm]
                line += f' | margin>={mm}: {len(sel) / len(conf):.0%} lists prec {np.mean(sel) if sel else float("nan"):.2f}'
        print(line)
