# Offline approximation of the e160 same-formula fusion of ranks 2-25 (rank 1 locked) under different weights.
# score(c) = sum_j lam_j * z_j(c) over judges [ICE, GL, V10, V9, CP, V11] (missing judge -> renormalise) + prior 1/(pos+1) * PW;
# candidates with the rank-1 formula are reordered among their own slots; others keep their slots.
import json, sys, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
H = '/home/amit/casmi26'; PW = 0.5
K = {}; F = {}
def key(s):
    if s not in K:
        m = Chem.MolFromSmiles(s); K[s] = Chem.MolToInchiKey(m)[:14] if m else s; F[s] = rdMolDescriptors.CalcMolFormula(m) if m else None
    return K[s]
W = {'default': [0.25, 0.25, 0.22, 0.10, 0.10, 0.08], 'lowsim': [0.10, 0.10, 0.40, 0.18, 0.14, 0.08], 'highsim': [0.33, 0.33, 0.15, 0.07, 0.07, 0.05],
     'nosim': [0.0, 0.0, 0.44, 0.22, 0.20, 0.14]}
def z(d, L):
    v = np.array([d.get(c) if d.get(c) is not None else np.nan for c in L], float)
    if np.isfinite(v).sum() < 2: return None
    sd = np.nanstd(v); return (v - np.nanmean(v)) / (sd if sd > 1e-9 else 1.0)
for T, ef, glf in (('VAL-C', 'e160s8a_C.json', 'C'), ('VAL-R(leaked V9/V10)', 'e160s8a_valr.json', 'R')):
    d = json.load(open(f'{H}/exp_spine/s8/{ef}')); M = d['members']
    J = [json.load(open(f'p3_iceB_{glf}.json')), json.load(open(f'p3_glt2_{glf}.json')), M['_v10_out'], M['_v9_out'], M.get('_cp_out', {}), M.get('_v11_out', {})]
    if T.startswith('VAL-C'): truth = {m: m for m in d['final']}
    else:
        tt = pd.read_csv(f'{H}/exp_spine/s12/valr_truth.csv'); truth = {m: key(s) for m, s in zip(tt.molecule_id, tt.smiles)}
    res = {}
    for name, lam in W.items():
        rr = []
        for mid, L0 in d['final'].items():
            L = L0[:25]; t = truth.get(mid)
            if not L or t is None: continue
            for s in L: key(s)
            f1 = F[L[0]]; idx = [i for i in range(1, len(L)) if F[L[i]] == f1]
            if len(idx) >= 2:
                Z = [z(j.get(mid) or {}, L) for j in J]
                sc = []
                for i in idx:
                    num, den = 0.0, 0.0
                    for lj, zj in zip(lam, Z):
                        if zj is not None and np.isfinite(zj[i]) and lj > 0: num += lj * zj[i]; den += lj
                    sc.append((num / den if den else 0.0) + PW / (i + 1))
                order = [idx[k] for k in np.argsort(-np.array(sc), kind='stable')]
                L = list(L); new = list(L)
                for slot, src in zip(idx, order): new[slot] = L[src]
                L = new
            pos = [i for i, s in enumerate(L) if K[s] == t]
            rr.append(1 / (pos[0] + 1) if pos else 0.0)
        res[name] = np.mean(rr)
    base = np.mean([1 / ([i + 1 for i, s in enumerate(L0[:25]) if K.get(s) == truth.get(m)] + [10 ** 9])[0] if truth.get(m) else 0 for m, L0 in d['final'].items()])
    print(T, '| e160 as is MRR %.4f |' % base, ' | '.join(f'{k} {v:.4f}' for k, v in res.items()), flush=True)
