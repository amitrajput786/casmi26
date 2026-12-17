# How similar are the competitors in the REAL pipeline lists (e160 final top-25) to the truth / to rank 1?
import json, numpy as np, pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem, rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
H = '/home/amit/casmi26'
def mol(s): return Chem.MolFromSmiles(s)
def fp(m): return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)
def ik(m): return Chem.MolToInchiKey(m)[:14]
for T, f in (('VAL-C', 'e160s8a_C.json'), ('VAL-R', 'e160s8a_valr.json')):
    d = json.load(open(f'{H}/exp_spine/s8/{f}'))
    if T == 'VAL-C': truth = {m: m for m in d['final']}
    else:
        tt = pd.read_csv(f'{H}/exp_spine/s12/valr_truth.csv'); truth = {m: ik(mol(s)) for m, s in zip(tt.molecule_id, tt.smiles)}
    s_r1_top5, s_truth_best, same_f, truth_r1 = [], [], [], []
    for m, L in d['final'].items():
        ms = [mol(s) for s in L[:25]]
        if any(x is None for x in ms[:5]) or len(ms) < 5: continue
        F = [fp(x) for x in ms]; fo = [rdMolDescriptors.CalcMolFormula(x) for x in ms]
        s_r1_top5 += [DataStructs.TanimotoSimilarity(F[0], F[i]) for i in range(1, 5)]
        same_f.append(np.mean([fo[i] == fo[0] for i in range(1, 5)]))
        ti = [i for i, x in enumerate(ms) if ik(x) == truth[m]]
        if ti:
            truth_r1.append(ti[0] == 0)
            s_truth_best.append(max(DataStructs.TanimotoSimilarity(F[ti[0]], F[i]) for i in range(len(F)) if i != ti[0]))
    print(f'{T}: lists {len(same_f)} | ranks 2-5 vs rank 1: median Tanimoto {np.median(s_r1_top5):.2f}, same formula {np.mean(same_f):.0%} '
          f'| closest competitor to the TRUTH: median Tanimoto {np.median(s_truth_best):.2f} (ENV lineups: 0.41) | truth at rank 1 {np.mean(truth_r1):.0%}')
