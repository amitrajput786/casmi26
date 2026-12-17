# Local end-to-end test of the EXACT moonshot cell B on VAL-C (rerun mode): production GL-T2 package, CLIP top-6 stashed analogs,
# e160 final lists as submission.csv. Reports inserts, rescues, damages, MRR delta.
import json, os, tempfile, time, shutil, pandas as pd, polars as pl
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
H = '/home/amit/casmi26'
kin = tempfile.mkdtemp(prefix='kin_'); shutil.copytree(f'{H}/kaggle_s13/glacier-t2', f'{kin}/glacier-t2'); shutil.copytree(f'{H}/kaggle_s13/iceberg-tb', f'{kin}/iceberg-tb')
root = tempfile.mkdtemp(prefix='msroot_'); os.symlink('/tmp/ice_site', f'{root}/ice_site')
comp = tempfile.mkdtemp(prefix='comp_'); pd.read_parquet(f'{H}/runs/valC_queries.parquet').to_parquet(f'{comp}/test.parquet')
d = json.load(open(f'{H}/exp_spine/s8/e160s8a_C.json')); F = d['final']
pd.DataFrame({'molecule_id': list(F), 'smiles': [';'.join(L[:25]) for L in F.values()]}).to_csv(f'{root}/submission.csv', index=False)
inj = pl.read_parquet(f'{H}/exp_spine/C_analog_v3_injected.parquet').to_pandas()
A = {m: g.sort_values('irank').smiles.tolist()[:6] for m, g in inj.groupby('molecule_id')}
c38 = open(f'{H}/exp_icet/c38_copy.py').read(); c38 = c38[:c38.index("if __name__ != 'c2_test':")]
cell = open(f'{H}/kaggle_s13/cell_moonshot_b.py').read().replace("'/kaggle/input'", repr(kin)).replace('/kaggle/working', root)
g = {'IS_RERUN': True, 'NB_T0': time.time(), 'COMP': comp, 'ROOT': root, '_MS_ANALOGS': A, '__name__': 'nb'}
exec(compile(c38, 'c38', 'exec'), g)
t0 = time.time(); exec(compile(cell, 'msb', 'exec'), g); print(f'cell B ran in {time.time() - t0:.0f}s')
K = {}
def ik(s):
    if s not in K:
        m = Chem.MolFromSmiles(s); K[s] = Chem.MolToInchiKey(m)[:14] if m else None
    return K[s]
def rr(L, t):
    for i, s in enumerate(L[:25]):
        if ik(s) == t: return 1 / (i + 1)
    return 0.0
new = pd.read_csv(f'{root}/submission.csv', dtype=str, keep_default_na=False)
NL = {m: x.split(';') for m, x in zip(new.molecule_id, new.smiles)}
a = json.load(open(f'{root}/moonshot_b_audit.json'))
print({k: v for k, v in a.items() if k != 'inserts'})
b0 = sum(rr(F[m], m) for m in F) / len(F); b1 = sum(rr(NL[m], m) for m in F) / len(F)
better = sum(rr(NL[m], m) > rr(F[m], m) for m in F); worse = sum(rr(NL[m], m) < rr(F[m], m) for m in F)
print(f'VAL-C MRR {b0:.4f} -> {b1:.4f} (delta {b1 - b0:+.4f}) | better {better} worse {worse} | rank-1 unchanged: {all(NL[m][0] == F[m][0] for m in F)}')
print('TEST_MS_B_DONE')
