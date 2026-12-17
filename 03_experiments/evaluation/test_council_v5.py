# Council v5 gated: rescues (W) vs damages (L) on real e160 lists, production judges (ICE-T B, GL-T or GL-T2), sweep Q / M / K.
# VAL-R = enveda-np-examples (host-measured, test-like; public anchor scorers leaked -> damages pessimistic). VAL-C = other set.
import json, os, sys, tempfile, time, itertools, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
H = '/home/amit/casmi26'; GLF = sys.argv[1] if len(sys.argv) > 1 else 'p3_glt'
c38 = open(f'{H}/exp_icet/c38_copy.py').read(); c38 = c38[:c38.index("if __name__ != 'c2_test':")]
base = open(f'{H}/kaggle_s13/cell_council_v5.py').read()
k = lambda s: (lambda m: Chem.MolToInchiKey(m)[:14] if m else None)(Chem.MolFromSmiles(s))
grid = [(q, m, K) for q in (0.10, 0.20, 0.30, 1.0) for m in (0.5, 1.0) for K in (3,)] + [(0.20, 0.5, 2), (0.20, 0.5, 5)]
for tag, ef in (('R', 'e160s8a_valr.json'), ('C', 'e160s8a_C.json')):
    d = json.load(open(f'{H}/exp_spine/s8/{ef}'))
    if tag == 'C': truth = {m: m for m in d['final']}
    else:
        T = pd.read_csv(f'{H}/exp_spine/s12/valr_truth.csv'); truth = {m: k(s) for m, s in zip(T.molecule_id, T.smiles)}
    for q, mm, K in grid:
        cell = base.replace('CN5_K, CN5_M, CN5_Q, CN5_CAP, CN5_LIB_GUARD = 3, 0.5, 0.20, 25, 0.825',
                            f'CN5_K, CN5_M, CN5_Q, CN5_CAP, CN5_LIB_GUARD = {K}, {mm}, {q}, 25, 0.825')
        S = dict(d['members']); S['_audit'] = d['audit']
        S['_ice_out'] = json.load(open(f'{H}/exp_icet/p3_iceB_{tag}.json')); S['_gl_out'] = json.load(open(f'{H}/exp_icet/{GLF}_{tag}.json'))
        work = tempfile.mkdtemp()
        pd.DataFrame({'molecule_id': list(d['final']), 'smiles': [';'.join(L[:25]) for L in d['final'].values()]}).to_csv(f'{work}/submission.csv', index=False)
        g = {'IS_RERUN': True, 'NB_T0': time.time(), '_C2_E160_STATE': S, 'COMP': work, '__name__': 'nb'}
        exec(compile(c38, 'c38', 'exec'), g)
        exec(compile(cell.replace("    _c5_run()\n", f"    _c5_run(work='{work}')\n"), 'c5', 'exec'), g)
        a = json.load(open(f'{work}/council_v5_audit.json')); F = a.get('fires', [])
        W = sum(k(e['chal']) == truth[e['mid']] for e in F); L = sum(k(e['lead']) == truth[e['mid']] for e in F)
        print(f'{tag} {GLF} Q={q:.2f} M={mm} K={K}: lists {a.get("lists_with_challenger")} agree {a.get("engine_agree")} '
              f'fired {len(F):2d}  rescues {W:2d}  damages {L:2d}  net {W - L:+d}  err {str(a.get("error"))[:60]}', flush=True)
print('TEST_V5_DONE')
