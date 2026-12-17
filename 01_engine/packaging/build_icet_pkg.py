"""Build the ICE-T package = casmi26-iceberg with (1) ICE-T inten.pt, (2) runner predicting stepped CE per energy + merge
(ICE-T was trained that way), (3) optional [M-H]- coverage in the runner (variant B; fuse.build_ice_input still filters,
so GLACIER inputs are unchanged).
usage: python build_icet_pkg.py <inten_ckpt> <out_dir> [A|B]
"""
import os, sys, shutil, re, json, hashlib
ck, out, var = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else 'A')
SRC = '/home/amit/casmi26/fwsim/casmi26-iceberg'
if os.path.exists(out): shutil.rmtree(out)
shutil.copytree(SRC, out, ignore=shutil.ignore_patterns('__pycache__'))
shutil.copyfile(ck, os.path.join(out, 'ckpt', 'inten.pt'))
r = open(os.path.join(out, 'ice_runner.py')).read()

PATCH = '''
# ===== ICE-T patch (Claude, 12 Dec): stepped CE predicted per energy and merged; optional [M-H]- coverage =====
ICET_NEG = %s
ICET_SUMMED = %s
def _icet_ces(sp):
    v = sp.get('ce_ev') or []
    return tuple(sorted({float(x) for x in v if x is not None}))
def is_covered(sp):
    md = sp.get('mode')
    pos = (md == 1) or (isinstance(md, str) and md.lower() in ('positive', 'pos', '+', '1'))
    neg = isinstance(md, str) and md.lower() in ('negative', 'neg', '-')
    return bool((pos and sp.get('adduct') in COV) or (ICET_NEG and neg and sp.get('adduct') == '[M-H]-'))
def _icet_pos_cov(sp):
    md = sp.get('mode')
    return ((md == 1) or (isinstance(md, str) and md.lower() in ('positive', 'pos', '+', '1'))) and sp.get('adduct') in COV
def molecule_plan(mol):
    out = []
    has_pos = any(_icet_pos_cov(s) for s in (mol.get('spectra') or []))
    for sp in mol.get('spectra') or []:
        if not is_covered(sp):
            continue
        if ICET_NEG == 'dual' and not _icet_pos_cov(sp) and not has_pos:
            continue                                   # variant D: [M-H]- only for dual-polarity molecules
        qm, qp = prep_spectrum(sp); ces = _icet_ces(sp)
        cl = ces if (ICET_SUMMED and len(ces) > 1) else (ce_bucket(spectrum_ce(sp)),)
        out.append((qm, qp, sp['adduct'], instr_token(sp), tuple(ce_bucket(c) for c in cl)))
    return out
def molecule_jobs(plan, cands):
    J = set()
    for _, _, ad, ins, cl in plan:
        for c in cands:
            for ce in cl:
                for e in ((ce,) if np.isfinite(ce) else SUM_CE):
                    J.add((c, ad, ins, e))
    return J
def _icet_pred(cache, c, ad, ins, ce):
    if np.isfinite(ce):
        return cache.get((c, ad, ins, ce))
    parts = [cache.get((c, ad, ins, e)) for e in SUM_CE]
    parts = [p for p in parts if p is not None]
    return merge(parts) if len(parts) == len(SUM_CE) else None
def score_molecule(plan, cands, cache):
    res = {}
    for c in cands:
        sims = []
        for qm, qp, ad, ins, cl in plan:
            preds = [_icet_pred(cache, c, ad, ins, ce) for ce in cl]
            if any(p is None for p in preds):
                continue
            pr = preds[0] if len(preds) == 1 else merge(preds)
            pm, pp = prep_query(pr[0], pr[1], FLOOR, TOPK, POWER, ENTW)
            s = entropy_sim(qm, qp, pm, pp, TOL, PPM)
            if np.isfinite(s):
                sims.append(s)
        res[c] = float(np.mean(sims)) if sims else None
    return res
''' % ({'B': "True", 'D': "'dual'"}.get(var, 'False'), 'True' if var in ('A', 'B') else 'False')
marker = '\n# ---------------------------------------------------------------------------------------------------- main ---------'
assert marker in r, 'runner layout changed'
if var != 'P2A':                      # P2A = new weights only, runner exactly as in P2a (pos only, mean CE)
    r = r.replace(marker, PATCH + marker, 1)
open(os.path.join(out, 'ice_runner.py'), 'w').write(r)
if var in ('B', 'D'):
    fp = os.path.join(out, 'fuse.py'); fu = open(fp).read()
    old = "            if covered_only and not (sp['mode'] == 'positive' and sp['adduct'] in ('[M+H]+', '[M+Na]+')):"
    new = "            if covered_only and not (sp['mode'] == 'positive' and sp['adduct'] in ('[M+H]+', '[M+Na]+')) and not (sp['mode'] == 'negative' and sp['adduct'] == '[M-H]-'):"
    assert old in fu; fu = fu.replace(old, new, 1)
    if var == 'D':   # negative-only molecules stay ICE-blind (neural rank-1 swap unchanged)
        old2 = "        items.append(dict(mid=str(mid), spectra=spectra, cands=[str(c) for c in cands]))"
        new2 = ("        if covered_only and not any(s['mode'] == 'positive' for s in spectra):\n"
                "            spectra = []\n" + old2)
        assert old2 in fu; fu = fu.replace(old2, new2, 1)
    open(fp, 'w').write(fu)
# manifest: refresh sha256 of changed files so any integrity check sees the real content
mf = os.path.join(out, 'MANIFEST.json')
if os.path.exists(mf):
    m = json.load(open(mf))
    for rel in ('ckpt/inten.pt', 'ice_runner.py', 'fuse.py'):
        p = os.path.join(out, rel); m['files'][rel] = {'bytes': os.path.getsize(p), 'sha256': hashlib.sha256(open(p, 'rb').read()).hexdigest()}
    m['model'] = 'ICE-T (ICEBERG 2.1 + timsTOF/NP contrastive fine-tune of ICEBERG-Score, Claude 12 Dec), variant ' + var
    json.dump(m, open(mf, 'w'), indent=1)
json.dump({'title': 'casmi26-iceberg-t', 'id': 'amit8218/casmi26-iceberg-t', 'licenses': [{'name': 'other'}]},
          open(os.path.join(out, 'dataset-metadata.json'), 'w'))
print('built', out, 'variant', var)
