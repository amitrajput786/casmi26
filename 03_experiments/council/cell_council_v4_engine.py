# ===== ENGINE COUNCIL v4-MULTI (Amit / Claude, 13 Dec 21:00): 5 output files (v3 + GL-T-led sub_gllead) for an LB dose-response. Base = ENGINE COUNCIL v2 (13 Dec): rank-1 decided by agreement of forward + inverse + neural judges =====
# LEAD = ICE (= ICE-T weights in this notebook); SUPPORT = FragX v3 (ours, inverse/fragment GNN, private pack casmi26-s11c-ortho-pack)
# + GLACIER + V10 + V9 (e160 members from _C2_E160_STATE). Within-list z over the final top 25.
# Rule (ICE-covered lists, library_max < 0.825): c* = best same-formula candidate in ranks 2..5 by LEAD; c* -> rank 1 iff
# z_lead(c*) - z_lead(r1) >= 0.5 AND >= 3 of 4 SUPPORT judges prefer c* by >= 0.5.  If FragX cannot run: all 3 of {GL, V10, V9} must agree.
# Validation (exact cell, live FragX, real e160 lists): VAL-C 24 fires 8W/0L | VAL-R 5 fires 3W/1L. Fallback offline: VAL-C 8W/0L, VAL-R 2W/0L.
# Commit run = dry run. Any error / time guard -> submission.csv byte-identical.
CN_K, CN_M_LEAD, CN_M_SUP, CN_N_AGREE, CN_CAP, CN_LIB_GUARD = 3, 0.5, 0.5, 3, 60, 0.825
CN_V1_M_LEAD, CN_V1_N = 0.5, 3
CN_START_MAX_H, CN_FRAGX_BUDGET_S = 8.85, 600
CN_FRAGX_SHA = '3d4555be27a52aa22bf1e1bcfd473122f8ee3b25ef7f4cb1e21c13c33e4c2553'
import json as _cnj, os as _cno, time as _cnt, traceback as _cntb, collections as _cnc, glob as _cng, sys as _cns, hashlib as _cnh
import pandas as _cnpd, math as _cnm, numpy as _cnnp
_CN_AD = {'[M+H]+': 0, '[M-H]-': 1, '[M+Na]+': 2, '[M+NH4]+': 3, '[M+CH2O2-H]-': 4}
_CN_CEL = {(40, 1): [40.], (20, 1): [20.], (60, 1): [60.], (40, 3): [20., 40., 60.], (30, 2): [20., 40.], (40, 2): [20., 60.], (50, 2): [40., 60.]}

def _cn_ce(v):
    try: return [float(x) for x in _cnnp.atleast_1d(_cnnp.asarray(v, dtype=float)) if _cnnp.isfinite(x) and 0 < float(x) < 300]
    except Exception: return []

def _cn_deiso(mz, it, prec):                                   # = S11C _sc_deiso (13C companions removed), same as FragX v3 eval
    it = _cnnp.asarray(it, _cnnp.float32).copy(); mz = _cnnp.asarray(mz, _cnnp.float64); k = it > 0
    if k.sum() < 2: return it
    d = mz[None, :] - mz[:, None]; tol = _cnnp.maximum(10e-6 * mz, 0.003)[None, :]
    cand = (_cnnp.abs(d - 1.00335) <= tol) & (it[:, None] > it[None, :]) & k[:, None] & k[None, :]
    if not cand.any(): return it
    nC = _cnnp.minimum(mz // 12, prec // 12)[:, None]; ratio = it[None, :] / _cnnp.maximum(it[:, None], 1e-12)
    it[(cand & (ratio <= nC * 0.011 + 0.05)).any(0)] = 0; return it

def _cn_fragx(mols, test_path, budget, audit, root='/kaggle/input'):
    """FragX v3 scores {mid: {smiles: cosine}} for the given lists (= S11C _sc_fragx)."""
    import torch
    ck_hits = sorted(_cng.glob(_cno.path.join(root, '**', 'fragx', 'fragx_v3.pt'), recursive=True), key=len)
    assert ck_hits, 'fragx_v3.pt not found'
    ckp = ck_hits[0]; fdir = _cno.path.dirname(ckp)
    assert _cnh.sha256(open(ckp, 'rb').read()).hexdigest() == CN_FRAGX_SHA, 'fragx_v3.pt sha mismatch'
    if fdir not in _cns.path: _cns.path.insert(0, fdir)
    import fragnn2_feat as G, fragnn2_model as FM
    te = _cnpd.read_parquet(test_path, columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'collision_energy_ev'])
    te = te[te.molecule_id.astype(str).isin(set(mols))]
    spec = {}
    for r in te.itertuples(index=False):
        mz = _cnnp.asarray(r.ms2_mzs, _cnnp.float32); it0 = _cnnp.asarray(r.ms2_normalized_intensities, _cnnp.float32); pr = float(r.precursor_mz)
        a = str(r.adduct); cel = _cn_ce(r.collision_energy_ev); ce, nce = (float(_cnnp.mean(cel)), float(len(cel))) if cel else (-1.0, 0.0)
        spec.setdefault(str(r.molecule_id), []).append((mz, _cn_deiso(mz, it0, pr), pr, _CN_AD.get(a, 0 if a.endswith('+') else 1), ce, nce))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(ckp, map_location=dev, weights_only=False)
    m = FM.FragNN2(D=ck['cfg']['D'], L=ck['cfg']['L']).to(dev); m.load_state_dict(ck['state']); m.eval()
    def conds(ce, nce):
        if ce is None or ce <= 0: return [(-1.0, 0.0)]
        L = _CN_CEL.get((int(round(ce)), int(round(nce)))); return [(c, 1.0) for c in L] if L else [(float(ce), float(nce))]
    t0 = _cnt.time(); out = {}
    with torch.no_grad():
        for mid, L in mols.items():
            if _cnt.time() - t0 > budget: audit['fragx_budget_hit'] = True; break
            sc = {}
            for s in L:
                try: gr = G.mol_graph2(s)
                except Exception: gr = None
                if gr is None: continue
                gd = FM.to_dev(gr, dev); enc = m.encode(gd); cr = []
                for mz, it, prec, ad, ce, nce in spec.get(mid) or []:
                    om, oi = FM.obs(mz, it, prec, dev)
                    if om.numel() == 0: continue
                    neg = int(ad) in FM.NEG_AD
                    ps = [torch.softmax(m.spectrum(gd, enc, FM.cond_vec(ad, c, n_, dev), neg).reshape(-1), 0) for c, n_ in conds(ce, nce)]
                    p_ = (ps[0] if len(ps) == 1 else torch.stack(ps).mean(0)).double()
                    cr.append(float(FM.cosine(m.ion_masses(gd, neg), p_, om, oi.double())))
                if cr: sc[s] = float(_cnnp.mean(cr))
            out[mid] = sc
    audit['fragx_lists'] = len(out); audit['fragx_s'] = round(_cnt.time() - t0, 1)
    return out

# ---- v3-MULTI: variants (name -> rule). 'safe' = Council v2 exactly and goes to submission.csv. ----
# judges in a rule: 'gl','v10','v9','fx' (FragX). need = how many of them must prefer the challenger by >= m_sup.
CN_VARIANTS = {  # lead: judge whose within-list z picks the challenger (ice = ICE-T B, gl = GL-T in S16)
    'safe':   dict(K=3, m_lead=0.5,  m_sup=0.5, judges=('gl', 'v10', 'v9', 'fx'), need=3, fb_judges=('gl', 'v10', 'v9'), fb_need=3, cap=60, lead='ice'),
    'mid':    dict(K=5, m_lead=0.75, m_sup=1.0, judges=('gl', 'v10', 'v9', 'fx'), need=2, fb_judges=('gl', 'v10', 'v9'), fb_need=2, cap=60, lead='ice'),
    'engine': dict(K=5, m_lead=0.75, m_sup=0.5, judges=('gl',), need=1, fb_judges=('gl',), fb_need=1, cap=120, lead='ice'),
    'gllead': dict(K=5, m_lead=1.0, m_sup=0.0, judges=('ice',), need=1, fb_judges=('ice',), fb_need=1, cap=120, lead='gl'),
}
CN_SUBMIT = 'engine'   # Kaggle accepts ONLY submission.csv here -> the variant that goes into submission.csv (safe|none|mid|engine|gllead)
CN_FILES = {'safe': 'submission.csv', 'none': 'sub_none.csv', 'mid': 'sub_mid.csv', 'engine': 'sub_engine.csv', 'gllead': 'sub_gllead.csv'}

def _cn_run(work='/kaggle/working', g=None, root='/kaggle/input'):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN')); t0 = _cnt.time(); el = (t0 - float(g['NB_T0'])) / 3600
    sub_path = _cno.path.join(work, 'submission.csv')
    sub = _cnpd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles']
    ids = [str(m) for m in sub.molecule_id]
    sub.to_csv(_cno.path.join(work, CN_FILES['none']), index=False)          # 'none' = the stack without Council
    audit = dict(rerun=rerun, session_h=round(el, 3), version='v3-multi', variants={})
    picks_by = {v: {} for v in CN_VARIANTS}
    try:
        if rerun and el > CN_START_MAX_H:
            raise RuntimeError(f'time guard: session {el:.2f} h')
        S = g.get('_C2_E160_STATE'); assert isinstance(S, dict), 'no e160 state'
        ice = S.get('_ice_out') or {}
        mem = {'gl': S.get('_gl_out') or {}, 'v10': S.get('_v10_out') or {}, 'v9': S.get('_v9_out') or {}}
        formula, key = g['_c2_chem'](); lib = g['_c2_libmax'](work, g); zf = g['_c2_z']
        st = _cnc.Counter(); pre = []
        kmax = max(r['K'] for r in CN_VARIANTS.values()); m_lead_min = min(r['m_lead'] for r in CN_VARIANTS.values())
        for mid, x in zip(ids, sub.smiles):                     # pass 1: lead-judge (ICE) challengers per K
            L = list(dict.fromkeys([t for t in x.split(';') if t]))[:25]
            if len(L) < 2: continue
            di = ice.get(mid) or {}
            if not any(v is not None for v in di.values()): st['ice_blind'] += 1; continue
            if rerun and lib.get(mid, 0.0) >= CN_LIB_GUARD: st['lib_guard'] += 1; continue
            zi = zf(L, di); r1 = L[0]; f1 = formula(r1)
            if not f1 or not _cnm.isfinite(zi.get(r1, _cnm.nan)): continue
            ch = {k: [s for s in L[1:k] if formula(s) == f1 and _cnm.isfinite(zi.get(s, _cnm.nan)) and key(s) != key(r1)] for k in (3, kmax)}
            best = {k: (max(v, key=lambda s: zi[s]) if v else None) for k, v in ch.items()}
            if best[kmax] is None: continue
            if zi[best[kmax]] - zi[r1] >= m_lead_min: pre.append((mid, L, r1, best, zi))
        audit['lead_candidates'] = len(pre)
        pre_gl = []                                             # pass 1b: GL-T-led challengers (variant gllead)
        glo = mem['gl']; k_gl = max([r['K'] for r in CN_VARIANTS.values() if r.get('lead') == 'gl'] or [5])
        for mid, x in zip(ids, sub.smiles):
            L = list(dict.fromkeys([t for t in x.split(';') if t]))[:25]
            if len(L) < 2: continue
            dg = glo.get(mid) or {}
            if not any(v is not None for v in dg.values()): st['gl_blind'] += 1; continue
            if rerun and lib.get(mid, 0.0) >= CN_LIB_GUARD: continue
            zg = zf(L, dg); r1 = L[0]; f1 = formula(r1)
            if not f1 or not _cnm.isfinite(zg.get(r1, _cnm.nan)): continue
            ch = [s for s in L[1:k_gl] if formula(s) == f1 and _cnm.isfinite(zg.get(s, _cnm.nan)) and key(s) != key(r1)]
            if not ch: continue
            c = max(ch, key=lambda s: zg[s])
            pre_gl.append((mid, L, r1, {3: c, kmax: c, k_gl: c}, zg))
        audit['gl_lead_candidates'] = len(pre_gl)
        mem['ice'] = ice
        fx = None
        try:                                                    # FragX v3 once, on every list any variant could fire
            tp = _cno.path.join(str(g.get('COMP')), 'test.parquet')
            if not rerun:
                smoke = {m: [t for t in x.split(';') if t][:25] for m, x in list(zip(ids, sub.smiles))[:3]}
                sa = {}; sm = _cn_fragx(smoke, tp, 120, sa, root)
                print(f'[council] FRAGX SMOKE OK lists {len(sm)} scored {sum(len(v) for v in sm.values())}', flush=True)
            fx = _cn_fragx({mid: L for mid, L, *_ in pre}, tp, CN_FRAGX_BUDGET_S, audit, root)
        except Exception as ex:
            audit['fragx_error'] = repr(ex)[:300]
            if not rerun: print(f'[council] FRAGX ERROR {audit["fragx_error"]}', flush=True)
        use_fx = fx is not None and audit.get('fragx_lists', 0) == len(pre)
        if fx is not None: mem['fx'] = fx
        for vn, R in CN_VARIANTS.items():
            judges, need = (R['judges'], R['need']) if (use_fx or 'fx' not in R['judges']) else (R['fb_judges'], R['fb_need'])
            cands = []
            for mid, L, r1, best, zi in (pre_gl if R.get('lead') == 'gl' else pre):
                c = best[3] if R['K'] == 3 else best[kmax]
                if c is None: continue
                ml = zi[c] - zi[r1]
                if ml < R['m_lead']: continue
                agree = 0
                for j in judges:
                    z = zf(L, mem.get(j, {}).get(mid) or {})
                    if _cnm.isfinite(z.get(c, _cnm.nan)) and _cnm.isfinite(z.get(r1, _cnm.nan)) and z[c] - z[r1] >= R['m_sup']: agree += 1
                if agree >= need:
                    cands.append(dict(mid=mid, lead=r1, chal=c, rank=L.index(c) + 1, m_lead=round(ml, 3), agree=agree))
            cands.sort(key=lambda e: -e['m_lead']); sel = cands[:R['cap']]
            picks_by[vn] = {e['mid']: (e['lead'], e['chal']) for e in sel}
            audit['variants'][vn] = dict(judges=list(judges), need=need, eligible=len(cands), fired=len(sel), fires=sel)
        audit['stats'] = dict(st); audit['fragx_used'] = use_fx
    except Exception:
        if not rerun: raise
        audit['error'] = _cntb.format_exc()[-1200:]; picks_by = {v: {} for v in CN_VARIANTS}
    def _apply(picks):
        def _sw(m, x):
            if m not in picks: return x
            L = [t for t in x.split(';') if t]; lead, chal = picks[m]
            assert L[0] == lead and chal in L[1:]
            return ';'.join([chal, lead] + [t for t in L[1:] if t != chal])
        res = sub.assign(smiles=[_sw(m, x) for m, x in zip(ids, sub.smiles)])
        for a, b in zip(sub.smiles, res.smiles):
            assert _cnc.Counter(a.split(';')) == _cnc.Counter(b.split(';'))
        return res
    # non-default variant files first (each falls back to the unchanged stack on any error)
    for vn in ('mid', 'engine', 'gllead'):
        p = _cno.path.join(work, CN_FILES[vn])
        try: _apply(picks_by[vn]).to_csv(p, index=False); audit['variants'].setdefault(vn, {})['written'] = True
        except Exception: sub.to_csv(p, index=False); audit['variants'].setdefault(vn, {})['written'] = 'fallback ' + _cntb.format_exc()[-300:]
    audit['seconds'] = round(_cnt.time() - t0, 1)
    _cnj.dump(audit, open(_cno.path.join(work, 'council_audit.json'), 'w'), indent=1, default=str)
    fired = {v: len(p) for v, p in picks_by.items()}
    if not rerun:
        print(f'[council] commit dry run ok (submission.csv unchanged): v4-multi SUBMIT={CN_SUBMIT} would fire {fired} | fragx_used {audit.get("fragx_used")} '
              f'lead_cands {audit.get("lead_candidates")} fragx_lists {audit.get("fragx_lists")} fragx_error {audit.get("fragx_error")}', flush=True)
        return audit
    assert CN_SUBMIT in ('none',) + tuple(CN_VARIANTS), CN_SUBMIT
    _pk = {} if CN_SUBMIT == 'none' else picks_by[CN_SUBMIT]
    if not _pk:
        print(f'[council] submission.csv NO CHANGE ({CN_SUBMIT}) | fired {fired}', flush=True); return audit
    res = _apply(_pk)
    sub.to_csv(_cno.path.join(work, 'submission_pre_council.csv'), index=False)
    tmp = sub_path + '.cn_tmp'; res.to_csv(tmp, index=False)
    assert _cnpd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _cno.replace(tmp, sub_path)
    print(f'[council] v4-multi fired {fired} | submission.csv = {CN_SUBMIT} | stats {audit.get("stats")}', flush=True)
    return audit

try:
    _cn_run()
except Exception:
    _cntb.print_exc()
    if not IS_RERUN:
        raise
    print('[council] unexpected error: submission.csv left unchanged', flush=True)
