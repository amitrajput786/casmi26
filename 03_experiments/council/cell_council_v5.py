# ===== COUNCIL v5 GATED (Amit / Claude, 14 Dec): research-driven gated rank-1 swap =====
# Research (MassSpecGym v1.5 audit, MS-AGG, selective prediction): keep the anchor; let our engines take rank 1 ONLY where the
# anchor is least sure. Rule per list (ICE-and-GL-covered, library_max < 0.825):
#   c = best same-formula challenger at ranks 2..CN5_K by engine z-mean (GL-T + ICE-T B, within-list z over the top 25)
#   fire iff  z_GL(c) - z_GL(r1) >= CN5_M  AND  z_ICE(c) - z_ICE(r1) >= CN5_M   (all engines agree)
#   anchor confidence a = mean over public scorers (V9, V10) of z(r1) - z(c); only the lowest-a CN5_Q fraction of ALL lists may
#   fire (bottom quantile of anchor confidence), at most CN5_CAP swaps, most-unsure first.
# Commit run = dry run. Any error -> submission.csv byte-identical.
CN5_K, CN5_M, CN5_Q, CN5_CAP, CN5_LIB_GUARD = 3, 0.5, 0.20, 25, 0.825
import json as _c5j, os as _c5o, time as _c5t, traceback as _c5tb, collections as _c5c, math as _c5m
import pandas as _c5pd, numpy as _c5np

def _c5_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN')); t0 = _c5t.time()
    sub_path = _c5o.path.join(work, 'submission.csv')
    sub = _c5pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles']
    ids = [str(m) for m in sub.molecule_id]
    audit = dict(rerun=rerun, version='v5-gated', K=CN5_K, M=CN5_M, Q=CN5_Q, CAP=CN5_CAP)
    picks = {}
    try:
        S = g.get('_C2_E160_STATE'); assert isinstance(S, dict), 'no e160 state'
        ice, gl = S.get('_ice_out') or {}, S.get('_gl_out') or {}
        anc = [S.get('_v9_out') or {}, S.get('_v10_out') or {}]
        formula, key = g['_c2_chem'](); lib = g['_c2_libmax'](work, g); zf = g['_c2_z']
        st = _c5c.Counter(); conf_all, cands = [], []
        fin = lambda z, s: _c5m.isfinite(z.get(s, _c5m.nan))
        for mid, x in zip(ids, sub.smiles):
            L = list(dict.fromkeys([t for t in x.split(';') if t]))[:25]
            if len(L) < 2: continue
            di, dg = ice.get(mid) or {}, gl.get(mid) or {}
            if not any(v is not None for v in di.values()) or not any(v is not None for v in dg.values()): st['engine_blind'] += 1; continue
            if rerun and lib.get(mid, 0.0) >= CN5_LIB_GUARD: st['lib_guard'] += 1; continue
            zi, zg = zf(L, di), zf(L, dg); r1 = L[0]; f1 = formula(r1)
            if not f1 or not fin(zi, r1) or not fin(zg, r1): continue
            ch = [s for s in L[1:CN5_K] if formula(s) == f1 and key(s) != key(r1) and fin(zi, s) and fin(zg, s)]
            if not ch: continue
            c = max(ch, key=lambda s: zi[s] + zg[s])
            za = [zf(L, d.get(mid) or {}) for d in anc]; ad = [z[r1] - z[c] for z in za if fin(z, r1) and fin(z, c)]
            a = float(_c5np.mean(ad)) if ad else _c5m.inf
            conf_all.append(a)
            if zg[c] - zg[r1] >= CN5_M and zi[c] - zi[r1] >= CN5_M:
                cands.append(dict(mid=mid, lead=r1, chal=c, rank=L.index(c) + 1, a=round(a, 3),
                                  d_gl=round(zg[c] - zg[r1], 3), d_ice=round(zi[c] - zi[r1], 3)))
        fin_conf = [x for x in conf_all if _c5m.isfinite(x)]
        thr = float(_c5np.quantile(fin_conf, CN5_Q)) if fin_conf else -_c5m.inf
        ok = sorted([e for e in cands if e['a'] <= thr], key=lambda e: e['a'])[:CN5_CAP]
        picks = {e['mid']: (e['lead'], e['chal']) for e in ok}
        audit.update(stats=dict(st), lists_with_challenger=len(conf_all), engine_agree=len(cands), conf_threshold=round(thr, 3),
                     fired=len(ok), fires=ok)
    except Exception:
        if not rerun: raise
        audit['error'] = _c5tb.format_exc()[-1200:]; picks = {}
    def _sw(m, x):
        if m not in picks: return x
        L = [t for t in x.split(';') if t]; lead, chal = picks[m]
        assert L[0] == lead and chal in L[1:]
        return ';'.join([chal, lead] + [t for t in L[1:] if t != chal])
    res = sub.assign(smiles=[_sw(m, x) for m, x in zip(ids, sub.smiles)])
    for a_, b_ in zip(sub.smiles, res.smiles):
        assert _c5c.Counter(a_.split(';')) == _c5c.Counter(b_.split(';'))
    audit['seconds'] = round(_c5t.time() - t0, 1)
    _c5j.dump(audit, open(_c5o.path.join(work, 'council_v5_audit.json'), 'w'), indent=1, default=str)
    if not rerun:
        print(f'[council5] commit dry run ok (submission.csv unchanged): v5-gated Q={CN5_Q} would fire {len(picks)} | '
              f'engine_agree {audit.get("engine_agree")} lists {audit.get("lists_with_challenger")} stats {audit.get("stats")}', flush=True)
        return audit
    if not picks:
        print(f'[council5] NO CHANGE | {audit.get("error", "no list passed the gate")}', flush=True); return audit
    sub.to_csv(_c5o.path.join(work, 'submission_pre_council5.csv'), index=False)
    tmp = sub_path + '.c5_tmp'; res.to_csv(tmp, index=False)
    assert _c5pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _c5o.replace(tmp, sub_path)
    print(f'[council5] v5-gated rank-1 changed on {len(picks)} lists (Q={CN5_Q}, cap {CN5_CAP}) | stats {audit.get("stats")}', flush=True)
    return audit

try:
    _c5_run()
except Exception:
    _c5tb.print_exc()
    if not IS_RERUN:
        raise
    print('[council5] unexpected error: submission.csv left unchanged', flush=True)
