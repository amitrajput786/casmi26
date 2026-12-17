# ===== MOONSHOT cell B R1 (Amit / Claude, 14 Dec FINAL): one generated analog to rank 1 or 2 when GLACIER clearly prefers it over the current rank 2 =====
# Research: generated one-edit analogs contain the absent truth in ~7-11% of truth-absent lists (VAL-C); naive rank-2/3 insertion loses
# (truths at ranks 2-3 pushed down), but inserting ONE analog only when GLACIER (same run, within-list z over list+analogs) beats the
# current rank 2 by >= MS_D gave VAL-C +0.0072 (71 inserts: 6 rescues, 11 rank-2->3 demotions). Rank 1 is never touched; lists whose
# rank 1 was changed by Council v5 are skipped. Analogs come from cell A (_MS_ANALOGS). Any error / time guard -> submission.csv unchanged.
MS_D, MS_GL_BUDGET_S, MS_MAX_START_H, MS_HARD_STOP_H = 0.0, 480.0, 8.45, 8.80
MS_R1 = 0.5   # rank-1 analog mode (FINAL GAMBLE, 14 Dec)
import json as _msj, os as _mso, time as _mst, math as _msm, shutil as _mssh, traceback as _mstb, collections as _msc, tempfile as _mstf
import numpy as _msnp, pandas as _mspd

def _ms_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN')); t0 = _mst.time()
    nb_t0 = g.get('NB_T0'); up = (t0 - float(nb_t0)) / 3600 if isinstance(nb_t0, (int, float)) else 0.0
    audit = dict(rerun=rerun, start_h=round(up, 3), D=MS_D, R1=MS_R1)
    sub_path = _mso.path.join(work, 'submission.csv')
    sub = _mspd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles']
    ids = [str(m) for m in sub.molecule_id]
    lists = {m: [t for t in x.split(';') if t][:25] for m, x in zip(ids, sub.smiles)}
    A = g.get('_MS_ANALOGS') or {}
    if not A:
        p = _mso.path.join(work, 'moonshot_analogs.json')
        if _mso.path.isfile(p): A = _msj.load(open(p))
    audit['mols_with_analogs'] = len(A)
    if rerun and up > MS_MAX_START_H:
        audit['status'] = f'time_guard ({up:.2f} h)'; return audit, {}
    skip = set()
    try:
        c5 = _msj.load(open(_mso.path.join(work, 'council_v5_audit.json')))
        skip = {e['mid'] for e in (c5.get('fires') or [])}
    except Exception:
        pass
    key = g['_c2_chem']()[1]
    jobs = {}
    for m, an in A.items():
        L = lists.get(str(m))
        if not L or len(L) < 2 or str(m) in skip: continue
        seen = {key(s) for s in L}
        an = [s for s in an if s and ';' not in s and key(s) and key(s) not in seen]
        if an: jobs[str(m)] = (L, an)
    audit['jobs'] = len(jobs)
    if not jobs:
        audit['status'] = 'no jobs'; return audit, {}
    left = (float(nb_t0) + MS_HARD_STOP_H * 3600 - _mst.time()) if (rerun and isinstance(nb_t0, (int, float))) else MS_GL_BUDGET_S
    bgt = max(60.0, min(MS_GL_BUDGET_S, left - 120.0))
    audit['gl_budget_s'] = round(bgt, 1)
    if left < 240.0:
        audit['status'] = 'no time'; return audit, {}
    import sys as _mssys, pathlib as _mspl, importlib as _msil, torch as _mstorch
    _inp = _mspl.Path('/kaggle/input')                      # same package pick as e160 (shortest path containing glacier / iceberg)
    gl_hits = sorted([p for p in _inp.rglob('gl_runner.py') if 'glacier' in str(p).lower()], key=lambda p: len(str(p)))
    ice_hits = sorted([p for p in _inp.rglob('fuse.py') if 'iceberg' in str(p).lower()], key=lambda p: len(str(p)))
    assert gl_hits and ice_hits, 'GL / ICE packages not found'
    gl_pkg, ice_pkg = str(gl_hits[0].parent), str(ice_hits[0].parent)
    for _p in (gl_pkg, ice_pkg):
        if _p not in _mssys.path: _mssys.path.insert(0, _p)
    gl_fuse, ice_fuse = _msil.import_module('gl_fuse'), _msil.import_module('fuse')
    audit['gl_pkg'] = gl_pkg
    test_df = _mspd.read_parquet(_mso.path.join(str(g.get('COMP')), 'test.parquet'))
    cands = {m: list(dict.fromkeys(L + an)) for m, (L, an) in jobs.items()}
    items_cov = ice_fuse.build_ice_input(test_df, cands, covered_only=True)
    items_all = ice_fuse.build_ice_input(test_df, cands, covered_only=False)
    gl_items, _ = g['_fw_gl_items_h1n1'](items_cov, items_all) if '_fw_gl_items_h1n1' in g else (items_all, None)
    root = str(g.get('ROOT', work)); dev = 'cuda' if _mstorch.cuda.is_available() else 'cpu'; site = _mso.path.join(root, 'ice_site')
    if _mso.path.isfile(_mso.path.join(site, '.ice_site_ok')):
        out = gl_fuse.run_gl(gl_pkg, gl_items, workdir=_mso.path.join(root, 'ms_gl_work'), device=dev, budget_s=bgt, site=site,
                             wheels=_mso.path.join(ice_pkg, 'wheels'))
    else:
        with _mstf.TemporaryDirectory(prefix='ms-compat-', dir=root) as stg:
            xargs = g['_v9_stage_ice_pkg'](ice_pkg, stg, '/kaggle/input')
            out = gl_fuse.run_gl(gl_pkg, gl_items, workdir=_mso.path.join(root, 'ms_gl_work'), device=dev, budget_s=bgt, site=site,
                                 wheels=_mso.path.join(stg, 'wheels'), extra_args=xargs)
    audit['gl_scored'] = sum(1 for v in out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
    picks = {}
    for m, (L, an) in jobs.items():
        d = out.get(m) or {}
        if d.get(L[1]) is None: continue
        pool = _msnp.array([d[s] for s in cands[m] if d.get(s) is not None and _msm.isfinite(d[s])], float)
        av = [(s, d[s]) for s in an if d.get(s) is not None and _msm.isfinite(d[s])]
        if pool.size < 3 or not av: continue
        sd = float(pool.std()) or 1.0
        s_best, v_best = max(av, key=lambda x: x[1])
        z = (v_best - float(d[L[1]])) / sd
        z1 = (v_best - float(d[L[0]])) / sd if d.get(L[0]) is not None and _msm.isfinite(d[L[0]]) else -1e9
        if s_best in L: continue
        if MS_R1 is not None and z1 >= MS_R1:
            picks[m] = (L[0], s_best, round(z1, 3), 1)
        elif z >= MS_D:
            picks[m] = (L[0], s_best, round(z, 3), 2)
    audit.update(status='applied' if rerun else 'dry_run', inserted=len(picks), rank1=sum(v[3] == 1 for v in picks.values()), seconds=round(_mst.time() - t0, 1),
                 inserts=[dict(mid=m, analog=v[1], z=v[2], pos=v[3]) for m, v in list(picks.items())[:200]])
    return audit, picks

_ms_root = str(globals().get('ROOT', '/kaggle/working')); _ms_sub = _mso.path.join(_ms_root, 'submission.csv')
_ms_bak = _mso.path.join(_ms_root, 'submission_pre_moonshot.csv')
try:
    _mssh.copy2(_ms_sub, _ms_bak)
    _ms_audit, _ms_picks = _ms_run(_ms_root)
    if bool(globals().get('IS_RERUN')) and _ms_picks:
        _ms_df = _mspd.read_csv(_ms_sub, dtype=str, keep_default_na=False)
        def _ms_sw(m, x):
            if m not in _ms_picks: return x
            L = [t for t in x.split(';') if t]; r1, a, _z, pos = _ms_picks[m]
            assert L[0] == r1 and a not in L
            return ';'.join(([a] + L)[:25] if pos == 1 else ([L[0], a] + L[1:])[:25])
        _ms_new = _ms_df.assign(smiles=[_ms_sw(str(m), x) for m, x in zip(_ms_df.molecule_id, _ms_df.smiles)])
        for _mid, _a, _b in zip(_ms_df.molecule_id, _ms_df.smiles, _ms_new.smiles):
            _la, _lb = _a.split(';'), _b.split(';')
            assert (_lb[1] == _la[0] if _ms_picks.get(str(_mid), (0, 0, 0, 2))[3] == 1 else _la[0] == _lb[0]) and len(_lb) == len(set(_lb)) and 1 <= len(_lb) <= 25 and all(t and ';' not in t for t in _lb)
        _ms_tmp = _ms_sub + '.ms_tmp'; _ms_new.to_csv(_ms_tmp, index=False)
        assert _mspd.read_csv(_ms_tmp, dtype=str, keep_default_na=False).equals(_ms_new)
        _mso.replace(_ms_tmp, _ms_sub)
        print(f'[moonshot-B] analog inserted on {len(_ms_picks)} lists (rank 1: {sum(v[3] == 1 for v in _ms_picks.values())}) | {_msj.dumps({k: v for k, v in _ms_audit.items() if k != "inserts"}, default=str)}', flush=True)
    else:
        print(f'[moonshot-B] commit dry run ok (submission.csv unchanged) / no change: {_msj.dumps({k: v for k, v in _ms_audit.items() if k != "inserts"}, default=str)}', flush=True)
except Exception:
    _mstb.print_exc()
    if _mso.path.isfile(_ms_bak): _mssh.copy2(_ms_bak, _ms_sub)
    if not bool(globals().get('IS_RERUN')):
        raise
    print('[moonshot-B] unexpected error: submission.csv restored', flush=True)
try:
    _msj.dump(globals().get('_ms_audit', {}), open(_mso.path.join(_ms_root, 'moonshot_b_audit.json'), 'w'), indent=1, default=str)
except Exception:
    pass
