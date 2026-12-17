# ── [claude dec14] MOONSHOT cell A: analog_gen v3 (S6 Phase A generator, LB-run on 9 Dec) -> STASH top-6 analogs per weak list (no list change) ──
# Runs AFTER the snapshot cell (submission_pre_overlay.csv is already saved byte-clean) and BEFORE e160.
# For molecules with library_max < 0.825 only: 1- and 2-edit analogs (analog_gen v3) of the top-30 DreaMS library neighbours
# (+ optional test-to-test congeners: rank-1 of library-confident test molecules with DreaMS cosine >= 0.65), neutral mass from
# [M+H]+/[M-H]- spectra first with multi-adduct fallback, +-10 ppm, generated on a 4-process CPU pool, pre-ranked by CLIPv2;
# the top-4 analogs not already in the list (InChIKey14) replace the bottom ranks (22-25), so e160 scores them natively.
# Saves DreaMS kNN + CLIPv2 for every pool member (s4_pool_scores.json) for the post-STRAT Phase C cell.
# STRAT later restores the snapshot for its weak group; Phase C handles those molecules.
# Guards: does nothing if uptime > 8.0 h at start; aborts at 8.2 h (e160 then still has >= 30 min of its 8.75 h window). Any error restores submission.csv.
# The rerun never raises; the commit run raises (and never writes submission.csv: dry run).
S4A_ON = True
S4_K = 6
S4_LIB_HOLD = 0.825
S4_NBRS = 30
S5_SEED = False
S5_SEED_COS = 0.65
S5_SEED_MAX = 5
S4_PROCS = 4
S4A_MAX_START_H = 8.0   # S4/S5 used 5.5 h: P2a reaches this cell at ~7.0-7.6 h on the 400-molecule rerun (VAL-R, 250 mols: e160 at ~4.75 h)
S4A_ABORT_H = 8.2       # -> S4/S5 Phase A was skipped by its own time guard. Phase A needs ~3-5 min; e160 sizes ICE/GL from the 8.75 h window.
_S4_AGEN_SRC = '"""analog_gen v3 (production, Claude): candidate structures that are 1 or 2 chemical edits away from DreaMS library neighbours,\nkept only when their exact monoisotopic mass matches the query\'s neutral mass within +-ppm.\n\nPublic API (S5 Phase A embeds this file verbatim):\n  ADDUCT                                   adduct -> m/z offset (precursor_mz = M + offset)\n  select_masses(rows) -> (primary, fallbacks)\n        rows = [(precursor_mz, adduct, ionization_mode), ...] for ONE molecule.\n        primary   = median neutral mass over [M+H]+ / [M-H]- spectra if any, else over the other labelled adducts in ADDUCT\n                    (fixes the mixed-adduct median that pulled the mass 0.5-1 Da off when a molecule had e.g. [M+H]+ and [M+Na]+ rows\n                    with a mislabelled one); None when nothing usable.\n        fallbacks = neutral masses under alternative adduct readings of the PRIMARY spectra:\n                    positive [M+Na]+, [M+NH4]+, [M-H2O+H]+; negative [M+FA-H]-, [M+Cl]- (minus the labelled one).\n  generate_for_mol(nbr_smis, target_mass, ppm_tol=10.0, fallback_masses=None) -> (list[(ik14, smiles)], edit_hits)\n        1-step edits on every neighbour; 2-step mass-gated pairs (disabled by default, STEP2_MAX_1STEP = -1);\n        if nothing matches target_mass, the fallback masses are tried in order (first that yields wins).\n"""\nfrom __future__ import annotations\n\nimport numpy as np\nfrom rdkit import Chem, RDLogger\nfrom rdkit.Chem import AllChem\nfrom rdkit.Chem.Descriptors import ExactMolWt\n\nRDLogger.DisableLog("rdApp.*")\n\nPROTON = 1.007276\nADDUCT = {"[M+H]+": PROTON, "[M+NH4]+": 18.033823, "[M-H2O+H]+": PROTON - 18.010565, "[M-2H2O+H]+": PROTON - 36.02113,\n          "[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M-H]-": -PROTON, "[M-H2O-H]-": -PROTON - 18.010565,\n          "[M+CH2O2-H]-": 44.998201, "[M+FA-H]-": 44.998201, "[M+Cl]-": 34.969402}\nFALLBACK_POS = ("[M+Na]+", "[M+NH4]+", "[M-H2O+H]+")\nFALLBACK_NEG = ("[M+FA-H]-", "[M+Cl]-")\n\nC, H, N, O, F, S, CL, BR = 12.0, 1.00782503207, 14.0030740048, 15.99491461956, 18.99840322, 31.97207100, 34.96885268, 78.9183371\nHEXOSE, PENTOSE, GLCA = "C1OC(CO)C(O)C(O)C1O", "C1OCC(O)C(O)C1O", "C1OC(C(=O)O)C(O)C(O)C1O"\n\n# (name, delta mass, reaction SMARTS). Single-product reactions only; every product is re-sanitised and mass-checked.\nEDITS = [\n    ("+CH2", C + 2 * H, ["[OX2H1:1]>>[OX2:1]C", "[SX2H1:1]>>[SX2:1]C", "[NX3;!H0:1]>>[NX3:1]C", "[CX4;!H0:1]>>[CX4:1]C", "[cH1:1]>>[c:1]C",\n                         "[CX3:1](=[OX1:2])-[CH2:3]>>[CX3:1](=[OX1:2])C[CH2:3]"]),\n    ("-CH2", -(C + 2 * H), ["[OX2,SX2:1]-[CH3]>>[*:1]", "[NX3:1]-[CH3]>>[NX3:1]", "[c,CX4:1]-[CH3]>>[*:1]",\n                            "([C,c,OX2,NX3:1]-[CH2;!R]-[C,c,OX2,NX3:2])>>[*:1]-[*:2]"]),\n    ("+C2H4", 2 * C + 4 * H, ["[OX2H1:1]>>[OX2:1]CC", "[CX4;!H0:1]>>[CX4:1]CC", "[cH1:1]>>[c:1]CC"]),\n    ("-C2H4", -(2 * C + 4 * H), ["[OX2,c,CX4,NX3:1]-[CH2]-[CH3]>>[*:1]"]),\n    ("+O", O, ["[cH1:1]>>[c:1]O", "[CX4;!H0;!$([CX4]=O):1]>>[CX4:1]O", "[NX3;H0;!$(N=*);!$(N-[O,N]):1]>>[N+:1][O-]"]),\n    ("-O", -O, ["[c,C:1]-[OX2H1]>>[c,C:1]", "[N+:1]-[O-]>>[N:1]", "[c,C:1]-[OX2:2]-[CH3:3]>>[c,C:1]-[CH3:3]",\n                "([CX4:1]-[OX2;!R]-[CX4:2])>>[*:1]-[*:2]"]),\n    ("+H2", 2 * H, ["[CX3:1]=[CX3:2]>>[CX4:1]-[CX4:2]", "[CX3:1]=[OX1:2]>>[CX4:1]-[OX2H1:2]"]),\n    ("-H2", -2 * H, ["[CX4;!H0:1]-[CX4;!H0:2]>>[CX3:1]=[CX3:2]", "[CX4;!H0:1]-[OX2H1:2]>>[CX3:1]=[OX1:2]"]),\n    ("+H2O", 2 * H + O, ["[CX3:1]=[CX3:2]>>[CX4:1]-[CX4:2]O"]),\n    ("-H2O", -(2 * H + O), ["[CX4;!H0:1]-[CX4:2](-[OX2H1])>>[CX3:1]=[CX3:2]"]),\n    ("+CO", C + O, ["[cH1,CX4;!H0,OX2H1,NX3;!H0:1]>>[*:1]C=O"]),\n    ("-CO", -(C + O), ["[c,C,O,N:1]-[CX3H1](=[OX1])>>[*:1]", "([c,C:1]-[CX3](=[OX1])-[OX2:2])>>[c,C:1]-[OX2:2]",\n                       "([c,C:1]-[CX3](=[OX1])-[C,N:2])>>[c,C:1]-[*:2]"]),\n    ("+C2H2O", 2 * C + 2 * H + O, ["[OX2H1,NX3;!H0,cH1,CX4;!H0:1]>>[*:1]C(=O)C"]),\n    ("-C2H2O", -(2 * C + 2 * H + O), ["[OX2,NX3,c,C:1]-[CX3](=[OX1])[CH3]>>[*:1]"]),\n    ("+CH2O", C + 2 * H + O, ["[cH1,CX4;!H0:1]>>[*:1]OC", "[cH1,CX4;!H0,OX2H1,NX3;!H0:1]>>[*:1]CO"]),\n    ("-CH2O", -(C + 2 * H + O), ["[c,C:1]-[OX2][CH3]>>[c,C:1]", "[c,C,O,N:1]-[CH2][OX2H1]>>[*:1]"]),\n    ("+NH", N + H, ["[cH1,CX4;!H0:1]>>[*:1]N"]),\n    ("-NH", -(N + H), ["[c,C:1]-[NX3H2]>>[c,C:1]", "([C,c:1]-[NX3H1]-[C,c:2])>>[*:1]-[*:2]"]),\n    ("H->F", F - H, ["[cH1,CX4;!H0:1]>>[*:1]F"]), ("F->H", -(F - H), ["[c,C:1]F>>[c,C:1]"]),\n    ("H->Cl", CL - H, ["[cH1,CX4;!H0:1]>>[*:1]Cl"]), ("Cl->H", -(CL - H), ["[c,C:1]Cl>>[c,C:1]"]),\n    ("+C6H10O5", 6 * C + 10 * H + 5 * O, [f"[OX2H1:1]>>[OX2:1]{HEXOSE}", f"[cH1:1]>>[c:1]{HEXOSE}"]),\n    ("-C6H10O5", -(6 * C + 10 * H + 5 * O), ["[OX2,c:1]-[CH1;R1]1O[CH1;R1]([CH2][OH])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]>>[*:1]"]),\n    ("+C5H8O4", 5 * C + 8 * H + 4 * O, [f"[OX2H1:1]>>[OX2:1]{PENTOSE}", f"[cH1:1]>>[c:1]{PENTOSE}"]),\n    ("-C5H8O4", -(5 * C + 8 * H + 4 * O), ["[OX2,c:1]-[CH1;R1]1O[CH2;R1][CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]>>[*:1]"]),\n    ("+C6H8O6", 6 * C + 8 * H + 6 * O, [f"[OX2H1,NX3;!H0:1]>>[*:1]{GLCA}"]),\n    ("-C6H8O6", -(6 * C + 8 * H + 6 * O), ["[OX2,NX3:1]-[CH1;R1]1O[CH1;R1](C(=O)[OH])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]>>[*:1]"]),\n    ("+SO3", S + 3 * O, ["[OX2H1,NX3;!H0:1]>>[*:1]S(=O)(=O)O"]), ("-SO3", -(S + 3 * O), ["[OX2,NX3:1]-S(=O)(=O)[OX2H1]>>[*:1]"]),\n    ("+C5H8", 5 * C + 8 * H, ["[cH1,OX2H1,NX3;!H0:1]>>[*:1]CC=C(C)C"]), ("-C5H8", -(5 * C + 8 * H), ["[c,OX2,NX3:1]-[CH2]-[CH1]=[C]([CH3])[CH3]>>[*:1]"]),\n    ("Delta0", 0.0, [\n        "([c:1](-[OX2H1:3]).[cH1:2])>>([cH1:1].[c:2]-[OX2H1:3])", "([c:1](-[OX2:3]-[CH3:4]).[cH1:2])>>([cH1:1].[c:2]-[OX2:3]-[CH3:4])",\n        "([c:1](-[CH3:3]).[cH1:2])>>([cH1:1].[c:2]-[CH3:3])", "([c:1](-[F:3]).[cH1:2])>>([cH1:1].[c:2]-[F:3])",\n        "([c:1](-[Cl:3]).[cH1:2])>>([cH1:1].[c:2]-[Cl:3])", "([c:1](-[Br:3]).[cH1:2])>>([cH1:1].[c:2]-[Br:3])",\n        "([c:1](-[CX2:3]#[NX1:4]).[cH1:2])>>([cH1:1].[c:2]-[CX2:3]#[NX1:4])",\n        "([c:1](-[CX4:3](F)(F)F).[cH1:2])>>([cH1:1].[c:2]-[CX4:3](F)(F)F)",\n        "([c:1](-[CX3:3](=[OX1:4])[OX2H1:5]).[cH1:2])>>([cH1:1].[c:2]-[CX3:3](=[OX1:4])[OX2H1:5])",\n        "([c:1](-[NX3H2:3]).[cH1:2])>>([cH1:1].[c:2]-[NX3H2:3])",\n        "([CX4;!$([CX4]=O):1](-[OX2H1:3]).[CX4;!$([CX4]=O);!H0:2])>>([CX4:1].[CX4:2]-[OX2H1:3])",\n        "([CX4;!$([CX4]=O):1](-[CH3:3]).[CX4;!$([CX4]=O);!H0:2])>>([CX4:1].[CX4:2]-[CH3:3])",\n        "([CX3:1]=[CX3:2]-[CX4;!H0:3])>>([CX4:1]-[CX3:2]=[CX3:3])"]),\n]\nRXN = {name: (dm, [AllChem.ReactionFromSmarts(s) for s in sm]) for name, dm, sm in EDITS}\n# 2-step pairs (both signs of each member): high-frequency natural-product combinations\n_PAIRS = [("CH2", "O"), ("CH2", "H2"), ("O", "H2"), ("H2O", "CH2"), ("C2H2O", "CH2")]\nPAIRS = [(s1 + a, s2 + b) for a, b in _PAIRS for s1 in "+-" for s2 in "+-" if (s1 + a) in RXN and (s2 + b) in RXN]\nSTEP2_MAX_1STEP = -1     # 2-step pairs OFF in S5: they add candidates that crowd out truths (VAL-B3 Phase C +0.0117 with them vs\n                         # +0.0155 without; VAL-C +0.0211 vs +0.0222; exp_spine/s5/sim_phaseC_v3*_K4.json). Set >= 0 to enable for neighbours\n                         # whose 1-step yield is <= this value.\nCAP_STEP1 = 16           # step-1 intermediates kept per (neighbour, pair)\nCAP_PER_NBR = 60         # products kept per neighbour from 2-step edits\n\n\ndef _ppm(a: float, b: float) -> float:\n    return abs(a - b) / b * 1e6\n\n\ndef _apply(mol, rxns):\n    out = {}\n    for rxn in rxns:\n        for prods in rxn.RunReactants((mol,)):\n            if len(prods) != 1 or prods[0].GetNumAtoms() == 0:\n                continue\n            try:\n                smi = Chem.MolToSmiles(prods[0], isomericSmiles=False, canonical=True)\n            except Exception:\n                continue\n            if "." in smi or smi in out:\n                continue\n            pm = Chem.MolFromSmiles(smi)\n            if pm is not None:\n                out[smi] = pm\n    return out\n\n\ndef _keep(pm, smi, target, ppm_tol, by_ik, hits, name):\n    if _ppm(float(ExactMolWt(pm)), target) > ppm_tol:\n        return False\n    try:\n        k = Chem.MolToInchiKey(pm)[:14]\n    except Exception:\n        return False\n    if k and k not in by_ik:\n        by_ik[k] = smi\n        hits[name] = hits.get(name, 0) + 1\n        return True\n    return False\n\n\ndef _generate(nbr_smis, target, ppm_tol):\n    by_ik, hits = {}, {}\n    gate = ppm_tol + 5.0\n    for smi in nbr_smis:\n        mol = Chem.MolFromSmiles(smi) if smi else None\n        if mol is None:\n            continue\n        m0 = float(ExactMolWt(mol))\n        n1 = 0\n        for name, (dm, rxns) in RXN.items():\n            if _ppm(m0 + dm, target) > gate:\n                continue\n            for psmi, pm in _apply(mol, rxns).items():\n                n1 += _keep(pm, psmi, target, ppm_tol, by_ik, hits, name)\n        if n1 > STEP2_MAX_1STEP:\n            continue\n        n2 = 0\n        for a, b in PAIRS:\n            if n2 >= CAP_PER_NBR:\n                break\n            dma, ra = RXN[a]\n            dmb, rb = RXN[b]\n            if _ppm(m0 + dma + dmb, target) > gate:\n                continue\n            mids = list(_apply(mol, ra).values())[:CAP_STEP1]\n            for mid in mids:\n                if _ppm(float(ExactMolWt(mid)) + dmb, target) > gate:\n                    continue\n                for psmi, pm in _apply(mid, rb).items():\n                    n2 += _keep(pm, psmi, target, ppm_tol, by_ik, hits, f"{a}{b}")\n                    if n2 >= CAP_PER_NBR:\n                        break\n                if n2 >= CAP_PER_NBR:\n                    break\n    return list(by_ik.items()), hits\n\n\ndef generate_for_mol(nbr_smis, target_mass, ppm_tol=10.0, fallback_masses=None):\n    """1/2-edit analogs of the neighbours at target_mass (+-ppm_tol); fallback masses tried in order only if nothing matches."""\n    if target_mass is None or not np.isfinite(target_mass) or target_mass <= 0:\n        return [], {}\n    out, hits = _generate(nbr_smis, float(target_mass), ppm_tol)\n    if not out:\n        for fm in fallback_masses or []:\n            if fm is None or not np.isfinite(fm) or fm <= 0 or _ppm(fm, target_mass) < 2 * ppm_tol:\n                continue\n            out, hits = _generate(nbr_smis, float(fm), ppm_tol)\n            if out:\n                hits = {f"fallback:{k}": v for k, v in hits.items()}\n                break\n    return out, hits\n\n\ndef select_masses(rows):\n    """rows: [(precursor_mz, adduct, ionization_mode)] of one molecule -> (primary neutral mass or None, [fallback masses])."""\n    prim, other, prim_rows = [], [], []\n    for pmz, add, mode in rows:\n        try:\n            pmz = float(pmz)\n        except Exception:\n            continue\n        a = str(add)\n        if a in ("[M+H]+", "[M-H]-"):\n            prim.append(pmz - ADDUCT[a]); prim_rows.append((pmz, a, str(mode)))\n        elif a in ADDUCT:\n            other.append(pmz - ADDUCT[a])\n    if prim:\n        M = float(np.median(prim)); base = prim_rows\n    elif other:\n        M = float(np.median(other)); base = [(float(p), str(a), str(md)) for p, a, md in rows if str(a) in ADDUCT]\n    else:\n        return None, []\n    fb = []\n    for pmz, a, mode in base:\n        pos = mode.lower().startswith("pos") or a.endswith("+")\n        for alt in (FALLBACK_POS if pos else FALLBACK_NEG):\n            if alt != a:\n                m = pmz - ADDUCT[alt]\n                if m > 50 and all(_ppm(m, x) > 20 for x in fb + [M]):\n                    fb.append(m)\n    return M, fb\n'
import glob as _s4_glob, json as _s4_j, math as _s4_m, os as _s4_os, sys as _s4_sys, time as _s4_t, shutil as _s4_sh, traceback as _s4_tb
import importlib.util as _s4_iu, multiprocessing as _s4_mp
import numpy as _s4_np, pandas as _s4_pd


def _s4_up_h(g):
    t0 = g.get('NB_T0')
    if isinstance(t0, (int, float)):
        return (_s4_t.time() - float(t0)) / 3600.0
    try:
        return (_s4_t.time() - _s4_os.stat('/proc/%d' % _s4_os.getpid()).st_ctime) / 3600.0
    except Exception:
        return 0.0


def _s4_find(g, key, pats):
    for d in (g.get(key), _s4_os.environ.get(key)):
        if d and _s4_os.path.exists(str(d)):
            return str(d)
    root = str(g.get('AGY_PREFLIGHT_ROOT', '/kaggle/input'))
    for p in pats:
        hits = sorted(_s4_glob.glob(root + p, recursive=True), key=len)
        if hits:
            return hits[0]
    return None


def _s4_ik14(s):
    from rdkit import Chem
    m = Chem.MolFromSmiles(s) if s else None
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m)[:14] or None
    except Exception:
        return None


def _s4a_run(g):
    work = str(g.get('ROOT', '/kaggle/working'))
    sub_p = _s4_os.path.join(work, 'submission.csv')
    rerun = bool(g.get('IS_RERUN', True))
    up = _s4_up_h(g)
    t0 = _s4_t.time()
    nb_t0 = g.get('NB_T0')
    dl = (float(nb_t0) + S4A_ABORT_H * 3600.0) if (rerun and isinstance(nb_t0, (int, float))) else float('inf')
    audit = dict(rerun=rerun, start_h=round(up, 3), status='not_run')
    if not S4A_ON or (rerun and up > S4A_MAX_START_H):
        audit['status'] = 'disabled' if not S4A_ON else f'time_guard ({up:.2f} h)'
        return audit
    sub = _s4_pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    ids = [str(m) for m in sub.molecule_id]
    lists = {m: [t for t in x.split(';') if t][:25] for m, x in zip(ids, sub.smiles)}
    lib = {}
    ev = _s4_os.path.join(work, 'frozen_candidate_evidence.parquet')
    if _s4_os.path.isfile(ev):
        e = _s4_pd.read_parquet(ev, columns=['molecule_id', 'library_max'])
        lib = {str(k): float(v) for k, v in e.groupby('molecule_id')['library_max'].max().items()}
    if isinstance(g.get('LIB_MAX'), dict):
        for k, v in g['LIB_MAX'].items():
            lib[str(k)] = max(lib.get(str(k), 0.0), float(v))
    elig = [m for m in ids if len(lists[m]) >= 2 and lib.get(m, 0.0) < S4_LIB_HOLD]
    audit.update(eligible=len(elig), lib_held=sum(1 for m in ids if lib.get(m, 0.0) >= S4_LIB_HOLD))
    if not elig:   # e.g. the commit run: every multi-candidate list is library-held -> nothing to do (no DreaMS / CLIPv2 load)
        audit.update(status='applied' if rerun else 'dry_run', mols_injected=0, analogs_injected=0, seconds=round(_s4_t.time() - t0, 1))
        return audit
    tp = g.get('S4_TEST_PARQUET') or _s4_os.path.join(str(g['COMP']), 'test.parquet')
    test = _s4_pd.read_parquet(tp)
    test['molecule_id'] = test['molecule_id'].astype(str)
    peers = [m for m in ids if lib.get(m, 0.0) >= S4_LIB_HOLD and lists[m]] if S5_SEED else []
    test_all = test
    test = test[test['molecule_id'].isin(set(elig) | set(peers))].reset_index(drop=True)
    if test.empty:
        audit.update(status='applied' if rerun else 'dry_run', mols_injected=0, analogs_injected=0, note='no test rows for eligible molecules', seconds=round(_s4_t.time() - t0, 1))
        return audit
    # module source embedded verbatim: exp_spine/analog_gen_v3.py
    clip_py = _s4_find(g, 'S4_CLIP_PY', ('/**/casmi26-dreams-clip-v2/dreams_clip_v2.py', '/**/dreams_clip_v2.py'))
    vote_py = _s4_find(g, 'S4_DREAMS_DIR', ('/**/dreams_vote.py',))
    if not clip_py or not vote_py:
        raise FileNotFoundError('CLIPv2 / DreaMS pkg not attached')
    pkg = vote_py if _s4_os.path.isdir(vote_py) else _s4_os.path.dirname(vote_py)
    src = _s4_os.path.join(work, 's5_src')
    _s4_os.makedirs(src, exist_ok=True)
    open(_s4_os.path.join(src, 's5_agen.py'), 'w').write(_S4_AGEN_SRC)
    for d in (src, _s4_os.path.dirname(clip_py), pkg):
        if d not in _s4_sys.path:
            _s4_sys.path.insert(0, d)
    import torch
    import s5_agen as ag
    import dreams_clip_v2 as clip2
    from dreams_vote import DreamsVote
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    # 1) DreaMS: raw query embeddings (for CLIPv2) + library neighbours
    try:
        V = DreamsVote(pkg, exclude_ik14=g.get('S4_KNN_EXCLUDE') or (), device=dev, lib_device=g.get('S4_LIB_DEVICE'))
    except RuntimeError as _oom:   # CUDA OOM while P2a still holds VRAM -> library on CPU (~+40 s), never skip the phase
        if 'out of memory' not in str(_oom).lower():
            raise
        torch.cuda.empty_cache(); audit['lib_device'] = 'cpu_oom_fallback'
        V = DreamsVote(pkg, exclude_ik14=g.get('S4_KNN_EXCLUDE') or (), device=dev, lib_device='cpu')
    orig_prep, orig_model, cap = V.prep, V.model, []

    def _safe_prep(mzs, ints, prec):
        mz = _s4_np.asarray(mzs, dtype=_s4_np.float64)
        it = _s4_np.asarray(ints, dtype=_s4_np.float64)
        pm = float(prec) if _s4_m.isfinite(float(prec)) else 100.0
        if len(mz) == 0 or len(it) == 0 or not _s4_np.isfinite(it).any() or float(_s4_np.nanmax(it)) <= 0:
            mz, it = _s4_np.array([pm]), _s4_np.array([1.0])
        return orig_prep(mz, it, pm)

    def _cap_model(x):
        y = orig_model(x)
        cap.append(y.detach().float().cpu())
        return y

    V.prep, V.model = _safe_prep, _cap_model
    try:
        V.fit_queries(test)
    finally:
        V.model = orig_model
    Q = torch.cat(cap, 0)
    q_by = {}
    for i, m in enumerate(test['molecule_id'].tolist()):
        q_by.setdefault(m, []).append(i)
    nbrs = {}
    for m, lsts in V.nbr.items():
        best = {}
        for lst in lsts:
            for k, w in lst:
                best[k] = max(best.get(k, 0.0), w)
        nbrs[m] = [V.ik2smi[k] for k in sorted(best, key=lambda k: -best[k]) if k in V.ik2smi][:S4_NBRS]
    Mt = {m: ag.select_masses(list(zip(gr['precursor_mz'], gr['adduct'], gr['ionization_mode'])))
          for m, gr in test[test['molecule_id'].isin(set(elig))].groupby('molecule_id')}
    Mt = {m: v for m, v in Mt.items() if v[0] is not None}
    n_seeded = 0
    if S5_SEED and peers:
        mv = {}
        for m, r in q_by.items():
            v = Q[r].numpy().mean(0)
            mv[m] = v / (float(_s4_np.linalg.norm(v)) + 1e-12)
        pm = [m for m in peers if m in mv]
        if pm:
            P = _s4_np.stack([mv[m] for m in pm])
            for m in elig:
                if m not in mv or m not in nbrs:
                    continue
                sc = P @ mv[m]
                add = [lists[pm[j]][0] for j in _s4_np.argsort(-sc) if pm[j] != m and sc[j] >= S5_SEED_COS][:S5_SEED_MAX]
                if add:
                    nbrs[m] = nbrs[m] + [a for a in add if a not in nbrs[m]]
                    n_seeded += 1
    audit['seeded_mols'] = n_seeded
    audit['t_dreams_s'] = round(_s4_t.time() - t0, 1)
    # 2) generation on a CPU process pool (spawn: workers import s4_agen from s4_src, never touch CUDA)
    jobs = [m for m in elig if m in Mt and nbrs.get(m)]
    t1 = _s4_t.time()
    ctx = _s4_mp.get_context('spawn')
    with ctx.Pool(S4_PROCS) as pool:
        ar = pool.starmap_async(ag.generate_for_mol, [(nbrs[m], float(Mt[m][0]), 10.0, list(Mt[m][1])) for m in jobs], chunksize=2)
        gen = ar.get(timeout=max(60.0, min(1800.0, dl - _s4_t.time())) if dl != float('inf') else 1800.0)
    audit['t_gen_s'] = round(_s4_t.time() - t1, 1)
    # 3) CLIPv2 ranking (GPU), dedup vs the incoming list by InChIKey14, top-K
    models = clip2.load(clip_py.replace('dreams_clip_v2.py', 'dreams_clip_v2_fp16.pt'), device=dev)
    inj, pool_sc, n_cands = {}, {}, []
    for m, (cands, _) in zip(jobs, gen):
        if _s4_t.time() > dl:
            raise TimeoutError('deadline in CLIPv2 ranking')
        n_cands.append(len(cands))
        L = lists[m]
        seen = {_s4_ik14(s) for s in L[:25]}   # vs the whole incoming list: no duplicate even when < K analogs survive
        keep = [(k, s) for k, s in cands if k and k not in seen]
        if not keep or m not in q_by:
            continue
        F = [(k, s, clip2.feat(s)) for k, s in keep]
        F = [t for t in F if t[2] is not None]
        if not F:
            continue
        sc = _s4_np.asarray(clip2.score(models, Q[q_by[m]].numpy(), _s4_np.stack([t[2] for t in F]), device=dev), dtype=float)
        # pre-ranker = CLIPv2 only: adding DreaMS kNN lifted 47-target Recall@4 (13 -> 17) but its analogs became kNN-inflated false
        # positives downstream (VAL-B3 Phase C +0.0163 -> +0.0021, exp_spine/s5/sim_phaseC_v3ck_K4.json), so it is NOT used
        top = [F[i][1] for i in _s4_np.argsort(-sc)[:S4_K]]
        if top:
            inj[m] = top
    # 4) MOONSHOT: stash only (no list change here); cell B scores list+analogs with GLACIER after e160 / Council v5
    audit.update(status='stashed' if rerun else 'dry_run', mols_with_analogs=len(inj), analogs=sum(len(v) for v in inj.values()),
                 cands_per_mol_median=float(_s4_np.median(n_cands)) if n_cands else 0.0, seconds=round(_s4_t.time() - t0, 1))
    del V, models
    if dev == 'cuda':
        torch.cuda.empty_cache()
    g['_MS_ANALOGS'] = inj
    _s4_j.dump(inj, open(_s4_os.path.join(work, 'moonshot_analogs.json' if rerun else 'moonshot_analogs_dryrun.json'), 'w'))
    return audit


try:
    _s4a_audit = _s4a_run(globals())
except Exception as _s4a_e:
    _s4a_audit = dict(status='error', error=repr(_s4a_e)[:300])
    globals()['_MS_ANALOGS'] = {}
    if not bool(globals().get('IS_RERUN', True)):
        _s4_tb.print_exc()
        raise
print('[moonshot-A]', _s4_j.dumps(_s4a_audit, default=str), flush=True)
try:
    _s4_j.dump(_s4a_audit, open(_s4_os.path.join(str(globals().get('ROOT', '/kaggle/working')), 'moonshot_a_audit.json'), 'w'), indent=1, default=str)
except Exception:
    pass
