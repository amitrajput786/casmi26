"""analog_gen v3 (production, Claude): candidate structures that are 1 or 2 chemical edits away from DreaMS library neighbours,
kept only when their exact monoisotopic mass matches the query's neutral mass within +-ppm.

Public API (S5 Phase A embeds this file verbatim):
  ADDUCT                                   adduct -> m/z offset (precursor_mz = M + offset)
  select_masses(rows) -> (primary, fallbacks)
        rows = [(precursor_mz, adduct, ionization_mode), ...] for ONE molecule.
        primary   = median neutral mass over [M+H]+ / [M-H]- spectra if any, else over the other labelled adducts in ADDUCT
                    (fixes the mixed-adduct median that pulled the mass 0.5-1 Da off when a molecule had e.g. [M+H]+ and [M+Na]+ rows
                    with a mislabelled one); None when nothing usable.
        fallbacks = neutral masses under alternative adduct readings of the PRIMARY spectra:
                    positive [M+Na]+, [M+NH4]+, [M-H2O+H]+; negative [M+FA-H]-, [M+Cl]- (minus the labelled one).
  generate_for_mol(nbr_smis, target_mass, ppm_tol=10.0, fallback_masses=None) -> (list[(ik14, smiles)], edit_hits)
        1-step edits on every neighbour; 2-step mass-gated pairs (disabled by default, STEP2_MAX_1STEP = -1);
        if nothing matches target_mass, the fallback masses are tried in order (first that yields wins).
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog("rdApp.*")

PROTON = 1.007276
ADDUCT = {"[M+H]+": PROTON, "[M+NH4]+": 18.033823, "[M-H2O+H]+": PROTON - 18.010565, "[M-2H2O+H]+": PROTON - 36.02113,
          "[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M-H]-": -PROTON, "[M-H2O-H]-": -PROTON - 18.010565,
          "[M+CH2O2-H]-": 44.998201, "[M+FA-H]-": 44.998201, "[M+Cl]-": 34.969402}
FALLBACK_POS = ("[M+Na]+", "[M+NH4]+", "[M-H2O+H]+")
FALLBACK_NEG = ("[M+FA-H]-", "[M+Cl]-")

C, H, N, O, F, S, CL, BR = 12.0, 1.00782503207, 14.0030740048, 15.99491461956, 18.99840322, 31.97207100, 34.96885268, 78.9183371
HEXOSE, PENTOSE, GLCA = "C1OC(CO)C(O)C(O)C1O", "C1OCC(O)C(O)C1O", "C1OC(C(=O)O)C(O)C(O)C1O"

# (name, delta mass, reaction SMARTS). Single-product reactions only; every product is re-sanitised and mass-checked.
EDITS = [
    ("+CH2", C + 2 * H, ["[OX2H1:1]>>[OX2:1]C", "[SX2H1:1]>>[SX2:1]C", "[NX3;!H0:1]>>[NX3:1]C", "[CX4;!H0:1]>>[CX4:1]C", "[cH1:1]>>[c:1]C",
                         "[CX3:1](=[OX1:2])-[CH2:3]>>[CX3:1](=[OX1:2])C[CH2:3]"]),
    ("-CH2", -(C + 2 * H), ["[OX2,SX2:1]-[CH3]>>[*:1]", "[NX3:1]-[CH3]>>[NX3:1]", "[c,CX4:1]-[CH3]>>[*:1]",
                            "([C,c,OX2,NX3:1]-[CH2;!R]-[C,c,OX2,NX3:2])>>[*:1]-[*:2]"]),
    ("+C2H4", 2 * C + 4 * H, ["[OX2H1:1]>>[OX2:1]CC", "[CX4;!H0:1]>>[CX4:1]CC", "[cH1:1]>>[c:1]CC"]),
    ("-C2H4", -(2 * C + 4 * H), ["[OX2,c,CX4,NX3:1]-[CH2]-[CH3]>>[*:1]"]),
    ("+O", O, ["[cH1:1]>>[c:1]O", "[CX4;!H0;!$([CX4]=O):1]>>[CX4:1]O", "[NX3;H0;!$(N=*);!$(N-[O,N]):1]>>[N+:1][O-]"]),
    ("-O", -O, ["[c,C:1]-[OX2H1]>>[c,C:1]", "[N+:1]-[O-]>>[N:1]", "[c,C:1]-[OX2:2]-[CH3:3]>>[c,C:1]-[CH3:3]",
                "([CX4:1]-[OX2;!R]-[CX4:2])>>[*:1]-[*:2]"]),
    ("+H2", 2 * H, ["[CX3:1]=[CX3:2]>>[CX4:1]-[CX4:2]", "[CX3:1]=[OX1:2]>>[CX4:1]-[OX2H1:2]"]),
    ("-H2", -2 * H, ["[CX4;!H0:1]-[CX4;!H0:2]>>[CX3:1]=[CX3:2]", "[CX4;!H0:1]-[OX2H1:2]>>[CX3:1]=[OX1:2]"]),
    ("+H2O", 2 * H + O, ["[CX3:1]=[CX3:2]>>[CX4:1]-[CX4:2]O"]),
    ("-H2O", -(2 * H + O), ["[CX4;!H0:1]-[CX4:2](-[OX2H1])>>[CX3:1]=[CX3:2]"]),
    ("+CO", C + O, ["[cH1,CX4;!H0,OX2H1,NX3;!H0:1]>>[*:1]C=O"]),
    ("-CO", -(C + O), ["[c,C,O,N:1]-[CX3H1](=[OX1])>>[*:1]", "([c,C:1]-[CX3](=[OX1])-[OX2:2])>>[c,C:1]-[OX2:2]",
                       "([c,C:1]-[CX3](=[OX1])-[C,N:2])>>[c,C:1]-[*:2]"]),
    ("+C2H2O", 2 * C + 2 * H + O, ["[OX2H1,NX3;!H0,cH1,CX4;!H0:1]>>[*:1]C(=O)C"]),
    ("-C2H2O", -(2 * C + 2 * H + O), ["[OX2,NX3,c,C:1]-[CX3](=[OX1])[CH3]>>[*:1]"]),
    ("+CH2O", C + 2 * H + O, ["[cH1,CX4;!H0:1]>>[*:1]OC", "[cH1,CX4;!H0,OX2H1,NX3;!H0:1]>>[*:1]CO"]),
    ("-CH2O", -(C + 2 * H + O), ["[c,C:1]-[OX2][CH3]>>[c,C:1]", "[c,C,O,N:1]-[CH2][OX2H1]>>[*:1]"]),
    ("+NH", N + H, ["[cH1,CX4;!H0:1]>>[*:1]N"]),
    ("-NH", -(N + H), ["[c,C:1]-[NX3H2]>>[c,C:1]", "([C,c:1]-[NX3H1]-[C,c:2])>>[*:1]-[*:2]"]),
    ("H->F", F - H, ["[cH1,CX4;!H0:1]>>[*:1]F"]), ("F->H", -(F - H), ["[c,C:1]F>>[c,C:1]"]),
    ("H->Cl", CL - H, ["[cH1,CX4;!H0:1]>>[*:1]Cl"]), ("Cl->H", -(CL - H), ["[c,C:1]Cl>>[c,C:1]"]),
    ("+C6H10O5", 6 * C + 10 * H + 5 * O, [f"[OX2H1:1]>>[OX2:1]{HEXOSE}", f"[cH1:1]>>[c:1]{HEXOSE}"]),
    ("-C6H10O5", -(6 * C + 10 * H + 5 * O), ["[OX2,c:1]-[CH1;R1]1O[CH1;R1]([CH2][OH])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]>>[*:1]"]),
    ("+C5H8O4", 5 * C + 8 * H + 4 * O, [f"[OX2H1:1]>>[OX2:1]{PENTOSE}", f"[cH1:1]>>[c:1]{PENTOSE}"]),
    ("-C5H8O4", -(5 * C + 8 * H + 4 * O), ["[OX2,c:1]-[CH1;R1]1O[CH2;R1][CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]>>[*:1]"]),
    ("+C6H8O6", 6 * C + 8 * H + 6 * O, [f"[OX2H1,NX3;!H0:1]>>[*:1]{GLCA}"]),
    ("-C6H8O6", -(6 * C + 8 * H + 6 * O), ["[OX2,NX3:1]-[CH1;R1]1O[CH1;R1](C(=O)[OH])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]>>[*:1]"]),
    ("+SO3", S + 3 * O, ["[OX2H1,NX3;!H0:1]>>[*:1]S(=O)(=O)O"]), ("-SO3", -(S + 3 * O), ["[OX2,NX3:1]-S(=O)(=O)[OX2H1]>>[*:1]"]),
    ("+C5H8", 5 * C + 8 * H, ["[cH1,OX2H1,NX3;!H0:1]>>[*:1]CC=C(C)C"]), ("-C5H8", -(5 * C + 8 * H), ["[c,OX2,NX3:1]-[CH2]-[CH1]=[C]([CH3])[CH3]>>[*:1]"]),
    ("Delta0", 0.0, [
        "([c:1](-[OX2H1:3]).[cH1:2])>>([cH1:1].[c:2]-[OX2H1:3])", "([c:1](-[OX2:3]-[CH3:4]).[cH1:2])>>([cH1:1].[c:2]-[OX2:3]-[CH3:4])",
        "([c:1](-[CH3:3]).[cH1:2])>>([cH1:1].[c:2]-[CH3:3])", "([c:1](-[F:3]).[cH1:2])>>([cH1:1].[c:2]-[F:3])",
        "([c:1](-[Cl:3]).[cH1:2])>>([cH1:1].[c:2]-[Cl:3])", "([c:1](-[Br:3]).[cH1:2])>>([cH1:1].[c:2]-[Br:3])",
        "([c:1](-[CX2:3]#[NX1:4]).[cH1:2])>>([cH1:1].[c:2]-[CX2:3]#[NX1:4])",
        "([c:1](-[CX4:3](F)(F)F).[cH1:2])>>([cH1:1].[c:2]-[CX4:3](F)(F)F)",
        "([c:1](-[CX3:3](=[OX1:4])[OX2H1:5]).[cH1:2])>>([cH1:1].[c:2]-[CX3:3](=[OX1:4])[OX2H1:5])",
        "([c:1](-[NX3H2:3]).[cH1:2])>>([cH1:1].[c:2]-[NX3H2:3])",
        "([CX4;!$([CX4]=O):1](-[OX2H1:3]).[CX4;!$([CX4]=O);!H0:2])>>([CX4:1].[CX4:2]-[OX2H1:3])",
        "([CX4;!$([CX4]=O):1](-[CH3:3]).[CX4;!$([CX4]=O);!H0:2])>>([CX4:1].[CX4:2]-[CH3:3])",
        "([CX3:1]=[CX3:2]-[CX4;!H0:3])>>([CX4:1]-[CX3:2]=[CX3:3])"]),
]
RXN = {name: (dm, [AllChem.ReactionFromSmarts(s) for s in sm]) for name, dm, sm in EDITS}
# 2-step pairs (both signs of each member): high-frequency natural-product combinations
_PAIRS = [("CH2", "O"), ("CH2", "H2"), ("O", "H2"), ("H2O", "CH2"), ("C2H2O", "CH2")]
PAIRS = [(s1 + a, s2 + b) for a, b in _PAIRS for s1 in "+-" for s2 in "+-" if (s1 + a) in RXN and (s2 + b) in RXN]
STEP2_MAX_1STEP = -1     # 2-step pairs OFF in S5: they add candidates that crowd out truths (VAL-B3 Phase C +0.0117 with them vs
                         # +0.0155 without; VAL-C +0.0211 vs +0.0222; exp_spine/s5/sim_phaseC_v3*_K4.json). Set >= 0 to enable for neighbours
                         # whose 1-step yield is <= this value.
CAP_STEP1 = 16           # step-1 intermediates kept per (neighbour, pair)
CAP_PER_NBR = 60         # products kept per neighbour from 2-step edits


def _ppm(a: float, b: float) -> float:
    return abs(a - b) / b * 1e6


def _apply(mol, rxns):
    out = {}
    for rxn in rxns:
        for prods in rxn.RunReactants((mol,)):
            if len(prods) != 1 or prods[0].GetNumAtoms() == 0:
                continue
            try:
                smi = Chem.MolToSmiles(prods[0], isomericSmiles=False, canonical=True)
            except Exception:
                continue
            if "." in smi or smi in out:
                continue
            pm = Chem.MolFromSmiles(smi)
            if pm is not None:
                out[smi] = pm
    return out


def _keep(pm, smi, target, ppm_tol, by_ik, hits, name):
    if _ppm(float(ExactMolWt(pm)), target) > ppm_tol:
        return False
    try:
        k = Chem.MolToInchiKey(pm)[:14]
    except Exception:
        return False
    if k and k not in by_ik:
        by_ik[k] = smi
        hits[name] = hits.get(name, 0) + 1
        return True
    return False


def _generate(nbr_smis, target, ppm_tol):
    by_ik, hits = {}, {}
    gate = ppm_tol + 5.0
    for smi in nbr_smis:
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            continue
        m0 = float(ExactMolWt(mol))
        n1 = 0
        for name, (dm, rxns) in RXN.items():
            if _ppm(m0 + dm, target) > gate:
                continue
            for psmi, pm in _apply(mol, rxns).items():
                n1 += _keep(pm, psmi, target, ppm_tol, by_ik, hits, name)
        if n1 > STEP2_MAX_1STEP:
            continue
        n2 = 0
        for a, b in PAIRS:
            if n2 >= CAP_PER_NBR:
                break
            dma, ra = RXN[a]
            dmb, rb = RXN[b]
            if _ppm(m0 + dma + dmb, target) > gate:
                continue
            mids = list(_apply(mol, ra).values())[:CAP_STEP1]
            for mid in mids:
                if _ppm(float(ExactMolWt(mid)) + dmb, target) > gate:
                    continue
                for psmi, pm in _apply(mid, rb).items():
                    n2 += _keep(pm, psmi, target, ppm_tol, by_ik, hits, f"{a}{b}")
                    if n2 >= CAP_PER_NBR:
                        break
                if n2 >= CAP_PER_NBR:
                    break
    return list(by_ik.items()), hits


def generate_for_mol(nbr_smis, target_mass, ppm_tol=10.0, fallback_masses=None):
    """1/2-edit analogs of the neighbours at target_mass (+-ppm_tol); fallback masses tried in order only if nothing matches."""
    if target_mass is None or not np.isfinite(target_mass) or target_mass <= 0:
        return [], {}
    out, hits = _generate(nbr_smis, float(target_mass), ppm_tol)
    if not out:
        for fm in fallback_masses or []:
            if fm is None or not np.isfinite(fm) or fm <= 0 or _ppm(fm, target_mass) < 2 * ppm_tol:
                continue
            out, hits = _generate(nbr_smis, float(fm), ppm_tol)
            if out:
                hits = {f"fallback:{k}": v for k, v in hits.items()}
                break
    return out, hits


def select_masses(rows):
    """rows: [(precursor_mz, adduct, ionization_mode)] of one molecule -> (primary neutral mass or None, [fallback masses])."""
    prim, other, prim_rows = [], [], []
    for pmz, add, mode in rows:
        try:
            pmz = float(pmz)
        except Exception:
            continue
        a = str(add)
        if a in ("[M+H]+", "[M-H]-"):
            prim.append(pmz - ADDUCT[a]); prim_rows.append((pmz, a, str(mode)))
        elif a in ADDUCT:
            other.append(pmz - ADDUCT[a])
    if prim:
        M = float(np.median(prim)); base = prim_rows
    elif other:
        M = float(np.median(other)); base = [(float(p), str(a), str(md)) for p, a, md in rows if str(a) in ADDUCT]
    else:
        return None, []
    fb = []
    for pmz, a, mode in base:
        pos = mode.lower().startswith("pos") or a.endswith("+")
        for alt in (FALLBACK_POS if pos else FALLBACK_NEG):
            if alt != a:
                m = pmz - ADDUCT[alt]
                if m > 50 and all(_ppm(m, x) > 20 for x in fb + [M]):
                    fb.append(m)
    return M, fb
