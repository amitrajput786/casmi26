"""ICE-T core: differentiable ICEBERG-Score forward on top of a frozen ICEBERG-Generate.
Mirrors ms_pred.iceberg.joint_model.JointModel.predict_mol (commit 708148c) up to the intensity model, but calls
IntenGNN.forward directly (predict_mol calls freeze(), which would stop training).
"""
import os, sys, numpy as np, torch

PKG = os.environ.get('ICE_PKG', '/home/amit/casmi26/fwsim/casmi26-iceberg')
SITE = os.environ.get('ICE_SITE', '/tmp/ice_site')


def setup(pkg=PKG, site=SITE, any_rdkit=True):
    sys.path.insert(0, pkg)
    import ice_runner as R
    class A: pass
    a = A(); a.pkg = pkg; a.site = site; a.any_rdkit = any_rdkit
    R.setup_env(a, lambda *x: None)
    return R


def load_joint(pkg, dev, inten_ckpt=None):
    from ms_pred.iceberg import gen_model, inten_model, joint_model
    mods = []
    for cls, f in ((gen_model.FragGNN, os.path.join(pkg, 'ckpt', 'gen.pt')),
                   (inten_model.IntenGNN, inten_ckpt or os.path.join(pkg, 'ckpt', 'inten.pt'))):
        c = torch.load(f, map_location='cpu', weights_only=False)
        m = cls(**c['hyper_parameters']); m.load_state_dict(c['state_dict'], strict=True); mods.append(m)
    jm = joint_model.JointModel(mods[0], mods[1]).to(dev)
    jm.gen_model_obj.eval()
    for p in jm.gen_model_obj.parameters():
        p.requires_grad_(False)
    return jm


def canon(smis):
    import ms_pred.common as common
    out = []
    for s in smis:
        try:
            out.append(common.smiles_from_inchi(common.inchi_from_smiles(common.rm_stereo(s))))
        except Exception:
            out.append(None)
    return out


def binned_pred(jm, root_smi, ces, adducts, instruments, dev, max_nodes=100):
    """root_smi: canonical SMILES list. Returns (B x n_bins) binned intensity tensor with grad into inten model."""
    import ms_pred.common as common
    from ms_pred.iceberg.joint_model import MAX_BROKEN_BONDS
    from ms_pred import nn_utils
    B = len(root_smi)
    with torch.no_grad():
        frag_preds, root_reprs = jm.gen_model_obj.predict_mol(
            root_smi=root_smi, collision_eng=list(ces), precursor_mz=[0.0] * B,
            instrument=list(instruments) if jm.embed_instrument else None, adduct=list(adducts),
            threshold=0.0, device=dev, max_nodes=max_nodes, canonical_root_smi=True)
        num_frags = frag_preds['nfrags']; max_nfrags = torch.max(num_frags)
        ind_maps = torch.arange(B, device=dev).repeat_interleave(num_frags)
        rep_roots, _, __ = nn_utils.slice_batched_graph(root_reprs, ind_maps)
        frag_mask = nn_utils.pack_padded_tensor(frag_preds['frags'], num_frags)
        frag_graphs = nn_utils.batched_mask_subgraph(
            rep_roots, nn_utils.pack_padded_tensor(frag_mask, frag_preds['natoms'].repeat_interleave(num_frags)),
            frag_mask.sum(dim=-1))
        broken_bonds = frag_preds['brokens']
        nhs = frag_preds['frag_form_vecs'][:, :, common.element_to_ind['H']]
        max_add_hs = broken_bonds[:, :max_nfrags]
        max_remove_hs = torch.min(broken_bonds, nhs)[:, :max_nfrags]
        mass_offset = torch.tensor(
            [(common.ion2mass[a], -common.ELECTRON_MASS) if common.is_positive_adduct(a[-1]) else
             (common.ion2mass[a], common.ELECTRON_MASS) for a in adducts], device=dev)[:, :, None] + \
            (torch.arange(MAX_BROKEN_BONDS * 2 + 1, device=dev)[None, None, :] - MAX_BROKEN_BONDS) * \
            common.CHEM_MASSES[common.element_to_ind['H']].item()
        masses = frag_preds['masses_no_adduct'][:, :max_nfrags, None, None] + mass_offset[:, None, :, :]
        tt = lambda x: torch.tensor(x, device=dev, dtype=torch.float)
        add_t = tt([common.ion2onehot_pos[a] for a in adducts])
        ce_t = tt(list(ces)); prec_t = tt([0.0] * B)
        ins_t = tt([common.instrument2onehot_pos[i] for i in instruments]) if jm.embed_instrument else None
    im = jm.inten_model_obj
    out = im.forward(frag_graphs, root_reprs, ind_maps, num_frags, adducts=add_t, collision_engs=ce_t,
                     instruments=ins_t, precursor_mzs=prec_t, broken=broken_bonds, max_add_hs=max_add_hs,
                     max_remove_hs=max_remove_hs, masses=masses, root_forms=frag_preds['root_form_vec'],
                     frag_forms=frag_preds['frag_form_vecs'][:, :max_nfrags])
    return out['output_binned'][:, 0, :]


def bin_target(im, mz, it):
    """real spectrum -> same buckets as the inten model (max intensity per bucket, max-normalised)."""
    b = im.inten_buckets.detach().cpu().numpy()
    mz = np.asarray(mz, float); it = np.asarray(it, float)
    if len(mz) == 0 or it.max() <= 0:
        return None
    idx = np.clip(np.searchsorted(b, mz, side="left"), 0, len(b) - 1)   # = torch.bucketize(right=False)
    out = np.zeros(len(b), np.float32)
    np.maximum.at(out, idx, (it / it.max()).astype(np.float32))
    return out
