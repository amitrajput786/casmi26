"""GL-T: fine-tune GLACIER (ms-pred glacier.JointModel, MassSpecGym ckpt) on timsTOF + NP lineups with the ICEBERG-2.0 lineup objective.
loss = d(truth) + w * relu(-log(p_top1 + 0.5)),  d = GLACIER's own entropy_loss_sparse (= retrieval-time entropy distance),
p = softmax(-d / tau) over [truth + k decoys]. Stepped CE: per-energy predictions (max-normalised) concatenated -> summed spectrum.
Same data as ICE-T (exp_icet/data/icet_*.pkl). OOM-safe, ckpt every --save-every steps, live heartbeat (live.txt).
usage: python glt_train.py --data data --out run_g1 [--hours 6] [--lr 5e-6]"""
import os, sys, time, json, random, pickle, argparse, numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--out', required=True); ap.add_argument('--init', default='')
ap.add_argument('--pkg', default='/home/amit/casmi26/fwsim/casmi26-glacier'); ap.add_argument('--site', default='/tmp/ice_site')
ap.add_argument('--hours', type=float, default=6.0); ap.add_argument('--k', type=int, default=5); ap.add_argument('--lr', type=float, default=5e-6)
ap.add_argument('--w', type=float, default=1.0); ap.add_argument('--tau', type=float, default=0.02); ap.add_argument('--accum', type=int, default=8)
ap.add_argument('--eval-every', type=int, default=600); ap.add_argument('--save-every', type=int, default=300); ap.add_argument('--val-n', type=int, default=150)
ap.add_argument('--np-frac', type=float, default=0.3); ap.add_argument('--hb', type=int, default=10); ap.add_argument('--updates', default='')
ap.add_argument('--max-atoms', type=int, default=60); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); random.seed(a.seed); torch.manual_seed(a.seed)
LOG = open(os.path.join(a.out, 'train.log'), 'a')
def log(*x):
    s = time.strftime('%m-%d %H:%M:%S ') + ' '.join(map(str, x)); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
def upd(msg):
    if a.updates: open(a.updates, 'a').write(time.strftime('%m-%d %H:%M') + ' [GL-T] ' + msg + '\n')

sys.path.insert(0, a.pkg)
import gl_runner as R
class _A: pass
_a = _A(); _a.pkg = a.pkg; _a.site = a.site; _a.any_rdkit = True; _a.wheels = '/home/amit/casmi26/fwsim/casmi26-iceberg/wheels'
R.setup_env(_a, lambda *x: None)
from ms_pred.glacier import dataset as gl_ds
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
m = R.load_model(a.pkg, dev, lambda *x: None, ckpt=a.init or None)
m.unfreeze(); m._predict_prepared = True
for p in m.parameters(): p.requires_grad_(True)
fz = R.Featurizer(m, cache=4096); collate = gl_ds.IntenDataset.collate_fn
ENV = pickle.load(open(os.path.join(a.data, 'icet_env.pkl'), 'rb')); NPX = pickle.load(open(os.path.join(a.data, 'icet_np.pkl'), 'rb'))
VAL = pickle.load(open(os.path.join(a.data, 'icet_val.pkl'), 'rb'))[:a.val_n]
log('device', dev, 'env', len(ENV), 'np', len(NPX), 'val', len(VAL), vars(a))
CAN = {}
def canon(s):
    if s not in CAN:
        c = R.canon(s)
        if c is not None:
            from rdkit import Chem
            mm = Chem.MolFromSmiles(c)
            if mm is None or mm.GetNumHeavyAtoms() > a.max_atoms: c = None
        CAN[s] = c
    return CAN[s]

def predict(cands, sp):
    """cands: canonical SMILES -> list of [N_i, 2] tensors (mass, intensity), CEs concatenated (each max-normalised)."""
    ces = sp['ces'] if sp['ces'] else [float('nan')]
    outs = [[] for _ in cands]
    for ce in ces:
        ce_b = R.ce_bucket(ce) if np.isfinite(ce) else 40.0
        items = [fz.item(c, sp['adduct'], float(ce_b), sp['instr']) for c in cands]
        batch = R._batch_to_device(collate(items), dev)
        pred = m.forward(batch['graphormer_input'], batch['num_atoms'], batch['adducts'], batch['collision_engs'],
                         root_form_vecs=batch['root_form_vecs'], masses=batch['masses'], adduct_mass_shifts=batch['adduct_mass_shifts'],
                         atom_form_vecs=batch['atom_form_vecs'], adj_matrices=batch['adj_matrices'], atom_hs=batch['atom_hs'],
                         total_hs=batch['total_hs'], instruments=batch['instruments'] if m.embed_instrument else None)
        o = pred['inten_pred_end_to_end']['output']                     # [B, N, 2]
        for i in range(len(cands)):
            x = o[i]; x = torch.stack([x[:, 0], x[:, 1] / (x[:, 1].max() + 1e-8)], -1); outs[i].append(x)
    return [torch.cat(v, 0) for v in outs]

TG = {}
def target(sp):
    k = id(sp)
    if k not in TG:
        mz = np.asarray(sp['mz'], np.float32); it = np.asarray(sp['it'], np.float32); it = it / max(it.max(), 1e-8)
        TG[k] = torch.tensor(np.stack([mz, it], -1))
    return TG[k].to(dev)

def dists(preds, sp):
    t = target(sp); n = max(p.shape[0] for p in preds)
    P = torch.zeros(len(preds), n, 2, device=dev)
    for i, p in enumerate(preds): P[i, :p.shape[0]] = p
    T = t[None].expand(len(preds), -1, -1)
    return m.entropy_loss_sparse(P, T)['loss']                            # [B], lower = better

def lineup(ex, k, train=True):
    t = canon(ex['smiles'])
    if t is None: return None
    dec = ex['decoys']
    if train:
        h = dec[:max(1, k // 2)]; r = random.sample(dec[len(h):], min(k - len(h), max(0, len(dec) - len(h)))); dec = h + r
    ds = [d for d in (canon(x) for x in dec) if d is not None and d != t]
    return [t] + list(dict.fromkeys(ds))[: (k if train else 24)]

def evaluate(tag):
    m.eval(); rk = {'pos': [], 'neg': [], 'all': []}
    with torch.no_grad():
        for ex in VAL:
            cs = lineup(ex, 24, train=False)
            if cs is None or len(cs) < 2: continue
            tot = torch.zeros(len(cs), device=dev); n = 0
            for sp in ex['spectra']:
                try:
                    pr = []
                    for i in range(0, len(cs), 8): pr += predict(cs[i:i + 8], sp)
                    tot += dists(pr, sp); n += 1
                except Exception:
                    torch.cuda.empty_cache(); continue
            if n == 0: continue
            r = 1 + int((tot[1:] < tot[0]).sum().item())
            pol = 'neg' if any(s['adduct'] == '[M-H]-' for s in ex['spectra']) else 'pos'
            rk[pol].append(r); rk['all'].append(r)
    m.train()
    res = {g: (len(v), round(float(np.mean([1 / x for x in v])), 4) if v else None, round(float(np.mean([x == 1 for x in v])), 3) if v else None) for g, v in rk.items()}
    log('EVAL', tag, res); return res

def save(path):
    torch.save({'hyper_parameters': dict(m.hparams), 'state_dict': m.state_dict()}, path)

opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-6)
base = evaluate('base'); upd(f'baseline val (n, MRR, top1): {base}')
best = base['all'][1] or 0; t_end = time.time() + a.hours * 3600; T0 = time.time(); LAST = 'none yet'
step = seen = n_skip = 0; run = {'spec': [], 'contr': [], 'p1': []}; HB = {'spec': [], 'contr': [], 'p1': []}
m.train(); opt.zero_grad()
while time.time() < t_end:
    ex = random.choice(NPX if random.random() < a.np_frac else ENV); sp = random.choice(ex['spectra'])
    cs = lineup(ex, a.k)
    if cs is None or len(cs) < 2: continue
    try:
        d = dists(predict(cs, sp), sp)
        p1 = torch.softmax(-d / a.tau, 0)[0]
        spec_l = d[0]; contr_l = torch.relu(-torch.log(p1 + 0.5))
        ((spec_l + a.w * contr_l) / a.accum).backward()
    except Exception as e:
        n_skip += 1
        if dev == 'cuda': torch.cuda.empty_cache()
        if 'out of memory' not in str(e).lower() and n_skip < 20: log('skip example:', repr(e)[:200])
        continue
    for q in (run, HB):
        q['spec'].append(spec_l.item()); q['contr'].append(contr_l.item()); q['p1'].append(p1.item())
    seen += 1
    if seen % a.hb == 0:
        for kk in HB: HB[kk] = HB[kk][-50:]
        el = time.time() - T0
        open(os.path.join(a.out, 'live.txt'), 'w').write(
            f"GL-T LIVE  {time.strftime('%H:%M:%S')}   step {step}   lineups {seen}   speed {seen / max(el, 1):.2f}/s   elapsed {el / 3600:.2f} h / {a.hours} h\n"
            f"last 50 lineups:  p1 (truth wins) {np.mean(HB['p1']):.3f}   spec dist {np.mean(HB['spec']):.4f}   lineup loss {np.mean(HB['contr']):.4f}   skipped {n_skip}\n"
            f"baseline (held-out): MRR {base['all'][1]}  top1 {base['all'][2]}\nlast EVAL: {LAST}\n")
    if seen % a.accum == 0:
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad(); step += 1
        if step % 100 == 0:
            log(f'step {step} ex {seen} spec {np.mean(run["spec"]):.4f} contr {np.mean(run["contr"]):.4f} p1 {np.mean(run["p1"]):.3f} skipped {n_skip}')
            run = {kk: [] for kk in run}
        if step % a.save_every == 0: save(os.path.join(a.out, 'glacier_last.pt'))
        if step % a.eval_every == 0:
            res = evaluate(f'step{step}'); LAST = f"step {step}: MRR {res['all'][1]} top1 {res['all'][2]} | pos top1 {res['pos'][2]} | neg top1 {res['neg'][2]}"
            save(os.path.join(a.out, 'glacier_last.pt'))
            if (res['all'][1] or 0) > best: best = res['all'][1]; save(os.path.join(a.out, 'glacier_best.pt')); log('NEW BEST', best)
            upd(f'step {step}: val {res} (base MRR {base["all"][1]}, best {best})')
res = evaluate('final'); save(os.path.join(a.out, 'glacier_last.pt'))
if (res['all'][1] or 0) > best: best = res['all'][1]; save(os.path.join(a.out, 'glacier_best.pt'))
upd(f'FINISHED steps {step}: final {res} base {base} best MRR {best}'); log('DONE best', best)
