"""ICE-T trainer: fine-tune ICEBERG-Score (inten.pt) on timsTOF + NP spectra with the ICEBERG 2.0 lineup objective.
loss = (1 - cos(pred_truth, real)) + w * relu(-log(p_top1 + 0.5)),  p = softmax(cos / tau) over [truth + k decoys]
Stepped CE (e.g. 20/40/60): predict at each energy, sum, compare (ICEBERG 2.0 recipe). Generator frozen.
usage: python icet_train.py --data DIR --out DIR [--init inten.pt] [--hours H] [--k 5] [--lr 1e-5]
"""
import os, sys, time, json, math, random, pickle, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import icet_core as C

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--out', required=True); ap.add_argument('--init', default='')
ap.add_argument('--pkg', default=C.PKG); ap.add_argument('--site', default=C.SITE)
ap.add_argument('--hours', type=float, default=5.0); ap.add_argument('--k', type=int, default=5)
ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--w', type=float, default=1.0); ap.add_argument('--tau', type=float, default=0.02)
ap.add_argument('--accum', type=int, default=8); ap.add_argument('--eval-every', type=int, default=1500)
ap.add_argument('--np-frac', type=float, default=0.3); ap.add_argument('--val-n', type=int, default=300)
ap.add_argument('--updates', default=''); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--max-load', type=float, default=900.0, help='cap on SMILES-length x candidates x CEs per example (OOM guard)')
ap.add_argument('--save-every', type=int, default=300)
ap.add_argument('--hb', type=int, default=10, help='write live.txt every N examples')
ap.add_argument('--skip-base', type=str, default='', help='known baseline JSON instead of re-evaluating, e.g. {"all":[150,0.6844,0.54]}')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
random.seed(a.seed); torch.manual_seed(a.seed)
LOG = open(os.path.join(a.out, 'train.log'), 'a')
def log(*x):
    s = time.strftime('%m-%d %H:%M:%S ') + ' '.join(map(str, x)); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
def upd(msg):
    if a.updates:
        open(a.updates, 'a').write(time.strftime('%m-%d %H:%M') + ' [ICE-T] ' + msg + '\n')

C.setup(a.pkg, a.site)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
jm = C.load_joint(a.pkg, dev, a.init or None); im = jm.inten_model_obj
ENV = pickle.load(open(os.path.join(a.data, 'icet_env.pkl'), 'rb'))
NPX = pickle.load(open(os.path.join(a.data, 'icet_np.pkl'), 'rb'))
VAL = pickle.load(open(os.path.join(a.data, 'icet_val.pkl'), 'rb'))[:a.val_n]
log('device', dev, 'env', len(ENV), 'np', len(NPX), 'val', len(VAL), vars(a))
CAN = {}
def canon(s):
    if s not in CAN: CAN[s] = C.canon([s])[0]
    return CAN[s]

def predict(cands, sp):
    """cands: canonical SMILES. Returns (n x bins) summed over the spectrum's CEs."""
    ces = sp['ces'] if sp['ces'] else [float('nan')]
    n = len(cands); out = None
    for ce in ces:
        p = C.binned_pred(jm, cands, [ce] * n, [sp['adduct']] * n, [sp['instr']] * n, dev)
        p = p / (p.max(dim=-1, keepdim=True).values + 1e-8)
        out = p if out is None else out + p
    return out

TG = {}
def target(sp):
    k = id(sp)
    if k not in TG: TG[k] = torch.tensor(C.bin_target(im, sp['mz'], sp['it']))   # CPU cache (GPU cache leaked VRAM -> OOM skips)
    return TG[k].to(dev, non_blocking=True)

def lineup(ex, k, train=True):
    t = canon(ex['smiles'])
    if t is None: return None
    dec = ex['decoys']
    if train:   # half hardest, half random (paper: same-formula + mutations)
        h = dec[:max(1, k // 2)]; r = random.sample(dec[len(h):], min(k - len(h), max(0, len(dec) - len(h))))
        dec = h + r
    ds = [d for d in (canon(x) for x in dec) if d is not None and d != t]
    return [t] + list(dict.fromkeys(ds))[: (k if train else 24)]

def evaluate(tag):
    im.eval(); rk = {'pos': [], 'neg': [], 'all': []}
    with torch.no_grad():
        for ex in VAL:
            cs = lineup(ex, 24, train=False)
            if cs is None or len(cs) < 2: continue
            sims = torch.zeros(len(cs), device=dev); nsp = 0
            for sp in ex['spectra']:
                try:
                    pr = torch.cat([predict(cs[i:i + 16], sp) for i in range(0, len(cs), 16)])
                except Exception as e:
                    continue
                sims += torch.nn.functional.cosine_similarity(pr, target(sp)[None].expand_as(pr), dim=-1); nsp += 1
            if nsp == 0: continue
            r = 1 + int((sims[1:] > sims[0]).sum().item())
            pol = 'neg' if any(s['adduct'] == '[M-H]-' for s in ex['spectra']) else 'pos'
            rk[pol].append(r); rk['all'].append(r)
    im.train()
    res = {g: (len(v), round(float(np.mean([1 / x for x in v])), 4) if v else None, round(float(np.mean([x == 1 for x in v])), 3) if v else None)
           for g, v in rk.items()}
    log('EVAL', tag, res); return res

opt = torch.optim.AdamW([p for p in im.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-6)
if a.skip_base:
    base = {k: tuple(v) for k, v in json.loads(a.skip_base).items()}; log('EVAL base (given)', base)
else:
    base = evaluate('base'); upd(f'baseline val (n, MRR, top1): {base}')
T0 = time.time(); LAST_EVAL = 'none yet'; HBQ = {'spec': [], 'contr': [], 'p1': []}
def heartbeat(step, seen):
    for kk in HBQ: HBQ[kk] = HBQ[kk][-50:]
    el = time.time() - T0
    s = (f"ICE-T LIVE  {time.strftime('%H:%M:%S')}   step {step}   lineups {seen}   speed {seen / max(el, 1):.2f}/s   "
         f"elapsed {el / 3600:.2f} h / {a.hours} h\n"
         f"last 50 lineups:  p1 (truth wins) {np.mean(HBQ['p1']):.3f}   spec loss {np.mean(HBQ['spec']):.4f}   "
         f"lineup loss {np.mean(HBQ['contr']):.4f}   skipped {globals().get('n_skip', 0)}\n"
         f"baseline (150 held-out): MRR {base['all'][1]}  top1 {base['all'][2]}\n"
         f"last EVAL: {LAST_EVAL}\n")
    open(os.path.join(a.out, 'live.txt'), 'w').write(s)
best = base['all'][1] or 0; t_end = time.time() + a.hours * 3600
step, seen, run = 0, 0, {'spec': [], 'contr': [], 'p1': []}
im.train(); opt.zero_grad()
while time.time() < t_end:
    ex = random.choice(NPX if random.random() < a.np_frac else ENV)
    sp = random.choice(ex['spectra'])
    cs = lineup(ex, a.k)
    if cs is None or len(cs) < 2: continue
    L = len(cs[0]); nce = max(1, len(sp['ces']))
    if L * len(cs) * nce > a.max_load:            # big molecule x many CEs: shrink the lineup instead of OOM
        keep = max(2, int(a.max_load // (L * nce)))
        if keep < 2 or L * 2 * nce > a.max_load: continue
        cs = cs[:keep]
    try:
        pr = predict(cs, sp)
        cos = torch.nn.functional.cosine_similarity(pr, target(sp)[None].expand_as(pr), dim=-1)
        p1 = torch.softmax(cos / a.tau, 0)[0]
        spec_l = 1 - cos[0]; contr_l = torch.relu(-torch.log(p1 + 0.5))
        ((spec_l + a.w * contr_l) / a.accum).backward()
    except Exception as e:                        # OOM anywhere in fwd/bwd: drop this example, keep training
        n_skip = globals().get('n_skip', 0) + 1; globals()['n_skip'] = n_skip
        pr = cos = p1 = spec_l = contr_l = None
        if dev == 'cuda': torch.cuda.empty_cache()
        if 'out of memory' not in str(e).lower(): log('skip example:', repr(e)[:160])
        continue
    run['spec'].append(spec_l.item()); run['contr'].append(contr_l.item()); run['p1'].append(p1.item()); seen += 1
    HBQ['spec'].append(spec_l.item()); HBQ['contr'].append(contr_l.item()); HBQ['p1'].append(p1.item())
    if seen % a.hb == 0: heartbeat(step, seen)
    if seen % a.accum == 0:
        torch.nn.utils.clip_grad_norm_(im.parameters(), 1.0); opt.step(); opt.zero_grad(); step += 1
        if step % 100 == 0:
            log(f'step {step} ex {seen} spec {np.mean(run["spec"]):.4f} contr {np.mean(run["contr"]):.4f} p1 {np.mean(run["p1"]):.3f} skipped {globals().get("n_skip", 0)}')
            run = {kk: [] for kk in run}
        if step % a.save_every == 0:
            torch.save({'hyper_parameters': dict(im.hparams), 'state_dict': im.state_dict()}, os.path.join(a.out, 'inten_last.pt'))
        if step % a.eval_every == 0:
            res = evaluate(f'step{step}')
            LAST_EVAL = f"step {step}: all MRR {res['all'][1]} top1 {res['all'][2]} | pos top1 {res['pos'][2]} | neg top1 {res['neg'][2]}"
            ck = {'hyper_parameters': dict(im.hparams), 'state_dict': im.state_dict()}
            torch.save(ck, os.path.join(a.out, 'inten_last.pt'))
            if (res['all'][1] or 0) > best:
                best = res['all'][1]; torch.save(ck, os.path.join(a.out, 'inten_best.pt')); log('NEW BEST', best)
            upd(f'step {step}: val {res} (base MRR {base["all"][1]}, best {best})')
res = evaluate('final')
ck = {'hyper_parameters': dict(im.hparams), 'state_dict': im.state_dict()}
torch.save(ck, os.path.join(a.out, 'inten_last.pt'))
if (res['all'][1] or 0) > best:
    best = res['all'][1]; torch.save(ck, os.path.join(a.out, 'inten_best.pt'))
upd(f'FINISHED steps {step}: final {res} base {base} best MRR {best}')
log('DONE best', best)
