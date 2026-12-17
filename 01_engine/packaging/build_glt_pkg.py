"""Build the GL-T Kaggle dataset: copy of fwsim/casmi26-glacier with ckpt/glacier.pt replaced by GL-T weights.
usage: build_glt_pkg.py <glacier_ckpt.pt> <out_dir> [dataset_slug=casmi26-glacier-t]
The e160 cell picks the shortest /kaggle/input/**/gl_runner.py path containing 'glacier';
/kaggle/input/datasets/amit8218/casmi26-glacier-t is 4 chars shorter than .../ahmedberatozer/casmi26-glacier."""
import sys, os, shutil, json, hashlib, torch
ck, out = sys.argv[1], sys.argv[2]
slug = sys.argv[3] if len(sys.argv) > 3 else 'casmi26-glacier-t'
src = '/home/amit/casmi26/fwsim/casmi26-glacier'
if os.path.exists(out): shutil.rmtree(out)
shutil.copytree(src, out, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
c = torch.load(ck, map_location='cpu', weights_only=False)
hp = {k: v for k, v in dict(c['hyper_parameters']).items()}
sd = {k: v.detach().cpu().contiguous() for k, v in c['state_dict'].items()}
dst = os.path.join(out, 'ckpt', 'glacier.pt')
torch.save({'hyper_parameters': hp, 'state_dict': sd}, dst)
torch.load(dst, map_location='cpu', weights_only=True)            # must load exactly like gl_runner does
sha = hashlib.sha256(open(dst, 'rb').read()).hexdigest()
mf = os.path.join(out, 'MANIFEST.json'); m = json.load(open(mf))
m['name'] = slug; m['glt_ckpt_sha256'] = sha; m['glt_source'] = os.path.abspath(ck)
m['model'] = 'GLACIER fine-tuned (GL-T: Enveda timsTOF + NP libraries, lineup loss) on ' + m.get('model', '')
for rel, f in (m.get('files') or {}).items():
    p = os.path.join(out, rel)
    if os.path.isfile(p) and rel != 'dataset-metadata.json':
        f['sha256'] = hashlib.sha256(open(p, 'rb').read()).hexdigest(); f['bytes'] = os.path.getsize(p)
json.dump(m, open(mf, 'w'), indent=1)
json.dump({'title': slug, 'id': f'amit8218/{slug}', 'licenses': [{'name': 'other'}]},
          open(os.path.join(out, 'dataset-metadata.json'), 'w'), indent=1)
print('built', out, 'glacier.pt sha256', sha)
