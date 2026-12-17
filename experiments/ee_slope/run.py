"""Reproduce the EE-Slope-MP pilot on immutable paired spectra."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import time

import numpy as np
import pandas as pd

from weightwatcher.WW_entropy_mp import (_prepare, _metrics, _joint, _histograms, probabilities)
from weightwatcher.WW_sharp_mp import fit_sharp_mp, mp_values, tail_values

LABELS = ('baseline', 'ee025', 'ee100', 'permuted', 'u_only', 'v_only')
IDS = ['dataset', 'model', 'layer']


def load(root, name):
    path = root / (name+'.npz')
    payload = path.read_bytes() if path.exists() else b''.join(
        p.read_bytes() for p in sorted(root.glob(name+'.npz.??')))
    info = json.loads((root/'index.json').read_text())[name]
    assert hashlib.sha256(payload).hexdigest() == info['sha256']
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        index = json.loads(str(data['index']))
        modes = data['modes']
    assert len(index)==info['matrices'] and len(modes)==info['modes']
    offset = 0
    for entry in index:
        n = min(entry[-2:])
        yield entry, modes[offset:offset+n]
        offset += n
    assert offset == len(modes)


def controls():
    # Matched eigenvalues with a Haar basis vs. a perfectly localized leading block.
    for i in range(8):
        rng = np.random.default_rng(1400+i)
        for m,n in [(128,128), (128,512)]:
            W = rng.normal(size=(m,n))/np.sqrt(n)
            u, s, vh = np.linalg.svd(W, full_matrices=False)
            key = [f'seed{i}', f'{m}x{n}', m, n]
            yield ['Gaussian']+key, np.column_stack((s*s,_histograms(u.T),_histograms(vh)))
            k = 32
            lam = np.r_[6*((np.arange(k)+.5)/k)**(-1/1.5), s[k:]**2]
            yield ['Haar-tail']+key, np.column_stack((lam,_histograms(u.T),_histograms(vh)))
            def localized(length):
                rest = np.linalg.qr(rng.normal(size=(length-k,m-k)),mode='reduced')[0]
                z = np.zeros((m,length))
                z[:k,:k] = np.eye(k)
                z[k:,k:] = rest.T
                return _histograms(z)
            yield ['Localized-tail']+key, np.column_stack((lam,localized(m),localized(n)))


def evaluate(entry, arr):
    dataset, model, layer, m, n = entry
    common = dict(dataset=dataset, model=model, layer=layer, M=m, N=n,
                  mean_u_entropy=arr[:,1].mean(), mean_v_entropy=arr[:,2].mean())
    assert len(arr)==min(m,n) and np.isfinite(arr).all()
    if len(arr)<12 or np.sum(arr[:,0]>max(arr[:,0].max(),1.e-300)*1.e-12)<12:
        return [dict(common, method='excluded',status='under_12_resolved_modes')]
    full, x, z = _prepare(arr[:,0],(m,n),arr[:,1],arr[:,2])
    base = fit_sharp_mp(full,(m,n))
    seed = int(hashlib.sha256('|'.join(entry[:3]).encode()).hexdigest()[:8],16)
    rng = np.random.default_rng(seed)
    shuffled = z[:,rng.permutation(len(x))]
    rows=[]
    for label,gamma,train in zip(LABELS, (0.,.25,1.,.25,.25,.25),
                                 (z,z,z,shuffled,z[:1],z[1:])):
        r = _joint(full,x,train,(m,n),base,gamma,.04)
        if gamma == 0:
            assert all(r[k]==base[k] for k in ['alpha','k','tail_onset','score','posterior_indices'])
        assert r['joint_loss'] <= r['baseline_joint_loss']+1.e-12
        p = probabilities(r,x)
        k = r['k']
        ix = np.array(r['posterior_indices'],dtype=int)
        assert len(ix)==r['posterior_k'] and k<=len(ix)
        row = dict(common,method=label,**{key:r[key] for key in (
            'gamma','alpha','alpha_at_bound','k','posterior_k','tail_onset','tail_weight',
            'q','bulk_mean','bulk_weighted_ks','tail_ks','score','cdf_rmse','slope_rmse',
            'joint_loss','baseline_joint_loss','kept_baseline','entropy_available',
            'converged','resolved_modes')})
        row['status'] = ('nonconverged' if not r['converged'] else
                         'short_tail' if len(ix)<2 or not np.isfinite(r['tail_ks']) else 'ok')
        row['energy_fraction_top_k'] = x[:k].sum()/x.sum()
        mc = mp_values(x,r['q'],r['bulk_mean'])[0]
        tc = tail_values(x,'sharp',r['alpha'],r['tail_onset'],1.)[0]
        pred = (1-r['tail_weight'])*mc+r['tail_weight']*tc
        row['full_ks']=np.max(np.abs(pred[::-1]-(np.arange(len(x))+.5)/len(x)))+.5/len(x)
        # Always evaluate on the true pairing. U-only and V-only fits allow cross-side checks.
        for prefix,target in [('',z),('u_',z[:1]),('v_',z[1:])]:
            row.update({prefix+key:val for key,val in _metrics(p,target).items()})
            row[prefix+'low_count']=int(np.sum(target<=.05))
            row[prefix+'high_count']=int(np.sum(target>=.95))
            row[prefix+'low_selected']=int(np.sum(target[:,ix]<=.05))
            row[prefix+'high_selected']=int(np.sum(target[:,ix]>=.95))
            row[prefix+'high_pct_top_k']=100*np.mean(target[:,:k]>=.95) if k else np.nan
        rows.append(row)
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('group')
    parser.add_argument('--root',type=Path,default=Path('benchdata/paired'))
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--parts',type=int,default=1)
    parser.add_argument('--out',type=Path,default=Path('out'))
    args=parser.parse_args()
    rows=[]
    t=time.monotonic()
    inputs=controls() if args.group=='synthetic' else load(args.root,args.group)
    for i,(entry,data) in enumerate(inputs):
        if i%args.parts!=args.shard:continue
        rows.extend(evaluate(entry,data))
        if (i//args.parts)%10==0:
            print(i,entry[:3],round(time.monotonic()-t,1),flush=True)
    assert rows
    df=pd.DataFrame(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    df.to_csv(args.out/f'{args.group}_{args.shard}.csv',index=False)
    print(df.groupby(['dataset','method','status']).size().to_string(),flush=True)


if __name__=='__main__':
    main()
