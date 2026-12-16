"""Standalone I-JEPA Silverstein density experiment. No WeightWatcher imports."""
from pathlib import Path
from itertools import combinations
import argparse
import csv
import hashlib
import json
import os
import sys
import urllib.request
import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import least_squares
from scipy.integrate import cumulative_trapezoid

HERE = Path(__file__).resolve().parent
REV = 'f157467ea509bc356ff9f61fd3c0d840eec5e04e'
URL = f'https://huggingface.co/facebook/ijepa_vith14_1k/resolve/{REV}/model.safetensors'
KEY = 'encoder.layer.31.output.dense.weight'
START, STOP = 2024625784, 2050840184
SHA = '57493df6d3c0b9a74817115cb531278a88aeaba31346f42f4a75fd79a95d6709'
M, N = 1280, 5120
C = M / N
# These two values are independent empirical estimates already measured on this
# matrix with WeightWatcher 0.9.1. They are inputs only, never a target.
SLOPE, MLE = 2.80191765406516, 2.9355120000239143
FIXED = (1.2, 1.5, 2., 2.4, 3., 4., 5., 6.)


def spectrum(checkpoint, offline):
    fixture = HERE / 'spectrum.txt'
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == 'f4cc86982f9a741123219d529593559130f727f3f2058b7720238768b14da014'
    e = np.loadtxt(fixture)
    assert len(e) == M and np.all(np.diff(e) > 0) and e[0] > 0
    if offline:
        return e, 'frozen spectrum'
    if checkpoint:
        with open(checkpoint, 'rb') as fh:
            h = json.loads(fh.read(int.from_bytes(fh.read(8), 'little')))
            assert h[KEY]['shape'] == [M, N] and h[KEY]['dtype'] == 'F32'
            assert [fh.tell()+u for u in h[KEY]['data_offsets']] == [START, STOP]
            fh.seek(START)
            raw = fh.read(STOP-START)
        source = 'local pinned tensor'
    else:
        req = urllib.request.Request(URL, headers={'Range':f'bytes={START}-{STOP-1}'})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 206:
                    raise OSError('range response unavailable')
                raw = resp.read(STOP-START+1)
        except OSError as exc:
            print('Range unavailable, using frozen spectrum:',type(exc).__name__, flush=True)
            return e, 'frozen spectrum (range unavailable)'
        source = 'Hugging Face tensor verified'
    assert hashlib.sha256(raw).hexdigest() == SHA
    w = np.frombuffer(raw, dtype='<f4').reshape(M, N).astype(float)
    recomputed = np.linalg.eigvalsh(w @ w.T)
    np.testing.assert_allclose(recomputed, e, rtol=1e-9, atol=1e-13)
    # Reuse the exact same float64 inputs to remove cross-BLAS drift.
    return e, source


def population(alpha, mass, scale, onset_ratio, atoms=40):
    survival = (np.arange(atoms, 0, -1)-.5)/atoms
    tau = np.r_[scale, scale*onset_ratio*survival**(-1/(alpha-1))]
    weights = np.r_[1-mass, np.full(atoms, mass/atoms)]
    return tau, weights


def boundary(tau, weights, c, a, steps):
    """Parametrize u=-1/v by Re u=a. Return lambda, F and dF/dlambda.

    The inverse companion transform is z=u+c sum w*tau*u/(u-tau).
    On real support, Im z=0 fixes Im u=b>0. Compute the CDF using a
    complex logarithmic potential, and the density by Stieltjes inversion.
    """
    square = (a[:,None]-tau)**2
    numer = c * weights * tau**2
    lo = np.maximum(1e-32, (a*1e-13)**2)
    hi = np.maximum(np.sum(numer), 4*lo)
    active = np.sum(numer/(square+lo[:,None]),axis=1)>1
    # Geometric bisection in b^2, including inactive points at the zero limit.
    for _ in range(steps):
        v2 = np.sqrt(lo*hi)
        left = np.sum(numer/(square+v2[:,None]),axis=1)>1
        lo = np.where(left, v2, lo)
        hi = np.where(left, hi, v2)
    u = a + 1j*(lo*hi)**.25
    v = -1/u
    poles = 1 + v[:,None]*tau
    lam = np.real(u + c*np.sum(weights*tau/poles,axis=1))
    phi = lam*v + np.log(v) - c*np.sum(weights*np.log(poles),axis=1)
    cdf = np.clip((phi.imag/np.pi - (1-c))/c,0,1)
    rho = np.where(active, v.imag/(np.pi*c), 0.)
    idx = np.argsort(lam)
    return lam[idx], np.maximum.accumulate(cdf[idx]), rho[idx]


def prediction(params, x, joint):
    alpha, mass, ls, lr = params
    tau,w = population(alpha,mass,np.exp(ls),np.exp(lr))
    # Explicitly match the PR's two grid policies to isolate initialization.
    span = np.geomspace(max(1e-12,tau[0]*1e-7), tau[-1]*(2+2*np.sqrt(C)), 110)
    near = np.outer(tau,[.96,1.,1.04]).ravel()
    bulk = np.array([]) if joint else tau[0]*np.exp(np.linspace(-3.5,4,328))
    z,F,_ = boundary(tau,w,C,np.r_[span,near,bulk],34)
    if F[0]>.03 or F[-1]<.97:
        raise ArithmeticError('incomplete boundary grid')
    return np.interp(x,z,F,left=0.,right=1.)


def fit(e, label, group, a, mass, sf, ratio, objective):
    s = np.median(e)
    x = e/s
    u = (np.arange(M)+.5)/M
    scale = x[:3*M//4].mean()*sf
    joint = objective=='joint'
    def residual(p):
        f = prediction(p,x,joint)
        r = 4*(f-u)
        if joint:
            r = np.r_[r,.25*np.log(np.maximum(f[12:]-f[:-12],1e-9)*M/12)]
        return r
    sol = least_squares(residual,[a,mass,np.log(scale),np.log(ratio)],
        bounds=([1.08,.001,np.log(max(x[0]*.1,1e-10)),0],
                [6.5,.999,np.log(x[-1]*2),np.log(20)]),
        diff_step=.003,loss='soft_l1',ftol=.0005,max_nfev=120)
    alpha,fraction,ls,lr=sol.x
    return dict(objective=objective,label=label,group=group,start_alpha=a,
        start_fraction=mass,start_scale=scale*s,start_ratio=ratio,alpha=alpha,
        fraction=fraction,scale=s*np.exp(ls),ratio=np.exp(lr),cost=sol.cost,
        fit_ks=np.max(abs(prediction(sol.x,x,joint)-u))+.5/M,
        success=bool(sol.success and round(fraction*M)>=2),nfev=sol.nfev,
        termination=sol.status,optimality=sol.optimality)


def starts():
    # Vary alpha only, followed by one-factor controls at the Slope-MP seed.
    for label,a in [('Slope-MP',SLOPE),('MLE',MLE)]+[(str(v),v) for v in FIXED]:
        yield label,'alpha',a,.25,1.,1.5
    for f in (.10,.60,.85):
        yield f'mass {f}','mass',SLOPE,f,1.,1.5
    for factor in (.5,2.):
        yield f'scale x{factor}','scale',SLOPE,.25,factor,1.5
    for ratio in (1.1,4.,10.):
        yield f'ratio {ratio}','ratio',SLOPE,.25,1.,ratio


def write_table(path,rows):
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def run_fits(e,out):
    rows=[]
    for objective in ['cdf','joint']:
        for args in starts():
            r=fit(e,*args,objective)
            rows.append(r)
            print(objective,r['label'],round(r['alpha'],6),round(r['cost'],4),r['success'],flush=True)
            write_table(out/'fits.csv',rows)
    return rows


def fields(row, atoms):
    return population(row['alpha'],row['fraction'],row['scale'],row['ratio'],atoms)


def density(row, grid, atoms=40, resolution=12288):
    tau,w = fields(row,atoms)
    # Dense sampling in u with additional support-edge points around isolated
    # atoms. Zero density in gaps comes from the real branch, not clipping.
    a = np.unique(np.r_[np.geomspace(.1*tau[0],3*tau[-1],resolution),
                        (tau[:,None]*(1+np.sqrt(C*w[:,None])*np.linspace(-2,2,97))).ravel()])
    a = a[a>0]
    pieces=[boundary(tau,w,C,part,41) for part in np.array_split(a,1+len(a)//1024)]
    lam,F,rho = np.concatenate(pieces,axis=1)
    order = np.argsort(lam)
    z = lam[order]
    f = np.interp(grid,z,np.maximum.accumulate(F[order]),left=0.,right=1.)
    pdf = np.interp(grid,z,rho[order],left=0.,right=0.)
    return pdf,f,float(w@tau)


def control():
    a = np.linspace(.1,2.5,16001)
    z,f,rho=boundary(np.ones(1),np.ones(1),C,a,41)
    mp = np.sqrt(np.maximum(0,(2.25-z)*(z-.25)))/(2*np.pi*C*z)
    err=float(np.max(abs(mp-rho)))
    assert err < 1.e-5, err
    assert abs(np.trapezoid(rho,z)-1)<1e-4
    return err


def analyze(e,rows,out):
    assert len(rows)==36 and all(r['success'] for r in rows)
    low=min([e[0]]+[fields(r,40)[0][0] for r in rows])*.15
    high=max([e[-1]]+[fields(r,40)[0][-1] for r in rows])*3
    grid=np.geomspace(low,high,65537)
    edges=10.**(np.arange(np.floor(10*np.log10(low)),np.ceil(10*np.log10(high))+1)/10)
    pdfs=[]; cdfs=[]; masses=[]
    for r in rows:
        pdf,F,mean=density(r,grid)
        integrated=cumulative_trapezoid(pdf,grid,initial=0.)
        mass=integrated[-1]
        err=np.max(abs(integrated-F))
        moment_error=abs(np.trapezoid(grid*pdf,grid)/mean-1)
        data_F=np.interp(e,grid,F)
        ks=np.max(abs(data_F-(np.arange(M)+.5)/M))+.5/M
        r.update(density_area=mass,cdf_integration_error=err,mean_lambda=mean,
                 moment_relative_error=moment_error,ks_data=ks,
                 beyond_max=1-np.interp(e[-1],grid,F),below_min=np.interp(e[0],grid,F))
        assert abs(mass-1)<.004 and err<.004 and moment_error<.02, r
        assert np.min(pdf)>=0 and np.isfinite(pdf).all()
        pdfs.append(pdf); cdfs.append(F)
        masses.append(np.diff(np.interp(edges,grid,F,left=0.,right=1.)))
    pdfs=np.stack(pdfs); cdfs=np.stack(cdfs); masses=np.stack(masses)
    pairs=[]
    for i,j in combinations(range(len(rows)),2):
        x,y=rows[i],rows[j]
        if x['objective']!=y['objective']:continue
        d=abs(pdfs[i]-pdfs[j])
        tv=.5*np.trapezoid(d,grid)
        pairs.append(dict(objective=x['objective'],left=x['label'],right=y['label'],
            alpha_only=(x['group']==y['group']=='alpha'),delta_alpha=abs(x['alpha']-y['alpha']),
            tv_density=tv,tv_grid_check=abs(tv-.5*np.trapezoid(d[::2],grid[::2])),
            tv_binned=.5*abs(masses[i]-masses[j]).sum(),ks_between=max(abs(cdfs[i]-cdfs[j])),
            hellinger=np.sqrt(.5*np.trapezoid((np.sqrt(pdfs[i])-np.sqrt(pdfs[j]))**2,grid))))
    write_table(out/'fits.csv',rows); write_table(out/'pairs.csv',pairs)
    names=[r['objective']+'_'+r['label'] for r in rows]
    np.savez_compressed(out/'density.npz',eigenvalues=e,labels=names,evaluation_grid=grid,
                        density=pdfs,cdf=cdfs,bin_edges=edges,bin_probabilities=masses)
    with (out/'mass_by_bin.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['left','right','empirical']+names)
        wr.writerows(zip(edges[:-1],edges[1:],np.histogram(e,edges)[0]/M,*masses))
    return pairs,edges,masses


def quadrature_check(e,rows,out):
    # Hold estimated parameters fixed. The quadrature order changes the
    # finite approximation to the Pareto population, not the observed data.
    selected=[r for r in rows if r['objective']=='cdf' and r['label'] in ('Slope-MP','MLE','1.5')]
    results=[]
    for atoms in [40,80,160]:
        high=max(fields(r,atoms)[0][-1] for r in selected)*3
        g=np.geomspace(min(e[0],.1*min(r['scale'] for r in selected)),high,65537)
        curves=[density(r,g,atoms,resolution=24576) for r in selected]
        for r,(pdf,F,mean) in zip(selected,curves):
            base,ref,_=curves[0]
            results.append(dict(atoms=atoms,label=r['label'],alpha=r['alpha'],
                mass=np.trapezoid(pdf,g),mean_lambda=mean,beyond_max=1-np.interp(e[-1],g,F),
                tv_vs_slope=.5*np.trapezoid(abs(pdf-base),g),ks_vs_slope=max(abs(F-ref))))
    write_table(out/'quadrature.csv',results)
    return results


def plots(e,rows,pairs,edges,masses,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ink='#162d44'
    plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                         'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#9eacb7'})
    x=np.sqrt(edges[1:]*edges[:-1])
    fig,axes=plt.subplots(2,1,figsize=(10,7.9),sharex=True)
    fig.subplots_adjust(left=.095,right=.967,top=.81,bottom=.13,hspace=.31)
    fig.text(.08,.936,'How the starting exponent changes the spectral density',weight='bold',size=17)
    fig.text(.08,.888,'Meta I-JEPA ViT-H/14   /   Block 31, MLP down   /   1,280 squared singular values',size=11)
    for ax,obj,title in zip(axes,['joint','cdf'],['CDF + log spacing','CDF only, refined grid']):
        relevant=[i for i,r in enumerate(rows) if r['objective']==obj and r['group']=='alpha']
        low=masses[relevant].min(axis=0)*10
        high=masses[relevant].max(axis=0)*10
        ax.fill_between(x,low,high,color='#e1d9f5',alpha=.92,label='10-start range',step='mid')
        ax.stairs(np.histogram(e,edges)[0]*10/M,edges,color='#495260',lw=1.15,label='Observed')
        for label,col,ls in [('Slope-MP','#00776f','-'),('MLE','#2652b3','--'),('1.5','#d4521e','-')]:
            i=next(i for i in relevant if rows[i]['label']==label)
            ax.plot(x,masses[i]*10,ls,color=col,lw=1.8,label=label+' start')
        ax.set_xscale('log');ax.set_xlim(.002,10000);ax.set_ylim(bottom=0)
        ax.grid(axis='y',alpha=.17)
        ax.set_ylabel('Mass per decade')
        ax.axvline(e[-1],lw=1,ls=':',color='#63778b')
        ax.text(e[-1]*1.19,.88*ax.get_ylim()[1],'Observed max',size=9,color='#63778b')
        ax.set_title(title,loc='left',weight='bold',size=12)
    axes[0].legend(loc='lower left',bbox_to_anchor=(0,1.125),ncol=5,frameon=False,fontsize=9.4)
    axes[1].set_xlabel('Eigenvalue λ of WWᵀ')
    fig.text(.095,.027,'Bins span 0.1 decade. Curves show bin mass divided by 0.1. All distances use the full modeled support.',size=9)
    fig.savefig(out/'density.png',dpi=175);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,6.7))
    fig.subplots_adjust(left=.08,right=.94,bottom=.18,top=.82,wspace=.25)
    cm=LinearSegmentedColormap.from_list('teal',['#f3faf9','#69c4b4','#086d72','#0d2b44'])
    fig.text(.06,.935,'How much probability mass moves between bins?',weight='bold',size=18)
    fig.text(.06,.88,'I-JEPA block 31   /   Same matrix and optimizer settings within each panel. Only the initial α changes.',size=11)
    labels=[r['label'] for r in rows if r['group']=='alpha' and r['objective']=='cdf']
    for ax,obj,title in zip(axes,['joint','cdf'],['CDF + log spacing','CDF only, refined grid']):
        mat=np.zeros((len(labels),len(labels)))
        for p in pairs:
            if p['objective']==obj and p['alpha_only']:
                i,j=labels.index(p['left']),labels.index(p['right'])
                mat[i,j]=mat[j,i]=100*p['tv_binned']
        ax.imshow(mat,cmap=cm,vmin=0,vmax=65)
        ax.set_title(title,weight='bold',loc='left')
        ax.set_xticks(range(10),labels,rotation=45,ha='right')
        ax.set_yticks(range(10),labels)
        for i,j in np.ndindex(mat.shape):
            val=mat[i,j]
            ax.text(j,i,'–' if i==j else f'{val:.1f}',va='center',ha='center',
                    color='white' if val>30 else ink,fontsize=8.8)
    fig.text(.065,.028,'Cells show total variation (%) using 0.1-decade bins. Zero means identical bin probabilities. Darker cells indicate larger differences.',size=10)
    fig.savefig(out/'distances.png',dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--checkpoint')
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    e,source=spectrum(args.checkpoint,args.offline)
    print('Input:',source,'range',e[0],e[-1],flush=True)
    err=control()
    rows=run_fits(e,out)
    pairs,edges,masses=analyze(e,rows,out)
    quadrature_check(e,rows,out)
    plots(e,rows,pairs,edges,masses,out)
    manifest=dict(input=source,model='facebook/ijepa_vith14_1k',revision=REV,key=KEY,
        shape=[M,N],matrix_sha256=SHA,mean_observed_lambda=e.mean(),max_observed_lambda=e[-1],
        control_mp_error=err,numpy=np.__version__,scipy=scipy_version,
        python=sys.version,commit=os.getenv('GITHUB_SHA','local'),run=os.getenv('GITHUB_RUN_ID','local'))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    summary=['## I-JEPA block 31 spectral density','',source,'',
        '| Objective | Starts | TV, raw | TV, binned | CDF distance |',
        '|---|---|---:|---:|---:|']
    for p in pairs:
        if p['left']=='Slope-MP' and p['right'] in ('MLE','1.5','2.4'):
            summary.append('| {objective} | {left} vs {right} | {tv_density:.5f} | {tv_binned:.5f} | {ks_between:.5f} |'.format(**p))
    summary+=['',f'Maximum absolute density mass error {max(abs(r["density_area"]-1) for r in rows):.6f}.',
              'All 36 fits and 306 within-objective pair comparisons are in the artifact.']
    result='\n'.join(summary)+'\n'
    print(result)
    (out/'summary.md').write_text(result)
    if 'GITHUB_STEP_SUMMARY' in os.environ:
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
            f.write(result)


if __name__=='__main__':
    main()
