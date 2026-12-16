"""Optional independent cross-check against PR #407 at aee2597a, after the study."""
import numpy as np
from pathlib import Path
import csv
from study import density, spectrum, starts, write_table
from weightwatcher.WW_silverstein import fit_silverstein
from sys import argv
out=Path(argv[1])
e,_=spectrum(None,True)
data=np.load(out/'density.npz')
grid=data['evaluation_grid']
rows=[]
with (out/'fits.csv').open() as stream:fits=list(csv.DictReader(stream))
for i,d in enumerate(fits):
    if d['group']!='alpha' or d['objective']!='cdf': continue
    seed={'Slope-MP':'sharp_mp','MLE':'mle'}.get(d['label'],float(d['start_alpha']))
    r=fit_silverstein(e,(1280,5120),alpha_init=seed,objective='cdf')
    row=dict(alpha=r['alpha'],scale=r['population_scale'],ratio=r['population_onset_ratio'],fraction=r['population_fraction'])
    p,f,mean=density(row,grid)
    rows.append(dict(label=d['label'],start_alpha=r['alpha_init'],standalone_alpha=float(d['alpha']),pr_alpha=r['alpha'],
        alpha_gap=abs(float(d['alpha'])-r['alpha']),pr_cost=r['cost'],standalone_cost=float(d['cost']),
        tv=.5*np.trapezoid(abs(data['density'][i]-p),grid),ks=max(abs(data['cdf'][i]-f))))
    print(rows[-1],flush=True)
write_table(out/'check_pr.csv',rows)
