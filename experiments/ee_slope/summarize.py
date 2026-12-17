"""Check completeness and compute paired differences. No averaging of failed fit sentinels."""
from pathlib import Path
import numpy as np
import pandas as pd

keys=['dataset','model','layer']
synthetic={'Gaussian','Haar-tail','Localized-tail'}
methods=['baseline','ee025','ee100','permuted','u_only','v_only']


def paired(df):
    idx=df.set_index(keys+['method']).sort_index()
    b=idx.xs('baseline',level='method')
    rows=[]
    for label in methods[1:]:
        q=idx.xs(label,level='method').loc[b.index]
        p=pd.DataFrame(index=b.index)
        p['method']=label
        p['ok']=(b.status=='ok')&(q.status=='ok')
        p['base_status']=b.status
        p['ee_status']=q.status
        p['U']=b.M
        p['V']=b.N
        p['square']=b.M==b.N
        for field in ['alpha','k','posterior_k','full_ks','bulk_weighted_ks','tail_ks',
                      'score','cdf_rmse','slope_rmse','low_recall','high_inclusion','separation',
                      'u_separation','v_separation','high_pct_top_k','energy_fraction_top_k']:
            p['base_'+field]=b[field]
            p['fit_'+field]=q[field]
            p['delta_'+field]=q[field]-b[field]
        p['delta_heldout']=p['delta_v_separation'] if label=='u_only' else (
            p['delta_u_separation'] if label=='v_only' else np.nan)
        rows.append(p.reset_index())
    return pd.concat(rows,ignore_index=True)


def main():
    path=Path('out')
    files=sorted(path.glob('*_[0-9].csv'))
    d=pd.concat([pd.read_csv(f,float_precision='round_trip') for f in files],ignore_index=True)
    assert not d.duplicated(keys+['method']).any()
    real=d[~d.dataset.isin(synthetic)].drop_duplicates(keys)
    assert len(real)==794,real.groupby('dataset').size()
    assert len(d.drop_duplicates(keys))==842
    assert len(d.query('method=="baseline"'))==788
    assert len(d.query('method=="excluded"'))==54
    assert len(d)==788*6+54
    assert all(set(g.method)==set(methods) for _,g in d[d.method!='excluded'].groupby(keys))
    r=Path('results')
    r.mkdir(exist_ok=True)
    d.to_csv(r/'details.csv',index=False)
    p=paired(d)
    p.to_csv(r/'paired.csv',index=False)
    ok=p[p.ok]
    g=ok.groupby(['dataset','method'])
    tab=g.agg(n=('ok','size'),median_baseline_alpha=('base_alpha','median'),
          median_ee_alpha=('fit_alpha','median'),median_delta_k=('delta_k','median'),
          changed_k=('delta_k',lambda a:sum(a!=0)),
          mean_separation_change=('delta_separation','mean'),
          mean_low_recall_change=('delta_low_recall','mean'),
          mean_high_inclusion_change=('delta_high_inclusion','mean'),
          mean_heldout_change=('delta_heldout','mean'),
          mean_full_ks_change=('delta_full_ks','mean'),
          mean_tail_ks_change=('delta_tail_ks','mean'),
          mean_bulk_ks_change=('delta_bulk_weighted_ks','mean'))
    tab.to_csv(r/'summary.csv')
    d.groupby(['dataset','method','status']).size().rename('count').to_csv(r/'coverage.csv')
    print(tab.xs('ee025',level='method').round(5).to_string())


if __name__=='__main__':
    main()
