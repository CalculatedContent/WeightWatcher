import numpy as np
import pytest

from weightwatcher.WW_entropy_mp import (fit_entropy_mp, fit_entropy_mp_matrix, _histograms,
                                          _metrics, _prob, _percentile, _reference)
from weightwatcher.WW_sharp_mp import fit_sharp_mp
from weightwatcher.weightwatcher import _mode_entropy


def fixture():
    rng=np.random.default_rng(378)
    w=rng.normal(size=(64,128))
    w[:13]*=3.
    u,s,v=np.linalg.svd(w,full_matrices=False)
    return w,s*s,_histograms(u.T),_histograms(v)


@pytest.mark.parametrize('n',[64,128,1024])
def test_histogram_matches_ww(n):
    rows=np.random.default_rng(n).normal(size=(20,n))
    rows[0]=1
    rows[1]=0
    np.testing.assert_allclose(_histograms(rows),[_mode_entropy(x) for x in rows],atol=1.e-12)


def test_gamma_zero_identity():
    w,x,u,v=fixture()
    expected=fit_sharp_mp(x,w.shape)
    r=fit_entropy_mp(x,w.shape,u,v,gamma=0)
    for key,value in expected.items():
        if isinstance(value,float) and np.isnan(value):
            assert np.isnan(r[key])
        else:
            assert r[key]==value,key


def test_order_and_side_symmetry():
    w,x,u,v=fixture()
    r=fit_entropy_mp(x,w.shape,u,v)
    q=fit_entropy_mp(x[::-1],w.T.shape,v[::-1],u[::-1])
    assert r['joint_loss']<=r['baseline_joint_loss']
    assert r['k']==q['k']
    assert q['alpha']==pytest.approx(r['alpha'],rel=1e-8)
    p=fit_entropy_mp_matrix(w)
    assert p['joint_loss']==pytest.approx(r['joint_loss'])


def test_loss_direction_and_no_evidence():
    z=np.array([[.01,.99],[.1,.96]])
    assert _metrics(np.array([1.,0.]),z)['entropy_loss']==0
    assert _metrics(np.array([0.,1.]),z)['entropy_loss']==2
    assert _metrics(np.array([.5,.5]),np.ones((2,2)))['entropy_loss']==0
    w,x,u,v=fixture()
    q=fit_entropy_mp(x,w.shape,np.zeros_like(u),np.zeros_like(v))
    assert q['kept_baseline'] and not q['entropy_available']


def test_posterior_and_null():
    x=np.geomspace(.002,100,120)
    p=_prob(x,1.,.5,2.4,2.,.25,.04)
    assert np.all((0<=p)&(p<=1)) and p[-1]==1
    assert abs(np.mean(_percentile(_reference(128),128))-.5)<1e-6


def test_directed_evidence_changes_joint_solution():
    w,x,u,v=fixture()
    r=fit_entropy_mp(x,w.shape,np.r_[np.zeros(25),np.full(39,4.6)],
                     np.r_[np.zeros(25),np.full(39,4.6)],gamma=1.)
    assert r['joint_loss']<r['baseline_joint_loss']
    assert r['joint_loss']==pytest.approx(r['score']+r['entropy_weight']*r['entropy_loss'])


@pytest.mark.parametrize('g',[-1.,np.inf,np.nan])
def test_invalid_gamma(g):
    w,x,u,v=fixture()
    with pytest.raises(ValueError):
        fit_entropy_mp(x,w.shape,u,v,gamma=g)


def test_incomplete():
    with pytest.raises(ValueError):
        fit_entropy_mp_matrix(np.eye(10))
    w,x,u,v=fixture()
    with pytest.raises(ValueError):
        fit_entropy_mp(x,w.shape,u[:-1],v)
    with pytest.raises(ValueError):
        fit_entropy_mp(np.zeros_like(x),w.shape,u,v)
