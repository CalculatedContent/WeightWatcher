"""Experimental Sharp MP / power-law survival-slope fit.

The numerical objective, initializations, MP quadrature, bounds and optimizer
are ported from rg_optimizers experiments/power_law_fit/grid.py, commit
214f973dbe8a2e0b9d0c2cd7512dfccce3ef3d67. No alpha=2 penalty or ERG
constraint is used. Only the sharp/effective/free/survival_slope configuration
is exposed. The CPU reference consumes a complete spectrum on the host;
optional JAX residual and Jacobian kernels accelerate the same objective.
"""
import operator

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
from scipy.special import betainc, expit, ndtr

from .WW_fit_backends import DeviceResidual, resolve_backend, sharp_residual_jax

THETA = np.linspace(0, np.pi, 1025)
CT, ST = np.cos(THETA), np.sin(THETA)
_CONFIG = ("sharp", "effective", "free", "survival_slope")

def mp_table(q):
    q=float(np.clip(q,.0001,1.))
    z=1+q-2*np.sqrt(q)*CT
    z=np.maximum(z,0)
    d=np.divide(2*ST**2,np.pi*z,out=np.zeros_like(z),where=z>1e-15)
    if q>1-1e-12: d[0]=2/np.pi
    F=np.r_[0,cumulative_trapezoid(d,THETA)]
    F/=F[-1]
    return z,F

def mp_values(x,q,mu,table=None):
    z,F=mp_table(q) if table is None else table
    # Interpolate in singular-value coordinate to resolve the square hard edge.
    y=x/mu
    c=np.interp(np.sqrt(np.maximum(y,0)),np.sqrt(z),F,left=0.,right=1.)
    den=np.sqrt(np.maximum((z[-1]-y)*(y-z[0]),0))/(2*np.pi*q*np.maximum(y,1e-300)*mu)
    return c,den

def tail_values(x,family,a,t,extra):
    z=np.log(np.maximum(x/t,1e-300))
    if family=="sharp":
        c=-np.expm1(-(a-1)*np.maximum(z,0))
        d=np.where(z>=0,(a-1)/t*np.exp(-a*np.maximum(z,0)),0.)
    elif family=="soft":
        h=8.
        b=(a-1)/h
        c=betainc(1-b,b,expit(h*z))
        lognorm=np.log(t)*(1-a)+np.log(np.pi/(h*np.sin(np.pi*b)))
        d=np.exp(-a*np.log(x)-np.logaddexp(0,-h*z)-lognorm)
    elif family=="finite":
        # Upper endpoint independently fitted above largest retained observation.
        norm=-np.expm1(-(a-1)*np.log(extra/t))
        c=np.clip(-np.expm1(-(a-1)*np.maximum(z,0))/max(norm,1e-12),0,1)
        d=np.where((z>=0)&(x<=extra),(a-1)/t*np.exp(-a*np.maximum(z,0))/max(norm,1e-12),0.)
    elif family=="lognormal":
        v=z/extra
        c=ndtr(v)
        d=np.exp(-.5*v*v)/(x*extra*np.sqrt(2*np.pi))
    else:
        c=np.zeros_like(x);d=np.zeros_like(x)
    return c,d

def aspect(policy,original_m,n,positive_m,pi,qfit):
    r=positive_m*(1-pi)
    if policy=="original": return original_m/n
    if policy=="one_sided": return r/n
    if policy=="two_sided": return r/max(n-original_m+r,r)
    return qfit

def _fit(lam,shape,config,trim=False,device=None,*, extra_loss=None, warm_start=None):
    family,geo,scale,obj=config
    m,n=sorted(shape)
    order=np.argsort(lam)[::-1]
    full=np.asarray(lam,dtype=float)[order]
    positive=full[full>max(full[0],1e-300)*1e-12]
    if len(positive)<12: return None
    # Keep a competing hypothesis for a single separated finger. Never call it
    # a finger solely because of a large gap. The untrimmed fit remains present.
    skip=int(trim and positive[0]/positive[1]>5.)
    if trim and not skip: return None
    desc=positive[skip:]
    norm=np.median(desc); x=desc[::-1]/norm
    N=len(x); u=(np.arange(N)+.5)/N
    logx=np.log(x)
    anchor_u=np.array([.15,.25,.35])
    anchor_x=np.exp(np.interp(anchor_u,u,logx))
    # Use two local windows, not histograms; compare local probability mass and
    # derivatives of log survival against the same model.
    windows=sorted(set([min(8,max(3,N//6)), min(16,max(4,N//4))]))
    pairs=[(np.arange(N-w),np.arange(w,N),w/N) for w in windows]
    logsu=np.log1p(-u); upper=u>=.5
    is_tail=family!="mp"
    low=[];high=[];starts=[]
    def add(lo,hi,v):
        low.append(lo);high.append(hi);starts.append(v)
    if scale=="free":add(np.log(x[0]*.05),np.log(x[-1]*2+1),np.log(np.mean(x[:max(4,int(.8*N))])))
    if geo=="effective":add(.01,1.,m/n)
    if is_tail:
        if family!="lognormal":add(1.02,6.5,2.3)
        add(np.log(x[0]*.1),np.log(x[-1]),np.log(np.quantile(x,.75)))
        add(.0001,.9,.2)
        if family=="finite":add(np.log(1.0001),np.log(1e4),np.log(2.))
        if family=="lognormal":add(.08,5.,1.)
    def unpack(p):
        j=0
        mu=None
        if scale=="free":mu=np.exp(p[j]);j+=1
        qfit=m/n
        if geo=="effective":qfit=p[j];j+=1
        a,t,pi,extra=2.,1.,0.,1.
        if is_tail:
            if family!="lognormal":a=p[j];j+=1
            t=np.exp(p[j]);pi=p[j+1];j+=2
            if family=="finite":extra=x[-1]*np.exp(p[j]);j+=1
            if family=="lognormal":extra=p[j];j+=1
        q=float(np.clip(aspect(geo,m,n,len(positive)-skip,pi,qfit),.0001,1.))
        tab=mp_table(q)
        penalty=np.zeros(3)
        if scale=="anchor":
            # From F_emp=(1-pi)F_MP+pi F_tail, infer bulk quantiles
            # at three lower anchors, then fix scale without a free parameter.
            tc,_=tail_values(anchor_x,family,a,t,extra)
            target=(anchor_u-pi*tc)/(1-pi)
            clipped=np.clip(target,.002,.995)
            quant=np.maximum(np.interp(clipped,tab[1],np.sqrt(tab[0]))**2,1e-12)
            mu=float(np.median(anchor_x/quant))
            penalty=4*(target-clipped)
        return mu,q,a,t,pi,extra,tab,penalty
    def evaluate(p):
        mu,q,a,t,pi,extra,tab,penalty=unpack(p)
        mc,md=mp_values(x,q,mu,tab);tc,td=tail_values(x,family,a,t,extra)
        c=np.clip((1-pi)*mc+pi*tc,0,1)
        logS=np.log(np.maximum(1-c,1e-10))
        base=[4*(c-u),penalty]
        for i,j,mass in pairs:
            if obj=="cdf_spacing":
                base.append(.25*np.log(np.maximum(c[j]-c[i],1e-10)/mass))
            else:
                delta=np.maximum(logx[j]-logx[i],.12)
                slope=(logS[j]-logS[i])/delta
                empirical=(logsu[j]-logsu[i])/delta
                # Log-survival derivative is sensitive to crossover and upper tail.
                base.append(.25*(slope-empirical))
        if obj=="survival_slope":base.append(.15*(logS[upper]-logsu[upper]))
        residual=np.concatenate(base)
        return residual,(mu,q,a,t,pi,extra,mc,md,tc,td,c,logS)
    def residual(p):
        r, parts = evaluate(p)
        if extra_loss is None:
            return r
        # Match the mean robust score reported below. The appended residual
        # contributes exactly extra_loss under SciPy soft_l1 with f_scale=.5.
        h = len(r) * extra_loss(x, parts) / (2 * .5**2)
        return np.r_[r, .5 * np.sqrt(h * (2. + h))]

    if extra_loss is not None and device is not None:
        raise ValueError("Additional Sharp MP losses currently require CPU")
    solver_options = {}
    solver_residual = residual
    if device is not None:
        if config != _CONFIG or trim:
            raise ValueError('Device objective is available only for the frozen Sharp MP fit')
        solver_residual = DeviceResidual(sharp_residual_jax, device, (x,), low, high)
        solver_options['jac'] = solver_residual.jac
    if not low: # completely anchored MP at geometric aspect ratio
        class Fixed:pass
        best=Fixed();best.x=np.array([]);best.success=True
        r=residual(best.x);best.cost=float(np.sum(np.sqrt(1+(r/.5)**2)-1)*.25)
    else:
        p0=np.clip(starts,np.array(low)+1e-9,np.array(high)-1e-9)
        ps=[p0]
        if is_tail:
            # Alternative onset / mass, identical objective, no alpha=2 initialization.
            p1=p0.copy(); j=int(scale=="free")+int(geo=="effective")+int(family!="lognormal")
            p1[j]=np.log(np.quantile(x,.5));p1[j+1]=.4
            ps.append(np.clip(p1,np.array(low)+1e-9,np.array(high)-1e-9))
        best=None
        if warm_start is not None:
            ps.append(np.clip(warm_start,np.array(low)+1e-9,np.array(high)-1e-9))
        for p0 in ps:
            r=least_squares(solver_residual,p0,bounds=(low,high),loss="soft_l1",f_scale=.5,max_nfev=65,ftol=2e-5, **solver_options)
            if best is None or r.cost<best.cost:best=r
    r,parts=evaluate(best.x)
    mu,q,a,t,pi,extra,mc,md,tc,td,c,logS=parts
    mix=(1-pi)*md+pi*td
    post=np.divide(pi*td,mix,out=np.zeros_like(x),where=mix>0)
    if not is_tail:post[:]=0
    # Descending index in original matrix, excluding modeled finger from the PL set.
    indices=np.flatnonzero(post[::-1]>=.5)+skip
    k=0
    for prob in post[::-1]:
        if prob<.5:break
        k+=1
    # k includes the separately retained finger for contiguous top-k intervention.
    k+=skip
    bw=1-post
    bmean=float(np.dot(bw,x)/max(bw.sum(),1e-12))
    bemp=(np.cumsum(bw)-.5*bw)/max(bw.sum(),1e-12)
    bks=float(np.max(np.abs(bemp-mc))) if bw.sum()>1 else None
    slopes=[]
    for i,j,_ in pairs:
        slopes.extend(((logS[j]-logS[i]-logsu[j]+logsu[i])/np.maximum(logx[j]-logx[i],.12)).tolist())
    # score calculated on the same loss convention for all model families
    score=float(np.mean(2*.5**2*(np.sqrt(1+(r/.5)**2)-1)))
    row=dict(method="__".join(config)+("__finger" if trim else ""),family=family,geometry=geo,normalization=scale,objective=obj,
        alpha=float(a) if family in ("sharp","soft","finite") else None,score=score,
        converged=bool(best.success),k=k,expected_tail_count=float(post.sum()),q=float(q),bulk_mean=float(mu*norm),
        bulk_mean_ratio=bmean/mu,bulk_weighted_ks=bks,tail_weight=float(pi),tail_onset=float(t*norm) if is_tail else None,
        upper_endpoint=float(extra*norm) if family=="finite" else None,
        lognormal_sigma=float(extra) if family=="lognormal" else None,
        cdf_rmse=float(np.sqrt(np.mean((c-u)**2))),slope_rmse=float(np.sqrt(np.mean(np.asarray(slopes)**2))),
        overlap=float(np.mean(2*np.minimum(post,1-post))),finger_count=skip,
        posterior_indices=indices.tolist(),posterior_k=len(indices))
    return row

def selected_tail_ks(values, alpha):
    """Two-sided conditional Pareto KS used in the Shakespeare audit.

    Condition on the minimum selected observation and omit that observation
    from the empirical CDF. This diagnostic is not a bootstrap p-value.
    """
    y = np.sort(np.asarray(values, dtype=np.float64))
    if len(y) < 2 or y[0] <= 0 or not np.isfinite(alpha) or alpha <= 1:
        return np.nan
    c = -np.expm1(-(alpha - 1) * np.log(y[1:] / y[0]))
    n = len(c)
    return float(max(np.max(np.arange(1, n + 1) / n - c),
                     np.max(c - np.arange(n) / n)))


def fit_sharp_mp(eigenvalues, matrix_shape, *, omit_top=0, backend='cpu'):
    """Fit the joint MP / Pareto slope objective to one complete ESD.

    Parameters are in eigenvalue (squared singular value) units. The fitted
    onset is not necessarily the boundary of the posterior-selected ECS.
    Posterior indices refer to the original descending spectrum, including
    any explicitly omitted leading modes in the index offset. The returned
    posterior_k and k (contiguous prefix) exclude omitted modes. A fit
    requires at least 12 positive modes after the relative numerical cutoff.
    """
    try:
        m, n = sorted(operator.index(d) for d in matrix_shape)
    except (TypeError, ValueError) as exc:
        raise ValueError("Sharp MP requires one complete 2-D matrix spectrum") from exc
    if m <= 0 or n <= 0:
        raise ValueError("Matrix dimensions must be positive")
    x = np.asarray(eigenvalues, dtype=np.float64)
    if x.ndim != 1 or len(x) != m:
        raise ValueError("Sharp MP requires one complete 2-D matrix spectrum")
    if not np.all(np.isfinite(x)) or np.any(x < 0) or not np.any(x > 0):
        raise ValueError("Eigenvalues must be finite, nonnegative and not all zero")
    if isinstance(omit_top, (bool, np.bool_)):
        raise ValueError("omit_top must be a nonnegative integer")
    try:
        omit_top = operator.index(omit_top)
    except TypeError as exc:
        raise ValueError("omit_top must be a nonnegative integer") from exc
    if not 0 <= omit_top < m:
        raise ValueError("omit_top must be smaller than the spectrum")
    x = np.sort(x)[::-1]
    y = x[omit_top:]
    device = resolve_backend(backend)
    result = _fit(y, (m - omit_top, n), _CONFIG, device=device)
    if result is None:
        raise ValueError("Sharp MP requires at least 12 positive modes after trimming")
    ids = np.asarray(result["posterior_indices"], dtype=int)
    result["fit_backend"] = device.name if device else "cpu"
    result["fit_precision"] = np.dtype(device.dtype).name if device else "float64"
    result["tail_ks"] = selected_tail_ks(y[ids], result["alpha"])
    result["posterior_indices"] = (ids + omit_top).tolist()
    result["count_above_onset"] = int(np.count_nonzero(y >= result["tail_onset"]))
    result["xmax"] = float(y[0])
    result["omitted_top"] = omit_top
    result["alpha_at_bound"] = bool(result["alpha"] <= 1.02001 or
                                    result["alpha"] >= 6.49999)
    return result


def sharp_mp_erg(eigenvalues, alpha, onset, posterior_k, *, omit_top=0):
    """Evaluate the fitted Pareto trace-log condition on the full spectrum.

    The fitted scale is onset * exp(1 / (alpha - 1)) in eigenvalue units.
    Restore leading modes excluded from the fit to the retained count, since
    the trace also includes them. The onset count need not equal posterior_k.
    """
    result = dict(detX_num=np.nan, num_ERG_spikes=np.nan, ERG_gap=np.nan,
                  detX_val=np.nan, detX_val_unrescaled=np.nan,
                  sharp_mp_erg_log_scale=np.nan, sharp_mp_erg_retained=np.nan)
    # DataFrame rows can promote integer counts to floats. Reject fractional
    # ranks and booleans before computing the signed gap.
    for count in (posterior_k, omit_top):
        if (isinstance(count, (bool, np.bool_)) or
                not isinstance(count, (int, np.integer, float, np.floating)) or
                not np.isfinite(count) or int(count) != count):
            return result
    posterior_k, omit_top = int(posterior_k), int(omit_top)
    # Failed fits use negative sentinels. Never substitute a Frobenius result.
    if (not np.isfinite(alpha) or alpha <= 1 or not np.isfinite(onset)
            or onset <= 0 or posterior_k <= 0):
        return result
    x = np.asarray(eigenvalues, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)) or np.any(x < 0):
        return result
    desc = np.sort(x[x > x.max() * 1e-12])[::-1]
    retained = posterior_k + omit_top
    if omit_top < 0 or retained > len(desc):
        return result

    log_scale = np.log(onset) + 1.0 / (alpha - 1.0)
    result.update(sharp_mp_erg_log_scale=log_scale, sharp_mp_erg_retained=retained)
    # Work in log space to avoid overflow in the scale or determinant.
    log_ratios = np.log(desc) - log_scale
    trace = np.cumsum(log_ratios)
    # Roundoff at an exact zero must not advance the first negative rank.
    trace[np.abs(trace) < 1e-9] = 0.0
    hits = np.flatnonzero((trace[:-1] >= 0) & (trace[1:] < 0))
    if hits.size:
        rank = int(hits[0]) + 2  # first negative, never the empty prefix
        result.update(detX_num=rank, num_ERG_spikes=rank, ERG_gap=rank - retained,
                      detX_val=desc[rank - 1],
                      detX_val_unrescaled=np.exp(log_ratios[rank - 1]))
    return result


def mixture_density(x, result):
    """Return the weighted MP and Pareto densities in original ESD units."""
    _, bulk = mp_values(x, result["q"], result["bulk_mean"])
    _, tail = tail_values(x, "sharp", result["alpha"], result["tail_onset"], 1.)
    pi = result["tail_weight"]
    return (1. - pi) * bulk, pi * tail


def frobenius_erg(eigenvalues, retained):
    """Legacy Frobenius normalization, evaluated in log space.

    Preserve the legacy full-rank convention when no negative prefix is
    encountered. Unlike the new Pareto condition, this includes zero modes
    in the arithmetic mean. Retained includes explicitly omitted top modes.
    """
    out = dict(num_ERG_spikes_old=np.nan, ERG_gap_old=np.nan)
    x = np.asarray(eigenvalues, dtype=np.float64)
    if (x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or np.any(x < 0)
            or x.max() <= 0 or x.min() == x.max()
            or not np.isfinite(retained) or int(retained) != retained
            or not 0 < retained <= len(x)):
        return out
    desc = np.sort(x)[::-1] / x.max()
    with np.errstate(divide="ignore"):
        trace = np.cumsum(np.log(desc) - np.log(desc.mean()))
    hits = np.flatnonzero(trace[:-1] < 0)
    rank = int(hits[0]) + 1 if hits.size else len(desc)
    return dict(num_ERG_spikes_old=rank, ERG_gap_old=rank - int(retained))
