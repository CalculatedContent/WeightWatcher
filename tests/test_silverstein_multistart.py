import numpy as np
import pytest
from weightwatcher import WeightWatcher
from weightwatcher.WW_silverstein import fit_silverstein, DEFAULT_ALPHA_STARTS


@pytest.mark.parametrize("init", [[], [1.4, np.nan], 7., 1., [[2.4]]])
def test_start_validation(init):
    with pytest.raises(ValueError, match="alpha_init"):
        fit_silverstein(np.arange(1, 33), (32, 64), alpha_init=init)


def test_multistart_selection():
    x = np.geomspace(.1, 20., 64)
    starts = [1.5, 2.4, 4.]
    rows = [fit_silverstein(x, (64, 128), alpha_init=a) for a in starts]
    ok = [r for r in rows if r['converged'] and r['k'] >= 2]
    best = min(ok, key=lambda r: r['cost'])
    multi = fit_silverstein(x, (64, 128), alpha_init=starts[::-1])
    assert multi['alpha_init'] == best['alpha_init']
    assert multi['alpha'] == pytest.approx(best['alpha'])
    assert multi['cost'] == pytest.approx(best['cost'])
    assert multi['n_valid_starts'] == len(ok)
    assert multi['alpha_spread'] == pytest.approx(np.ptp([r['alpha'] for r in ok]))


def test_analyze_default_and_legacy():
    torch = pytest.importorskip('torch')
    layer = torch.nn.Linear(96, 48, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(np.random.default_rng(17).normal(size=(48, 96))))
    watcher = WeightWatcher(model=torch.nn.Sequential(layer))
    def analyze(init):
        return watcher.analyze(pl_package='silverstein', silverstein_alpha_init=init,
                               plot=False, savefig=False).iloc[0]
    legacy = analyze(2.4)
    default = analyze(None)
    assert legacy.silverstein_n_starts == 1
    assert legacy.silverstein_alpha_init == 2.4
    assert default.silverstein_n_starts == len(DEFAULT_ALPHA_STARTS)
    assert default.silverstein_cost <= legacy.silverstein_cost
