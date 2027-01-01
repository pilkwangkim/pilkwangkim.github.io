"""Compact quadrature and verification results for the fixed device in example A."""
import json
import numpy as np

from check_negf_occupation import (
    ROOT, KT, MU_L, MU_R, CURRENT_PREFACTOR, integrate, energy_grid, resonance_data,
)


def build():
    peaks = resonance_data()
    ceiling = MU_L + 18 * KT
    # Resolve the contact window on a background mesh, and the resonances
    # on nested scales. The two reservoirs are varied in the browser.
    edges = [1e-10, *np.arange(.001, ceiling, .001), ceiling]
    for peak in peaks:
        x, w = peak["energyEV"], peak["widthEV"]
        if x < ceiling:
            edges.extend(v for k in (0, .25, .5, 1, 2, 4, 8, 16, 32)
                         for v in (x - k*w, x + k*w) if 1e-10 < v < ceiling)
    e = np.unique(edges)
    nodes, weights = np.polynomial.legendre.leggauss(6)
    half = np.diff(e)[:, None] / 2
    grid = (e[:-1, None] + half * (1 + nodes)).ravel()
    tr = integrate(grid, eta=0)["transmission"]
    measure = (half * weights).ravel()
    fl = 1 / (1 + np.exp((grid-MU_L)/KT))
    fr = 1 / (1 + np.exp((grid-MU_R)/KT))
    calc = CURRENT_PREFACTOR * 1e9 * np.dot(measure, tr * (fl-fr))
    reference = integrate(energy_grid(peaks, 4), eta=0)
    assert abs(calc - reference["landauer_current_nA"]) < 1e-4

    rows = []
    for count in (100, 200, 400, 800, 1600):
        d = integrate(np.linspace(1e-10, ceiling, count), eta=0)
        assert d["relative_bond_spread"] < 1e-10
        local = [(round((x - peaks[2]["energyEV"])*1000, 7), round(y/1000, 7))
                 for x, y in zip(d["energies"], d["current_spectrum_nA_per_eV"])
                 if abs(x - peaks[2]["energyEV"]) < .008]
        rows.append(dict(count=count, current=round(d["landauer_current_nA"], 8),
                         spread=float(f'{d["relative_bond_spread"]:.2g}'), points=local))
    return dict(center=peaks[2]["energyEV"]*1000, scale=CURRENT_PREFACTOR*1e6,
                quadrature=np.column_stack((grid*1000, tr, measure*1000)).round(10).tolist(),
                cases=rows, reference=round(reference["landauer_current_nA"], 8))


if __name__ == "__main__":
    target = ROOT / "assets/code/negf-window.json"
    target.write_text(json.dumps(build(), separators=(",", ":"), allow_nan=False) + "\n")
