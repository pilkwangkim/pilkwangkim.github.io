"""Generate the three analytic mini-plots used in the transport reading guide."""
from math import exp
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "_includes" / "transport-curves"
DEST.mkdir(exist_ok=True)


def panel(key, title, legends, xticks, traces):
    # All panels use y in [0, 1], with the horizontal domain mapped to [0, 1].
    x = lambda u: 34 + 230*u
    y = lambda v: 105 - 72*v
    out = [f'<svg viewBox="0 0 280 133" role="img" aria-label="{title}" xmlns="http://www.w3.org/2000/svg" style="display:block;width:100%;max-width:300px;margin:auto;font:14px sans-serif;fill:currentColor">']
    for v in (0, .5, 1):
        out.append(f'<path d="M34 {y(v)}H264" fill="none" stroke="currentColor" opacity=".18"/>')
        out.append(f'<text x="29" y="{y(v)+5}" text-anchor="end">{v:g}</text>')
    for u, label in xticks:
        out.append(f'<text x="{x(u)}" y="126" text-anchor="middle">{label}</text>')
    for i, (label, curve) in enumerate(zip(legends, traces)):
        color = ("#3389bc", "#c87520")[i]
        values = [curve(k/200) for k in range(201)]
        assert all(0 <= v <= 1 for v in values)
        d = ' '.join(f'{x(k/200):.2f},{y(v):.2f}' for k, v in enumerate(values))
        dash = ' stroke-dasharray="5 3"' if i else ''
        out.append(f'<path d="M{d}" fill="none" stroke="{color}" stroke-width="2.5"{dash}/>')
        out.append(f'<path d="M{35+94*i} 14h19" stroke="{color}" stroke-width="2.5"{dash}/>')
        out.append(f'<text x="{60+94*i}" y="19">{label}</text>')
    (DEST / (key + ".html")).write_text("\n".join([*out, "</svg>"])+"\n")


panel("drude", "Drude step response", ["J(t) / J(∞)"],
      [(0, "0"), (.25, "τ"), (.5, "2τ"), (.75, "3τ"), (1, "4τ")],
      [lambda u: 1-exp(-4*u)])
panel("msbte", "Right-moving and left-moving occupations", ["f⁺", "f⁻"],
      [(0, "0"), (.5, "L/2"), (1, "L")],
      [lambda u: .9-.7*2*u/3, lambda u: .2+.7*2*(1-u)/3])
panel("negf", "Transmission near an isolated level", ["T(E)"],
      [(.125, "Eᵣ−1.5Γ"), (.5, "Eᵣ"), (.875, "Eᵣ+1.5Γ")],
      [lambda u: 1/(1+(8*u-4)**2)])
