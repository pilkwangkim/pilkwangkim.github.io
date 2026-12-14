"""Worked examples for the ISPD 2027 guide. Run with python3 worked_examples.py.

The timing window, path breakdown and edits are teaching examples.
Only the hold penalty uses public AES measurements, rounded as in the article.
Source: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/reference_results/aes/baseline.csv
"""


def timing_window():
    """3. Added delay, setup and hold (ps)."""
    def slack(period, skew, b):
        setup = period + skew - 40 - (770 + b)
        hold = 65 + b - (skew + 35)
        return setup, hold

    for b in (0, 8, 10, 20, 30):
        setup, hold = slack(800, 40, b)
        print(b, setup, hold, min(setup, hold) >= 0)


def aes_penalty():
    """7. Public AES BC hold penalty (ns, points)."""
    # One BC scene out of three. Times in ns.
    weight = 1 / 3

    def hold(slack, limit):
        excess = max(0.0, -slack - limit)
        cost = weight * excess / (limit + 1e-6)
        return excess, cost

    w, wc = hold(-0.01856813, 0.010)
    t, tc = hold(-1.37974643, 1.000)
    print(f"WNS  {w:.8f} ns  {wc:.6f} pt")
    print(f"TNS  {t:.8f} ns  {tc:.6f} pt")
    print(f"BC total         {wc + tc:.6f} pt")


def path_arrival():
    """9.1. Illustrative path arrival (ps)."""
    arrival = 100
    for pin, delay in [("L/Q", 80), ("U/A", 110), ("U/Y", 320), ("R/D", 260)]:
        arrival += delay
        print(pin, delay, arrival)
    print("Setup slack", 900 - arrival, "ps")


def edit_comparison():
    """10. Changes in endpoint slack (ps)."""
    def metrics(slacks):
        negative = [min(0, s) for s in slacks]
        return min(negative), sum(negative)

    base = [-40, -38, -5]
    w0, t0 = metrics(base)

    for gains in ([20, 0, 0], [8, 8, 8]):
        after = [s + g for s, g in zip(base, gains)]
        w, t = metrics(after)
        print(after, "ΔWNS", w - w0, "ΔTNS", t - t0)


if __name__ == "__main__":
    for example in (timing_window, aes_penalty, path_arrival, edit_comparison):
        print(f"\n{example.__doc__}")
        example()
