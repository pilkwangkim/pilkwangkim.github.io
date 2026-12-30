from cmath import exp
from math import cos, pi

def dft(x):
    N = len(x)
    return [sum(value * exp(-2j*pi*k*n/N)
                for n, value in enumerate(x))
            for k in range(N)]

assert abs(dft([1, 0, -1, 0])[1] - 2) < 1e-10
assert abs(dft([0, 1, 0, -1])[1] + 2j) < 1e-10


def fft(x):
    N = len(x)
    if N == 0 or N & (N - 1):
        raise ValueError("length must be a power of two")
    if N == 1:
        return [complex(x[0])]

    even, odd = fft(x[::2]), fft(x[1::2])
    h = N // 2
    out = [0j] * N
    for k in range(h):
        q = exp(-2j*pi*k/N) * odd[k]
        out[k] = even[k] + q
        out[k+h] = even[k] - q
    return out


def inverse(X):
    # Conjugating before and after flips the rotation.
    y = fft([z.conjugate() for z in X])
    return [z.conjugate()/len(X) for z in y]

def record(phase):
    return [cos(2*pi*3*n/32) + 0.5*cos(2*pi*7*n/32 + phase)
            for n in range(32)]

for x in (record(0), record(pi/3), [1, 2] + [0]*6):
    X = fft(x)
    assert max(abs(a-b) for a, b in zip(X, dft(x))) < 1e-10
    assert max(abs(a-b) for a, b in zip(inverse(X), x)) < 1e-10

X = fft(record(0))
assert abs(X[3]-16) < 1e-10 and abs(X[7]-8) < 1e-10


slow = [0j] * len(X)
slow[3], slow[29] = X[3], X[29]
recovered = inverse(slow)
for n, y in enumerate(recovered):
    assert abs(y - cos(2*pi*3*n/32)) < 1e-10


def amplitudes(x):
    N = len(x)
    if N < 2:
        raise ValueError("need at least two samples")
    X = fft(x)
    return [abs(X[k]) / N * (1 if k in (0, N//2) else 2)
            for k in range(N//2 + 1)]

a = amplitudes([3 + 2*(-1)**n for n in range(8)])
assert a == [3, 0, 0, 0, 2]
assert abs(amplitudes(record(0))[7] - 0.5) < 1e-10


a = [cos(2*pi*(3 if n < 64 else 7)*n/32)
     for n in range(128)]
b = a[::-1]
assert max(abs(abs(p)-abs(q))
           for p, q in zip(fft(a), fft(b))) < 1e-10

def peaks(x):
    w = [0.5 - 0.5*cos(2*pi*n/32) for n in range(32)]
    for start in range(0, len(x)-31, 4):
        y = fft([x[start+n]*w[n] for n in range(32)])
        yield max(range(17), key=lambda k: abs(y[k]))

assert list(peaks(a))[::24] == [3, 7]
assert list(peaks(b))[::24] == [7, 3]

print("All FFT checks passed.")
