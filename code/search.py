"""Floating-point search for functionals (numpy, scipy).  Its output is a proposal; verify.py decides.

usage: python3 search.py out.json name order levels d0 d1 emin emax
Bisects the scalar threshold on [emin, emax] and stores the best functional that verify.py accepts.
"""
import json
import os
import sys
from fractions import Fraction as Q
import numpy as np
from scipy.optimize import linprog
import verify as V


def setup(k):
    idx = [(m, i) for m in range(1, k + 1, 2) for i in range((m + 1) // 2)]
    polys = [V.apply_functional(k, {b: Q(1)}) for b in idx]
    mons = sorted({e for p in polys for e in p})
    C = np.array([[float(p.get(e, 0)) for e in mons] for p in polys])
    return idx, np.array(mons), C


def evaluate(S, E, j, d):
    idx, mons, C = S
    X = np.sqrt(2) * E
    M = X[:, None] ** mons[:, 0] * (j * (j + 1.0))[:, None] ** mons[:, 1] * d[:, None] ** mons[:, 2]
    return M @ C.T


def rows(S, ds, e):
    out = []
    r0 = 3 - 2 * np.sqrt(2)
    cheb = lambda a, b, n: (a + b) / 2 - (b - a) / 2 * np.cos(np.pi * np.arange(n) / (n - 1))
    for l in range(0, V.N + 1, 2):
        D = np.unique(np.concatenate([cheb(e if l == 0 else l + 1, V.N + 2, 45), (e if l == 0 else l + 1) + .02 * np.arange(12)]))
        A, den = V.block(l)
        q = np.prod([a * D + b for a, b in den], axis=0)
        for d in ds:
            R = 0
            for (n, j), num in A.items():
                a = sum(float(c) * D ** p for p, c in num.items()) / q * r0 ** n
                R = R + a[:, None] * evaluate(S, D + n, np.full_like(D, j), np.full_like(D, d))
            out.append(R)
    for j in list(range(0, V.N + 1, 2)) + [10, 12, 14, 18, 24, 34, 50, 80, 150, 400, 2000, 20000]:
        lo = max(V.N + 2, j + 1)
        E = lo / cheb(1e-4, 1, 25)
        for d in ds:
            out.append(evaluate(S, E, np.full_like(E, j), np.full_like(E, d)))
    R = np.vstack(out)
    I = evaluate(S, np.zeros(len(ds)), np.zeros(len(ds)), np.array(ds))
    return np.vstack([I, R])


def solve(S, d0, d1, e):
    ds = np.linspace(float(d0), float(d1), 7)
    R = rows(S, ds, float(e))
    R /= np.abs(R).max(axis=1, keepdims=True)
    for _ in range(4):                                  # equilibrate
        col = np.abs(R).max(axis=0)
        if _ == 0:
            scale = np.ones(len(col))
        scale = scale / col
        R = R / col
        R /= np.abs(R).max(axis=1, keepdims=True)
    n = R.shape[1]
    A = np.hstack([-R, np.ones((len(R), 1))])
    res = linprog(np.r_[np.zeros(n), -1], A_ub=A, b_ub=np.zeros(len(R)), bounds=[(-1, 1)] * n + [(None, 1)],
                  method='highs-ds', options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    if res.x is None or res.x[-1] <= 0:
        return None, -1
    return res.x[:-1] * scale, res.x[-1]


def main():
    out, name, k, levels = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    d0, d1, lo, hi = map(Q, sys.argv[5:9])
    V.set_levels(levels)
    S = setup(k)
    best = None
    while hi - lo > Q(1, 400) or best is None:
        e = hi if best is None else (lo + hi) / 2
        e = Q(round(e * 1000), 1000)
        w, t = solve(S, d0, d1, e)
        ok = False
        if w is not None:
            w = w / np.abs(w).max()
            W = {b: Q(*float(x).as_integer_ratio()) for b, x in zip(S[0], w)}
            ok, log = V.verify(k, W, d0, d1, e, quiet=True)
            bad = [x[0] for x in log if not x[1]]
        print(name, 'k', k, 'e', e, float(e), 'margin %.2e' % t, 'VERIFIED' if ok else 'no', [] if w is None else bad, flush=True)
        if ok:
            best = hi = e
            json.dump({name: {'order': k, 'levels': levels, 'd': [str(d0), str(d1)], 'scalar_below': str(e),
                              'functional': [float(x).hex() for x in w]}}, open(out, 'w'), indent=1)
        else:
            if best is None:
                break
            lo = e


if __name__ == '__main__':
    main()
