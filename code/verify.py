"""Exact verification of scalar bounds for three-dimensional crossing solutions.

Standard library only.  All decisions are made in the field Q(sqrt 2).

Conventions.  z = 1/2 + s, zb = 1/2 + t.  A functional is a list of rationals w[m,i], m odd, 0 <= i < m/2, and
    L(K) = sum w[m,i] 2^(-m) [s^i t^(m-i)] K(z, zb),   K = (z zb)^(-d) G(z, zb).
A node is r^E P_j(cos phi) with rho = r exp(i phi), z = 4 rho/(1+rho)^2, and at z = zb = 1/2 one has r = 3 - 2 sqrt 2.

usage: python3 verify.py certificates.json [name ...]
       python3 verify.py --controls certificates.json
"""
import json
import sys
from fractions import Fraction as Q
from functools import lru_cache
from math import comb, isqrt

N = 8          # last descendant level that is summed (a certificate may name another)
SPLITS = 26    # largest bisection depth


def set_levels(n):
    global N
    assert n % 2 == 0
    N = n
    block.cache_clear()


# ---------- sign of p + q sqrt 2 ----------
def sign(p, q):
    if p >= 0 and q >= 0:
        return 1 if (p or q) else 0
    if p <= 0 and q <= 0:
        return -1
    a = p * p - 2 * q * q
    return (1 if a > 0 else -1) if p > 0 else (1 if a < 0 else -1)


# ---------- polynomials: dict exponent tuple -> Fraction ----------
def padd(a, b, c=1):
    r = dict(a)
    for k, v in b.items():
        x = r.get(k, 0) + c * v
        if x:
            r[k] = x
        else:
            r.pop(k, None)
    return r


def pmul(a, b):
    r = {}
    for k, v in a.items():
        for l, w in b.items():
            m = tuple(x + y for x, y in zip(k, l))
            r[m] = r.get(m, 0) + v * w
    return {k: v for k, v in r.items() if v}


# ---------- Taylor expansion of a node at z = zb = 1/2 ----------
def series_mul(a, b, k):
    r = [Q(0)] * (k + 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b[:k + 1 - i]):
                r[i + j] += x * y
    return r


@lru_cache(None)
def node(k):
    """Coefficients of (4 z zb)^(-d) (r/r*)^E P_j, as {(i, l): polynomial in (X, J, d)}, X = sqrt2 E, J = j(j+1)."""
    geo = [Q((-2) ** i) for i in range(k + 1)]                      # 1/(1+2s)
    root = [Q(comb(2 * i, i), 2 ** i) for i in range(k + 1)]        # (1-2s)^(-1/2)
    d1 = series_mul(geo, root, k)
    T = [Q(0)] + [2 * d1[i] / (i + 1) for i in range(k)]            # log(rho/rho*) = sqrt2 T(s)
    lg = [Q(0)] + [Q(-(-2) ** i, i) for i in range(1, k + 1)]       # log(1+2s)
    # exponent of the s-factor: X T(s)/2 - d log(1+2s)
    one = {(0, 0, 0): Q(1)}
    expo = [padd({(1, 0, 0): T[i] / 2} if T[i] else {}, {(0, 0, 1): -lg[i]} if lg[i] else {}) for i in range(k + 1)]
    ex = [one]                                                      # exp by n e_n = sum i a_i e_(n-i)
    for n in range(1, k + 1):
        acc = {}
        for i in range(1, n + 1):
            if expo[i]:
                acc = padd(acc, pmul(expo[i], ex[n - i]), Q(i, n))
        ex.append(acc)
    # sigma = sin^2(phi/2) = (1 - cosh D)/2, D = (T(s)-T(t))/sqrt2, so D^2 = (T(s)-T(t))^2/2
    def bmul(a, b):
        r = {}
        for (i, l), x in a.items():
            for (p, q), y in b.items():
                if i + l + p + q <= k:
                    r[i + p, l + q] = r.get((i + p, l + q), 0) + x * y
        return {u: v for u, v in r.items() if v}
    diff = {}
    for i in range(1, k + 1):
        diff[i, 0] = T[i]
        diff[0, i] = -T[i]
    D2 = {u: v / 2 for u, v in bmul(diff, diff).items()}
    sig, pw, fact = {}, {(0, 0): Q(1)}, 1
    for q in range(1, k // 2 + 1):
        pw = bmul(pw, D2)
        fact *= (2 * q - 1) * (2 * q)
        sig = padd(sig, pw, Q(-1, 2 * fact))
    # P_j(cos phi) = sum_m prod_{i<m}(i(i+1)-J)/(m!)^2 sigma^m
    leg = {}
    cf, pw = one, {(0, 0): Q(1)}
    m = 0
    while pw:
        for u, v in pw.items():
            leg[u] = padd(leg.get(u, {}), cf, v)
        cf = pmul(cf, {(0, 0, 0): Q(m * (m + 1), (m + 1) ** 2), (0, 1, 0): Q(-1, (m + 1) ** 2)})
        m += 1
        pw = bmul(pw, sig)
    return ex, leg


def apply_functional(k, w):
    """Polynomial F(X, J, d) with L(node) = F * r*^E * 4^d."""
    ex, leg = node(k)
    F = {}
    for (m, i), c in w.items():
        l = m - i
        for (a, b), p in leg.items():
            if a <= i and b <= l:
                F = padd(F, pmul(p, pmul(ex[i - a], ex[l - b])), c / 2 ** m)
    return F


# ---------- radial coefficients of the conformal block ----------
def pxmul(a, b):
    r = [Q(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] += x * y
    return r


@lru_cache(None)
def legendre(j):
    if j < 2:
        return [Q(1)] if j == 0 else [Q(0), Q(1)]
    a, b = legendre(j - 1), legendre(j - 2)
    r = [Q(0)] + [Q(2 * j - 1, j) * x for x in a]
    for i, x in enumerate(b):
        r[i] -= Q(j - 1, j) * x
    return r


def to_legendre(p):
    p, out = list(p), {}
    for j in range(len(p) - 1, -1, -1):
        c = p[j] / legendre(j)[j]
        if c:
            out[j] = c
            for i, x in enumerate(legendre(j)):
                p[i] -= c * x
    return out


def chebyshev(m, second):
    a, b = [Q(1)], [Q(0), Q(2 if second else 1)]
    for _ in range(m):
        c = [Q(0)] + [2 * x for x in b]
        for i, x in enumerate(a):
            c[i] -= x
        a, b = b, c
    return a


@lru_cache(None)
def angular(m, i):
    """cos(m phi) P_i and sin(m phi) d/dphi P_i in the Legendre basis."""
    P = legendre(i)
    dP = [n * x for n, x in enumerate(P)][1:] or [Q(0)]
    U = to_legendre(pxmul(chebyshev(m, False), P))
    V = to_legendre(pxmul(pxmul([Q(-1), Q(0), Q(1)], chebyshev(m - 1, True)), dP))
    return U, V


@lru_cache(None)
def block(l):
    """A_{n,j}(D) for n <= N as numerators over one common product of linear factors (slope, const)."""
    A = {(0, l): ({0: Q(1)}, ())}
    for n in range(2, N + 1, 2):
        row = {}
        for h in range(1, n // 2 + 1):
            p = n - 2 * h
            for (nn, i), (num, den) in list(A.items()):
                if nn != p:
                    continue
                U, V = angular(2 * h, i)
                for j in set(U) | set(V) | {i}:
                    al = 4 * U.get(j, 0) + (2 if j == i else 0)     # coefficient of E' = D + p
                    be = 4 * V.get(j, 0)
                    if not al and not be:
                        continue
                    t = {}
                    for e, x in num.items():
                        t[e] = t.get(e, 0) + x * (al * p + be)
                        t[e + 1] = t.get(e + 1, 0) + x * al
                    row.setdefault(j, []).append((t, den))
        for j, parts in row.items():
            full = []
            for _, den in parts:
                for f in set(den):
                    while full.count(f) < den.count(f):
                        full.append(f)
            tot = {}
            for t, den in parts:
                for f in set(full):
                    for _ in range(full.count(f) - den.count(f)):
                        t = linmul(t, f)
                for e, x in t.items():
                    tot[e] = tot.get(e, 0) + x
            fac = (2 * n, n * (n - 3) + j * (j + 1) - l * (l + 1))
            tot = {e: x for e, x in tot.items() if x}
            if tot:
                A[n, j] = (tot, tuple(full) + (fac,))
    full = []
    for _, den in A.values():
        for f in set(den):
            while full.count(f) < den.count(f):
                full.append(f)
    out = {}
    for key, (t, den) in A.items():
        for f in set(full):
            for _ in range(full.count(f) - den.count(f)):
                t = linmul(t, f)
        out[key] = t
    return out, tuple(full)


def linmul(t, f):
    r = {}
    for e, x in t.items():
        r[e + 1] = r.get(e + 1, 0) + x * f[0]
        r[e] = r.get(e, 0) + x * f[1]
    return r


# ---------- Bernstein test on a box ----------
def substitute(poly, maps):
    """poly: exponent tuple -> Q; maps: variable index -> affine (a, b), v = a + (b-a) x.  Dense tensor out."""
    nv = len(maps)
    for v in range(nv):
        a, b = maps[v]
        new = {}
        for e, c in poly.items():
            n = e[v]
            for q in range(n + 1):
                x = c * comb(n, q) * a ** (n - q) * (b - a) ** q
                if x:
                    f = e[:v] + (q,) + e[v + 1:]
                    new[f] = new.get(f, 0) + x
        poly = new
    return poly


def bernstein(poly, deg):
    for v, n in enumerate(deg):
        new = {}
        for e, c in poly.items():
            for i in range(e[v], n + 1):
                f = e[:v] + (i,) + e[v + 1:]
                new[f] = new.get(f, 0) + c * Q(comb(i, e[v]), comb(n, e[v]))
        poly = new
    return poly


class Tensor:
    """Bernstein coefficients p + q sqrt2 as integers with a common positive scale."""
    def __init__(self, P, R, maps):
        P, R = substitute(P, maps), substitute(R, maps)
        nv = len(maps)
        self.deg = tuple(max([e[v] for e in list(P) + list(R)] + [0]) for v in range(nv))
        P, R = bernstein(P, self.deg), bernstein(R, self.deg)
        den = 1
        for x in list(P.values()) + list(R.values()):
            den = den * x.denominator // gcd(den, x.denominator)
        self.shape = tuple(n + 1 for n in self.deg)
        size = 1
        self.stride = []
        for n in reversed(self.shape):
            self.stride.insert(0, size)
            size *= n
        self.data = [(0, 0)] * size
        for e in set(P) | set(R):
            pos = sum(a * b for a, b in zip(e, self.stride))
            self.data[pos] = (int(P.get(e, 0) * den), int(R.get(e, 0) * den))

    def split(self, data, v):
        n, st = self.deg[v], self.stride[v]
        L, H = list(data), list(data)
        for base in range(len(data)):
            if (base // st) % (n + 1):
                continue
            row = [data[base + i * st] for i in range(n + 1)]
            for step in range(n + 1):
                L[base + step * st] = (row[0][0] << (n - step), row[0][1] << (n - step))
                H[base + (n - step) * st] = (row[-1][0] << (n - step), row[-1][1] << (n - step))
                row = [(a[0] + b[0], a[1] + b[1]) for a, b in zip(row, row[1:])]
        return L, H


def gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def positive(P, R, maps, strict=False):
    """Prove P + R sqrt2 >= 0 (or > 0) on the box.  Returns (proved, pieces, witness)."""
    T = Tensor(P, R, maps)
    nv = len(maps)
    corners = []
    for mask in range(2 ** nv):
        corners.append(sum(T.deg[v] * T.stride[v] for v in range(nv) if mask >> v & 1))
    low = 1 if strict else 0
    stack, pieces = [(T.data, 0, [(Q(0), Q(1))] * nv)], 0
    while stack:
        data, depth, box = stack.pop()
        for c in corners:
            if sign(*data[c]) < low:
                return False, pieces, box
        if all(sign(p, q) >= low for p, q in data):
            pieces += 1
            continue
        if depth >= SPLITS:
            return False, pieces, box
        shift = max(0, max(max(abs(p), abs(q)) for p, q in data).bit_length() - 900)
        fl = [float(p >> shift) + 2 ** .5 * float(q >> shift) for p, q in data]
        best, axis = -1., 0
        for v in range(nv):
            n, st = T.deg[v], T.stride[v]
            s = max([abs(fl[b + st] - fl[b]) for b in range(len(fl)) if (b // st) % (n + 1) < n] + [0.])
            if n and s > best:
                best, axis = s, v
        A, B = T.split(data, axis)
        a, b = box[axis]
        m = (a + b) / 2
        stack.append((A, depth + 1, box[:axis] + [(a, m)] + box[axis + 1:]))
        stack.append((B, depth + 1, box[:axis] + [(m, b)] + box[axis + 1:]))
    return True, pieces, None


# ---------- the three families of inequalities ----------
def split_parity(F):
    """F(X, J, d) with X = sqrt2 E -> (P, R), polynomials in (E, J, d), F = P + R sqrt2."""
    P, R = {}, {}
    for (a, b, c), x in F.items():
        (R if a % 2 else P)[a, b, c] = x * 2 ** (a // 2)
    return P, R


def radius_power(n):
    """(3 - 2 sqrt2)^n as a pair."""
    p, q = 1, 0
    for _ in range(n):
        p, q = 3 * p - 4 * q, 3 * q - 2 * p
    return p, q


def finite_sum(l, F):
    """Cleared sum over levels n <= N, as (P, R) in (D, d)."""
    A, den = block(l)
    P0, R0 = split_parity(F)
    tot = [{}, {}]
    for (n, j), num in A.items():
        J = j * (j + 1)
        x, y = radius_power(n)
        parts = []
        for G in (P0, R0):
            g = {}
            for (a, b, c), v in G.items():
                for q in range(a + 1):
                    k = (q, c)
                    g[k] = g.get(k, 0) + v * J ** b * comb(a, q) * n ** (a - q)
            h = {}
            for (a, c), v in g.items():
                for e, u in num.items():
                    h[a + e, c] = h.get((a + e, c), 0) + v * u
            parts.append(h)
        p, r = parts
        tot[0] = padd(padd(tot[0], p, x), r, 2 * y)
        tot[1] = padd(padd(tot[1], p, y), r, x)
    return tot[0], tot[1], den


def tail(F, k, j):
    """u^k F at E = 1/u.  Fixed j: polynomial in (u, d).  j None: spins >= N+2 in (u, w, d)."""
    out = []
    for G in split_parity(F):
        h = {}
        for (a, b, c), v in G.items():
            if j is not None:
                key = (k - a, c)
                h[key] = h.get(key, 0) + v * (j * (j + 1)) ** b
                continue
            j0 = N + 2                                  # u j = j0 u + (1 - (j0+1) u) w
            uj = {(1, 0): Q(j0), (0, 1): Q(1), (1, 1): Q(-(j0 + 1))}
            uj1 = padd(uj, {(1, 0): Q(1)})
            t = {(k - a - 2 * b, 0): v}
            assert k - a - 2 * b >= 0
            for _ in range(b):
                t = pmul(pmul(t, uj), uj1)
            for (p, q), x in t.items():
                h[p, q, c] = h.get((p, q, c), 0) + x
        out.append({e: x for e, x in h.items() if x})
    return out


def read_functional(k, vec):
    w, it = {}, iter(vec)
    for m in range(1, k + 1, 2):
        for i in range((m + 1) // 2):
            s = next(it)
            w[m, i] = Q(*float.fromhex(s).as_integer_ratio()) if isinstance(s, str) and 'x' in s else Q(s)
    assert next(it, None) is None
    return w


def verify(k, w, d0, d1, e, first_scalar=None, quiet=False):
    """True when every crossing solution with d0 <= d <= d1 must contain a scalar below e."""
    assert Q(1, 2) <= d0 < d1 and Q(1) <= e < N + 2
    F = apply_functional(k, w)
    dbox = (d0, d1)
    log = []

    def record(name, res):
        log.append((name, *res))
        if not quiet:
            print('  %-12s %-5s pieces=%d' % (name, 'ok' if res[0] else 'FAIL', res[1]), '' if res[0] else res[2],
                  flush=True)
        return res[0]
    I = {(c,): v for (a, b, c), v in F.items() if a == 0 and b == 0}
    ok = record('identity', positive(I, {}, [dbox], strict=True))
    for l in range(0, N + 1, 2):
        lo = Q(l + 1) if l else (e if first_scalar is None else first_scalar)
        P, R, den = finite_sum(l, F)
        assert all(a > 0 and a * lo + b > 0 for a, b in den)
        ok &= record('spin %d' % l, positive(P, R, [(lo, Q(N + 2)), dbox]))
    for j in range(0, N + 1, 2):
        P, R = tail(F, k, j)
        ok &= record('tail %d' % j, positive(P, R, [(Q(0), Q(1, N + 2)), dbox]))
    P, R = tail(F, k, None)
    ok &= record('tail >=%d' % (N + 2), positive(P, R, [(Q(0), Q(1, N + 3)), (Q(0), Q(1)), dbox]))
    return ok, log


def main(argv):
    if not __debug__:
        raise SystemExit('run without -O')
    controls = '--controls' in argv
    argv = [a for a in argv if a != '--controls']
    certs = json.load(open(argv[0]))
    names = argv[1:] or list(certs)
    good = True
    for name in names:
        c = certs[name]
        k, d0, d1, e = c['order'], Q(c['d'][0]), Q(c['d'][1]), Q(c['scalar_below'])
        set_levels(c.get('levels', 8))
        w = read_functional(k, c['functional'])
        print(name, 'order', k, 'd in [%s, %s]' % (d0, d1), 'scalar below', e, flush=True)
        ok, _ = verify(k, w, d0, d1, e)
        print(name, 'VERIFIED' if ok else 'REJECTED', flush=True)
        good &= ok
        if controls:
            bad, _ = verify(k, {a: -b for a, b in w.items()}, d0, d1, e, quiet=True)
            low, log = verify(k, w, d0, d1, e, first_scalar=Q(1), quiet=True)
            print(name, 'negated functional', 'ACCEPTED' if bad else 'rejected', '; scalars allowed from 1',
                  'ACCEPTED' if low else 'rejected at ' + str([x[0] for x in log if not x[1]]), flush=True)
            good &= not bad and not low
    print('ALL CHECKS AS EXPECTED' if good else 'SOME CHECK FAILED')
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
