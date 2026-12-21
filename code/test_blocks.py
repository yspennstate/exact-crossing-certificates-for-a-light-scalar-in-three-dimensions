"""Checks of verify.py against the definitions, in 80-digit arithmetic (needs mpmath).

1. The truncated radial series satisfies the Dolan-Osborn quadratic Casimir equation in z, zb up to the first
   omitted level.
2. The Taylor polynomials of a node agree with numerical differentiation of (z zb)^(-d) r^E P_j.
"""
import sys
from fractions import Fraction as Q
import mpmath as mp
import verify as V

mp.mp.dps = 80


def rho(z):
    return z / (1 + mp.sqrt(1 - z)) ** 2


def node(E, j, z, zb):
    a, b = rho(z), rho(zb)
    r = mp.sqrt(a * b)
    return r ** E * mp.legendre(j, (a + b) / (2 * r))


def block(D, l, z, zb):
    A, den = V.block(l)
    q = mp.mpf(1)
    for a, b in den:
        q *= a * D + b
    return sum(mp.polyval([mp.mpf(t.get(e, Q(0)).numerator) / t.get(e, Q(0)).denominator
                           for e in range(max(t), -1, -1)], D) / q * node(D + n, j, z, zb)
               for (n, j), t in A.items())


def casimir(f, z, zb):
    h = mp.mpf(10) ** -20
    g = f(z, zb)
    a, b = f(z + h, zb), f(z - h, zb)
    c, e = f(z, zb + h), f(z, zb - h)
    f1, f2, g1, g2 = (a - b) / (2 * h), (a + b - 2 * g) / h ** 2, (c - e) / (2 * h), (c + e - 2 * g) / h ** 2
    return (z * z * (1 - z) * f2 - z * z * f1 + zb * zb * (1 - zb) * g2 - zb * zb * g1
            + z * zb / (z - zb) * ((1 - z) * f1 - (1 - zb) * g1)) / g


ok = True
for D, l in ((mp.mpf('1.7'), 0), (mp.mpf('3.4'), 2), (mp.mpf('5.9'), 4), (mp.mpf('7.3'), 6), (mp.mpf(9), 8)):
    want = (D * (D - 3) + l * (l + 1)) / 2
    errs = []
    for x in (mp.mpf('.2'), mp.mpf('.1')):
        errs.append(abs(casimir(lambda p, q: block(D, l, p, q), x, x * mp.mpf('.6')) - want))
    order = mp.log(errs[0] / errs[1], 2)
    good = order > V.N + 1.5
    ok &= good
    print('Casimir D=%s l=%d residuals %s order %s' % (D, l, [mp.nstr(x, 3) for x in errs], mp.nstr(order, 4)), good)

ex, leg = V.node(5)
for E, j, d in ((mp.mpf('2.3'), 2, mp.mpf('.52')), (mp.mpf('11.5'), 10, mp.mpf('.6'))):
    for i, l in ((1, 0), (1, 2), (2, 3), (0, 5)):
        p = {}
        for (a, b), c in leg.items():
            if a <= i and b <= l:
                p = V.padd(p, V.pmul(c, V.pmul(ex[i - a], ex[l - b])))
        val = sum(mp.mpf(c.numerator) / c.denominator * (mp.sqrt(2) * E) ** a * mp.mpf(j * (j + 1)) ** b * d ** e
                  for (a, b, e), c in p.items())
        r0 = 3 - 2 * mp.sqrt(2)

        def poly_node(s, t):
            a, b = rho(mp.mpf(1) / 2 + s), rho(mp.mpf(1) / 2 + t)
            r = mp.sqrt(a * b)
            return (4 * (mp.mpf(1) / 2 + s) * (mp.mpf(1) / 2 + t)) ** -d * (r / r0) ** E * mp.legendre(j, (a + b) / (2 * r))
        num = mp.diff(poly_node, (mp.mpf(0), mp.mpf(0)), (i, l)) / mp.factorial(i) / mp.factorial(l)
        good = abs(num - val) < mp.mpf(10) ** -8 * (1 + abs(val))
        ok &= good
        print('Taylor E=%s j=%d (%d,%d)' % (E, j, i, l), mp.nstr(val, 12), mp.nstr(num, 12), good)

print('ALL TESTS PASS' if ok else 'A TEST FAILED')
sys.exit(not ok)
