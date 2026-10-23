r"""Ancillary check for Appendix C of "Softmax Beyond the Simplex".

Vinberg's T-algebra axioms, as stated by Barnum, Ududec and van de Wetering
(arXiv:2306.00362v2, Defn. 31), tested at random points on the Hermitian-style
matrix algebra over a Cayley--Dickson algebra A:

    T_ij = A (i != j),  T_ii = R,  product = matrix product in A with every
    product that lands on the diagonal replaced by its real part (T_ii = R),
    involution = conjugate transpose,  tr = sum of the diagonal.

    axiom 4:  t(uw) = (tu)w          t, u, w upper triangular
    axiom 5:  t(uu*) = (tu)u*        t, u upper triangular
    trace:    tr(a(bc)) = tr((ab)c),  tr(ab) = tr(ba)   a, b, c arbitrary

For the octonions at rank 3 it also checks, against the Albert cone H_3(O):
    (i)   t t* is Hermitian and in the closed cone (tr, S_2, det >= 0), and
          det(t t*) = (t_11 t_22 t_33)^2;
    (ii)  every sampled interior element X factors as X = t t* (Cholesky from
          the bottom row up);
    (iii) the Siegel / Truong--Tuncel chart v v*, v = (1, u_1, u_2), u in O^2,
          gives primitive (rank-one) elements:  X o X = tr(X) X,  S_2 = det = 0.

Usage:  python verify_talgebra.py            (numpy only; about a minute)
The 'naive' row repeats the octonion rank-3 test WITHOUT the diagonal
projection, which fails axiom 5 in entry (1,1) by an associator.
"""
import numpy as np

SEED = 20261012
rng = np.random.default_rng(SEED)


# ---- Cayley--Dickson algebras ----------------------------------------------
def conj(x):
    y = -x.copy()
    y[..., 0] = x[..., 0]
    return y


def mul(x, y):
    n = x.shape[-1]
    if n == 1:
        return x * y
    h = n // 2
    a, b = x[..., :h], x[..., h:]
    c, d = y[..., :h], y[..., h:]
    # (a, b)(c, d) = (ac - d* b, da + b c*)
    return np.concatenate([mul(a, c) - mul(conj(d), b),
                           mul(d, a) + mul(b, conj(c))], axis=-1)


# ---- matrices over A, shape (r, r, dim) -------------------------------------
def mmul(X, Y, project=True):
    r = X.shape[0]
    Z = np.zeros_like(X)
    for i in range(r):
        for k in range(r):
            for j in range(r):
                Z[i, k] += mul(X[i, j], Y[j, k])
    if project:
        for i in range(r):
            Z[i, i, 1:] = 0.0
    return Z


def star(X):
    return conj(np.transpose(X, (1, 0, 2)))


def tr(X):
    return sum(X[i, i, 0] for i in range(X.shape[0]))


def upper(r, dim):
    t = np.zeros((r, r, dim))
    for i in range(r):
        t[i, i, 0] = rng.normal()
        for j in range(i + 1, r):
            t[i, j] = rng.normal(size=dim)
    return t


def general(r, dim):
    t = np.zeros((r, r, dim))
    for i in range(r):
        for j in range(r):
            if i == j:
                t[i, i, 0] = rng.normal()
            else:
                t[i, j] = rng.normal(size=dim)
    return t


def axioms(dim, r, trials, project=True):
    a4 = a5 = tc = tcomm = 0.0
    w4 = np.zeros((r, r))
    w5 = np.zeros((r, r))
    for _ in range(trials):
        t, u, w = upper(r, dim), upper(r, dim), upper(r, dim)
        mm = lambda X, Y: mmul(X, Y, project)
        D4 = mm(t, mm(u, w)) - mm(mm(t, u), w)
        a4 = max(a4, np.abs(D4).max())
        w4 = np.maximum(w4, np.abs(D4).max(axis=2))
        D5 = mm(t, mm(u, star(u))) - mm(mm(t, u), star(u))
        a5 = max(a5, np.abs(D5).max())
        w5 = np.maximum(w5, np.abs(D5).max(axis=2))
        a, b, c = general(r, dim), general(r, dim), general(r, dim)
        tc = max(tc, abs(tr(mm(a, mm(b, c))) - tr(mm(mm(a, b), c))))
        tcomm = max(tcomm, abs(tr(mm(a, b)) - tr(mm(b, a))))
    return a4, a5, tc, tcomm, w4, w5


# ---- Albert algebra H_3(O) --------------------------------------------------
def nsq(z):
    return float(z @ z)


def invariants(X):
    """tr, S_2 (sum of principal 2x2 minors), det of a Hermitian 3x3 octonion matrix."""
    a1, a2, a3 = X[0, 0, 0], X[1, 1, 0], X[2, 2, 0]
    x3, x1, x2 = X[0, 1], X[1, 2], X[2, 0]
    trace = a1 + a2 + a3
    s2 = a1 * a2 + a2 * a3 + a3 * a1 - nsq(x1) - nsq(x2) - nsq(x3)
    det = (a1 * a2 * a3 - a1 * nsq(x1) - a2 * nsq(x2) - a3 * nsq(x3)
           + 2 * mul(mul(x1, x2), x3)[0])
    return trace, s2, det


def jordan(X, Y):
    return 0.5 * (mmul(X, Y) + mmul(Y, X))


def outer(v):
    n, dim = v.shape
    X = np.zeros((n, n, dim))
    for i in range(n):
        for j in range(n):
            X[i, j] = mul(v[i], conj(v[j]))
    return X


def albert(trials=200, interior_trials=300):
    dim = 8
    herm = deterr = 0.0
    inside = True
    for _ in range(trials):
        t = upper(3, dim)
        for i in range(3):
            t[i, i, 0] = abs(t[i, i, 0])
        X = mmul(t, star(t))
        herm = max(herm, np.abs(X - star(X)).max())
        trace, s2, det = invariants(X)
        inside &= min(trace, s2, det) >= -1e-12
        deterr = max(deterr, abs(det - (t[0, 0, 0] * t[1, 1, 0] * t[2, 2, 0]) ** 2))

    # (ii) interior elements: positive sums of 3..6 random pure states, the
    # pure states taken from the whole projective plane (random row order)
    fact = 0.0
    mindet = np.inf
    for _ in range(interior_trials):
        X = np.zeros((3, 3, dim))
        for _ in range(rng.integers(3, 7)):
            v = np.zeros((3, dim))
            v[0, 0] = rng.normal()
            v[1] = rng.normal(size=dim)
            v[2] = rng.normal(size=dim)
            X += rng.exponential() * outer(v[rng.permutation(3)])
        mindet = min(mindet, invariants(X)[2])
        t = np.zeros((3, 3, dim))
        t[2, 2, 0] = np.sqrt(X[2, 2, 0])
        t[1, 2] = X[1, 2] / t[2, 2, 0]
        t[0, 2] = X[0, 2] / t[2, 2, 0]
        t[1, 1, 0] = np.sqrt(X[1, 1, 0] - nsq(t[1, 2]))
        t[0, 1] = (X[0, 1] - mul(t[0, 2], conj(t[1, 2]))) / t[1, 1, 0]
        t[0, 0, 0] = np.sqrt(X[0, 0, 0] - nsq(t[0, 1]) - nsq(t[0, 2]))
        fact = max(fact, np.abs(mmul(t, star(t)) - X).max() / np.abs(X).max())

    # (iii) the affine chart of the octonionic projective plane
    rk1 = 0.0
    for _ in range(trials):
        v = np.zeros((3, dim))
        v[0, 0] = 1.0
        v[1] = rng.normal(size=dim)
        v[2] = rng.normal(size=dim)
        X = outer(v)
        _, s2, det = invariants(X)
        rk1 = max(rk1, np.abs(jordan(X, X) - tr(X) * X).max(), abs(s2), abs(det))
    return herm, inside, deterr, mindet, fact, rk1


if __name__ == "__main__":
    print(f"seed {SEED}")
    print(f"{'algebra':12s}{'rank':>5s}{'axiom 4':>11s}{'axiom 5':>11s}"
          f"{'tr assoc':>11s}{'tr comm':>11s}")
    rows = [("R", 1), ("C", 2), ("H", 4), ("O", 8), ("sedenions", 16)]
    for name, dim in rows:
        for r in (3, 4):
            a4, a5, tc, tcomm, _, _ = axioms(dim, r, trials=60)
            print(f"{name:12s}{r:5d}{a4:11.2e}{a5:11.2e}{tc:11.2e}{tcomm:11.2e}")
    a4, a5, tc, tcomm, _, w5 = axioms(8, 3, trials=60, project=False)
    print(f"{'O (naive)':12s}{3:5d}{a4:11.2e}{a5:11.2e}{tc:11.2e}{tcomm:11.2e}")
    print("  naive octonion rank 3, axiom 5 worst discrepancy by entry:")
    print("  " + str(np.array2string(w5, precision=1)).replace("\n", "\n  "))
    _, _, _, _, _, w5s = axioms(16, 3, trials=60)
    print("  sedenion rank 3, axiom 5 worst discrepancy by entry:")
    print("  " + str(np.array2string(w5s, precision=1)).replace("\n", "\n  "))
    _, _, _, _, w4, _ = axioms(8, 4, trials=60)
    print("  octonion rank 4, axiom 4 worst discrepancy by entry:")
    print("  " + str(np.array2string(w4, precision=1)).replace("\n", "\n  "))
    herm, inside, deterr, mindet, fact, rk1 = albert()
    print("H_3(O):")
    print(f"  (i)   t t* Hermitian (max err {herm:.1e}); in the closed cone: {inside}; "
          f"max |det(t t*) - (t11 t22 t33)^2| = {deterr:.1e}  (200 samples)")
    print(f"  (ii)  300 interior samples (min det {mindet:.2e}): "
          f"max relative |t t* - X| = {fact:.1e}")
    print(f"  (iii) chart v v*, v = (1,u1,u2): max |X o X - tr(X) X|, |S2|, |det| = {rk1:.1e}"
          "  (200 samples)")
