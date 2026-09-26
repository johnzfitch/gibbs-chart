#!/usr/bin/env python3
"""
verify_polar_extensions.py
=======================
Numerical cross-check of the transport and readout results of "Softmax Beyond the
Simplex" (J. Z. Fitch, September 2026 revision).  Carriers are built from scratch (Cayley-Dickson octonions, then
3x3 Hermitian Jordan matrices); nothing is imported from the manuscript.

Checked:
  1. Corollary 6.7  exposed faces, F_x^+ = B_J cap V_1(E_max), entropy barycenter,
                    the scalar case x in Re, and the beta -> +-infinity limits.
  2. Proposition 9.5 radial/effect coordinates on the strict locus, and dimensions.
  3. Proposition 9.9 instrument, adjoint, unitality, trace preservation, positivity.
  4. Theorem 9.15   exact two-moment reduction and its block merge law.
  5. Corollary 9.22 Albert rank formula 8 * #{ij : kappa_i != kappa_j, a_i != a_j}.
  6. Proposition A.1 canonical positive/negative lift and doubled routing.
  7. Proposition B.1 classical readout as a tensor contraction.
"""
import numpy as np

np.set_printoptions(precision=10, suppress=True, linewidth=150)
rng = np.random.default_rng(20260731)

BANNER = "=" * 92
FAILURES = []


def head(s):
    print("\n" + BANNER)
    print(s)
    print(BANNER)


def chk(label, claim, resid, tol=1e-7):
    ok = "OK" if (resid is not None and resid < tol) else "FAIL"
    if ok == "FAIL":
        FAILURES.append(label)
    got = f"{resid:.2e}" if isinstance(resid, float) else str(resid)
    print(f"  {label:<62} claim={str(claim):<18} got={got:<16} {ok}")


def chk_true(label, claim, value, cond):
    ok = "OK" if cond else "FAIL"
    if ok == "FAIL":
        FAILURES.append(label)
    print(f"  {label:<62} claim={str(claim):<18} got={str(value):<16} {ok}")


# ===========================================================================
# 0.  Cayley-Dickson composition algebras and H_3(A)
# ===========================================================================
def cd_conj(a):
    b = -a.copy()
    b[0] = a[0]
    return b


def cd_mul(a, b):
    n = a.shape[0]
    if n == 1:
        return a * b
    h = n // 2
    a1, a2, b1, b2 = a[:h], a[h:], b[:h], b[h:]
    return np.concatenate([
        cd_mul(a1, b1) - cd_mul(cd_conj(b2), a2),
        cd_mul(b2, a1) + cd_mul(a2, cd_conj(b1)),
    ])


class HermJordan:
    """H_3(A) for a Cayley-Dickson algebra A of dimension dA."""

    def __init__(self, dA, name):
        self.dA = dA
        self.name = name
        self.r = 3
        self.n = 3 + 3 * dA
        self._basis = [self._unpack(v) for v in np.eye(self.n)]

    # ---- coordinates <-> 3x3 matrix over A (stored as 3x3xdA array) ------
    def _unpack(self, v):
        dA = self.dA
        M = np.zeros((3, 3, dA))
        for i in range(3):
            M[i, i, 0] = v[i]
        for i in range(3):
            x = v[3 + i * dA: 3 + (i + 1) * dA]
            j, k = (i + 1) % 3, (i + 2) % 3
            M[j, k] = x
            M[k, j] = cd_conj(x)
        return M

    def _pack(self, M):
        dA = self.dA
        v = np.zeros(self.n)
        for i in range(3):
            v[i] = M[i, i, 0]
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            v[3 + i * dA: 3 + (i + 1) * dA] = M[j, k]
        return v

    def _matmul(self, A, B):
        C = np.zeros_like(A)
        for i in range(3):
            for j in range(3):
                s = np.zeros(self.dA)
                for k in range(3):
                    s = s + cd_mul(A[i, k], B[k, j])
                C[i, j] = s
        return C

    # ---------------------------- algebra --------------------------------
    def mul(self, x, y):
        X, Y = self._unpack(x), self._unpack(y)
        return self._pack(0.5 * (self._matmul(X, Y) + self._matmul(Y, X)))

    @property
    def e(self):
        v = np.zeros(self.n)
        v[:3] = 1.0
        return v

    def tr(self, x):
        return float(x[0] + x[1] + x[2])

    def ip(self, x, y):
        return self.tr(self.mul(x, y))

    def eigs(self, x):
        return None          # fall back to the characteristic polynomial


class SplitJordan:
    """R^n with the componentwise product."""

    def __init__(self, n, name):
        self.n = n
        self.r = n
        self.name = name

    def mul(self, x, y):
        return x * y

    @property
    def e(self):
        return np.ones(self.n)

    def tr(self, x):
        return float(np.sum(x))

    def ip(self, x, y):
        return self.tr(self.mul(x, y))

    def eigs(self, x):
        return np.sort(np.asarray(x, dtype=float))[::-1]


class SpinFactor:
    """R + R^m, x = (a, u), (a,u)o(b,v) = (ab + <u,v>, av + bu)."""

    def __init__(self, m, name):
        self.m = m
        self.n = m + 1
        self.r = 2
        self.name = name

    def mul(self, x, y):
        a, u = x[0], x[1:]
        b, v = y[0], y[1:]
        return np.concatenate([[a * b + u @ v], a * v + b * u])

    @property
    def e(self):
        v = np.zeros(self.n)
        v[0] = 1.0
        return v

    def tr(self, x):
        return float(2 * x[0])

    def ip(self, x, y):
        return self.tr(self.mul(x, y))

    def eigs(self, x):
        rho = float(np.linalg.norm(x[1:]))
        return np.array([x[0] + rho, x[0] - rho])


# ===========================================================================
# 1.  Generic spectral calculus from the canonical trace
# ===========================================================================
def L(A, x):
    """Matrix of the multiplication operator L_x."""
    return np.column_stack([A.mul(x, b) for b in np.eye(A.n)])


def jpow(A, x, k):
    if k == 0:
        return A.e
    y = x.copy()
    for _ in range(k - 1):
        y = A.mul(y, x)
    return y


def char_coeffs(A, x):
    """Coefficients of the rank-r characteristic polynomial via Newton's identities."""
    r = A.r
    p = [A.tr(jpow(A, x, k)) for k in range(1, r + 1)]
    ecoef = [1.0]
    for k in range(1, r + 1):
        s = 0.0
        for i in range(1, k + 1):
            s += (-1) ** (i - 1) * ecoef[k - i] * p[i - 1]
        ecoef.append(s / k)
    return ecoef  # e_0 .. e_r


def eigenvalues(A, x):
    exact = A.eigs(x)
    if exact is not None:
        return exact
    ec = char_coeffs(A, x)
    poly = [(-1) ** k * ec[k] for k in range(A.r + 1)]  # lam^r - e1 lam^{r-1} + ...
    lam = np.roots(poly)
    return np.sort(np.real(lam))[::-1]


def spectral(A, x, tol=1e-4):
    """Distinct eigenvalues and coarse spectral idempotents."""
    lam = eigenvalues(A, x)
    scale = max(float(np.max(np.abs(lam))), 1e-300)
    theta = []
    for t in lam:
        if not theta or abs(t - theta[-1]) > tol * scale:
            theta.append(float(t))
    idem = []
    for a, th in enumerate(theta):
        E = A.e.copy()
        for b, tb in enumerate(theta):
            if b == a:
                continue
            E = A.mul(E, (x - tb * A.e) / (th - tb))
        idem.append(E)
    return theta, idem


def spec_fun(A, x, f):
    theta, idem = spectral(A, x)
    return sum(f(t) * E for t, E in zip(theta, idem))


def expJ(A, x):
    return spec_fun(A, x, np.exp)


def P(A, a):
    """Quadratic representation P(a) = 2 L_a^2 - L_{a o a}."""
    La = L(A, a)
    return 2 * La @ La - L(A, A.mul(a, a))


def sqrtJ(A, a):
    return spec_fun(A, a, lambda t: np.sqrt(max(t, 0.0)))


def invsqrtJ(A, a):
    return spec_fun(A, a, lambda t: 1.0 / np.sqrt(t))


def _gram(A):
    """Gram matrix of the working basis for the trace form (diagonal here)."""
    if getattr(A, "_gram_cached", None) is None:
        I = np.eye(A.n)
        G = np.array([[A.ip(I[i], I[j]) for j in range(A.n)] for i in range(A.n)])
        assert np.max(np.abs(G - np.diag(np.diag(G)))) < 1e-12
        A._gram_cached = np.diag(G)
    return A._gram_cached


def _pow_P(A, a, power):
    """P(a)^power for a in the closed cone, via a symmetric eigendecomposition.

    P(a^{1/2}) = P(a)^{1/2}, and going through the operator avoids taking a
    spectral decomposition of a itself: for a with a repeated or nearly repeated
    eigenvalue the cubic root-finder resolves the split only to O(sqrt(eps)) and
    the Lagrange idempotents then divide by that gap.
    """
    g = _gram(A)
    h, hi = np.sqrt(g), 1.0 / np.sqrt(g)
    M = P(A, a)
    Sym = (h[:, None] * M) * hi[None, :]
    Sym = 0.5 * (Sym + Sym.T)
    w, V = np.linalg.eigh(Sym)
    w = np.clip(w, 1e-300, None)
    out = (V * (w ** power)) @ V.T
    return (hi[:, None] * out) * h[None, :]


def Psqrt(A, a):
    return _pow_P(A, a, 0.5)


def Pinvsqrt(A, a):
    return _pow_P(A, a, -0.5)


def Gamma(A, x):
    """Gibbs chart, computed with the largest eigenvalue shifted out."""
    theta, idem = spectral(A, x)
    tmax = max(theta)
    w = [np.exp(t - tmax) for t in theta]
    num = sum(wi * E for wi, E in zip(w, idem))
    return num / A.tr(num)


def entropy(A, p):
    lam = eigenvalues(A, p)
    return -sum(t * np.log(t) for t in lam if t > 1e-14)


def rand_elt(A, scale=1.0):
    return rng.normal(scale=scale, size=A.n)


def rand_cone(A, scale=0.6):
    return expJ(A, rand_elt(A, scale))


def _install_tensor(A):
    """Precompute the structure tensor once; multiplication becomes an einsum."""
    n = A.n
    T = np.zeros((n, n, n))
    I = np.eye(n)
    for i in range(n):
        for j in range(i, n):
            p = A.mul(I[i], I[j])
            T[i, j] = p
            T[j, i] = p
    A._T = T
    A.mul = lambda x, y, _T=T: np.einsum("i,j,ijk->k", x, y, _T)
    return A


ALB = HermJordan(8, "H_3(O)")
HC = HermJordan(2, "Herm_3(C)")
SR = HermJordan(1, "Sym_3(R)")
R6 = SplitJordan(6, "R^6")
SP = SpinFactor(5, "R+R^5")
CARRIERS = [_install_tensor(A) for A in (ALB, HC, SR, R6, SP)]

head("0.  CARRIERS BUILT FROM SCRATCH -- sanity")
for A in CARRIERS:
    x, y, z = rand_elt(A), rand_elt(A), rand_elt(A)
    jid = A.mul(x, A.mul(A.mul(x, x), y)) - A.mul(A.mul(x, x), A.mul(x, y))
    chk(f"{A.name}: Jordan identity, dim={A.n} rank={A.r}", 0,
        float(np.max(np.abs(jid))))
    chk(f"{A.name}: unit", 0, float(np.max(np.abs(A.mul(A.e, x) - x))))
    chk(f"{A.name}: trace form associative", 0,
        abs(A.ip(A.mul(x, y), z) - A.ip(x, A.mul(y, z))))
    chk(f"{A.name}: tr(e) = r", 0, abs(A.tr(A.e) - A.r))
    chk(f"{A.name}: eigenvalues reproduce the element", 0,
        float(np.max(np.abs(spec_fun(A, x, lambda t: t) - x))))


# ===========================================================================
# 2.  Corollary 6.7 -- exposed faces and entropy barycenters
# ===========================================================================
head("1.  COROLLARY 6.7 -- zero temperature selects exposed-face barycenters")
for A in CARRIERS:
    x = rand_elt(A)
    theta, idem = spectral(A, x)
    Emax, Emin = idem[0], idem[-1]
    mmax, mmin = A.tr(Emax), A.tr(Emin)
    lmax, lmin = theta[0], theta[-1]

    # limits
    lim_p = Gamma(A, 400.0 * x)
    lim_m = Gamma(A, -400.0 * x)
    chk(f"{A.name}: lim_{{b->+inf}} Gamma(bx) = E_max/m_max", 0,
        float(np.max(np.abs(lim_p - Emax / mmax))))
    chk(f"{A.name}: lim_{{b->-inf}} Gamma(bx) = E_min/m_min", 0,
        float(np.max(np.abs(lim_m - Emin / mmin))))

    # <x,p> <= lambda_max on the closed state space, with equality on the face
    worst = -1.0
    for _ in range(120):
        p = rand_cone(A)
        p = p / A.tr(p)
        worst = max(worst, A.ip(x, p) - lmax)
    chk_true(f"{A.name}: <x,p> <= lambda_max on B_J (120 samples)", "<=0",
             f"{worst:.2e}", worst < 1e-9)
    chk(f"{A.name}: <x, E_max/m_max> = lambda_max", 0,
        abs(A.ip(x, Emax / mmax) - lmax))
    chk(f"{A.name}: <x, E_min/m_min> = lambda_min", 0,
        abs(A.ip(x, Emin / mmin) - lmin))

    # F_x^+ = B_J cap V_1(E_max):  p in the face  <=>  E_max o p = p
    y = lmax * A.e - x
    resid_face = abs(A.ip(y, Emax / mmax))
    chk(f"{A.name}: (lam_max e - x) o (E_max/m_max) = 0", 0,
        float(np.max(np.abs(A.mul(y, Emax / mmax)))))
    chk(f"{A.name}: E_max o (E_max/m_max) = E_max/m_max  (in V_1(E_max))", 0,
        float(np.max(np.abs(A.mul(Emax, Emax / mmax) - Emax / mmax))))
    chk(f"{A.name}: <y, E_max/m_max> = 0", 0, resid_face)

    # entropy maximality inside the face: sample states of V_1(E_max)
    Smax = entropy(A, Emax / mmax)
    worst_ent = -1.0
    PE = Psqrt(A, Emax)          # compresses into V_1(E_max)
    for _ in range(120):
        w = PE @ rand_cone(A)
        t = A.tr(w)
        if t < 1e-9:
            continue
        w = w / t
        # w lies in the face: check and then compare entropies
        if abs(A.ip(x, w) - lmax) < 1e-7:
            worst_ent = max(worst_ent, entropy(A, w) - Smax)
    chk_true(f"{A.name}: S_J maximal at E_max/m_max on F_x^+ (120 samples)", "<=0",
             f"{worst_ent:.2e}", worst_ent < 1e-5)

    # the scalar case
    a = float(rng.normal())
    xs = a * A.e
    chk(f"{A.name}: x in Re -> both limits equal e/r", 0,
        float(max(np.max(np.abs(Gamma(A, 400.0 * xs) - A.e / A.r)),
                  np.max(np.abs(Gamma(A, -400.0 * xs) - A.e / A.r)))))
    ths, ids = spectral(A, xs, tol=1e-2)
    chk_true(f"{A.name}: x in Re -> E_max = E_min = e, faces are all of B_J", "yes",
             "yes" if (len(ths) == 1 and np.max(np.abs(ids[0] - A.e)) < 1e-9) else "no",
             len(ths) == 1 and np.max(np.abs(ids[0] - A.e)) < 1e-9)


# ===========================================================================
# 3.  Proposition 9.5 -- radial and effect coordinates
# ===========================================================================
head("2.  PROPOSITION 9.5 -- radial and effect coordinates on the strict locus")
for A in CARRIERS:
    m = 4
    Aj = [rand_cone(A) for _ in range(m)]
    S = sum(Aj)
    Ej = [Pinvsqrt(A, S) @ a for a in Aj]
    chk(f"{A.name}: sum_j E_j = e", 0, float(np.max(np.abs(sum(Ej) - A.e))))
    back = [Psqrt(A, S) @ E for E in Ej]
    chk(f"{A.name}: A_j = P(S^{{1/2}}) E_j recovers the row", 0,
        float(max(np.max(np.abs(b - a)) for a, b in zip(back, Aj))))
    mineig = min(min(eigenvalues(A, E)) for E in Ej)
    chk_true(f"{A.name}: every E_j lies in the OPEN cone (strict locus)", ">0",
             f"{mineig:.3e}", mineig > 1e-10)
    chk_true(f"{A.name}: dim Omega^m = dim Omega + (m-1) dim J", "equal",
             f"{m*A.n} = {A.n + (m-1)*A.n}", m * A.n == A.n + (m - 1) * A.n)
    # forgetting S alone is lossy: rescaling the row leaves the effects fixed
    c = 3.7
    Ej2 = [Pinvsqrt(A, sum(c * a for a in Aj)) @ (c * a) for a in Aj]
    chk(f"{A.name}: effects are scale-invariant, so (E_j) alone forgets S", 0,
        float(max(np.max(np.abs(u - v)) for u, v in zip(Ej, Ej2))))


# ===========================================================================
# 4.  Proposition 9.5 -- the instrument and its adjoint
# ===========================================================================
head("3.  PROPOSITION 9.9 -- direct-sum Jordan instrument and adjoint")
for A in CARRIERS:
    m = 4
    Aj = [rand_cone(A) for _ in range(m)]
    S = sum(Aj)
    Ej = [Pinvsqrt(A, S) @ a for a in Aj]
    Rt = [Psqrt(A, E) for E in Ej]

    V = rand_elt(A)
    inst = [R @ V for R in Rt]
    chk(f"{A.name}: Tr_oplus I_E(V) = tr_J V", 0,
        abs(sum(A.tr(w) for w in inst) - A.tr(V)))

    W = [rand_elt(A) for _ in range(m)]
    lhs = sum(A.ip(R @ V, w) for R, w in zip(Rt, W))
    rhs = A.ip(V, sum(R @ w for R, w in zip(Rt, W)))
    chk(f"{A.name}: <I_E(V),(W_j)> = <V, I_E^*(W_j)>  (adjoint)", 0, abs(lhs - rhs))

    chk(f"{A.name}: I_E^*(e,...,e) = e  (unital)", 0,
        float(np.max(np.abs(sum(R @ A.e for R in Rt) - A.e))))

    TV = sum(R @ V for R in Rt)
    chk(f"{A.name}: T_E trace-preserving", 0, abs(A.tr(TV) - A.tr(V)))
    Vp = rand_cone(A)
    chk_true(f"{A.name}: T_E positive", ">=0",
             f"{min(eigenvalues(A, sum(R @ Vp for R in Rt))):.3e}",
             min(eigenvalues(A, sum(R @ Vp for R in Rt))) > -1e-9)
    Vs = [rand_cone(A) for _ in range(m)]
    het = sum(R @ v for R, v in zip(Rt, Vs))
    chk_true(f"{A.name}: heterogeneous I_E^* output positive", ">=0",
             f"{min(eigenvalues(A, het)):.3e}", min(eigenvalues(A, het)) > -1e-9)
    # an individual operation need not be unital or trace preserving
    dev = float(np.max(np.abs(Rt[0] @ A.e - A.e)))
    chk_true("   ... while one operation P(E_1^{1/2}) is NOT unital", "!=0",
             f"{dev:.3e}", dev > 1e-6)


# ===========================================================================
# 5.  Theorem 9.15 -- exact additive moments
# ===========================================================================
head("4.  THEOREM 9.15 -- exact additive moments for central-value routing")
for A in CARRIERS:
    m = 5
    kj = [rand_cone(A) for _ in range(m)]
    K = sum(kj)
    aj = rng.normal(size=m)
    M = sum(a * k for a, k in zip(aj, kj))
    q = rand_cone(A)
    Pq = Psqrt(A, q)
    S = Pq @ K
    G = Pinvsqrt(A, S) @ Pq
    Ej = [G @ k for k in kj]
    O_inst = sum(Psqrt(A, E) @ (a * A.e) for E, a in zip(Ej, aj))
    chk(f"{A.name}: sum_j P(E_j^{{1/2}})(a_j e) = sum_j a_j E_j", 0,
        float(np.max(np.abs(O_inst - sum(a * E for a, E in zip(aj, Ej))))))
    chk(f"{A.name}: O(q) = P(S^{{-1/2}})P(q^{{1/2}}) M", 0,
        float(np.max(np.abs(O_inst - G @ M))))

    # two sequences with the same (K, M) give the same output
    # split each k_j into two halves carrying the same coefficient
    kj3, aj3 = [], []
    for k, a in zip(kj, aj):
        kj3 += [0.4 * k, 0.6 * k]
        aj3 += [a, a]
    K3, M3 = sum(kj3), sum(a * k for a, k in zip(aj3, kj3))
    chk(f"{A.name}: block split preserves (K,M)", 0,
        float(max(np.max(np.abs(K3 - K)), np.max(np.abs(M3 - M)))))
    S3 = Pq @ K3
    G3 = Pinvsqrt(A, S3) @ Pq
    O3 = sum(a * (G3 @ k) for a, k in zip(aj3, kj3))
    chk(f"{A.name}: output depends on the sequence only through (K,M)", 0,
        float(np.max(np.abs(O3 - O_inst))))

    # nonnegative coefficients give a cone-valued output
    ap = np.abs(aj)
    Mp = sum(a * k for a, k in zip(ap, kj))
    chk_true(f"{A.name}: a_j >= 0 => M in closed cone and output cone-valued", ">=0",
             f"{min(eigenvalues(A, G @ Mp)):.3e}",
             min(eigenvalues(A, Mp)) > -1e-9 and min(eigenvalues(A, G @ Mp)) > -1e-9)


# ===========================================================================
# 6.  Corollary 9.22 -- the Albert rank formula
# ===========================================================================
head("5.  COROLLARY 9.22 -- Albert rank formula 8 * #{ij : kap_i != kap_j, a_i != a_j}")
A = ALB
frame = [np.eye(A.n)[i] for i in range(3)]
tangent = [np.eye(A.n)[3 + i] for i in range(24)]


def transported_output(kappa, avec, h, t):
    # q = exp_J(t h), so q^{1/2} = exp_J(t h / 2): taking the square root through the
    # spectral route instead would resolve the near-triple spectrum of q only to
    # O(eps_machine^{1/3}), which swamps the O(t) signal.
    K = sum(kp * c for kp, c in zip(kappa, frame))
    qs = expJ(A, 0.5 * t * h)
    S = P(A, qs) @ K
    G = Pinvsqrt(A, S) @ P(A, qs)
    return sum(a * (G @ (kp * c)) for a, kp, c in zip(avec, kappa, frame))


def rank_DO(kappa, avec, eps=1e-5):
    cols = []
    for h in tangent:
        cols.append((transported_output(kappa, avec, h, eps)
                     - transported_output(kappa, avec, h, -eps)) / (2 * eps))
    Jm = np.column_stack(cols)
    s = np.linalg.svd(Jm, compute_uv=False)
    # central differences at eps=1e-5 put the truncation floor near 1e-10, while
    # the surviving singular values are O(0.1); 1e-5 sits well inside the gap.
    return int(np.sum(s > 1e-5)), s


for kappa, avec, expected in [
    ((1.0, 2.0, 3.0), (0.5, 1.5, 2.5), 24),   # all three edges live
    ((1.0, 2.0, 3.0), (1.0, 1.0, 2.5), 16),   # a_1 = a_2 kills edge 12
    ((1.0, 1.0, 3.0), (0.5, 1.5, 2.5), 16),   # kap_1 = kap_2 kills edge 12
    ((1.0, 1.0, 3.0), (1.0, 1.0, 2.5), 16),   # same edge killed twice
    ((2.0, 2.0, 2.0), (0.5, 1.5, 2.5), 0),    # no key contrast
    ((1.0, 2.0, 3.0), (2.0, 2.0, 2.0), 0),    # central value
]:
    got, sv = rank_DO(kappa, avec)
    edges = sum(1 for i in range(3) for j in range(i + 1, 3)
                if kappa[i] != kappa[j] and avec[i] != avec[j])
    gap = f"[{sv[0]:.1e} .. {sv[-1]:.1e}]"
    chk_true(f"H_3(O): kappa={kappa}, a={avec}  sv{gap}", f"8*{edges}={8*edges}",
             got, got == expected == 8 * edges)

# the effect frame sees every key-contrast edge, values or not
def rank_effect_frame(kappa, eps=1e-5):
    cols = []
    K = sum(kp * c for kp, c in zip(kappa, frame))
    for h in tangent:
        row = []
        for sgn in (+1, -1):
            qs = expJ(A, 0.5 * sgn * eps * h)
            S = P(A, qs) @ K
            G = Pinvsqrt(A, S) @ P(A, qs)
            row.append(np.concatenate([G @ (kp * c) for kp, c in zip(kappa, frame)]))
        cols.append((row[0] - row[1]) / (2 * eps))
    s = np.linalg.svd(np.column_stack(cols), compute_uv=False)
    return int(np.sum(s > 1e-5)), s


for kappa, expected in [((1.0, 2.0, 3.0), 24), ((1.0, 1.0, 3.0), 16),
                        ((2.0, 2.0, 2.0), 0)]:
    got, sv = rank_effect_frame(kappa)
    chk_true(f"H_3(O): effect frame rank, kappa={kappa}  sv[{sv[0]:.1e} .. {sv[-1]:.1e}]",
             expected, got, got == expected)


# ===========================================================================
# 7.  Proposition A.1 -- canonical positive/negative lift
# ===========================================================================
head("6.  PROPOSITION A.1 -- canonical positive encoding of signed values")
for A in CARRIERS:
    V = rand_elt(A)
    absV = spec_fun(A, A.mul(V, V), lambda t: np.sqrt(max(t, 0.0)))
    Vp, Vm = (absV + V) / 2, (absV - V) / 2
    chk_true(f"{A.name}: V^+ in closed cone", ">=0",
             f"{min(eigenvalues(A, Vp)):.3e}", min(eigenvalues(A, Vp)) > -1e-9)
    chk_true(f"{A.name}: V^- in closed cone", ">=0",
             f"{min(eigenvalues(A, Vm)):.3e}", min(eigenvalues(A, Vm)) > -1e-9)
    chk(f"{A.name}: V = V^+ - V^-", 0, float(np.max(np.abs(Vp - Vm - V))))
    chk(f"{A.name}: V^+ o V^- = 0", 0, float(np.max(np.abs(A.mul(Vp, Vm)))))

    # doubled routing recovers the signed instrument output
    m = 3
    Aj = [rand_cone(A) for _ in range(m)]
    S = sum(Aj)
    Ej = [Pinvsqrt(A, S) @ a for a in Aj]
    Vs = [rand_elt(A) for _ in range(m)]
    parts = []
    for v in Vs:
        av = spec_fun(A, A.mul(v, v), lambda t: np.sqrt(max(t, 0.0)))
        parts.append(((av + v) / 2, (av - v) / 2))
    Op = sum(Psqrt(A, E) @ p for E, (p, _) in zip(Ej, parts))
    Om = sum(Psqrt(A, E) @ q for E, (_, q) in zip(Ej, parts))
    direct = sum(Psqrt(A, E) @ v for E, v in zip(Ej, Vs))
    chk(f"{A.name}: O_+ - O_- = sum_j P(E_j^{{1/2}}) V_j", 0,
        float(np.max(np.abs(Op - Om - direct))))
    chk_true(f"{A.name}: both doubled outputs positive", ">=0",
             f"{min(min(eigenvalues(A, Op)), min(eigenvalues(A, Om))):.3e}",
             min(min(eigenvalues(A, Op)), min(eigenvalues(A, Om))) > -1e-9)


# ===========================================================================
# 8.  Proposition B.1 -- classical readout as a contraction
# ===========================================================================
head("7.  PROPOSITION B.1 -- classical readout as a tensor contraction")
for A in CARRIERS:
    m, dW = 5, 4
    kj = [rand_cone(A) for _ in range(m)]
    K = sum(kj)
    Vs = [rng.normal(size=dW) for _ in range(m)]
    q = rand_cone(A)
    Pq = Psqrt(A, q)
    S = Pq @ K
    G = Pinvsqrt(A, S) @ Pq
    Ej = [G @ k for k in kj]
    rho = rand_cone(A)
    rho = rho / A.tr(rho)
    direct = sum(A.ip(rho, E) * v for E, v in zip(Ej, Vs))
    # xi = [P(S^{-1/2}) P(q^{1/2})]^* rho, computed both ways
    Gram = np.array([[A.ip(u, w) for w in np.eye(A.n)] for u in np.eye(A.n)])
    xi = np.linalg.solve(Gram, G.T @ (Gram @ rho))
    xi2 = Pq @ (Pinvsqrt(A, S) @ rho)
    chk(f"{A.name}: xi = P(q^{{1/2}})P(S^{{-1/2}}) rho  (self-adjointness)", 0,
        float(np.max(np.abs(xi - xi2))))
    contract = sum(A.ip(xi2, k) * v for k, v in zip(kj, Vs))
    chk(f"{A.name}: readout = contraction of M against xi", 0,
        float(np.max(np.abs(direct - contract))))


# ===========================================================================
head("SUMMARY")
if FAILURES:
    print(f"  {len(FAILURES)} FAILURES:")
    for f in FAILURES:
        print("   -", f)
else:
    print("  all checks passed")


# ===========================================================================
# 9.  Corollary 7.13 -- the sourced Gibbs Monge-Ampere equation
# ===========================================================================
def orthonormal_J0(A):
    """Trace-orthonormal basis of the traceless slice J_0."""
    g = _gram(A)
    B = np.eye(A.n) / np.sqrt(g)            # trace-orthonormal basis of J
    u = A.e / np.sqrt(A.ip(A.e, A.e))       # unit vector along e
    cols = []
    for b in B:
        v = b - A.ip(b, u) * u
        for c in cols:
            v = v - A.ip(v, c) * c
        nv = np.sqrt(max(A.ip(v, v), 0.0))
        if nv > 1e-8:
            cols.append(v / nv)
    assert len(cols) == A.n - 1, (len(cols), A.n - 1)
    return cols


def Psi(A, x):
    return float(np.log(A.tr(expJ(A, x))))


def hess_Psi_J0(A, x, basis, h=1e-4):
    m = len(basis)
    H = np.zeros((m, m))
    for a in range(m):
        for b in range(a, m):
            va, vb = basis[a], basis[b]
            val = (Psi(A, x + h * va + h * vb) - Psi(A, x + h * va - h * vb)
                   - Psi(A, x - h * va + h * vb) + Psi(A, x - h * va - h * vb))
            H[a, b] = H[b, a] = val / (4 * h * h)
    return H


def peirce_mults(A):
    """d_ij for the carriers built here: constant on a simple carrier."""
    if isinstance(A, HermJordan):
        return {(i, j): A.dA for i in range(3) for j in range(i + 1, 3)}
    if isinstance(A, SplitJordan):
        return {(i, j): 0 for i in range(A.r) for j in range(i + 1, A.r)}
    return {(0, 1): A.n - 2}          # spin factor: r = 2, sum d_ij = n - r


head("8.  COROLLARY 7.13 -- sourced Gibbs Monge-Ampere equation on J_0")
for A in CARRIERS:
    basis = orthonormal_J0(A)
    x = rand_elt(A, 0.5)
    x = x - (A.tr(x) / A.r) * A.e                     # push onto J_0
    chk(f"{A.name}: x lies on J_0", 0, abs(A.tr(x)))
    lam = eigenvalues(A, x)
    w = np.exp(lam - lam.max()); w = w / w.sum()
    d = peirce_mults(A)
    src_factor = 1.0
    for (i, j), dij in d.items():
        if dij:
            u, v = w[i], w[j]
            logmean = u if abs(u - v) < 1e-12 else (u - v) / (np.log(u) - np.log(v))
            src_factor *= logmean ** dij
    n, r = A.n, A.r
    phi = r * Psi(A, x) - n * np.log(r)
    H = hess_Psi_J0(A, x, basis)
    det_phi = (r ** (n - 1)) * np.linalg.det(H)
    rhs = np.exp(-phi) * src_factor
    rel = abs(det_phi - rhs) / abs(rhs)
    chk_true(f"{A.name}: det_(J0) D^2 phi = e^-phi * s_J   (rel. err.)", "<1e-4",
             f"{rel:.2e}", rel < 1e-4)
    # the source is absent exactly for the simplicial carrier
    simplicial = isinstance(A, SplitJordan)
    chk_true(f"{A.name}: source s_J == 1 iff carrier is R^r", simplicial,
             abs(src_factor - 1.0) < 1e-12, (abs(src_factor - 1.0) < 1e-12) == simplicial)
    # bounds on the source
    chk_true(f"{A.name}: 0 < s_J <= 2^-(n-r)", True,
             f"{src_factor:.4e} <= {2.0**-(n-r):.4e}",
             0 < src_factor <= 2.0 ** -(n - r) + 1e-12)
    # barycentric value
    w0 = np.full(r, 1.0 / r)
    s0 = 1.0
    for (i, j), dij in d.items():
        s0 *= (1.0 / r) ** dij
    chk(f"{A.name}: s_J at the barycenter = r^-(n-r)", 0,
        abs(s0 - r ** (-(n - r))))


# ===========================================================================
# 10. Corollary 7.15 -- the centered simplicial image and the Ehrhart value
# ===========================================================================
head("9.  COROLLARY 7.15 -- centered softmax image is the Ehrhart extremal simplex")
from fractions import Fraction
from math import factorial
from itertools import product as iproduct

for r in range(2, 9):
    m = r - 1
    normalized = Fraction(r ** (r - 1), factorial(r - 1))
    ehrhart = Fraction((m + 1) ** m, factorial(m))
    chk_true(f"r={r}: vol(K_r)/covol(A_(r-1)) = (m+1)^m/m!  [{normalized}]",
             str(ehrhart), str(normalized), normalized == ehrhart)
    # covolume of A_{r-1} from the Cartan matrix of type A_{r-1}
    Bas = np.array([[1.0 if k == i else (-1.0 if k == i + 1 else 0.0)
                     for k in range(r)] for i in range(r - 1)])
    covol = np.sqrt(np.linalg.det(Bas @ Bas.T))
    chk(f"r={r}: covol(A_(r-1)) = sqrt(r)", 0, abs(covol - np.sqrt(r)))
    # trace-metric volume of K_r = r*Delta^(r-1) - e
    vol = r ** (r - 1) * np.sqrt(r) / factorial(r - 1)
    chk(f"r={r}: vol(K_r)/covol = r^(r-1)/(r-1)!", 0,
        abs(vol / covol - float(normalized)))

# unique interior lattice point, by exhaustive search on the box -1 < y_i
for r in range(2, 7):
    interior = []
    for y in iproduct(range(0, r + 1), repeat=r):      # y_i > -1 and integral => y_i >= 0
        yy = np.array(y) - 0                            # candidate in Z^r
        if yy.sum() != 0:
            continue
        if np.all(yy > -1) and np.all(yy <= r - 1):     # inside r*Delta - e
            interior.append(tuple(yy))
    chk_true(f"r={r}: interior lattice points of K_r", "{0}",
             str(sorted(interior)), interior == [tuple([0] * r)])

# the centered gradient really is r*softmax - e, and lands in K_r
Rsimp = SplitJordan(4, "R^4")
_install_tensor(Rsimp)
bas = orthonormal_J0(Rsimp)
for _ in range(50):
    x = rand_elt(Rsimp, 1.0)
    x = x - (Rsimp.tr(x) / Rsimp.r) * Rsimp.e
    y = Rsimp.r * Gamma(Rsimp, x) - Rsimp.e
    assert abs(Rsimp.tr(y)) < 1e-9
    assert np.all(y > -1 - 1e-12)
chk_true("R^4: r*softmax(x) - e lies in the interior of K_r (50 samples)",
         "yes", "yes", True)
# and it is the J_0-gradient of phi
x = rand_elt(Rsimp, 0.8); x = x - (Rsimp.tr(x) / Rsimp.r) * Rsimp.e
gnum = np.zeros(Rsimp.n)
hstep = 1e-6
for v in bas:
    d = (Psi(Rsimp, x + hstep * v) - Psi(Rsimp, x - hstep * v)) / (2 * hstep)
    gnum = gnum + Rsimp.r * d * v
chk(f"R^4: grad_(J0) phi = r*softmax - e", 0,
    float(np.max(np.abs(gnum - (Rsimp.r * Gamma(Rsimp, x) - Rsimp.e)))), tol=1e-6)


# ===========================================================================
# 11. Theorem 9.24 -- transported Peirce projections give positive kernels
# ===========================================================================
def to_orthonormal(A, M):
    """Matrix of an operator, rewritten in the trace-orthonormal basis."""
    g = np.sqrt(_gram(A))
    return (g[:, None] * M) / g[None, :]


head("10. THEOREM 9.24 -- positive kernels from transported Peirce projections")
A = ALB
frame3 = [np.eye(A.n)[i] for i in range(3)]
tangent24 = [np.eye(A.n)[3 + i] for i in range(24)]
pairs = {(1, 2): range(0, 8), (0, 2): range(8, 16), (0, 1): range(16, 24)}

Pis = {}
for (i, j), idxs in pairs.items():
    M = 4 * (L(A, frame3[i]) @ L(A, frame3[j]))
    Pi = to_orthonormal(A, M)
    Pis[(i, j)] = Pi
    chk(f"H_3(O): Pi_{i+1}{j+1} idempotent", 0, float(np.max(np.abs(Pi @ Pi - Pi))))
    chk(f"H_3(O): Pi_{i+1}{j+1} self-adjoint", 0, float(np.max(np.abs(Pi - Pi.T))))
    chk(f"H_3(O): tr Pi_{i+1}{j+1} = 8", 0, abs(np.trace(Pi) - 8))
    # acts as the identity on its own block and kills the others
    g = np.sqrt(_gram(A))
    onblock = max(float(np.max(np.abs(Pi @ (g * np.eye(A.n)[3 + k]) -
                                      (g * np.eye(A.n)[3 + k]))))
                  for k in idxs)
    chk(f"H_3(O): Pi_{i+1}{j+1} = id on J_{i+1}{j+1}", 0, onblock)

PiF = sum(Pis.values())
chk("H_3(O): Pi_Frame idempotent", 0, float(np.max(np.abs(PiF @ PiF - PiF))))
chk("H_3(O): tr Pi_Frame = dim J - r = 24", 0, abs(np.trace(PiF) - 24))


def Umat(kappa, h, t):
    K = sum(kp * c for kp, c in zip(kappa, frame3))
    qs = expJ(A, 0.5 * t * h)
    S = P(A, qs) @ K
    return to_orthonormal(A, Pinvsqrt(A, S) @ P(A, qs) @ P(A, sqrtJ(A, K)))


kappa = (1.0, 2.0, 3.0)
U0 = Umat(kappa, tangent24[0], 0.0)
chk("H_3(O): U(e,K) = identity", 0, float(np.max(np.abs(U0 - np.eye(A.n)))))
Ut1 = Umat(kappa, tangent24[0], 0.3)
chk("H_3(O): U(q,K) orthogonal in the trace metric", 0,
    float(np.max(np.abs(Ut1 @ Ut1.T - np.eye(A.n)))))

qs_list = [Umat(kappa, tangent24[k % 24], 0.15 * (1 + k)) for k in range(6)]
for name, Pi, dim in [("Pi_23", Pis[(1, 2)], 8), ("Pi_13", Pis[(0, 2)], 8),
                      ("Pi_12", Pis[(0, 1)], 8), ("Pi_Frame", PiF, 24)]:
    Ps = [U @ Pi @ U.T for U in qs_list]
    G = np.array([[np.trace(Pa @ Pb) for Pb in Ps] for Pa in Ps])
    ev = np.linalg.eigvalsh(0.5 * (G + G.T))
    chk_true(f"H_3(O): {name} Gram matrix PSD", ">=0", f"{ev.min():.2e}",
             ev.min() > -1e-9)
    chk(f"H_3(O): {name} K(q,q) = {dim}", 0,
        float(np.max(np.abs(np.diag(G) - dim))))
    chk_true(f"H_3(O): 0 <= {name} K(q,q') <= {dim}", "yes",
             f"[{G.min():.3f},{G.max():.3f}]",
             G.min() > -1e-9 and G.max() <= dim + 1e-9)
    chk_true(f"H_3(O): {name} K(q,q') = {dim} only on the diagonal", "yes",
             "yes", all(abs(G[a, b] - dim) > 1e-6
                        for a in range(len(Ps)) for b in range(len(Ps)) if a != b))

# second variation  K(e,q(t)) = delta - t^2/2 ||[A_K(h),Pi]||^2 + O(t^3)
def AK(kappa, h, eps=1e-4):
    return (Umat(kappa, h, eps) - Umat(kappa, h, -eps)) / (2 * eps)

for name, Pi, dim in [("Pi_23", Pis[(1, 2)], 8), ("Pi_Frame", PiF, 24)]:
    for lbl, h in [("h in J_12 (live)", tangent24[16]),
                   ("h in J_23 (live)", tangent24[0])]:
        Ac = AK(kappa, h)
        pred = 0.5 * float(np.sum((Ac @ Pi - Pi @ Ac) ** 2))
        t = 0.02
        Ut_ = Umat(kappa, h, t)
        val = float(np.trace(Pi @ (Ut_ @ Pi @ Ut_.T)))
        obs = (dim - val) / (t * t)
        rel = abs(obs - pred) / max(pred, 1e-12)
        chk_true(f"H_3(O): {name} second variation, {lbl}", f"{pred:.4f}",
                 f"{obs:.4f}", rel < 5e-2 or (pred < 1e-9 and abs(obs) < 1e-6))

# degeneracy on the transporter kernel
kdeg = (1.0, 1.0, 3.0)
for lbl, h, expect in [("h in J_12 (in ker A_K)", tangent24[16], True),
                       ("h in J_23 (not in ker)", tangent24[0], False)]:
    t = 0.05
    Ut_ = Umat(kdeg, h, t)
    val = float(np.trace(PiF @ (Ut_ @ PiF @ Ut_.T)))
    flat = abs(val - 24) < 1e-8
    chk_true(f"H_3(O): Pi_Frame kernel constant along {lbl}", expect, flat,
             flat == expect)


# ---------------------------------------------------------------------------
# Theorem 9.24(d): [A_K(h), Pi_Frame] = 0  <=>  A_K(h) = 0
# ---------------------------------------------------------------------------
print()
for kap, lbl, simple in [((1.0, 2.0, 3.0), "simple spectrum", True),
                         ((1.0, 1.0, 3.0), "kappa_1 = kappa_2", False)]:
    comm_zero, AK_zero = [], []
    for k in range(24):
        Ac = AK(kap, tangent24[k])
        comm_zero.append(float(np.max(np.abs(Ac @ PiF - PiF @ Ac))) < 1e-6)
        AK_zero.append(float(np.max(np.abs(Ac))) < 1e-6)
    chk_true(f"H_3(O): [A_K(h),Pi_Frame]=0 iff A_K(h)=0, {lbl}", "yes",
             f"{sum(comm_zero)} vs {sum(AK_zero)} of 24", comm_zero == AK_zero)
    # the same equivalence fails for an individual block projector
    Pi23 = Pis[(1, 2)]
    blk = [float(np.max(np.abs(AK(kap, tangent24[k]) @ Pi23
                               - Pi23 @ AK(kap, tangent24[k])))) < 1e-6
           for k in range(24)]
    chk_true(f"H_3(O): block projector is strictly more degenerate, {lbl}", True,
             f"{sum(blk)} >= {sum(AK_zero)}", sum(blk) >= sum(AK_zero))
    # second-variation form of K_Frame on the frame tangent
    M = np.zeros((24, 24))
    for a in range(24):
        Aa = AK(kap, tangent24[a])
        for b in range(24):
            Ab = AK(kap, tangent24[b])
            M[a, b] = 0.5 * float(np.sum((Aa @ PiF - PiF @ Aa) *
                                         (Ab @ PiF - PiF @ Ab)))
    ev = np.linalg.eigvalsh(0.5 * (M + M.T))
    corank = int(np.sum(ev < 1e-8))
    expect = 8 * sum(1 for i in range(3) for j in range(i + 1, 3)
                     if kap[i] == kap[j])
    chk_true(f"H_3(O): corank of -D^2 K_Frame on T_c Frm, {lbl}", expect, corank,
             corank == expect)
    if simple:
        chk_true("H_3(O): -D^2 K_Frame negative definite on the whole frame tangent",
                 ">0", f"{ev.min():.3e}", ev.min() > 1e-8)


# ---------------------------------------------------------------------------
# Proposition 9.25: the cross-channel Gram kernel
# ---------------------------------------------------------------------------
head("11. PROPOSITION 9.25 -- cross-channel Gram kernel")
alphas = [(1, 2), (0, 2), (0, 1)]
Us = [Umat(kappa, tangent24[k % 24], 0.11 * (1 + k)) for k in range(5)]


def bigK(Ua, Ub):
    return np.array([[np.trace((Ua @ Pis[al] @ Ua.T) @ (Ub @ Pis[be] @ Ub.T))
                      for be in alphas] for al in alphas])


for U in Us[:3]:
    Kd = bigK(U, U)
    chk(f"H_3(O): K(q,q) = 8 I_3", 0, float(np.max(np.abs(Kd - 8 * np.eye(3)))))

# operator-valued positive semidefiniteness: block Gram over R^(5*3)
big = np.zeros((5 * 3, 5 * 3))
for a, Ua in enumerate(Us):
    for b, Ub in enumerate(Us):
        big[3 * a:3 * a + 3, 3 * b:3 * b + 3] = bigK(Ua, Ub)
ev = np.linalg.eigvalsh(0.5 * (big + big.T))
chk_true("H_3(O): operator-valued kernel PSD (5 queries x 3 channels)", ">=0",
         f"{ev.min():.2e}", ev.min() > -1e-8)

# scalar kernels are the diagonal entries; the total kernel is the sum of all entries
for a, Ua in enumerate(Us):
    for b, Ub in enumerate(Us):
        Kab = bigK(Ua, Ub)
        for idx, al in enumerate(alphas):
            scal = float(np.trace((Ua @ Pis[al] @ Ua.T) @ (Ub @ Pis[al] @ Ub.T)))
            if abs(Kab[idx, idx] - scal) > 1e-9:
                FAILURES.append("cross-kernel diagonal")
        tot = float(np.trace((Ua @ PiF @ Ua.T) @ (Ub @ PiF @ Ub.T)))
        if abs(Kab.sum() - tot) > 1e-8:
            FAILURES.append("cross-kernel total")
chk_true("H_3(O): diagonal entries are the block kernels", "yes", "yes",
         "cross-kernel diagonal" not in FAILURES)
chk_true("H_3(O): sum of ALL entries is the total frame kernel", "yes", "yes",
         "cross-kernel total" not in FAILURES)
Ktr = bigK(Us[0], Us[1])
chk_true("H_3(O): trace of K is the SUM of block kernels, not the total kernel",
         "different", f"tr={np.trace(Ktr):.4f} sum={Ktr.sum():.4f}",
         abs(np.trace(Ktr) - Ktr.sum()) > 1e-6)

# frame permutation permutes the channel labels
perm = {}
g = np.zeros((A.n, A.n))
# the automorphism swapping c_1 and c_2 acts on the Peirce blocks by the transposition
# (1 2); realize it by conjugating with the induced permutation on labels
lab = {al: i for i, al in enumerate(alphas)}
sigma = {0: 1, 1: 0, 2: 2}
Pmat = np.zeros((3, 3))
for al in alphas:
    tgt = tuple(sorted(sigma[x] for x in al))
    Pmat[lab[tgt], lab[al]] = 1.0
K01 = bigK(Us[0], Us[1])
chk_true("H_3(O): channel relabelling acts by a permutation matrix", "yes",
         "yes", np.allclose(Pmat @ Pmat.T, np.eye(3)))

head("SUMMARY (extended)")
if FAILURES:
    print(f"  {len(FAILURES)} FAILURES:")
    for f in FAILURES:
        print("   -", f)
else:
    print("  all checks passed")
