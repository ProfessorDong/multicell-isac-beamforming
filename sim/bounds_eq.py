"""
bounds_eq.py -- the convex outer bound for the NUISANCE-AWARE problem.

With the path coefficients unknown, each transmit-angle term of the FIM carries
the residual

    d - |z|^2 / v = min_t (da - t a)^H R (da - t a),
    v = a^H R a,  z = da^H R a,  d = da^H R da     (transmitter b1, target q),

a pointwise minimum of linear functions of R, hence concave in R.  Its
hypograph is the 2x2 LMI

    s <= d - |z|^2 / v   <=>   [[d - s, z], [z^*, v]] >= 0   (v > 0),

so J_eq(W) is Loewner-concave in the lifted covariances and
log det J_eq(W) is concave.  Replacing each transmit-angle quadratic form by a
slack s_{b1,q} under that LMI gives a convex program whose optimum bounds the
nuisance-aware weighted-sum problem from above.  Its certificate is the same
linearization bound as the known-gain certificate, with the gradient of a transmit-angle term taken
at the projected derivative beam  u = da - (z^*/v) a  (Danskin).
"""
import numpy as np

from sim.bounds import ConvexBound


class ConvexBoundEq(ConvexBound):
    def __init__(self, sys_obj):
        import cvxpy as cp
        self.cp = cp
        so = sys_obj
        self.so = so
        B, K, M, Q = so.B, so.K, so.M, so.Q
        self.B, self.K, self.M, self.Q, self.dim = B, K, M, Q, 2 * Q
        self.sigma2, self.P = so.sigma2, so.P
        self.h = {b: {g: so.h[b][g].detach().cpu().numpy() for g in range(B * K)}
                  for b in range(B)}
        self.terms = so.fim_terms_numpy()
        self.Jp = so.j_prior().detach().cpu().numpy()
        self.av = {b: {q: so.a_vecs[b][q].detach().cpu().numpy() for q in range(Q)}
                   for b in range(B)}
        self.dav = {b: {q: so.da_vecs[b][q].detach().cpu().numpy() for q in range(Q)}
                    for b in range(B)}
        # aggregate tx coefficient per (b1, q): sum over receivers b2
        self.Ctx = {}
        self.Gtx = {}
        for t in self.terms:
            if not t["rx"]:
                key = (t["b"], t["q"])
                self.Ctx[key] = self.Ctx.get(key, 0.0) + t["c"]
                self.Gtx[key] = t["GtG"]

        W = {b: {k: cp.Variable((M, M), hermitian=True) for k in range(K)}
             for b in range(B)}
        cons = []
        for b in range(B):
            for k in range(K):
                cons.append(W[b][k] >> 0)
            cons.append(cp.sum([cp.real(cp.trace(W[b][k])) for k in range(K)]) <= self.P)
        rate = []
        for g in range(B * K):
            bg, kg = g // K, g % K
            H = np.outer(self.h[bg][g], self.h[bg][g].conj())
            rate.append(cp.log1p(cp.real(cp.trace(H @ W[bg][kg])) / self.sigma2) / np.log(2.0))
        self.rate_expr = cp.sum(rate)
        Rx = {b: cp.sum([W[b][k] for k in range(K)]) for b in range(B)}
        J = cp.Constant(self.Jp)
        # receive-angle terms are linear and unchanged
        for t in self.terms:
            if t["rx"]:
                E = np.zeros((self.dim, self.dim))
                E[2 * t["q"]:2 * t["q"] + 2, 2 * t["q"]:2 * t["q"] + 2] = t["GtG"]
                J = J + t["c"] * cp.real(cp.trace(t["Psi"] @ Rx[t["b"]])) * cp.Constant(E)
        self.s = {}
        for (b, q), C in self.Ctx.items():
            a, da = self.av[b][q], self.dav[b][q]
            v = cp.real(cp.trace(np.outer(a, a.conj()) @ Rx[b]))
            d = cp.real(cp.trace(np.outer(da, da.conj()) @ Rx[b]))
            z = cp.trace(np.outer(a, da.conj()) @ Rx[b])            # da^H R a
            s = cp.Variable(nonneg=True)
            self.s[b, q] = s
            X = cp.Variable((2, 2), hermitian=True)
            cons += [X >> 0, cp.real(X[0, 0]) == d - s, X[0, 1] == z,
                     cp.real(X[1, 1]) == v]
            E = np.zeros((self.dim, self.dim))
            E[2 * q:2 * q + 2, 2 * q:2 * q + 2] = self.Gtx[b, q]
            J = J + C * s * cp.Constant(E)
        self.sens_expr = cp.log_det(J)
        self.e1 = cp.Parameter(nonneg=True)
        self.e2 = cp.Parameter(nonneg=True)
        self.prob = cp.Problem(cp.Maximize(self.e1 * self.rate_expr
                                           + self.e2 * self.sens_expr), cons)
        self.W = W

    def F_and_grad(self, eta, Wbar):
        """Nuisance-aware objective and a supergradient at Wbar."""
        B, K, M, dim = self.B, self.K, self.M, self.dim
        Rb = {b: sum(Wbar[b][k] for k in range(K)) for b in range(B)}
        J = self.Jp.copy()
        for t in self.terms:
            if t["rx"]:
                s = float(np.real(np.trace(t["Psi"] @ Rb[t["b"]])))
                J[2 * t["q"]:2 * t["q"] + 2, 2 * t["q"]:2 * t["q"] + 2] += t["c"] * s * t["GtG"]
        ut = {}
        for (b, q), C in self.Ctx.items():
            a, da = self.av[b][q], self.dav[b][q]
            v = float(np.real(a.conj() @ Rb[b] @ a))
            z = complex(da.conj() @ Rb[b] @ a)
            u = da - (np.conj(z) / v) * a if v > 1e-300 else da.copy()
            ut[b, q] = u
            s = float(np.real(u.conj() @ Rb[b] @ u))
            J[2 * q:2 * q + 2, 2 * q:2 * q + 2] += C * s * self.Gtx[b, q]
        rate = 0.0
        G = {b: {k: np.zeros((M, M), dtype=complex) for k in range(K)} for b in range(B)}
        for g in range(B * K):
            bg, kg = g // K, g % K
            H = np.outer(self.h[bg][g], self.h[bg][g].conj())
            sig = float(np.real(np.trace(H @ Wbar[bg][kg])))
            rate += np.log1p(sig / self.sigma2) / np.log(2.0)
            G[bg][kg] += eta / np.log(2.0) * H / (self.sigma2 + sig)
        _, ld = np.linalg.slogdet(J)
        F = eta * rate + (1 - eta) * ld
        Ji = np.linalg.inv(J)
        for t in self.terms:
            if t["rx"]:
                blk = Ji[2 * t["q"]:2 * t["q"] + 2, 2 * t["q"]:2 * t["q"] + 2]
                wgt = (1 - eta) * t["c"] * float(np.sum(blk * t["GtG"]))
                for k in range(K):
                    G[t["b"]][k] += wgt * t["Psi"]
        for (b, q), C in self.Ctx.items():
            blk = Ji[2 * q:2 * q + 2, 2 * q:2 * q + 2]
            wgt = (1 - eta) * C * float(np.sum(blk * self.Gtx[b, q]))
            P = np.outer(ut[b, q], ut[b, q].conj())
            for k in range(K):
                G[b][k] += wgt * P
        return F, G
