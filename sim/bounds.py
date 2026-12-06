"""
bounds.py -- the convex outer bound and its certificate (Section IV-D), built once per
realization and re-solved across the weight eta.

The program is

    max_{W_{b,k} >= 0}  eta * sum_g log2(1 + tr(H_g W_g) / sigma^2)
                        + (1 - eta) * log det J(W)
    s.t.  sum_k tr(W_{b,k}) <= P_b,

with J(W) affine in W through the bilinear terms of the FIM.  Its value bounds
the weighted-sum problem from above because interference is dropped and rank is
relaxed.  eta enters through two nonnegative CVXPY parameters, so the problem is
compiled once and only re-solved for each eta.

An approximate primal value is not a certificate, so every solve is followed by
the certificate

    U_cert = F(Wbar) - sum tr(G Wbar) + sum_b P_b [max_k lmax(G_{b,k})]_+ ,

valid at ANY feasible reference Wbar; when a solve fails, the rank-one
covariances of the algorithm's own design serve as the reference.
"""
import numpy as np


class ConvexBound:
    def __init__(self, sys_obj, terms=None):
        import cvxpy as cp
        self.cp = cp
        so = sys_obj
        self.so = so
        B, K, M, Q = so.B, so.K, so.M, so.Q
        self.B, self.K, self.M, self.Q, self.dim = B, K, M, Q, 2 * Q
        self.sigma2, self.P = so.sigma2, so.P
        self.h = {b: {g: so.h[b][g].detach().cpu().numpy() for g in range(B * K)}
                  for b in range(B)}
        self.terms = so.fim_terms_numpy(terms)
        self.Jp = so.j_prior().detach().cpu().numpy()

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
        J = cp.Constant(self.Jp)
        for t in self._merged_terms():
            b, q, c, Psi, GtG = t
            sq = cp.sum([cp.real(cp.trace(Psi @ W[b][k])) for k in range(K)])
            E = np.zeros((self.dim, self.dim))
            E[2 * q:2 * q + 2, 2 * q:2 * q + 2] = GtG
            J = J + c * sq * cp.Constant(E)
        self.sens_expr = cp.log_det(J)
        self.e1 = cp.Parameter(nonneg=True)
        self.e2 = cp.Parameter(nonneg=True)
        self.prob = cp.Problem(cp.Maximize(self.e1 * self.rate_expr
                                           + self.e2 * self.sens_expr), cons)
        self.W = W

    def _merged_terms(self):
        """Terms grouped by (BS, target block, GtG) with Psi summed, to keep the
        CVXPY expression small; the value of J(W) is unchanged."""
        groups = {}
        for t in self.terms:
            key = (t["b"], t["q"], t["GtG"].tobytes())
            if key in groups:
                groups[key][3] = groups[key][3] + t["c"] * t["Psi"]
            else:
                groups[key] = [t["b"], t["q"], t["GtG"], t["c"] * t["Psi"]]
        return [(b, q, 1.0, Psi, GtG) for (b, q, GtG, Psi) in groups.values()]

    # ------------------------------------------------------------ evaluation
    def F_and_grad(self, eta, Wbar):
        """Objective of the convex program and its gradient blocks at Wbar."""
        B, K, M, dim = self.B, self.K, self.M, self.dim
        J = self.Jp.copy()
        for t in self.terms:
            s = sum(np.real(np.trace(t["Psi"] @ Wbar[t["b"]][k])) for k in range(K))
            J[2 * t["q"]:2 * t["q"] + 2, 2 * t["q"]:2 * t["q"] + 2] += t["c"] * s * t["GtG"]
        rate = 0.0
        G = {b: {k: np.zeros((M, M), dtype=complex) for k in range(K)} for b in range(B)}
        for g in range(B * K):
            bg, kg = g // K, g % K
            H = np.outer(self.h[bg][g], self.h[bg][g].conj())
            sig = float(np.real(np.trace(H @ Wbar[bg][kg])))
            rate += np.log1p(sig / self.sigma2) / np.log(2.0)
            G[bg][kg] += eta / np.log(2.0) * H / (self.sigma2 + sig)
        sign, ld = np.linalg.slogdet(J)
        F = eta * rate + (1 - eta) * ld
        Ji = np.linalg.inv(J)
        for t in self.terms:
            blk = Ji[2 * t["q"]:2 * t["q"] + 2, 2 * t["q"]:2 * t["q"] + 2]
            wgt = (1 - eta) * t["c"] * float(np.sum(blk * t["GtG"]))
            for k in range(K):
                G[t["b"]][k] += wgt * t["Psi"]
        return F, G

    def certificate(self, eta, Wbar):
        F, G = self.F_and_grad(eta, Wbar)
        lin, sup = 0.0, 0.0
        for b in range(self.B):
            lm = -np.inf
            for k in range(self.K):
                Gh = 0.5 * (G[b][k] + G[b][k].conj().T)
                lin += float(np.real(np.trace(Gh @ Wbar[b][k])))
                lm = max(lm, float(np.linalg.eigvalsh(Gh)[-1]))
            sup += self.P * max(0.0, lm)
        return float(F - lin + sup), float(F)

    def solve(self, eta):
        """Primal solve; returns (F_primal, rate_ub, sens_ub, status, Wbar|None)."""
        cp = self.cp
        self.e1.value, self.e2.value = float(eta), float(1.0 - eta)
        for sv in (cp.CLARABEL, cp.SCS):
            try:
                self.prob.solve(solver=sv)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException:
                continue
            if self.W[0][0].value is not None and \
                    self.prob.status in ("optimal", "optimal_inaccurate"):
                Wv = {b: {k: np.asarray(self.W[b][k].value) for k in range(self.K)}
                      for b in range(self.B)}
                # project onto the feasible set (PSD, power) before certifying
                for b in range(self.B):
                    for k in range(self.K):
                        X = 0.5 * (Wv[b][k] + Wv[b][k].conj().T)
                        ev, V = np.linalg.eigh(X)
                        Wv[b][k] = (V * np.clip(ev, 0, None)) @ V.conj().T
                    tot = sum(np.real(np.trace(Wv[b][k])) for k in range(self.K))
                    if tot > self.P:
                        for k in range(self.K):
                            Wv[b][k] *= self.P / tot
                return (float(self.prob.value), float(self.rate_expr.value),
                        float(self.sens_expr.value), f"{sv}:{self.prob.status}", Wv)
        return (np.nan, np.nan, np.nan, "failed", None)

    def bound(self, eta, w_fallback=None):
        """Certified upper bound at eta: (U_cert, F_primal, status)."""
        Fp, _, _, st, Wv = self.solve(eta)
        if Wv is None:
            if w_fallback is None:
                return np.nan, np.nan, st
            Wv = {b: {k: np.outer(w_fallback[b][k].detach().cpu().numpy(),
                                  w_fallback[b][k].detach().cpu().numpy().conj())
                      for k in range(self.K)} for b in range(self.B)}
            st = "fallback-ref"
        U, _ = self.certificate(eta, Wv)
        return U, Fp, st
