"""
isac_core.py -- model and algorithm for "Monostatic and Bistatic Fisher
Information for Multi-Cell ISAC Beamforming".

Everything the paper's equations define is implemented once, here:

* geometry, 3GPP UMa communication channels, and the sensing link budget
  (bistatic radar equation with a coherent dwell of L samples);
* the aggregate FIM in its bilinear-term form, J(w) = J_prior +
  sum_i c_i (sum_k w_{b_i,k}^H Psi_i w_{b_i,k}) E_i, with every term rank one
  (Psi_i = u_i u_i^H) and labelled as a receive-angle ("rx") or
  transmit-angle ("tx") term of a link (b1, b2) and target q;
* its Wirtinger gradient for any subset of terms (monostatic, bistatic,
  receive-angle only), so that the function climbed and the gradient used
  can never disagree;
* the receive-angle information J_rx and the nuisance-aware equivalent FIM
  J_eq in closed form (each link's transmit-angle information d is reduced to
  d - |z|^2 / v, the Schur complement over that link's complex coefficient);
* Algorithm 1: proximal SCA-WMMSE with the backtracking safeguard, using the
  closed-form update of the paper verbatim,
      w_{b,k} = Phi_b^{-1} ( eta a~_k v_k u_k h_{b,k} + (1 - eta) q_{b,k}
                             + rho w_{b,k}^{(t)} ),
  with u_k the MMSE receiver (no conjugate) and mu_b found by bisection.

Conventions: rates in bit/s/Hz, sensing utility in nats, gradients w.r.t. w^*.
Beamformers are passed as w[b][k] (torch complex tensors of length M); users are
indexed globally by g = b * K + k.
"""
import os

import numpy as np
import torch

_dev_env = os.environ.get("ISAC_DEVICE", "").strip().lower()
if _dev_env in ("cpu", "cuda"):
    device = torch.device(_dev_env)
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float64)
cdtype = torch.complex128

_LOG2E = 1.0 / np.log(2.0)          # nats -> bits
C_LIGHT = 3.0e8


# ---------------------------------------------------------------------------
#  Array model
# ---------------------------------------------------------------------------
def steering_vector(M, phi):
    """Unit-norm ULA steering vector, phase reference at the array centroid.

    a(phi) = exp(j pi n sin phi) / sqrt(M), n = -(M-1)/2, ..., (M-1)/2, so that
    a^H da = 0 for the derivative below.
    """
    n = torch.arange(M, device=device, dtype=torch.float64) - (M - 1) / 2.0
    return torch.exp(1j * torch.pi * n * np.sin(float(phi))) / (M ** 0.5)


def steering_vector_deriv(M, phi):
    """d a(phi) / d phi for the centered reference: j pi cos(phi) Lambda a."""
    n = torch.arange(M, device=device, dtype=torch.float64) - (M - 1) / 2.0
    return 1j * torch.pi * np.cos(float(phi)) * n * steering_vector(M, phi)


def compute_path_loss_db(d_3d, fc_GHz, los=False):
    """Path loss in dB used for the communication links.

    NLOS: 3GPP TR 38.901 UMa, optional NLOS model, 32.4 + 20 log10 fc + 30 log10 d.
    LOS : 32.4 + 20 log10 fc + 21 log10 d (kept for the legacy link budget only).
    d in meters (floored at 1 m), fc in GHz.
    """
    d = max(float(d_3d), 1.0)
    if los:
        return 32.4 + 20 * np.log10(fc_GHz) + 21 * np.log10(d)
    return 32.4 + 20 * np.log10(fc_GHz) + 30 * np.log10(d)


def _wrap(x):
    return float((x + np.pi) % (2 * np.pi) - np.pi)


# ---------------------------------------------------------------------------
#  Multi-cell ISAC system
# ---------------------------------------------------------------------------
class ISACSystem:
    """Multi-cell ISAC system: channels, FIM, utilities and Algorithm 1.

    Parameters of note
    ------------------
    link_budget : 'radar' (default) or 'legacy'.
        'radar': |beta_{b1,b2,q}|^2 = M^2 lambda^2 sigma_RCS |xi|^2 /
                 ((4 pi)^3 d_{b1,q}^2 d_{b2,q}^2), the bistatic radar equation for
                 isotropic elements with the transmit and receive array gains
                 (M each) moved into beta by the unit-norm steering vectors;
                 xi is a unit-power Rician fluctuation, reciprocal
                 (xi_{b1,b2,q} = xi_{b2,b1,q}); the radar noise per sample is
                 N0 W F and a coherent dwell of L samples gives
                 sigma_r^2 = N0 W F / L; communication path loss uses the
                 3D BS-user distance with heights h_bs, h_ut.
        'legacy': the coefficients of the earlier code (one-way LOS path gain
                 times sqrt(sigma_RCS), attributed to the illuminating BS,
                 sigma_r^2 = N0 W F, 2D distances).  Kept only so that the
                 refactored implementation can be regression-tested.
    dwell_L : coherent dwell in samples (radar link budget only).
    """

    def __init__(self, B=2, M=16, K_per_cell=4, Q=2, seed=42,
                 P_dBm=40.0, fc_GHz=28.0, bw=100e6, nf_dB=7.0,
                 isd=500.0, rho=0.1, max_iter=300, tol=1e-5,
                 rician_K_dB=10.0, sigma_rcs=1.0, prior_sigma_p=50.0,
                 link_budget="radar", dwell_L=2048, h_bs=25.0, h_ut=1.5,
                 target_pos=None):
        self.B, self.M, self.K, self.Q = B, M, K_per_cell, Q
        self.seed = seed
        self.P_dBm = P_dBm
        self.P = 10 ** ((P_dBm - 30) / 10)          # watts per BS
        self.fc_GHz = fc_GHz
        self.bw = bw
        self.nf_dB = nf_dB
        self.isd = isd
        self.rho = rho
        self.max_iter = max_iter
        self.tol = tol
        self.prior_sigma_p = prior_sigma_p
        self.link_budget = link_budget
        self.dwell_L = dwell_L
        self.h_bs, self.h_ut = h_bs, h_ut
        self.lam = C_LIGHT / (fc_GHz * 1e9)

        noise_dBm = -174 + 10 * np.log10(bw) + nf_dB
        self.sigma2 = 10 ** ((noise_dBm - 30) / 10)     # per-sample noise power
        if link_budget == "radar":
            self.sigma_r2 = self.sigma2 / float(dwell_L)
        elif link_budget == "legacy":
            self.sigma_r2 = self.sigma2
        else:
            raise ValueError(link_budget)

        self.rician_K = 10 ** (rician_K_dB / 10)
        self.sigma_rcs = sigma_rcs
        self.rng = np.random.default_rng(seed)

        if B == 1:
            self.bs_pos = np.array([[0.0, 0.0]])
        elif B == 2:
            self.bs_pos = np.array([[-isd / 2, 0.0], [isd / 2, 0.0]])
        else:
            self.bs_pos = np.array([[0, 0], [-isd / 2, -isd * np.sqrt(3) / 6],
                                    [isd / 2, -isd * np.sqrt(3) / 6]], dtype=float)
        # Array broadside of each BS points at the network centroid.
        _c = self.bs_pos.mean(axis=0)
        _d = _c[None, :] - self.bs_pos
        self.bs_boresight = np.arctan2(_d[:, 1], _d[:, 0])
        self.bs_boresight[np.linalg.norm(_d, axis=1) < 1e-9] = 0.0

        # Random draws, always in this order: users, targets, communication
        # channels, sensing fluctuations.  A seed therefore fixes the same user
        # and target drop and the same small-scale fading under either link
        # budget.
        self.user_pos = self._gen_user_positions()
        self.target_pos = self._gen_target_positions()
        self._gen_comm_channels()
        self._draw_sensing_fluctuations()
        if target_pos is not None:
            self.target_pos = np.asarray(target_pos, dtype=float).reshape(Q, 2)
        self._build_sensing()
        self.design_terms = self.terms

    # ------------------------------------------------------------------ drops
    def _gen_user_positions(self):
        pos = []
        for b in range(self.B):
            for _ in range(self.K):
                ang = self.rng.uniform(0, 2 * np.pi)
                r = self.isd / 3 * np.sqrt(self.rng.uniform(0.01, 1))
                pos.append([self.bs_pos[b, 0] + r * np.cos(ang),
                            self.bs_pos[b, 1] + r * np.sin(ang)])
        return np.array(pos)

    def _gen_target_positions(self):
        cx, cy = self.bs_pos.mean(axis=0)
        pos = []
        for _ in range(self.Q):
            ang = self.rng.uniform(0, 2 * np.pi)
            r = self.isd / 4 * np.sqrt(self.rng.uniform(0.1, 1))
            pos.append([cx + r * np.cos(ang), cy + r * np.sin(ang)])
        return np.array(pos)

    def _gen_comm_channels(self):
        KT = self.B * self.K
        self.h = {}
        for b in range(self.B):
            self.h[b] = {}
            for g in range(KT):
                d2 = np.linalg.norm(self.user_pos[g] - self.bs_pos[b])
                if self.link_budget == "legacy":
                    d = d2 + 1e-3
                else:
                    d = np.hypot(d2, self.h_bs - self.h_ut)
                pl = 10 ** (-compute_path_loss_db(d, self.fc_GHz, los=False) / 10)
                hv = np.sqrt(pl / 2) * (self.rng.standard_normal(self.M)
                                        + 1j * self.rng.standard_normal(self.M))
                self.h[b][g] = torch.tensor(hv, device=device, dtype=cdtype)
        self._stack_channels()

    def _stack_channels(self):
        """Hs[b] is (KT, M) with row g = h_{b,g}^H, so (Hs[b] @ W_b)[g, k] = h_{b,g}^H w_{b,k}."""
        KT = self.B * self.K
        self.Hs = torch.stack([torch.stack([self.h[b][g].conj() for g in range(KT)])
                               for b in range(self.B)])          # (B, KT, M)

    def refresh_channels(self):
        """Call after editing self.h in place (e.g. ray-traced channel override)."""
        self._stack_channels()

    def _draw_sensing_fluctuations(self):
        """Unit-power Rician fluctuations of the echo coefficients."""
        Kf = self.rician_K
        los = np.sqrt(Kf / (1 + Kf))
        s = np.sqrt(1 / (2 * (1 + Kf)))
        B, Q = self.B, self.Q
        self.xi = np.zeros((B, B, Q), dtype=complex)
        if self.link_budget == "legacy":
            for b in range(B):
                for q in range(Q):
                    z = los + s * (self.rng.standard_normal()
                                   + 1j * self.rng.standard_normal())
                    self.xi[b, :, q] = z            # attributed to the illuminating BS
        else:
            for q in range(Q):
                for b1 in range(B):
                    for b2 in range(b1, B):
                        z = los + s * (self.rng.standard_normal()
                                       + 1j * self.rng.standard_normal())
                        self.xi[b1, b2, q] = z
                        self.xi[b2, b1, q] = z      # reciprocity

    # -------------------------------------------------------- sensing geometry
    def _geometry(self, pos):
        """Angles, distances, steering vectors and Jacobians for targets at pos."""
        B, Q, M = self.B, self.Q, self.M
        phi = np.zeros((B, Q))
        dist = np.zeros((B, Q))
        a, da, G = {}, {}, {}
        for b in range(B):
            a[b], da[b], G[b] = {}, {}, {}
            for q in range(Q):
                dx = pos[q, 0] - self.bs_pos[b, 0]
                dy = pos[q, 1] - self.bs_pos[b, 1]
                d = float(np.hypot(dx, dy))
                phi[b, q] = _wrap(np.arctan2(dy, dx) - self.bs_boresight[b])
                dist[b, q] = d
                a[b][q] = steering_vector(M, phi[b, q])
                da[b][q] = steering_vector_deriv(M, phi[b, q])
                G[b][q] = torch.tensor([[-dy / d ** 2, dx / d ** 2]], device=device)
        return phi, dist, a, da, G

    def _beta_for(self, dist):
        B, Q = self.B, self.Q
        beta = np.zeros((B, B, Q), dtype=complex)
        for q in range(Q):
            for b1 in range(B):
                for b2 in range(B):
                    if self.link_budget == "legacy":
                        pl = 10 ** (-compute_path_loss_db(dist[b1, q], self.fc_GHz,
                                                          los=True) / 10)
                        beta[b1, b2, q] = np.sqrt(pl) * np.sqrt(self.sigma_rcs) \
                            * self.xi[b1, b2, q]
                    else:
                        g2 = (self.M ** 2 * self.lam ** 2 * self.sigma_rcs
                              / ((4 * np.pi) ** 3 * dist[b1, q] ** 2 * dist[b2, q] ** 2))
                        beta[b1, b2, q] = np.sqrt(g2) * self.xi[b1, b2, q]
        return beta

    def _build_sensing(self):
        pos = self.target_pos
        self.phi, self.d_bq, self.a_vecs, self.da_vecs, self.G_mats = self._geometry(pos)
        self.beta = self._beta_for(self.d_bq)           # (B, B, Q): tx, rx, target
        self.D_mats = {b: {q: torch.outer(self.da_vecs[b][q], self.da_vecs[b][q].conj())
                           for q in range(self.Q)} for b in range(self.B)}
        self.terms = self._make_terms(self.a_vecs, self.da_vecs, self.G_mats, self.beta)

    def set_targets(self, pos):
        """Move the targets (same fluctuations xi), rebuilding geometry and beta."""
        self.target_pos = np.asarray(pos, dtype=float).reshape(self.Q, 2)
        self._build_sensing()
        self.design_terms = self.terms

    def _make_terms(self, a, da, G, beta, weight=1.0):
        """Bilinear terms, grouped by transmitting BS.

        For every ordered link (b1, b2), b1 == b2 included, and target q:
          rx term: u = a_{b1,q},  coef = c ||da_{b2,q}||^2,  E = G_{b2,q}^T G_{b2,q}
          tx term: u = da_{b1,q}, coef = c,                  E = G_{b1,q}^T G_{b1,q}
        with c = 2 |beta_{b1,b2,q}|^2 / sigma_r^2 (times `weight`).
        The monostatic term of the paper is the sum of the two b1 == b2 terms.
        """
        B, Q = self.B, self.Q
        terms = {}
        for b1 in range(B):
            U, coef, E, blk, is_rx, is_mono, rx_bs = [], [], [], [], [], [], []
            for q in range(Q):
                GtG_tx = (G[b1][q].T @ G[b1][q])
                for b2 in range(B):
                    c = weight * 2.0 * abs(beta[b1, b2, q]) ** 2 / self.sigma_r2
                    rx = float(torch.dot(da[b2][q].conj(), da[b2][q]).real)
                    GtG_rx = (G[b2][q].T @ G[b2][q])
                    U.append(a[b1][q]); coef.append(c * rx); E.append(GtG_rx)
                    blk.append(q); is_rx.append(True); is_mono.append(b1 == b2)
                    rx_bs.append(b2)
                    U.append(da[b1][q]); coef.append(c); E.append(GtG_tx)
                    blk.append(q); is_rx.append(False); is_mono.append(b1 == b2)
                    rx_bs.append(b2)
            terms[b1] = dict(
                U=torch.stack(U, dim=1),                                  # (M, T)
                coef=torch.tensor(coef, device=device),                   # (T,)
                E=torch.stack(E),                                         # (T, 2, 2)
                blk=torch.tensor(blk, device=device, dtype=torch.long),
                rx=torch.tensor(is_rx, device=device),
                mono=torch.tensor(is_mono, device=device),
                rx_bs=torch.tensor(rx_bs, device=device, dtype=torch.long),
                # vectors needed for the nuisance correction of tx terms
                a=torch.stack([a[b1][q] for q in range(Q)], dim=1),       # (M, Q)
                da=torch.stack([da[b1][q] for q in range(Q)], dim=1))
        return terms

    def hypothesis_terms(self, positions_list):
        """Expected-FIM terms: average of the bilinear terms over target hypotheses.

        Each hypothesis keeps the target fluctuations xi; geometry and the
        radar-equation distances follow the hypothesized positions.  The result
        has the same bilinear structure, so Algorithm 1 applies unchanged.
        """
        S = len(positions_list)
        merged = None
        for pos in positions_list:
            pos = np.asarray(pos, dtype=float).reshape(self.Q, 2)
            _, dist, a, da, G = self._geometry(pos)
            beta = self._beta_for(dist)
            t = self._make_terms(a, da, G, beta, weight=1.0 / S)
            if merged is None:
                merged = {b: {k: [v] for k, v in t[b].items()} for b in t}
            else:
                for b in t:
                    for k, v in t[b].items():
                        merged[b][k].append(v)
        out = {}
        for b in merged:
            m = merged[b]
            out[b] = dict(U=torch.cat(m["U"], dim=1), coef=torch.cat(m["coef"]),
                          E=torch.cat(m["E"]), blk=torch.cat(m["blk"]),
                          rx=torch.cat(m["rx"]), mono=torch.cat(m["mono"]),
                          rx_bs=torch.cat(m["rx_bs"]),
                          a=torch.cat(m["a"], dim=1), da=torch.cat(m["da"], dim=1),
                          n_hyp=S)
        return out

    # ------------------------------------------------------------ utilities
    def _W(self, w, b):
        """Beams of BS b as columns.  Sensing functions accept any number of
        beams per BS (e.g. time-shared designs stacked as sqrt(tau) w_1,
        sqrt(1 - tau) w_2); communication functions use the K data beams."""
        return torch.stack([w[b][k] for k in w[b]], dim=1)               # (M, n_beams)

    def _mask(self, t, mode, which):
        m = torch.ones_like(t["rx"])
        if mode == "mono":
            m = m & t["mono"]
        elif mode == "bi":
            m = m & ~t["mono"]
        elif mode != "both":
            raise ValueError(mode)
        if which == "rx":
            m = m & t["rx"]
        elif which not in ("full", "eq"):
            raise ValueError(which)
        return m

    def j_prior(self):
        dim = 2 * self.Q
        if np.isfinite(self.prior_sigma_p):
            return torch.eye(dim, device=device) / self.prior_sigma_p ** 2
        return torch.zeros(dim, dim, device=device)

    def _term_values(self, w, terms, mode, which):
        """Per-term quadratic forms s_i = sum_k |u_i^H w_{b_i,k}|^2 (nuisance-corrected if which='eq')."""
        vals = {}
        for b, t in terms.items():
            Wb = self._W(w, b)
            s = (torch.abs(t["U"].conj().T @ Wb) ** 2).sum(dim=1)        # (T,)
            if which == "eq":
                # tx term of link (b, b2) for target q: d - |z|^2 / v with
                # v = sum_k |a^H w_k|^2, z = sum_k (da^H w_k) conj(a^H w_k).
                A = t["a"].conj().T @ Wb                                  # (Qh, K)
                Dd = t["da"].conj().T @ Wb
                v = (torch.abs(A) ** 2).sum(dim=1)
                z = (Dd * A.conj()).sum(dim=1)
                pen = torch.where(v > 1e-300, torch.abs(z) ** 2 / torch.clamp(v, min=1e-300),
                                  torch.zeros_like(v))
                # map each tx term to its (hypothesis, target) column of a / da
                col = self._tx_columns(t)
                txm = ~t["rx"]
                s = s.clone()
                s[txm] = torch.clamp(s[txm] - pen[col[txm]], min=0.0)
            vals[b] = s * self._mask(t, mode, which)
        return vals

    def _tx_columns(self, t):
        """Column of t['a'] / t['da'] belonging to each term (cached)."""
        if "col" not in t:
            Q = self.Q
            T = t["U"].shape[1]
            per_hyp = 2 * self.B * Q          # terms per hypothesis for this tx BS
            idx = torch.arange(T, device=device)
            hyp = idx // per_hyp
            t["col"] = hyp * Q + t["blk"]
        return t["col"]

    def compute_fim(self, w, mode="both", which="full", terms=None):
        """Aggregate FIM.  which = 'full' (J), 'rx' (receive-angle part J_rx),
        'eq' (nuisance-aware equivalent FIM J_eq).  J_prior is always included."""
        terms = self.terms if terms is None else terms
        Q = self.Q
        blocks = torch.zeros(Q, 2, 2, device=device)
        vals = self._term_values(w, terms, mode, which)
        for b, t in terms.items():
            blocks.index_add_(0, t["blk"], (t["coef"] * vals[b])[:, None, None] * t["E"])
        J = self.j_prior().clone()
        for q in range(Q):
            J[2 * q:2 * q + 2, 2 * q:2 * q + 2] += blocks[q]
        return J

    def sensing_utility(self, w, mode="both", which="full", terms=None):
        J = self.compute_fim(w, mode=mode, which=which, terms=terms)
        return float(torch.logdet(J)), J

    def sensing_utility_aopt(self, w, mode="both", which="full", terms=None):
        J = self.compute_fim(w, mode=mode, which=which, terms=terms)
        return -float(torch.trace(torch.linalg.inv(J))), J

    def compute_crb(self, J):
        J_inv = torch.linalg.inv(J)
        rmse = [float(torch.sqrt(torch.trace(J_inv[2 * q:2 * q + 2, 2 * q:2 * q + 2])))
                for q in range(self.Q)]
        return J_inv, rmse

    def _effective_U(self, t, Wb):
        """Term vectors of the nuisance-aware FIM.

        A tx term's information under an unknown link coefficient is
        d - |z|^2 / v = min_c sum_k |(da - c^* a)^H w_k|^2, attained at c = z / v,
        i.e. the quadratic form of the projected derivative beam
        u~ = da - (z^* / v) a.  By the envelope theorem its gradient is
        u~ u~^H w_k, so J_eq is differentiated exactly like J with u~ in place
        of da (rx terms are unchanged)."""
        A = t["a"].conj().T @ Wb
        Dd = t["da"].conj().T @ Wb
        v = (torch.abs(A) ** 2).sum(dim=1)
        z = (Dd * A.conj()).sum(dim=1)
        cz = torch.where(v > 1e-300, z.conj() / torch.clamp(v, min=1e-300),
                         torch.zeros_like(z))
        col = self._tx_columns(t)
        txm = ~t["rx"]
        U = t["U"].clone()
        U[:, txm] = t["U"][:, txm] - t["a"][:, col[txm]] * cz[col[txm]][None, :]
        return U

    def _grad_from_weights(self, w, terms, mode, which, Jw):
        """q_{b,k} = sum_i coef_i tr(Jw_q E_i) u_i u_i^H w_{b,k} over masked terms
        (u_i replaced by the projected derivative beam for tx terms if which='eq')."""
        grad = {}
        for b, t in terms.items():
            blk = Jw[t["blk"]]                                            # (T, 2, 2)
            tr = torch.einsum("tij,tji->t", blk, t["E"])
            cw = t["coef"] * tr * self._mask(t, mode, which)
            Wb = self._W(w, b)
            U = self._effective_U(t, Wb) if which == "eq" else t["U"]
            Gb = U @ (cw[:, None] * (U.conj().T @ Wb))                    # (M, K)
            grad[b] = {k: Gb[:, k].contiguous() for k in range(self.K)}
        return grad

    def _diag_blocks(self, X):
        return torch.stack([X[2 * q:2 * q + 2, 2 * q:2 * q + 2] for q in range(self.Q)])

    def sensing_gradient(self, w, J_inv, mode="both", which="full", terms=None):
        """d log det J / d w^*  (eq. sens_grad), restricted to the same terms as J."""
        terms = self.terms if terms is None else terms
        return self._grad_from_weights(w, terms, mode, which, self._diag_blocks(J_inv))

    def sensing_gradient_aopt(self, w, J_inv, mode="both", which="full", terms=None):
        """d(-tr J^{-1}) / d w^*: tr(J^-1 E_i) replaced by tr(J^-1 E_i J^-1)."""
        terms = self.terms if terms is None else terms
        return self._grad_from_weights(w, terms, mode, which,
                                       self._diag_blocks(J_inv @ J_inv))

    # --------------------------------------------------------- communication
    def _Wc(self, w, b):
        return torch.stack([w[b][k] for k in range(self.K)], dim=1)      # (M, K)

    def _amplitudes(self, w):
        """Amp[g, b, k] = h_{b,g}^H w_{b,k}."""
        return torch.stack([self.Hs[b] @ self._Wc(w, b) for b in range(self.B)], dim=1)

    def _desired_total(self, w):
        A = self._amplitudes(w)                                           # (KT, B, K)
        KT = self.B * self.K
        g = torch.arange(KT, device=device)
        des = A[g, g // self.K, g % self.K]
        tot = (torch.abs(A) ** 2).sum(dim=(1, 2)) + self.sigma2
        return des, tot

    def compute_sinr(self, w):
        des, tot = self._desired_total(w)
        p = torch.abs(des) ** 2
        return p / (tot - p)

    def compute_sum_rate(self, w, alpha=None):
        sinr = self.compute_sinr(w)
        if alpha is None:
            return float(torch.sum(torch.log2(1 + sinr)))
        alpha = torch.as_tensor(alpha, device=device, dtype=torch.float64)
        return float(torch.sum(alpha * torch.log2(1 + sinr)))

    def wmmse_update(self, w):
        """MMSE receivers u_g and MSE weights v_g = 1/e_g at w (dicts keyed by g)."""
        des, tot = self._desired_total(w)
        u_t = des / tot
        e = torch.clamp(1.0 - torch.abs(des) ** 2 / tot, min=1e-10)
        v_t = 1.0 / e
        KT = self.B * self.K
        return {g: u_t[g] for g in range(KT)}, {g: v_t[g] for g in range(KT)}

    def _uhat_com_nat(self, wx, u, v, alpha):
        """WMMSE minorizer of sum_g alpha_g ln(1 + SINR_g), auxiliaries frozen."""
        KT = self.B * self.K
        A = self._amplitudes(wx)
        g = torch.arange(KT, device=device)
        des = A[g, g // self.K, g % self.K]
        tot = (torch.abs(A) ** 2).sum(dim=(1, 2)) + self.sigma2
        ut = torch.stack([u[i] for i in range(KT)])
        vt = torch.stack([v[i] for i in range(KT)]).real
        al = torch.as_tensor(alpha, device=device, dtype=torch.float64)
        e = (torch.abs(ut) ** 2 * tot - 2 * (ut.conj() * des).real + 1).real
        return float(torch.sum(al * (torch.log(vt) - vt * e + 1.0)))

    # ------------------------------------------------------ closed-form update
    def _prep_update(self, w, u, v, alpha, q_grad):
        """Eigendecomposition of S_b = sum_g alpha_g v_g |u_g|^2 h_{b,g} h_{b,g}^H
        and the right-hand sides of the closed-form update in that eigenbasis.

        Phi_b = c_com S_b + (rho + mu) I shares S_b's eigenvectors for every
        (c_com, rho, mu), so one eigendecomposition per BS serves the whole
        bisection and every backtracking trial."""
        KT = self.B * self.K
        al = torch.as_tensor(alpha, device=device, dtype=torch.float64)
        ut = torch.stack([u[g] for g in range(KT)])
        vt = torch.stack([v[g] for g in range(KT)]).real
        cg = al * vt * torch.abs(ut) ** 2                                  # (KT,)
        prep = {}
        for b in range(self.B):
            Hh = self.Hs[b]                                               # rows h^H
            S = (Hh.conj().T * cg[None, :]) @ Hh                          # sum_g cg h h^H
            S = 0.5 * (S + S.conj().T)
            lam, U = torch.linalg.eigh(S)
            lam = lam.real.clamp_min(0.0)
            gidx = torch.arange(b * self.K, (b + 1) * self.K, device=device)
            # r_{b,k} = alpha_g v_g u_g h_{b,g}  (u_g NOT conjugated: d/dw^* of
            # -v_g e_g(w, u_g) is v_g u_g h - v_g |u_g|^2 h h^H w)
            r = Hh[gidx].conj().T * (al[gidx] * vt[gidx] * ut[gidx])[None, :]
            q = torch.stack([q_grad[b][k] for k in range(self.K)], dim=1)
            wt = self._Wc(w, b)
            Uh = U.conj().T
            prep[b] = dict(lam=lam, U=U, rt=Uh @ r, qt=Uh @ q, wt=Uh @ wt)
        return prep

    def _bf_update_fast(self, prep, c_com, c_sen, rho, n_bisect=200):
        """Closed-form update with mu_b by bisection on the per-BS power.

        [c_com S_b + (rho + mu_b) I] w_{b,k} = c_com r_{b,k} + c_sen q_{b,k} + rho w_{b,k}^t.
        The power is strictly decreasing in mu_b and tends to 0, so an expanding
        bracket always terminates; mu_b = 0 when the budget is already met.
        """
        w_new = {}
        self._last_mu = {}
        for b in range(self.B):
            d = prep[b]
            rhs = c_com * d["rt"] + c_sen * d["qt"] + rho * d["wt"]       # (M, K)
            base = (c_com * d["lam"] + rho).detach().cpu().numpy()
            num = (torch.abs(rhs) ** 2).sum(dim=1).detach().cpu().numpy()

            def power(mu):
                with np.errstate(divide="ignore", invalid="ignore"):
                    return float(np.sum(num / (base + mu) ** 2))

            if power(0.0) <= self.P and np.all(base > 0):
                mu = 0.0
            else:
                lo, hi = 0.0, 1.0
                while power(hi) > self.P:
                    lo, hi = hi, hi * 4.0
                for _ in range(n_bisect):
                    mid = 0.5 * (lo + hi)
                    if power(mid) > self.P:
                        lo = mid
                    else:
                        hi = mid
                    if hi - lo <= 1e-13 * max(1.0, hi):
                        break
                mu = hi
            self._last_mu[b] = mu
            scale = 1.0 / (torch.tensor(base, device=device) + mu)
            Wb = d["U"] @ (rhs * scale[:, None])
            w_new[b] = {k: Wb[:, k].contiguous() for k in range(self.K)}
        return w_new

    def _bf_update(self, w, u, v, alpha, c_com, c_sen, rho, q_grad):
        return self._bf_update_fast(self._prep_update(w, u, v, alpha, q_grad),
                                    c_com, c_sen, rho)

    # --------------------------------------------------------- initialization
    def init_beamformers(self):
        """MRT: w_{b,k} = sqrt(P_b / K_b) h_{b,k} / ||h_{b,k}||."""
        w = {}
        for b in range(self.B):
            w[b] = {}
            for k in range(self.K):
                h = self.h[b][b * self.K + k]
                w[b][k] = (self.P / self.K) ** 0.5 * h / torch.linalg.norm(h)
        return w

    def random_beamformers(self, rng):
        w = {}
        for b in range(self.B):
            w[b] = {}
            for k in range(self.K):
                z = (rng.standard_normal(self.M) + 1j * rng.standard_normal(self.M))
                w[b][k] = torch.tensor(z / np.sqrt(2), device=device, dtype=cdtype)
            nrm = torch.sqrt(sum(torch.sum(torch.abs(w[b][k]) ** 2) for k in range(self.K)))
            for k in range(self.K):
                w[b][k] = w[b][k] * (self.P ** 0.5) / nrm
        return w

    # ------------------------------------------------------------ Algorithm 1
    def proximal_sca_wmmse(self, eta=0.5, alpha=None, max_iter=None, rho=None,
                           verbose=False, mode="both", max_backtrack=60,
                           w_init=None, metric="logdet", which="full",
                           terms=None, record_time=False):
        """Algorithm 1.  Returns (w, history).

        mode / which / terms select the sensing objective that is designed
        against (and whose gradient is used): mode in {'both','mono','bi'},
        which in {'full','rx'}, terms = expected-FIM hypothesis terms or None
        for the nominal geometry.  history['sens_utility'] reports that same
        objective; evaluate other metrics with compute_fim afterwards.
        """
        import time as _time
        KT = self.B * self.K
        alpha = torch.ones(KT, device=device) if alpha is None else \
            torch.as_tensor(alpha, device=device, dtype=torch.float64)
        max_iter = self.max_iter if max_iter is None else max_iter
        rho = self.rho if rho is None else rho
        terms = self.design_terms if terms is None else terms
        sens = (lambda ww: self.sensing_utility(ww, mode=mode, which=which, terms=terms)) \
            if metric == "logdet" else \
            (lambda ww: self.sensing_utility_aopt(ww, mode=mode, which=which, terms=terms))
        gradf = self.sensing_gradient if metric == "logdet" else self.sensing_gradient_aopt

        w = self.init_beamformers() if w_init is None else \
            {b: {k: w_init[b][k].clone() for k in w_init[b]} for b in w_init}
        hist = {"objective": [], "comm_utility": [], "sens_utility": [], "rho": [],
                "n_trials": 0, "n_backtrack": 0, "stalled": False, "converged": False,
                "t_total": 0.0, "t_test": 0.0}
        t_start = _time.perf_counter()
        u_sen, J = sens(w)
        for it in range(max_iter):
            u, v = self.wmmse_update(w)
            J_inv = torch.linalg.inv(J)
            q_grad = gradf(w, J_inv, mode=mode, which=which, terms=terms)
            prep = self._prep_update(w, u, v, alpha, q_grad)
            accepted = False
            for _bt in range(max_backtrack):
                w_new = self._bf_update_fast(prep, eta * _LOG2E, 1.0 - eta, rho)
                hist["n_trials"] += 1
                t0 = _time.perf_counter()
                u_com_new = self.compute_sum_rate(w_new, alpha)
                u_sen_new, J_new = sens(w_new)
                obj_new = eta * u_com_new + (1 - eta) * u_sen_new
                # Acceptance test f(w+) >= g(w+; w^t, rho)  (eq. backtrack_test)
                d_re, d_sq = 0.0, 0.0
                for b in range(self.B):
                    for k in range(self.K):
                        dk = w_new[b][k] - w[b][k]
                        d_re += 2.0 * float(torch.real(torch.vdot(q_grad[b][k], dk)))
                        d_sq += float(torch.sum(torch.abs(dk) ** 2))
                g_new = (eta * _LOG2E * self._uhat_com_nat(w_new, u, v, alpha)
                         + (1 - eta) * (u_sen + d_re) - rho * d_sq)
                hist["t_test"] += _time.perf_counter() - t0
                if obj_new >= g_new - 1e-10 * max(1.0, abs(g_new)):
                    accepted = True
                    break
                rho *= 2.0
                hist["n_backtrack"] += 1
            if not accepted:
                hist["stalled"] = True
                break
            obj_prev = hist["objective"][-1] if hist["objective"] else None
            w, J, u_sen = w_new, J_new, u_sen_new
            hist["objective"].append(obj_new)
            hist["comm_utility"].append(u_com_new)
            hist["sens_utility"].append(u_sen_new)
            hist["rho"].append(rho)
            if verbose and (it < 3 or it % 10 == 0):
                print(f"  iter {it:3d}: f={obj_new:.6f} rho={rho:.4g}")
            if obj_prev is not None and \
                    abs(obj_new - obj_prev) <= self.tol * max(1.0, abs(obj_prev)):
                hist["converged"] = True
                break
        hist["t_total"] = _time.perf_counter() - t_start
        hist["rho_final"] = rho
        hist["n_iter"] = len(hist["objective"])
        if not hist["objective"]:            # stalled at the first iteration
            r0 = self.compute_sum_rate(w, alpha)
            hist["objective"].append(eta * r0 + (1 - eta) * u_sen)
            hist["comm_utility"].append(r0)
            hist["sens_utility"].append(u_sen)
            hist["rho"].append(rho)
        return w, hist

    def comm_only_wmmse(self, alpha=None, max_iter=None, verbose=False):
        return self.proximal_sca_wmmse(eta=1.0, alpha=alpha, max_iter=max_iter,
                                       verbose=verbose)

    def sensing_only(self, max_iter=None, verbose=False):
        return self.proximal_sca_wmmse(eta=0.0, max_iter=max_iter, verbose=verbose)

    # ------------------------------------------------------------- helpers
    def metrics(self, w, terms=None):
        """Rate and sensing figures of one design under the three FIMs."""
        out = {"rate": self.compute_sum_rate(w)}
        for tag, which in (("J", "full"), ("Jeq", "eq"), ("Jrx", "rx")):
            J = self.compute_fim(w, which=which, terms=terms)
            out["U_" + tag] = float(torch.logdet(J))
            if tag != "Jrx":
                _, rmse = self.compute_crb(J)
                out["rmse_" + tag] = np.array(rmse)
        return out

    def power(self, w):
        return np.array([float(sum(torch.sum(torch.abs(w[b][k]) ** 2) for k in w[b]))
                         for b in range(self.B)])

    def fim_terms_numpy(self, terms=None):
        """Bilinear terms as numpy dicts (b, q, c, Psi, GtG) for the convex programs.

        Each term is c * tr(Psi R_{x,b}) * GtG in block q, Psi = u u^H rank one."""
        terms = self.terms if terms is None else terms
        out = []
        for b, t in terms.items():
            U = t["U"].detach().cpu().numpy()
            for i in range(U.shape[1]):
                out.append(dict(b=b, q=int(t["blk"][i]), c=float(t["coef"][i]),
                                Psi=np.outer(U[:, i], U[:, i].conj()),
                                GtG=t["E"][i].detach().cpu().numpy(),
                                rx=bool(t["rx"][i]), mono=bool(t["mono"][i])))
        return out
