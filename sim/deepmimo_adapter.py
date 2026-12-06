"""
deepmimo_adapter.py -- Bridge the DeepMIMO O1_28 ray-traced scenario to the
simulator's  h[b][g]  channel format expected by ISACSystem (run_gpu.py).

Usage
-----
Called from run_mc.py with a Monte-Carlo seed.  Returns a dict
    h[b][g]  = complex ndarray (M,)
matching the synthetic generator's output shape, but with ray-traced
channels from DeepMIMO O1 at 28 GHz.

Design
------
  - Two BSs: TX_1 at (235.5, 389.5) and TX_11 at (235.5, 851.5), ISD ~ 462 m
    along the same Orbison Avenue corridor.
  - User grid: RX set 0 along the avenue (x in [242, 278], y in [297, 847]).
  - 4 users per cell selected from two latitude bands (near each BS).
  - Each MC seed corresponds to a different random choice of 4 users per cell.
  - Antenna array: M = 16-element ULA (matches paper default).
"""

from __future__ import annotations

import os
from typing import Dict, Tuple, Optional

import numpy as np

# Lazy import so the rest of the simulator runs without DeepMIMO installed.
def _dm_import():
    import deepmimo as dm  # noqa
    from deepmimo.datasets.load import load as _load
    dm.load = _load  # expose at top level
    return dm


# --------------------------------------------------------------------------
# Scenario configuration
# --------------------------------------------------------------------------

SCENARIO = "o1_28"

# Map cell index b -> (tx_set_id, tx_idx_within_set) in DeepMIMO O1.
# txrx_set_5 = TX_1,  txrx_set_12 = TX_11.  (See params.json mapping.)
BS_TX_SETS: Tuple[Tuple[int, int], ...] = ((5, 0), (12, 0))


# User-selection bands along Orbison Ave (RX set 0, which has x in [242, 278]).
# "Near TX_1"  : y in [320, 470]
# "Near TX_11" : y in [770, 920]
USER_BAND_Y = ((320.0, 470.0), (770.0, 920.0))
USER_RX_SET = 0  # RX grid running along the avenue


_SCENARIO_CACHE: Optional[Dict] = None


def _load_scenario(M: int, max_paths: int = 10):
    """Load and cache the DeepMIMO scenario for BS_TX_SETS (both TXs)."""
    global _SCENARIO_CACHE
    if _SCENARIO_CACHE is not None and _SCENARIO_CACHE["M"] == M:
        return _SCENARIO_CACHE

    dm = _dm_import()

    tx_sets = {tx_id: [tx_i] for tx_id, tx_i in BS_TX_SETS}
    ds = dm.load(SCENARIO, tx_sets=tx_sets, max_paths=max_paths)

    # Filter to RX set 0 (Orbison Ave grid) sub-datasets
    # ds is a MacroDataset with (#TX) * (#RX_sets) entries.
    # For 2 TX and 3 RX_sets, len(ds) = 6.  We pick sub-datasets whose
    # rx_set matches USER_RX_SET.
    sub_by_bs = {}  # sub_by_bs[b] = Dataset for BS b, on RX_set 0
    # Order returned by DeepMIMO: cycle TX then RX.  We infer from tx_pos.
    # Simpler: inspect each sub's tx_pos to find which BS it corresponds to,
    # then pick the one whose rx_pos x-range matches USER_RX_SET.
    for i in range(len(ds)):
        sub = ds[i]
        tx_pos = np.asarray(sub.tx_pos).flatten()
        b_match = None
        for b_idx, (tx_id, _) in enumerate(BS_TX_SETS):
            # Match by TX y coordinate (389.5 for TX_1, 851.5 for TX_11)
            expected_y = {5: 389.5, 12: 851.5}[tx_id]
            if abs(tx_pos[1] - expected_y) < 1.0:
                b_match = b_idx
                break
        if b_match is None:
            continue
        rx_xs = np.asarray(sub.rx_pos)[:, 0]
        # RX set 0 has x in [242, 278]; RX set 1 and 2 are different
        if rx_xs.min() < 240 or rx_xs.max() > 290:
            continue
        if b_match not in sub_by_bs:
            sub_by_bs[b_match] = sub

    if len(sub_by_bs) != len(BS_TX_SETS):
        raise RuntimeError(
            f"Could not locate RX set 0 sub-datasets for all BSs. "
            f"Found only: {list(sub_by_bs.keys())}"
        )

    # Compute channels at the requested antenna count for each sub
    ch_params = dm.ChannelParameters()
    ch_params.num_paths = max_paths
    ch_params.bs_antenna["shape"] = [M, 1]
    ch_params.ue_antenna["shape"] = [1, 1]
    ch_params.freq_domain = False  # time-domain impulse responses

    # Compute channels separately for each sub.  We do this once; then
    # slice per-user indices per seed (much cheaper than reloading).
    channels_per_bs = {}
    paths_per_bs = {}
    delays_per_bs = {}
    rx_pos_per_bs = {}
    for b, sub in sub_by_bs.items():
        # Restrict to a narrow latitude band that contains the users we care
        # about (union of the two USER_BAND_Y windows).
        rxp = np.asarray(sub.rx_pos)
        band_union = (
            ((rxp[:, 1] >= USER_BAND_Y[0][0]) & (rxp[:, 1] <= USER_BAND_Y[0][1])) |
            ((rxp[:, 1] >= USER_BAND_Y[1][0]) & (rxp[:, 1] <= USER_BAND_Y[1][1]))
        )
        keep_idxs = np.where(band_union)[0]
        # Trim: this is much faster than computing channels for 500k users
        sub_trimmed = sub.trim(idxs=keep_idxs)
        sub_trimmed.compute_channels(ch_params)
        ch = np.asarray(sub_trimmed.channel)
        # DeepMIMO v4 channel layout: (N_users, n_rx_ant, n_tx_ant, n_paths).
        # Our n_rx_ant = 1, so squeeze axis 1.  The per-path components and
        # delays are kept so that the frequency response
        #     H(f) = sum_l h^(l) exp(-j 2 pi f tau_l)
        # can be evaluated at any baseband offset f; the narrowband channel is
        # its value at f = 0 (coherent tap summation).
        if ch.ndim == 4:
            ch = ch.squeeze(1)             # (N_ue, M, N_paths)
        paths = np.nan_to_num(ch.astype(np.complex128))
        tau = np.nan_to_num(np.asarray(sub_trimmed.delay, dtype=np.float64))
        paths_per_bs[b] = paths
        delays_per_bs[b] = tau[:, :paths.shape[-1]]
        channels_per_bs[b] = paths.sum(axis=-1)       # (N_ue, M) narrowband, f = 0
        rx_pos_per_bs[b] = np.asarray(sub_trimmed.rx_pos)

    _SCENARIO_CACHE = {
        "M": M,
        "channels_per_bs": channels_per_bs,
        "paths_per_bs": paths_per_bs,
        "delays_per_bs": delays_per_bs,
        "rx_pos_per_bs": rx_pos_per_bs,
        "bs_pos": np.array([[235.5, 389.5, 6.0], [235.5, 851.5, 6.0]]),
    }
    return _SCENARIO_CACHE


def get_deepmimo_channels(seed: int, M: int = 16, K_per_cell: int = 4,
                          freqs: Optional[np.ndarray] = None,
                          ) -> Dict[int, Dict[int, np.ndarray]]:
    """Return  h[b][g]  for a given MC seed using DeepMIMO O1_28.

    g is the global user index = b * K_per_cell + k for k in local cell.
    The channel h[b][g] is the M-vector from BS b to global user g (needed
    for cross-cell interference).
    """
    scen = _load_scenario(M)
    rng = np.random.default_rng(seed)

    # For each cell, pick K_per_cell users in the band near that cell
    chosen_users = {}  # chosen_users[b] = list of user indices (into scen rx_pos_per_bs[b])
    rx_pos = {}
    for b in range(len(BS_TX_SETS)):
        rxp = scen["rx_pos_per_bs"][b]
        # y band for THIS cell
        y_lo, y_hi = USER_BAND_Y[b]
        mask = (rxp[:, 1] >= y_lo) & (rxp[:, 1] <= y_hi)
        cand = np.where(mask)[0]
        if len(cand) < K_per_cell:
            raise RuntimeError(f"Only {len(cand)} candidate users in band for BS {b}")
        chosen = rng.choice(cand, size=K_per_cell, replace=False)
        chosen_users[b] = chosen
        rx_pos[b] = rxp[chosen]

    # Now compute h[b][g] for every (b, g).  The channel from BS b to user g
    # is the row of the matrix channels_per_bs[b] at the row index of user g's
    # local position (for the cell that g belongs to), re-used across BSs.
    # Cross-cell interference: h[b_other][g_user_in_cell_b] = the entry in
    # channels_per_bs[b_other] at user g's position (which must be present in
    # b_other's rx_pos_per_bs as well -- same grid is shared across TXs).
    # Since all TXs share the SAME RX grid (just computed separately), we can
    # directly look up the same user position in each TX's channel matrix.

    # Build a position-to-idx lookup per BS
    pos_to_idx = {}
    for b in range(len(BS_TX_SETS)):
        rxp = scen["rx_pos_per_bs"][b]
        pos_to_idx[b] = {tuple(np.round(rxp[i, :2], 2)): i
                         for i in range(rxp.shape[0])}

    h = {}
    K = K_per_cell
    for b in range(len(BS_TX_SETS)):
        h[b] = {}
        for g in range(len(BS_TX_SETS) * K):
            b_owner = g // K
            k_loc = g % K
            global_pos = tuple(np.round(rx_pos[b_owner][k_loc, :2], 2))
            # Find this position in BS b's table
            idx_b = pos_to_idx[b].get(global_pos, None)
            if idx_b is None:
                # Fallback: nearest neighbour
                rxp_b = scen["rx_pos_per_bs"][b]
                d = np.linalg.norm(rxp_b[:, :2] - np.array(global_pos), axis=1)
                idx_b = int(np.argmin(d))
            if freqs is None:
                h[b][g] = scen["channels_per_bs"][b][idx_b].astype(np.complex128)
            else:
                # (N_f, M): sum over paths of h^(l) exp(-j 2 pi f tau_l)
                ph = np.exp(-2j * np.pi * np.outer(freqs, scen["delays_per_bs"][b][idx_b]))
                h[b][g] = ph @ scen["paths_per_bs"][b][idx_b].T

    return h, rx_pos


def get_deepmimo_bs_positions() -> np.ndarray:
    return np.array([[235.5, 389.5, 6.0], [235.5, 851.5, 6.0]])


if __name__ == "__main__":
    # Quick test
    h, rx_pos = get_deepmimo_channels(seed=0, M=16, K_per_cell=4)
    print("Loaded DeepMIMO channels:")
    for b in h:
        for g in h[b]:
            hh = h[b][g]
            print(f"  h[{b}][{g}]: shape={hh.shape}, norm={np.linalg.norm(hh):.4e}")
    print("User positions per cell:")
    for b, p in rx_pos.items():
        print(f"  BS {b}: {p[:, :2]}")
