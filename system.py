"""RIS-assisted downlink: channels, 2-bit phases, WMMSE precoder, AO and exhaustive search."""
import itertools

import numpy as np
from numba import njit, prange

M, K, N = 2, 2, 4                                   # BS antennas, users, RIS elements
PHASES = np.array([1, 1j, -1, -1j])                 # exp(j*theta), theta in {0, pi/2, pi, 3pi/2}
CONFIGS = np.array(list(itertools.product(range(4), repeat=N)))     # all 256 phase-index vectors

# Path loss C0*(d/D0)^(-alpha) with C0 = -30 dB and D0 = 1 m
D_BS_RIS, D_RIS_USER = 51.0, 10.0                   # m
USER_ANGLES = np.deg2rad([30.0, -30.0])             # seen from the RIS, from the BS-RIS axis
ALPHA_RIS, ALPHA_DIRECT = 2.8, 3.5
RICIAN_DB, BLOCKAGE_DB, NOISE_DBM = 3.0, 48.0, -80.0

# The average random-phase RIS-path gain is -129.79 dB per BS antenna, so 10 dB SNR needs 59.79 dBm.
SNR_DB = np.arange(-10.0, 31.0, 5.0)
P_TX = 10 ** ((SNR_DB + 49.79 - 30) / 10)           # W

SEED = 2026
TRAINING, VALIDATION, TEST = 0, 1, 2                # independent random streams


def rng_stream(*key):
    return np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=key))


# ---------------- channels ----------------
def path_gain(d, alpha):
    return 1e-3 * d ** (-alpha)


def steering(n, sin_angle):
    """Half-wavelength uniform linear array."""
    return np.exp(1j * np.pi * np.arange(n) * sin_angle)


def cn(rng, *shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def draw_channels(rng, n):
    """n channel draws, scaled so that the noise power is 1.

    H_br (n,N,M): BS to RIS, h_ru (n,K,N): RIS to users, h_d (n,K,M): direct link.
    """
    kappa = 10 ** (RICIAN_DB / 10)
    los, nlos = np.sqrt(kappa / (kappa + 1)), np.sqrt(1 / (kappa + 1))
    noise = 10 ** ((NOISE_DBM - 30) / 10)
    user_pos = D_RIS_USER * np.stack([np.cos(USER_ANGLES), np.sin(USER_ANGLES)], 1) + [D_BS_RIS, 0]
    d_direct = np.linalg.norm(user_pos, axis=1)

    # The RIS faces the BS, so the line-of-sight part of H_br is all ones.
    H_br = np.sqrt(path_gain(D_BS_RIS, ALPHA_RIS) / noise) * (los + nlos * cn(rng, n, N, M))
    h_ru = np.stack([np.sqrt(path_gain(D_RIS_USER, ALPHA_RIS))
                     * (los * steering(N, np.sin(a)) + nlos * cn(rng, n, N)) for a in USER_ANGLES], 1)
    g_d = path_gain(d_direct, ALPHA_DIRECT) / 10 ** (BLOCKAGE_DB / 10) / noise
    h_d = np.stack([np.sqrt(g) * cn(rng, n, M) for g in g_d], 1)
    return H_br, h_ru, h_d


def effective_channel(ch, psi):
    """Rows h_d^H + h_ru^H Psi H_br, shape (n,K,M). psi (n,N) holds one phase-index vector per draw."""
    H_br, h_ru, h_d = ch
    return (h_ru.conj() * PHASES[psi][:, None, :]) @ H_br + h_d


# ---------------- WMMSE precoder (Shi et al., 2011) ----------------
@njit
def sum_rate(H, W):
    p = np.abs(H @ W) ** 2
    s = np.diag(p)
    return np.log2(1 + s / (p.sum(axis=1) - s + 1)).sum()


@njit
def tx_power(q, lam, mu):
    total = 0.0
    for i in range(len(q)):
        total += q[i] / max(lam[i] + mu, 1e-150) ** 2
    return total


@njit
def wmmse_single(H, W, P, tol=1e-5, max_iter=2000):
    Hh = np.ascontiguousarray(H.conj().T)
    rate = sum_rate(H, W)
    for _ in range(max_iter):
        HW = H @ W
        d = np.diag(HW)
        total = (np.abs(HW) ** 2).sum(axis=1) + 1
        u = d / total                                   # MMSE receiver (conjugate)
        v = 1 / (1 - np.abs(d) ** 2 / total)            # MSE weight
        lam, U = np.linalg.eigh((Hh * (v * np.abs(u) ** 2)) @ H)
        lam = np.maximum(lam, 0)
        U = np.ascontiguousarray(U)
        Q = np.ascontiguousarray(U.conj().T) @ (Hh * (v * u))
        q = (np.abs(Q) ** 2).sum(axis=1)

        # Bisection on the multiplier of the power constraint
        mu = 0.0
        if tx_power(q, lam, 0.0) > P:
            lo, mu = 0.0, np.sqrt(q.sum() / P)
            for _ in range(80):
                mid = (lo + mu) / 2
                if tx_power(q, lam, mid) > P:
                    lo = mid
                else:
                    mu = mid
        W = U @ (Q / np.maximum(lam + mu, 1e-150).reshape(-1, 1))
        last, rate = rate, sum_rate(H, W)
        if abs(rate - last) <= tol * last:
            break
    return W, rate


@njit(parallel=True)
def wmmse(H, P):
    """Precoders W (n,M,K) and sum rates (n,) for effective channels H (n,K,M) and powers P (n,)."""
    n, K, M = H.shape
    W, rate = np.empty((n, M, K), np.complex128), np.empty(n)
    for i in prange(n):
        # Start from the better of maximum ratio transmission and zero forcing, with equal power.
        mrt, zf = H[i].conj().T.copy(), np.ascontiguousarray(np.linalg.inv(H[i]))
        for k in range(K):
            mrt[:, k] *= np.sqrt(P[i] / K / (np.abs(mrt[:, k]) ** 2).sum())
            zf[:, k] *= np.sqrt(P[i] / K / (np.abs(zf[:, k]) ** 2).sum())
        W0 = zf if sum_rate(H[i], zf) > sum_rate(H[i], mrt) else mrt
        W[i], rate[i] = wmmse_single(H[i], W0, P[i])
    return W, rate


def rate_of(ch, psi, P):
    """Sum rate of one RIS configuration per draw, with the WMMSE precoder."""
    return wmmse(effective_channel(ch, psi), np.broadcast_to(P, len(psi)).copy())[1]


# ---------------- search over the RIS configuration ----------------
def exhaustive(ch, P):
    """Best sum rate over all 256 configurations (the bound)."""
    n = len(ch[0])
    best = np.zeros(n)
    for psi in CONFIGS:
        best = np.maximum(best, rate_of(ch, np.tile(psi, (n, 1)), P))
    return best


def alternating_optimization(ch, P, max_sweeps=20):
    """Element-wise AO from all-zero phases. Stops after a sweep with no gain."""
    n = len(ch[0])
    psi = np.zeros((n, N), int)
    best = rate_of(ch, psi, P)
    for _ in range(max_sweeps):
        gain = False
        for e in range(N):
            trial = np.repeat(psi[None], 4, 0)
            trial[:, :, e] = np.arange(4)[:, None]
            rates = np.stack([rate_of(ch, t, P) for t in trial])
            q = rates.argmax(0)
            better = rates.max(0) > best
            psi[better, e] = q[better]
            best = np.maximum(best, rates.max(0))
            gain |= better.any()
        if not gain:
            break
    return best
