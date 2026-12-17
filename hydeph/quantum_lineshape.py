"""Quantum generating-function lineshape evaluator, spectral smearing, and PL helpers."""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np

# Module-level physical constants and parameters
HBAR_EV_FS = 0.6582119514             # reduced Planck constant in eV*fs
KB_EV_K = 8.617333262e-5              # Boltzmann constant in eV/K
KB_MEV_K = 8.617333262e-2             # Boltzmann constant in meV/K
MODE_COUPLING_PREFACTOR = 0.1196127   # Prefactor: THz^2*A^2 to meV (meV^-1 amu^-1 A^-2)
DEFAULT_THERMALIZATION_STEPS = 300    # MD thermalization steps
FFT_TIME_POINTS = 8193                # Baseline time grid points for Hermitian FFT
FFT_N = 131072                        # Baseline zero-pad FFT size

# Canonical deduplicated color cycle for temperature plots
_COLOR_CYCLE = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#8c564b", "#e377c2"]


def compute_lineshape_fwhm(energies_meV: np.ndarray, intensities: np.ndarray) -> float:
    """Computes full width at half maximum (meV) with linear interpolation at half-height crossings."""
    eg = np.asarray(energies_meV, dtype=float)
    a = np.asarray(intensities, dtype=float)
    if len(eg) <= 1 or len(a) != len(eg):
        return 0.0
    max_val = float(np.max(a))
    if max_val <= 0.0:
        return 0.0

    pk_idx = int(np.argmax(a))
    half_max = 0.5 * max_val

    left_idx = pk_idx
    while left_idx > 0 and a[left_idx - 1] >= half_max:
        left_idx -= 1
    if left_idx > 0 and a[left_idx] > a[left_idx - 1]:
        frac = (half_max - a[left_idx - 1]) / (a[left_idx] - a[left_idx - 1])
        e_left = float(eg[left_idx - 1] + frac * (eg[left_idx] - eg[left_idx - 1]))
    else:
        e_left = float(eg[left_idx])

    right_idx = pk_idx
    while right_idx < len(a) - 1 and a[right_idx + 1] >= half_max:
        right_idx += 1
    if right_idx < len(a) - 1 and a[right_idx] > a[right_idx + 1]:
        frac = (a[right_idx] - half_max) / (a[right_idx] - a[right_idx + 1])
        e_right = float(eg[right_idx] + frac * (eg[right_idx + 1] - eg[right_idx]))
    else:
        e_right = float(eg[right_idx])

    return max(0.0, float(e_right - e_left))


def compute_quantum_lineshape(
    hw_grid_meV: np.ndarray,
    s_cont_per_eV: np.ndarray,
    temp_k: float,
    dephasing_gamma_meV: float = 1.0,
    time_window_tau_fs: Optional[float] = None,
    e_min_meV: Optional[float] = None,
    e_max_meV: Optional[float] = None,
    n_e: int = 1500,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes normalized emission lineshape A(E - E_ZPL, T) via the Hermitian time-domain generating function."""
    hw_grid_meV = np.asarray(hw_grid_meV, dtype=float)
    s_cont_per_eV = np.asarray(s_cont_per_eV, dtype=float)
    mask = (hw_grid_meV > 0.1) & (s_cont_per_eV > 0.0)
    hw = hw_grid_meV[mask]
    s_val = s_cont_per_eV[mask] / 1000.0
    dhw = float(hw_grid_meV[1] - hw_grid_meV[0]) if len(hw_grid_meV) > 1 else 1.0

    if e_min_meV is None or e_max_meV is None:
        total_s = float(np.sum(s_val * dhw))
        mean_hw = float(np.sum(hw * s_val * dhw) / total_s) if total_s > 0 else 35.0
        erel = total_s * mean_hw
        sigma_fc = np.sqrt(max(1.0, total_s)) * mean_hw
        if e_min_meV is None:
            e_min_meV = -max(250.0, erel + 4.5 * sigma_fc)
        if e_max_meV is None:
            e_max_meV = max(60.0, 2.5 * mean_hw)

    energy_grid = np.linspace(e_min_meV, e_max_meV, n_e)
    if len(hw) == 0:
        return energy_grid, np.zeros_like(energy_grid)

    if temp_k < 0.1:
        n_bose = np.zeros_like(hw)
    else:
        n_bose = 1.0 / (np.exp(np.clip(hw / (KB_MEV_K * temp_k), 1e-9, 500.0)) - 1.0)

    # Scale FFT time window with 1/gamma while guaranteeing Nyquist coverage of [e_min_meV, e_max_meV]
    gamma_eff = max(1e-4, float(dephasing_gamma_meV))
    tau_decay_fs = 1000.0 * HBAR_EV_FS / gamma_eff
    max_t_fs = float(np.clip(max(6000.0, 6.0 * tau_decay_fs), 6000.0, 100000.0))

    max_e_span = max(abs(float(e_min_meV)), abs(float(e_max_meV)), 1500.0)
    dt_nyquist = (np.pi * 1000.0 * HBAR_EV_FS) / (1.5 * max_e_span)
    n_t = max(FFT_TIME_POINTS, int(np.ceil(max_t_fs / max(1e-3, dt_nyquist))) + 1)

    t_pos = np.linspace(0.0, max_t_fs, n_t)
    dt = float(t_pos[1] - t_pos[0])

    w_fs = hw / (1000.0 * HBAR_EV_FS)
    w_re = (s_val * (2.0 * n_bose + 1.0)) * dhw
    w_im = s_val * dhw
    sum_w_re = float(np.sum(w_re))

    # Bound peak temporary array memory (~16 MB) when evaluating G(t) for very fine t grids
    if len(w_fs) * len(t_pos) <= 2_000_000:
        wt = np.outer(w_fs, t_pos)
        g_re = (w_re @ np.cos(wt)) - sum_w_re
        g_im = w_im @ np.sin(wt)
    else:
        chunk_size = max(512, 2_000_000 // max(1, len(w_fs)))
        g_re = np.empty_like(t_pos)
        g_im = np.empty_like(t_pos)
        for s0 in range(0, len(t_pos), chunk_size):
            s1 = min(len(t_pos), s0 + chunk_size)
            wt_c = np.outer(w_fs, t_pos[s0:s1])
            g_re[s0:s1] = (w_re @ np.cos(wt_c)) - sum_w_re
            g_im[s0:s1] = w_im @ np.sin(wt_c)

    gamma_fs_inv = (dephasing_gamma_meV / 1000.0) / HBAR_EV_FS
    if time_window_tau_fs is not None and time_window_tau_fs > 0:
        damping = np.exp(-gamma_fs_inv * t_pos - 0.5 * (t_pos / time_window_tau_fs) ** 2)
    else:
        damping = np.exp(-gamma_fs_inv * t_pos - 0.5 * (t_pos / max_t_fs) ** 2)
    G_pos = np.exp(g_re + 1j * g_im) * damping

    # Zero-padded 1D FFT evaluation of 2 * Re \int_0^T dt G(t) exp(i * w_out * t) with trapezoidal endpoints
    n_fft = max(FFT_N, 1 << int(np.ceil(np.log2(max(2 * n_t, FFT_N)))))
    h_pos = G_pos.copy()
    if len(h_pos) > 1:
        h_pos[0] *= 0.5
        h_pos[-1] *= 0.5
    spec_fft = np.real(np.fft.ifft(h_pos, n=n_fft)) * (2.0 * n_fft * dt / (2.0 * np.pi * HBAR_EV_FS))
    freqs_rad_fs = 2.0 * np.pi * np.fft.fftfreq(n_fft, d=dt)
    order = np.argsort(freqs_rad_fs)
    e_fft_meV = freqs_rad_fs[order] * (1000.0 * HBAR_EV_FS)
    spec_sorted = spec_fft[order]

    a_unnorm = np.interp(energy_grid, e_fft_meV, spec_sorted, left=0.0, right=0.0)
    a_unnorm = np.maximum(0.0, a_unnorm)

    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    total_area = float(trapz_fn(a_unnorm, energy_grid))
    a_norm = a_unnorm / total_area if total_area > 0 else a_unnorm
    return energy_grid, a_norm


def compute_photoluminescence_spectrum(
    e_rel_meV: np.ndarray,
    a_norm: np.ndarray,
    e_zpl_eV: float,
) -> Tuple[np.ndarray, np.ndarray]:
    r"""Computes normalized photoluminescence spectrum I_PL(hbar omega) \propto (hbar omega)^3 * A(hbar omega - E_ZPL)."""
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    photon_energy_eV = e_zpl_eV + (np.asarray(e_rel_meV, dtype=float) / 1000.0)
    mask = photon_energy_eV > 0.0
    i_pl = np.zeros_like(photon_energy_eV)
    if np.any(mask):
        i_pl[mask] = (photon_energy_eV[mask] ** 3) * a_norm[mask]
        area = float(trapz_fn(i_pl, photon_energy_eV))
        if area > 0:
            i_pl = i_pl / area
    return photon_energy_eV, i_pl


def _wigner_seitz_radius(cell: object) -> float:
    """Returns the inscribed Wigner-Seitz sphere radius 0.5 * min_{n!=0} ||n @ cell||."""
    cell_arr = np.asarray(cell, dtype=float)
    if cell_arr.shape != (3, 3):
        return float("inf")
    combos = np.array(
        [
            [i, j, k]
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            for k in (-1, 0, 1)
            if (i, j, k) != (0, 0, 0)
        ],
        dtype=float,
    )
    norms = np.linalg.norm(combos @ cell_arr, axis=1)
    pos_norms = norms[norms > 1e-8]
    return 0.5 * float(np.min(pos_norms)) if len(pos_norms) > 0 else float("inf")


def _smear_harmonic_spectral_density(
    hw_grid: np.ndarray,
    hw_modes: np.ndarray,
    sk_modes: np.ndarray,
    sigma_smear: float,
    variable_dispersion: bool = False,
) -> np.ndarray:
    """Broadens discrete Huang-Rhys sticks S_k using constant or linear frequency-dependent sigma."""
    if len(hw_modes) == 0:
        return np.zeros_like(hw_grid)
    if variable_dispersion:
        max_hw = max(1e-6, float(np.max(hw_modes)))
        sigma_low = float(np.clip(1.8 * sigma_smear, 3.2, 6.0))
        sigma_high = float(np.clip(0.78 * sigma_smear, 1.2, 3.0))
        sigmas: object = sigma_low + (sigma_high - sigma_low) * (np.asarray(hw_modes, dtype=float) / max_hw)
        sigmas = np.asarray(sigmas, dtype=float)[None, :]
    else:
        sigmas = float(sigma_smear)
    diff = (hw_grid[:, None] - hw_modes[None, :]) / sigmas
    gauss = np.exp(-0.5 * (diff ** 2)) / (np.sqrt(2.0 * np.pi) * sigmas)
    return gauss @ sk_modes
