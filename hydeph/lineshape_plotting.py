"""Smart axis scaling and multi-temperature publication plotting for phonon densities and optical lineshapes."""

from __future__ import annotations

import os
import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import ToolkitConfig
from .quantum_lineshape import _COLOR_CYCLE

logger = logging.getLogger(__name__)


def get_smart_phonon_limits(
    config: ToolkitConfig,
    hw_grid: np.ndarray,
    s_norm: Optional[np.ndarray],
    anharmonic_dict: Optional[Dict[float, Any]] = None,
    s_0k_max: Optional[float] = None,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Determines optimal [x_min, x_max] and [y_min, y_max] for phonon density plots."""
    user_xmin = getattr(config, "phonon_hw_min", None)
    user_xmax = getattr(config, "phonon_hw_max", None)
    user_ymin = getattr(config, "phonon_y_min", None)
    user_ymax = getattr(config, "phonon_y_max", None)

    peak_y = float(np.max(s_norm)) if (s_norm is not None and len(s_norm) > 0 and np.max(s_norm) > 0) else 1.0
    active = hw_grid[s_norm >= 0.008] if s_norm is not None else np.array([])

    if anharmonic_dict:
        ref_max = s_0k_max if (s_0k_max is not None and s_0k_max > 0) else 1.0
        for _t, data in anharmonic_dict.items():
            s_t = data.get("s_anh")
            if s_t is not None and len(s_t) == len(hw_grid):
                dens_t = s_t / ref_max
                peak_y = max(peak_y, float(np.max(dens_t)))
                active = np.concatenate([active, hw_grid[dens_t >= 0.008]])
            vdos = data.get("vdos")
            if vdos is not None and len(vdos) == len(hw_grid):
                dens_v = vdos / np.max(vdos) if np.max(vdos) > 0 else vdos
                peak_y = max(peak_y, float(np.max(dens_v)))
                active = np.concatenate([active, hw_grid[dens_v >= 0.008]])

    if not config.smart_axis_scaling:
        x_min = float(user_xmin) if user_xmin is not None else float(hw_grid[0])
        x_max = float(user_xmax) if user_xmax is not None else float(hw_grid[-1])
        y_min = float(user_ymin) if user_ymin is not None else 0.0
        y_max = float(user_ymax) if user_ymax is not None else max(1.05, 1.05 * peak_y)
        return (x_min, x_max), (y_min, y_max)

    x_min = float(user_xmin) if user_xmin is not None else 0.0
    if user_xmax is not None:
        x_max = float(user_xmax)
    elif len(active) > 0:
        high_val = float(np.max(active))
        pad = max(6.0, high_val * 0.06)
        candidate_max = min(float(hw_grid[-1]), high_val + pad)
        if candidate_max > 100:
            candidate_max = np.ceil(candidate_max / 25.0) * 25.0
        elif candidate_max > 40:
            candidate_max = np.ceil(candidate_max / 10.0) * 10.0
        else:
            candidate_max = np.ceil(candidate_max / 5.0) * 5.0
        x_max = min(float(hw_grid[-1]), float(candidate_max))
    else:
        x_max = float(hw_grid[-1])

    y_min = float(user_ymin) if user_ymin is not None else 0.0
    y_max = float(user_ymax) if user_ymax is not None else max(1.18, peak_y * 1.15)
    return (x_min, x_max), (y_min, y_max)


def get_smart_lineshape_limits(
    config: ToolkitConfig,
    lineshape_dict: Dict[float, Tuple[np.ndarray, np.ndarray]],
    anharmonic_dict: Optional[Dict[float, Any]] = None,
    active_curve_subset: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Determines optimal [e_min, e_max] and [y_min, y_max] for lineshape plots."""
    all_curves = [(eg, an_harm) for _t, (eg, an_harm) in lineshape_dict.items()]
    if anharmonic_dict:
        for _t, data in anharmonic_dict.items():
            if "energies" in data and "lineshape" in data:
                all_curves.append((data["energies"], data["lineshape"]))

    if not all_curves:
        return (-250.0, 50.0), (0.0, 1.0)

    global_max_I = max(float(np.max(a)) for (_, a) in all_curves)
    user_emin = config.lineshape_e_min
    user_emax = config.lineshape_e_max
    user_ymin = config.lineshape_y_min
    user_ymax = config.lineshape_y_max

    if not config.smart_axis_scaling:
        grid_min = min(float(eg[0]) for (eg, _) in all_curves)
        grid_max = max(float(eg[-1]) for (eg, _) in all_curves)
        e_min_final = float(user_emin) if user_emin is not None else grid_min
        e_max_final = float(user_emax) if user_emax is not None else grid_max
        y_min_final = float(user_ymin) if user_ymin is not None else 0.0
        y_max_final = float(user_ymax) if user_ymax is not None else 1.05 * global_max_I
        return (e_min_final, e_max_final), (y_min_final, y_max_final)

    if user_emin is not None and user_emax is not None:
        e_min_final = float(user_emin)
        e_max_final = float(user_emax)
    else:
        curve_scope_x = active_curve_subset if active_curve_subset else all_curves
        active_mins = []
        active_maxs = []
        for eg, a in curve_scope_x:
            peak = float(np.max(a))
            if peak <= 0:
                continue
            mask = a >= 0.02 * peak
            if np.any(mask):
                active_mins.append(float(eg[mask].min()))
                active_maxs.append(float(eg[mask].max()))

        if active_mins and active_maxs:
            raw_min = min(active_mins)
            raw_max = max(active_maxs)
            pad = max(20.0, (raw_max - raw_min) * 0.06)
            smart_min = raw_min - pad
            if abs(smart_min) > 400:
                smart_min = np.floor(smart_min / 50.0) * 50.0
            elif abs(smart_min) > 150:
                smart_min = np.floor(smart_min / 25.0) * 25.0
            else:
                smart_min = np.floor(smart_min / 10.0) * 10.0

            smart_max = max(raw_max + pad * 0.4, 35.0)
            if smart_max > 100:
                smart_max = np.ceil(smart_max / 25.0) * 25.0
            else:
                smart_max = np.ceil(smart_max / 10.0) * 10.0

            grid_min = min(float(eg[0]) for (eg, _) in curve_scope_x)
            grid_max = max(float(eg[-1]) for (eg, _) in curve_scope_x)
            smart_min = max(grid_min, float(smart_min))
            smart_max = min(grid_max, float(smart_max))
        else:
            smart_min, smart_max = -250.0, 50.0

        e_min_final = float(user_emin) if user_emin is not None else smart_min
        e_max_final = float(user_emax) if user_emax is not None else smart_max

    curve_scope = active_curve_subset if active_curve_subset else all_curves
    peak_I = max(float(np.max(a)) for (_, a) in curve_scope)
    if peak_I <= 0:
        peak_I = 1.0
    y_min_final = float(user_ymin) if user_ymin is not None else (-0.015 * peak_I)
    y_max_final = float(user_ymax) if user_ymax is not None else (1.15 * peak_I)
    if y_max_final <= y_min_final:
        y_max_final = y_min_final + 1.0

    return (e_min_final, e_max_final), (y_min_final, y_max_final)


def _add_zpl_secondary_axis(ax2: Any, zpl_energy_eV: Optional[float]) -> None:
    if zpl_energy_eV is not None and zpl_energy_eV > 0:
        try:
            secax = ax2.secondary_xaxis(
                "top",
                functions=(lambda e: zpl_energy_eV + e / 1000.0, lambda hw: (hw - zpl_energy_eV) * 1000.0),
            )
            secax.set_xlabel(r"Absolute Photon Energy $\hbar\omega$ (eV)", fontsize=11)
        except Exception:
            pass


def plot_combined(
    config: ToolkitConfig,
    lineshape_dict: Dict[float, Tuple[np.ndarray, np.ndarray]],
    hw_grid: np.ndarray,
    s_cont: np.ndarray,
    anharmonic_dict: Optional[Dict[float, Any]] = None,
    zpl_energy_eV: Optional[float] = None,
    s_cont_std: Optional[np.ndarray] = None,
    lineshape_std_dict: Optional[Dict[float, np.ndarray]] = None,
) -> None:
    """Plots a combined multi-temperature figure of phonon densities and lineshapes."""
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    show_harmonic = config.show_harmonic_in_anharmonic
    temp_colors = {T: _COLOR_CYCLE[i % len(_COLOR_CYCLE)] for i, T in enumerate(config.temperatures)}

    ax = axs[0]
    s_0k_max = float(np.max(s_cont)) if np.max(s_cont) > 0 else 1.0
    s_norm = s_cont / s_0k_max

    if anharmonic_dict:
        for T in config.temperatures:
            if T in anharmonic_dict:
                col = temp_colors.get(T, "#1f77b4")
                s_t = anharmonic_dict[T].get("s_anh")
                t_str = f"{int(T)} K" if float(T).is_integer() else f"{T} K"
                if s_t is not None:
                    dens = s_t / s_0k_max
                    lbl = f"Thermal $S(\\hbar\\omega)$ ({t_str})"
                else:
                    vdos = anharmonic_dict[T]["vdos"]
                    dens = vdos / np.max(vdos) if np.max(vdos) > 0 else vdos
                    lbl = f"Anharmonic VDOS ({t_str})"
                ax.fill_between(hw_grid, 0, dens, color=col, alpha=0.18, label=lbl)
                ax.plot(hw_grid, dens, color=col, lw=2.0)

        if show_harmonic:
            ax.plot(hw_grid, s_norm, color="black", lw=2.2, linestyle="--", label=r"Harmonic $S(\hbar\omega)$ ($0\ \mathrm{K}$)")
    else:
        ax.fill_between(hw_grid, 0, s_norm, color="#2196F3", alpha=0.25, label=r"Harmonic $S(\hbar\omega)$ ($0\ \mathrm{K}$)")
        ax.plot(hw_grid, s_norm, color="#1976D2", lw=2.2)

    if s_cont_std is not None:
        s_std_norm = s_cont_std / s_0k_max
        ax.fill_between(
            hw_grid,
            np.maximum(0, s_norm - s_std_norm),
            s_norm + s_std_norm,
            color="gray",
            alpha=0.25,
            label=r"Committee $\pm 1\sigma$",
        )

    hw_xlim, hw_ylim = get_smart_phonon_limits(config, hw_grid, s_norm, anharmonic_dict=anharmonic_dict, s_0k_max=s_0k_max)
    ax.set_xlim(hw_xlim)
    ax.set_ylim(hw_ylim)
    ax.set_xlabel(r"Phonon Frequency $\hbar\omega$ (meV)", fontsize=11)
    ax.set_ylabel(r"Normalized Density / Coupling", fontsize=11)
    ax.set_title(r"(a) Electron-Phonon Coupling & Thermal VDOS", loc="left", fontweight="bold", fontsize=12)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, loc="upper right", framealpha=0.9, fontsize=8.8)

    ax2 = axs[1]
    for T in config.temperatures:
        if T not in lineshape_dict:
            continue
        eg, an_harm = lineshape_dict[T]
        col = temp_colors.get(T, "#1f77b4")
        t_str = f"{int(T)} K" if float(T).is_integer() else f"{T} K"

        if anharmonic_dict and T in anharmonic_dict:
            an_anh = anharmonic_dict[T]["lineshape"]
            fwhm = anharmonic_dict[T].get("fwhm_meV", 0.0)
            ax2.plot(eg, an_anh, color=col, lw=2.4, linestyle="-", label=f"Anharmonic {t_str} (FWHM = {fwhm:.1f} meV)")
            ax2.fill_between(eg, 0, an_anh, color=col, alpha=0.10)
            if show_harmonic:
                ax2.plot(eg, an_harm, color=col, lw=1.5, linestyle="--", alpha=0.6, label=f"Harmonic {t_str}")
        else:
            ax2.plot(eg, an_harm, color=col, lw=2.2, label=f"Harmonic {t_str}")
            ax2.fill_between(eg, 0, an_harm, color=col, alpha=0.12)

        if lineshape_std_dict and T in lineshape_std_dict:
            a_std = lineshape_std_dict[T]
            ax2.fill_between(eg, np.maximum(0, an_harm - a_std), an_harm + a_std, color=col, alpha=0.20)

    e_xlim, e_ylim = get_smart_lineshape_limits(config, lineshape_dict, anharmonic_dict=anharmonic_dict)
    ax2.set_xlim(e_xlim)
    if config.lineshape_y_scale.lower() == "log":
        ax2.set_yscale("log")
        ax2.set_ylim(bottom=max(1e-6, e_ylim[1] * 1e-4), top=e_ylim[1] * 1.5)
    else:
        ax2.set_ylim(e_ylim)

    ax2.axvline(0.0, color="gray", linestyle=":", lw=1.2, label=r"ZPL ($E=E_{\mathrm{ZPL}}$)")
    ax2.set_xlabel(r"Energy Relative to ZPL: $E - E_{\mathrm{ZPL}}$ (meV)", fontsize=11)
    ax2.set_ylabel(r"Normalized Emission Intensity", fontsize=11)
    ax2.set_title(r"(b) Multi-Temperature Optical Lineshapes $A(E, T)$", loc="left", fontweight="bold", fontsize=12)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(frameon=True, loc="upper left", framealpha=0.9, fontsize=8.8, ncol=2 if len(lineshape_dict) > 2 else 1)
    _add_zpl_secondary_axis(ax2, zpl_energy_eV)

    plt.tight_layout()
    fig_name = config.anharmonic_figure_name if anharmonic_dict else config.lineshape_figure_name
    out_fig = os.path.join(config.workspace_dir, fig_name)
    plt.savefig(out_fig, dpi=300)
    plt.close(fig)
    logger.info(f"[+] Combined lineshape figure saved: {out_fig} (X-limits: {e_xlim[0]:.1f} to {e_xlim[1]:.1f} meV)")


def plot_individual(
    config: ToolkitConfig,
    lineshape_dict: Dict[float, Tuple[np.ndarray, np.ndarray]],
    hw_grid: np.ndarray,
    s_cont: np.ndarray,
    anharmonic_dict: Optional[Dict[float, Any]] = None,
    zpl_energy_eV: Optional[float] = None,
    s_cont_std: Optional[np.ndarray] = None,
    lineshape_std_dict: Optional[Dict[float, np.ndarray]] = None,
) -> None:
    """Plots per-temperature figures of phonon densities and lineshapes."""
    show_harmonic = config.show_harmonic_in_anharmonic
    prefix = config.individual_figure_prefix
    s_0k_max = float(np.max(s_cont)) if np.max(s_cont) > 0 else 1.0
    s_norm = s_cont / s_0k_max
    temp_colors = {T: _COLOR_CYCLE[i % len(_COLOR_CYCLE)] for i, T in enumerate(config.temperatures)}
    global_e_xlim, _ = get_smart_lineshape_limits(config, lineshape_dict, anharmonic_dict=anharmonic_dict)

    for T in config.temperatures:
        if T not in lineshape_dict:
            continue
        eg, an_harm = lineshape_dict[T]
        col = temp_colors.get(T, "#1f77b4")
        t_str = f"{int(T)} K" if float(T).is_integer() else f"{T} K"

        fig, axs = plt.subplots(1, 2, figsize=(14, 5.0), dpi=300)
        ax = axs[0]
        vdos_sub = {T: anharmonic_dict[T]} if (anharmonic_dict and T in anharmonic_dict) else None
        hw_xlim, hw_ylim = get_smart_phonon_limits(config, hw_grid, s_norm, anharmonic_dict=vdos_sub, s_0k_max=s_0k_max)

        if anharmonic_dict and T in anharmonic_dict:
            s_t = anharmonic_dict[T].get("s_anh")
            if s_t is not None:
                dens = s_t / s_0k_max
                lbl = f"Thermal $S(\\hbar\\omega)$ ({t_str})"
            else:
                vdos = anharmonic_dict[T]["vdos"]
                dens = vdos / np.max(vdos) if np.max(vdos) > 0 else vdos
                lbl = f"Anharmonic VDOS ({t_str})"
            ax.fill_between(hw_grid, 0, dens, color=col, alpha=0.25, label=lbl)
            ax.plot(hw_grid, dens, color=col, lw=2.2)
            if show_harmonic:
                ax.plot(hw_grid, s_norm, color="black", lw=2.0, linestyle="--", label=r"Harmonic $S(\hbar\omega)$ ($0\ \mathrm{K}$)")
        else:
            ax.fill_between(hw_grid, 0, s_norm, color=col, alpha=0.25, label=r"Harmonic $S(\hbar\omega)$")
            ax.plot(hw_grid, s_norm, color=col, lw=2.2)

        if s_cont_std is not None:
            s_std_norm = s_cont_std / s_0k_max
            ax.fill_between(hw_grid, np.maximum(0, s_norm - s_std_norm), s_norm + s_std_norm, color="gray", alpha=0.25, label=r"Committee $\pm 1\sigma$")

        ax.set_xlim(hw_xlim)
        ax.set_ylim(hw_ylim)
        ax.set_xlabel(r"Phonon Frequency $\hbar\omega$ (meV)", fontsize=11)
        ax.set_ylabel(r"Normalized Density / Coupling", fontsize=11)
        ax.set_title(f"(a) Phonon Density at {t_str}", loc="left", fontweight="bold", fontsize=11.5)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(frameon=True, loc="upper right", framealpha=0.9, fontsize=9.2)

        ax2 = axs[1]
        curves_T = [(eg, an_harm)]
        if anharmonic_dict and T in anharmonic_dict:
            an_anh = anharmonic_dict[T]["lineshape"]
            curves_T.append((eg, an_anh))
            fwhm = anharmonic_dict[T].get("fwhm_meV", 0.0)
            ax2.plot(eg, an_anh, color=col, lw=2.4, linestyle="-", label=f"Anharmonic MD ({t_str}, FWHM = {fwhm:.1f} meV)")
            ax2.fill_between(eg, 0, an_anh, color=col, alpha=0.15)
            if show_harmonic:
                ax2.plot(eg, an_harm, color="gray", lw=1.8, linestyle="--", label=f"Harmonic Theory ({t_str})")
        else:
            ax2.plot(eg, an_harm, color=col, lw=2.2, linestyle="-", label=f"Harmonic Theory ({t_str})")
            ax2.fill_between(eg, 0, an_harm, color=col, alpha=0.15)

        if lineshape_std_dict and T in lineshape_std_dict:
            a_std = lineshape_std_dict[T]
            ax2.fill_between(eg, np.maximum(0, an_harm - a_std), an_harm + a_std, color=col, alpha=0.20, label=r"Harmonic $\pm 1\sigma$")

        e_xlim_T, e_ylim_T = get_smart_lineshape_limits(config, lineshape_dict, anharmonic_dict=anharmonic_dict, active_curve_subset=curves_T)
        share_x = config.individual_shared_x
        ax2.set_xlim(global_e_xlim if share_x else e_xlim_T)
        if config.lineshape_y_scale.lower() == "log":
            ax2.set_yscale("log")
            ax2.set_ylim(bottom=max(1e-6, e_ylim_T[1] * 1e-4), top=e_ylim_T[1] * 1.5)
        else:
            ax2.set_ylim(e_ylim_T)

        ax2.axvline(0.0, color="gray", linestyle=":", lw=1.2, label=r"ZPL ($E=E_{\mathrm{ZPL}}$)")
        ax2.set_xlabel(r"Energy Relative to ZPL: $E - E_{\mathrm{ZPL}}$ (meV)", fontsize=11)
        ax2.set_ylabel(r"Normalized Emission Intensity", fontsize=11)
        ax2.set_title(f"(b) Optical Lineshape at {t_str}", loc="left", fontweight="bold", fontsize=11.5)
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend(frameon=True, loc="upper left", framealpha=0.9, fontsize=9.0)
        _add_zpl_secondary_axis(ax2, zpl_energy_eV)

        plt.tight_layout()
        t_tag = f"{int(T)}K" if float(T).is_integer() else f"{T}K"
        out_file = os.path.join(config.workspace_dir, f"{prefix}_{t_tag}.png")
        plt.savefig(out_file, dpi=300)
        plt.close(fig)
        xlim_used = global_e_xlim if share_x else e_xlim_T
        logger.info(f"[+] Individual lineshape figure saved: {out_file} (X-limits: {xlim_used[0]:.1f} to {xlim_used[1]:.1f} meV)")
