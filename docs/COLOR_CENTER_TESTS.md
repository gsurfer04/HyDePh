# Color Center Benchmark & Stress-Test Plan

Sequential plan for testing HyDePh across physical, electronic, and vibrational regimes beyond the current baseline suite.

## Covered Baseline Regimes

| System | Host Class | Charge / Spin | Key Physics Already Covered | Status |
|---|---|---|---|---|
| **Diamond $\mathrm{NV}^-$** | Stiff 3D covalent | $-1$ / Triplet ($S=1$) | Moderate coupling ($S \approx 3.5$), localized modes, excited-state Jahn-Teller | Tested (`benchmarks/diamond-nvminus`) |
| **4H-SiC $kk$-$\mathrm{VV}^0$** | Polar covalent polytype | $0$ / Triplet ($S=1$) | Multi-site divacancy, sharp sideband peaks, conjugate `qe_gs_on_es` emission forces | Tested (`benchmarks/4H-SiC`) |
| **NaCl $F$-center** | Soft rocksalt ionic | $0$ / Doublet ($S=1/2$) | Strong coupling ($S \approx 12$), large GS/ES curvature asymmetry, $(\hbar\omega)^3$ emission | Tested (`benchmarks/NaCl`) |
| **h-BN $\mathrm{C_2C_B}$** | Anisotropic 2D / vdW layered | $0$ / Doublet ($S=1/2$) | vdW dispersion (`vdw_corr`), planar MD / per-layer COM constraint (`anharmonic_layer_com_constraint`) | Tested |

---

## Sequential New Color Center Tests

### 1. [x] Diamond $\mathrm{SiV}^-$ (Split-Vacancy Heavy Impurity)
- **Completed Run Summary (`HyDePhTest/diamond-sivminus`, `v0.13.0` refreshed Dec 2026)**:
  - Stages 1–3 (`3×3×3`, `215` atoms): sub-HOMO Spin DOWN $\Delta\text{SCF}$ ($e_u \to e_g$, GS JT pre-nudge). Adiabatic DFT $E_{\mathrm{ZPL}} = 1.6820\ \mathrm{eV}$, $E_{\mathrm{abs}} = 1.7229\ \mathrm{eV}$, $E_{\mathrm{em}} = 1.6482\ \mathrm{eV}$, $\Delta E_{\mathrm{rel,GS}} = 33.8\ \mathrm{meV}$, $\Delta E_{\mathrm{rel,ES}} = 40.9\ \mathrm{meV}$, $\Delta E_{\mathrm{Stokes}} = 74.7\ \mathrm{meV}$, $\Delta Q = 0.3274\ \mathrm{amu}^{1/2}\text{\AA}$.
  - Stages 4–5 (auto-deduced NEP profile): Both GS & ES **PASSED** all QC gates (GS test RMSE `0.12 meV/atom` / `0.0682 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `2.25 meV / 8.8%`; ES test RMSE `0.34 meV/atom` / `0.1116 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `4.30 meV / 13.7%`).
  - Stage 6 (`8×8×8`, `4,095` atoms, `12,282` modes, `0` imaginary modes, GPU GPUMD additive `"sum"` MD): $S_{\mathrm{tot}} = 0.901$ ($\mathrm{DWF}_0 = 40.61\%$; $\mathrm{DWF}(T) = 40.61\%, 39.74\%, 34.51\%, 20.97\%$ at $10, 77, 150, 300\ \mathrm{K}$); 1D CC $S_{\mathrm{1D}} = 0.66$, $\hbar\Omega = 51.4\ \mathrm{meV}$; anharmonic ZPL $\mathrm{FWHM} = 2.1, 2.1, 2.1, 2.2\ \mathrm{meV}$ across `10–300 K`.
- **Host / Geometry**: Diamond $D_{3d}$ split-vacancy (`Si` on bond/inversion center between two vacant `C` sites).
- **Charge / Spin**: `charge=-1.0`, `spin_polarized=True`, `spin_multiplicity=2` (doublet, $S=1/2$).
- **New Physics & Pipeline Stress Targets**:
  - **Inversion-symmetric split-vacancy centroid**: Verifies `DefectBuilder` defect detection and Wigner-Seitz core radius on an interstitial-bridge defect.
  - **Ultra-low Huang-Rhys regime ($S \approx 0.1\text{--}0.3$, $\mathrm{DWF}_0 \sim 70\text{--}80\%$)**: Tests force/energy signal-to-noise in `Delta-NEP` training, $\Delta Q$, and NVE cumulant sampling when $\mathbf{R}_{\mathrm{ES}} - \mathbf{R}_{\mathrm{GS}}$ is small.
  - **Quasi-local heavy-atom resonance ($\sim 64\ \mathrm{meV}$)**: Checks that $8\times 8\times 8$ spliced embedding resolves the sharp Si resonance inside the diamond acoustic continuum without artificial mode splitting.
  - **Dual GS/ES dynamic Jahn-Teller**: Both ${}^2E_g$ and ${}^2E_u$ manifolds are orbitally degenerate (`auto_jahn_teller_distortion=True`).
- **Caveats**: Prefer $\mathrm{SiV}^-$ (small SOC) over $\mathrm{PbV}^-$ under collinear QE $\Delta\text{SCF}$.

### 2. [x] Closed-Shell Singlet Center: Diamond H3 ($\mathrm{N\text{-}V\text{-}N}^0$) or MgO $F^0$ ($V_{\mathrm{O}}^0$)
- **Completed Run Summary (`HyDePhTest/mgo-f0`, MgO $F^0$, `v0.13.0` refreshed Dec 2026)**:
  - Stages 1–3 (`3×3×3`, `215` atoms): open-shell singlet ES ($M_S = 0$) with isotropic outward breathing of the 6 NN $\mathrm{Mg}$; adiabatic DFT $E_{\mathrm{ZPL}} = 2.3001\ \mathrm{eV}$, $E_{\mathrm{abs}} = 3.0273\ \mathrm{eV}$, $E_{\mathrm{em}} = 1.6825\ \mathrm{eV}$, $\Delta E_{\mathrm{rel,GS}} = 617.6\ \mathrm{meV}$, $\Delta E_{\mathrm{rel,ES}} = 727.2\ \mathrm{meV}$, $\Delta E_{\mathrm{Stokes}} = 1344.7\ \mathrm{meV}$, $\Delta Q = 1.2033\ \mathrm{amu}^{1/2}\text{\AA}$.
  - Stages 4–5 (auto-deduced NEP profile): Both GS & ES **PASSED** all QC gates (GS test RMSE `0.11 meV/atom` / `0.0428 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `13.68 meV / 2.2%`; ES test RMSE `0.12 meV/atom` / `0.0485 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `8.00 meV / 1.2%`).
  - Stage 6 (`5×5×5`, `999` atoms, `2,994` modes, `0` imaginary modes, GPU GPUMD `"sum"` MD): $S_{\mathrm{tot}} = 9.167$ ($\mathrm{DWF}_0 = 0.01\%$); 1D CC $S_{\mathrm{1D}} = 10.34$ ($\hbar\Omega = 59.7\ \mathrm{meV}$); anharmonic $\mathrm{FWHM} = 435.8, 459.8, 456.7, 500.5\ \mathrm{meV}$ across `10, 77, 150, 300 K`.
- **Host / Geometry**:
  - *Option A — Diamond H3 ($\mathrm{NVN}^0$)*: Two substitutional N atoms adjacent to a C vacancy in diamond.
  - *Option B — MgO $F^0$ / $F^+$ ($V_{\mathrm{O}}^0$ / $V_{\mathrm{O}}^+$)*: Oxygen vacancy in divalent rocksalt MgO ($\Theta_D \approx 940\ \mathrm{K}$).
- **Charge / Spin**: `charge=0.0`, `spin_multiplicity=1` (closed-shell singlet for H3 or MgO $F^0$; `charge=+1.0`, `spin_multiplicity=2` if testing MgO $F^+$).
- **New Physics & Pipeline Stress Targets**:
  - **Singlet $\Delta\text{SCF}$ ($S_0 \to S_1$)**: Exercises `delta_scf` constrained occupations on a closed-shell singlet manifold, where orbital/spin collapse and `hole_electron_gap_eV` outlier filtering are critical.
  - **Divalent polar oxide (MgO)**: Bridges the stiffness gap between 4H-SiC and NaCl and stress-tests `nep89` + polar Fröhlich electron-phonon coupling in an ionic oxide.
- **Caveats**: Open-shell singlet $S_1$ in single-determinant $\Delta\text{SCF}$ can mix with triplet character unless spin-purified or monitored carefully in Stage 1/3 QC.

### 3. [x] h-BN $V_{\mathrm{B}}^-$ (Charged 2D / Layered Spin Defect)
- **Completed Run Summary (`HyDePhTest/h-BN/VB_minus`, `v0.13.0` refreshed Dec 2026)**:
  - Stages 1–3 (`6×6×2` AA' bulk h-BN, `287` atoms, PBE+D3): Spin DOWN `574 -> 575` (`lumo_degeneracy=2` fractional `0.5/0.5` on $e''$, preserving $D_{3h}$ ES symmetry). Adiabatic DFT $E_{\mathrm{ZPL}} = 1.7192\ \mathrm{eV}$, $E_{\mathrm{abs}} = 1.7930\ \mathrm{eV}$, $E_{\mathrm{em}} = 1.6339\ \mathrm{eV}$, $\Delta E_{\mathrm{rel,GS}} = 85.3\ \mathrm{meV}$, $\Delta E_{\mathrm{rel,ES}} = 73.8\ \mathrm{meV}$, $\Delta E_{\mathrm{Stokes}} = 159.1\ \mathrm{meV}$, $\Delta Q = 0.4906\ \mathrm{amu}^{1/2}\text{\AA}$.
  - Stages 4–5 (auto-deduced NEP profile): Both GS & ES **PASSED** all QC gates (GS test RMSE `0.14 meV/atom` / `0.0553 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `2.01 meV / 2.9%`; ES test RMSE `0.36 meV/atom` / `0.0870 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `1.49 meV / 2.1%`).
  - Stage 6 (`2,398` embedded atoms, `7,191` modes, `59` soft interlayer imaginary modes filtered, GPU GPUMD `"sum"` + `add_spring ghost_com` per-layer COM constraint): $S_{\mathrm{tot}} = 1.178$ ($\mathrm{DWF}_0 = 30.78\%$; $\mathrm{DWF}(T) = 29.99\%, 14.17\%, 5.42\%, 0.65\%$ at `10, 77, 150, 300 K`); 1D CC $S_{\mathrm{1D}} = 1.57$, $\hbar\Omega = 54.4\ \mathrm{meV}$; anharmonic ZPL $\mathrm{FWHM} = 2.2, 2.2, 2.2, 2.5\ \mathrm{meV}$ at `10, 77, 150, 300 K`.
  - **Physics note**: Automatic `(0.5, 0.5)` fractional occupation on degenerate Spin DOWN $e''$ LUMO suppresses the excited-state ${}^3E'' \otimes e'$ Jahn-Teller distortion (giving $D_{3h}$ $S \approx 1.2$ rather than $C_{2v}$ $S \sim 3.5$).
- **Host / Geometry**: Negatively charged boron vacancy in hexagonal BN (monolayer and/or multi-layer vdW stack).
- **Charge / Spin**: `charge=-1.0`, `spin_polarized=True`, `spin_multiplicity=3` (triplet, $S=1$).
- **New Physics & Pipeline Stress Targets**:
  - **Charged defect in vdW layered host**: Direct contrast to neutral doublet $\mathrm{C_2C_B}$ in the same h-BN host.
  - **Large in-plane relaxation + broad PSB ($S \sim 3.5\text{--}4$)**: Stress-tests `anharmonic_layer_com_constraint="auto"`, `anharmonic_planar_md`, and `vdw_corr` when defect breathing and Jahn-Teller distortion are strong.

### 4. [x] 4H-SiC $\mathrm{V}^{4+}$ ($V_{\mathrm{Si}}\text{-}$Substituted Vanadium, $3d^1$)
- **Completed Run Summary (`HyDePhTest/SiC-4H-V4plus`, `v0.13.0` refreshed Dec 2026)**:
  - Stages 1–3 (`3×3×2` supercell, `144` atoms, $k$-site $\mathrm{V}^{4+}$): Spin UP `293 -> 295` ($^2E \to {}^2T_2$ intra-$d$ promotion over empty JT partner `294`, `lumo_degeneracy=1`, `local-TF` mixing). Adiabatic DFT $E_{\mathrm{ZPL}} = 1.1253\ \mathrm{eV}$, $E_{\mathrm{abs}} = 1.1640\ \mathrm{eV}$, $E_{\mathrm{em}} = 1.0643\ \mathrm{eV}$, $\Delta E_{\mathrm{rel,GS}} = 61.0\ \mathrm{meV}$, $\Delta E_{\mathrm{rel,ES}} = 38.8\ \mathrm{meV}$, $\Delta E_{\mathrm{Stokes}} = 99.8\ \mathrm{meV}$, $\Delta Q = 0.7763\ \mathrm{amu}^{1/2}\text{\AA}$.
  - Stages 4–5 (auto-deduced NEP profile with Bravais-translation cutoff cap): Both GS & ES **PASSED** all QC gates (GS test RMSE `0.29 meV/atom` / `0.1100 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `3.51 meV / 6.6%`; ES test RMSE `0.71 meV/atom` / `0.1294 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `7.70 meV / 14.8%`).
  - Stage 6 (`8×8×3`, `1,536` atoms, `4,605` modes, `0` imaginary modes, GPU GPUMD `"sum"` MD): $S_{\mathrm{tot}} = 1.809$ ($\mathrm{DWF}_0 = 16.37\%$; $\mathrm{DWF}(T) = 16.37\%, 14.44\%, 8.24\%, 1.62\%$ at `10, 77, 150, 300 K`); 1D CC $S_{\mathrm{1D}} = 2.10$, $\hbar\Omega = 29.1\ \mathrm{meV}$; anharmonic $\mathrm{FWHM} = 2.1, 2.1, 2.5, 132.4\ \mathrm{meV}$ at `10, 77, 150, 300 K`.
- **Host / Geometry**: Substitutional vanadium on a Si site in 4H-SiC ($h$ or $k$ site).
- **Charge / Spin**: `charge=0.0`, `spin_polarized=True`, `spin_multiplicity=2` (doublet, $3d^1$, $S=1/2$).
- **New Physics & Pipeline Stress Targets**:
  - **Intra-$d$ crystal-field excitation**: Moves beyond $sp$ dangling-bond and $s\text{-}p$ $F$-center defects into localized $3d$ states with very small $\Delta Q$ and telecom-band ZPL ($\sim 0.9\text{--}1.0\ \mathrm{eV}$).
  - **Closely spaced $d$-manifold tracking**: Heavy test of `delta_scf` eigenvalue/band selection, orbital symmetry breaking, and `filter_es_state_crossing_outliers` across Stage 3 active learning (motivated `_find_super_lumo_defect_transition` in `hydeph/qe/parsers.py`).
- **Caveats**: Choose $3d^1$ ($\mathrm{V}^{4+}$) rather than multi-electron $3d^n$ centers (e.g., $\mathrm{Cr}^{3+}$), where spin-flip/multiplet states are outside single-determinant collinear $\Delta\text{SCF}$.

### 5. [x] Non-Centrosymmetric Polar Wurtzite Center: AlN ($V_{\mathrm{N}}^0$)
- **Completed Run Summary (`HyDePhTest/AlN-VN0`, `v0.13.0` refreshed Dec 2026)**:
  - Stages 1–3 (`4×4×2` wurtzite $P6_3mc$, `127` atoms): Spin UP $a_1 \to e$ (`lumo_degeneracy=2`) with strong axial/basal anisotropy around the polar $c$-axis; adiabatic DFT $E_{\mathrm{ZPL}} = 0.4738\ \mathrm{eV}$, $E_{\mathrm{abs}} = 0.7220\ \mathrm{eV}$, $E_{\mathrm{em}} = 0.1417\ \mathrm{eV}$, $\Delta E_{\mathrm{rel,GS}} = 332.1\ \mathrm{meV}$, $\Delta E_{\mathrm{rel,ES}} = 248.1\ \mathrm{meV}$, $\Delta E_{\mathrm{Stokes}} = 580.3\ \mathrm{meV}$, $\Delta Q = 1.4576\ \mathrm{amu}^{1/2}\text{\AA}$.
  - Stages 4–5 (auto-deduced NEP profile): Both GS & ES **PASSED** all QC gates (GS test RMSE `0.61 meV/atom` / `0.0899 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `6.45 meV / 2.0%`; ES test RMSE `0.58 meV/atom` / `0.0799 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `3.27 meV / 1.2%`).
  - Stage 6 (`8×8×5`, `1,279` atoms, `3,834` modes, `0` imaginary modes, process-isolated spliced Hessian + GPU GPUMD `"sum"` MD): $S_{\mathrm{tot}} = 10.704$ ($\mathrm{DWF}_0 = 0.00\%$); 1D CC $\hbar\Omega = 36.2\ \mathrm{meV}$, $S_{\mathrm{1D}} = 9.19$; anharmonic $\mathrm{FWHM} = 283.4, 283.0, 293.2, 342.2\ \mathrm{meV}$ at `10, 77, 150, 300 K`.
- **Host / Geometry**: Wurtzite AlN ($P6_3mc$ — lacks inversion symmetry, polar $c$-axis).
- **Charge / Spin**: System-dependent (`charge=0.0`, `spin_polarized=True`, `spin_multiplicity=2` for $V_{\mathrm{N}}^0$).
- **New Physics & Pipeline Stress Targets**:
  - **Polar piezoelectric/pyroelectric anisotropy**: Tests supercell embedding, acoustic sum rule, and axial vs. basal phonon decomposition in a non-centrosymmetric wurtzite crystal.
  - **Wide PBE gap ($\sim 4.1\ \mathrm{eV}$)**: Avoids the severe PBE band-gap underestimation of GaN ($\sim 1.7\ \mathrm{eV}$) or Si ($\sim 0.6\ \mathrm{eV}$) that causes spurious conduction-band state collapse during $\Delta\text{SCF}$.
