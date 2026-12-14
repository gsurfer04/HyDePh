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
- **Completed Run Summary (`HyDePhTest/diamond-sivminus`)**:
  - Stages 1–3: `43/43` GS and `43/43` ES DFT frames converged (sub-HOMO Spin DOWN `426 -> 431` $e_u \to e_g$ $\Delta\text{SCF}$, GS JT pre-nudge). Adiabatic DFT $E_{\mathrm{ZPL}} = 1.6045\ \mathrm{eV}$, $\Delta E_{\mathrm{rel,GS}} = 25.7\ \mathrm{meV}$, $\Delta E_{\mathrm{rel,ES}} = 31.4\ \mathrm{meV}$, $\Delta Q_{\mathrm{DFT}} = 0.2028\ \mathrm{amu}^{1/2}\text{\AA}$.
  - Stages 4–5 (auto-deduced NEP hyperparameters): GS & ES **PASSED** all QC gates (GS $\Delta E_{\mathrm{rel}}$ error `3.79 meV / 14.8%`, ES `0.20 meV / 0.6%`).
  - Stage 6 (`8×8×8`, `4,095` atoms, GPU GPUMD additive `"sum"` MD): $S_{\mathrm{harm}} = 0.821$ ($\mathrm{DWF}_0 = 44.0\%$; $\mathrm{DWF}(T) = 44.0\%, 43.3\%, 38.7\%, 25.6\%$ at $10, 77, 150, 300\ \mathrm{K}$), $S_{\mathrm{anh}} = 0.806, 1.043, 0.917, 0.900$ ($\sigma_{\Delta U} = 8.2, 24.1, 32.1, 45.7\ \mathrm{meV}$, $T_{\mathrm{equil}} = 9.9, 76.8, 149.2, 298.5\ \mathrm{K}$); `64` GPU trajectories completed in `920.1 s` (~`230 s` per temperature; total Stage 6 walltime `20.42 min`).
- **Host / Geometry**: Diamond $D_{3d}$ split-vacancy (`Si` on bond/inversion center between two vacant `C` sites).
- **Charge / Spin**: `charge=-1.0`, `spin_polarized=True`, `spin_multiplicity=2` (doublet, $S=1/2$).
- **New Physics & Pipeline Stress Targets**:
  - **Inversion-symmetric split-vacancy centroid**: Verifies `DefectBuilder` defect detection and Wigner-Seitz core radius on an interstitial-bridge defect.
  - **Ultra-low Huang-Rhys regime ($S \approx 0.1\text{--}0.3$, $\mathrm{DWF}_0 \sim 70\text{--}80\%$)**: Tests force/energy signal-to-noise in `Delta-NEP` training, $\Delta Q$, and NVE cumulant sampling when $\mathbf{R}_{\mathrm{ES}} - \mathbf{R}_{\mathrm{GS}}$ is small.
  - **Quasi-local heavy-atom resonance ($\sim 64\ \mathrm{meV}$)**: Checks that $8\times 8\times 8$ spliced embedding resolves the sharp Si resonance inside the diamond acoustic continuum without artificial mode splitting.
  - **Dual GS/ES dynamic Jahn-Teller**: Both ${}^2E_g$ and ${}^2E_u$ manifolds are orbitally degenerate (`auto_jahn_teller_distortion=True`).
- **Caveats**: Prefer $\mathrm{SiV}^-$ (small SOC) over $\mathrm{PbV}^-$ under collinear QE $\Delta\text{SCF}$.

### 2. [x] Closed-Shell Singlet Center: Diamond H3 ($\mathrm{N\text{-}V\text{-}N}^0$) or MgO $F^0$ ($V_{\mathrm{O}}^0$)
- **Completed Run Summary (`HyDePhTest/mgo-f0`, MgO $F^0$)**:
  - Stages 1–3: `43/43` GS and `43/43` ES frames converged; open-shell singlet ES ($M_S = 0$, `total_magnetization = 0.00`, `absolute_magnetization = 1.87` $\mu_B$) with isotropic outward breathing of the 6 NN $\mathrm{Mg}$ (`2.106 Å -> 2.189–2.192 Å`), $\Delta Q_{\mathrm{DFT}} = 1.2172\ \mathrm{amu}^{1/2}\text{\AA}$. Adiabatic DFT $E_{\mathrm{ZPL}} = 2.3001\ \mathrm{eV}$, $E_{\mathrm{abs}} = 2.9947\ \mathrm{eV}$, $E_{\mathrm{em}} = 1.6834\ \mathrm{eV}$, $\Delta E_{\mathrm{rel,GS}} = 616.7\ \mathrm{meV}$, $\Delta E_{\mathrm{rel,ES}} = 694.7\ \mathrm{meV}$, $\Delta E_{\mathrm{Stokes}} = 1.3114\ \mathrm{eV}$. `1` ES state-crossing outlier (`rattle_00`, $\Delta E_{\mathrm{vert}} = 3.516\ \mathrm{eV}$) excluded.
  - Stages 4–5 (auto-deduced NEP profile): Both GS & ES **PASSED** all QC gates (GS test RMSE `0.09 meV/atom` / `0.0404 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `7.95 meV / 1.3%`; ES test RMSE `0.11 meV/atom` / `0.0455 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `18.98 meV / 2.7%`).
  - Stage 6 (`5×5×5`, `999` atoms, GPU GPUMD `"sum"` MD): `0` imaginary modes; $S_{\mathrm{harm}} = 9.198$ ($\mathrm{DWF}_0 = 0.01\%$, localized LO breathing peak at `78.34 meV` with $S_k = 2.95$); $S_{\mathrm{1D}} = 9.98$ ($\hbar\Omega = 59.6\ \mathrm{meV}$); $S_{\mathrm{anh}} = 8.87\text{--}10.22$ and $\mathrm{FWHM} = 435.2\text{--}494.5\ \mathrm{meV}$ across `10–300 K` (`64` GPU trajectories completed in `622.4 s`).
- **Host / Geometry**:
  - *Option A — Diamond H3 ($\mathrm{NVN}^0$)*: Two substitutional N atoms adjacent to a C vacancy in diamond.
  - *Option B — MgO $F^0$ / $F^+$ ($V_{\mathrm{O}}^0$ / $V_{\mathrm{O}}^+$)*: Oxygen vacancy in divalent rocksalt MgO ($\Theta_D \approx 940\ \mathrm{K}$).
- **Charge / Spin**: `charge=0.0`, `spin_multiplicity=1` (closed-shell singlet for H3 or MgO $F^0$; `charge=+1.0`, `spin_multiplicity=2` if testing MgO $F^+$).
- **New Physics & Pipeline Stress Targets**:
  - **Singlet $\Delta\text{SCF}$ ($S_0 \to S_1$)**: Exercises `delta_scf` constrained occupations on a closed-shell singlet manifold, where orbital/spin collapse and `hole_electron_gap_eV` outlier filtering are critical.
  - **Divalent polar oxide (MgO)**: Bridges the stiffness gap between 4H-SiC and NaCl and stress-tests `nep89` + polar Fröhlich electron-phonon coupling in an ionic oxide.
- **Caveats**: Open-shell singlet $S_1$ in single-determinant $\Delta\text{SCF}$ can mix with triplet character unless spin-purified or monitored carefully in Stage 1/3 QC.

### 3. [x] h-BN $V_{\mathrm{B}}^-$ (Charged 2D / Layered Spin Defect)
- **Completed Run Summary (`HyDePhTest/h-BN/VB_minus`)**:
  - Stages 1–3 (`6×6×2` AA' bulk h-BN, `287` atoms, PBE+D3): `43` GS and `42` ES converged frames; Spin DOWN `574 -> 575` (`lumo_degeneracy=2` fractional `0.5/0.5` on $e''$, preserving $D_{3h}$ ES symmetry: 3 NN N–N `2.6723 Å -> 2.6921 Å`, $\Delta Q_{\mathrm{DFT}} = 0.2885\ \mathrm{amu}^{1/2}\text{\AA}$). Adiabatic DFT $E_{\mathrm{ZPL}} = 1.7192\ \mathrm{eV}$, $E_{\mathrm{abs}} = 1.7891\ \mathrm{eV}$, $E_{\mathrm{em}} = 1.6490\ \mathrm{eV}$, $\Delta E_{\mathrm{rel,GS}} = 70.2\ \mathrm{meV}$, $\Delta E_{\mathrm{rel,ES}} = 69.9\ \mathrm{meV}$, $\Delta E_{\mathrm{Stokes}} = 140.1\ \mathrm{meV}$.
  - Stages 4–5 (auto-deduced NEP profile): Both GS & ES **PASSED** all QC gates (GS test RMSE `0.15 meV/atom` / `0.0570 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `2.48 meV / 3.5%`; ES test RMSE `0.50 meV/atom` / `0.0932 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `6.81 meV / 9.8%`, `Max disp = 0.0582 Å`).
  - Stage 6 (`11×11×5`, `2,419` atoms, CPU `CPUNEP` with 10-sheet per-layer COM constraint): `52` soft interlayer imaginary modes filtered (`<= 8.78i meV`, `7,200` valid modes); $S_{\mathrm{harm}} = 1.137$ ($\mathrm{DWF}_0 = 32.07\%$, $\omega_{\mathrm{eff}} = 68.1\ \mathrm{meV}$); $S_{\mathrm{anh}} = 1.071, 1.025, 1.033, 1.070$ at `10, 77, 150, 300 K` (`2,786 s` per temperature; total Stage 6 walltime `187.75 min`).
  - **Physics note**: Automatic `(0.5, 0.5)` fractional occupation on degenerate Spin DOWN $e''$ LUMO suppresses the excited-state ${}^3E'' \otimes e'$ Jahn-Teller distortion (giving $D_{3h}$ $S \approx 1.1$ rather than $C_{2v}$ $S \sim 3.5$), and Stage 5 ES equilibrium refinement (`0.0582 Å`) inflated 1D CC $\Delta Q$ (`1.0822 amu^(1/2)*A`, $S_{\mathrm{1D}} = 4.20$) relative to $\Delta Q_{\mathrm{DFT}} = 0.2885$.
- **Host / Geometry**: Negatively charged boron vacancy in hexagonal BN (monolayer and/or multi-layer vdW stack).
- **Charge / Spin**: `charge=-1.0`, `spin_polarized=True`, `spin_multiplicity=3` (triplet, $S=1$).
- **New Physics & Pipeline Stress Targets**:
  - **Charged defect in vdW layered host**: Direct contrast to neutral doublet $\mathrm{C_2C_B}$ in the same h-BN host.
  - **Large in-plane relaxation + broad PSB ($S \sim 3.5\text{--}4$)**: Stress-tests `anharmonic_layer_com_constraint="auto"`, `anharmonic_planar_md`, and `vdw_corr` when defect breathing and Jahn-Teller distortion are strong.

### 4. [x] 4H-SiC $\mathrm{V}^{4+}$ ($V_{\mathrm{Si}}\text{-}$Substituted Vanadium, $3d^1$)
- **Completed Run Summary (`HyDePhTest/SiC-4H-V4plus`)**:
  - Stages 1–3 (`3×3×2` supercell, `144` atoms, $k$-site $\mathrm{V}^{4+}$): Spin UP `293 -> 295` ($^2E \to {}^2T_2$ intra-$d$ promotion over empty `0.184 eV` JT partner `294`, `lumo_degeneracy=1`, `local-TF` mixing), with V displacement `0.0809 Å` largely along $-z$ ($\Delta Q_{\mathrm{DFT}} = 0.7321\ \mathrm{amu}^{1/2}\text{\AA}$). Adiabatic DFT $E_{\mathrm{ZPL}} = 1.1253\ \mathrm{eV}$, $E_{\mathrm{em}} = 1.0722\ \mathrm{eV}$, $\Delta E_{\mathrm{rel,GS}} = 53.0\ \mathrm{meV}$, $\Delta E_{\mathrm{rel,ES}} = 52.0\ \mathrm{meV}$; `40` GS and `40` ES frames extracted.
  - Stages 4–5 (auto-deduced NEP profile): Both GS & ES **PASSED** all QC gates (GS test RMSE `0.53 meV/atom` / `0.1179 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `3.28 meV / 6.2%`; ES test RMSE `0.39 meV/atom` / `0.1181 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `3.74 meV / 7.2%`, `Max disp = 0.0214 Å`).
  - Stage 6 (`8×8×3`, `1,536` atoms, `0` imaginary modes, GPU GPUMD `"sum"` MD): $S_{\mathrm{harm}} = 2.298$ ($\mathrm{DWF}_0 = 10.05\%$, soft V-centered resonance peak at `21.02 meV`; $\mathrm{DWF}(T) = 10.05\%, 8.19\%, 3.55\%, 0.35\%$ at $10, 77, 150, 300\ \mathrm{K}$); 1D CC $\Delta Q = 0.8456\ \mathrm{amu}^{1/2}\text{\AA}$, $S_{\mathrm{1D}} = 2.32$, $\hbar\Omega = 27.2\ \mathrm{meV}$; $S_{\mathrm{anh}} = 2.151, 2.236, 2.395, 3.120$ and $\mathrm{FWHM} = 1.7, 1.9, 3.2, 139.3\ \mathrm{meV}$ at `10, 77, 150, 300 K` (`64` GPU trajectories completed in `468.7 s`, `~116–119 s` per temperature).
- **Host / Geometry**: Substitutional vanadium on a Si site in 4H-SiC ($h$ or $k$ site).
- **Charge / Spin**: `charge=0.0`, `spin_polarized=True`, `spin_multiplicity=2` (doublet, $3d^1$, $S=1/2$).
- **New Physics & Pipeline Stress Targets**:
  - **Intra-$d$ crystal-field excitation**: Moves beyond $sp$ dangling-bond and $s\text{-}p$ $F$-center defects into localized $3d$ states with very small $\Delta Q$ and telecom-band ZPL ($\sim 0.9\text{--}1.0\ \mathrm{eV}$).
  - **Closely spaced $d$-manifold tracking**: Heavy test of `delta_scf` eigenvalue/band selection, orbital symmetry breaking, and `filter_es_state_crossing_outliers` across Stage 3 active learning (motivated `_find_super_lumo_defect_transition` in `hydeph/qe/parsers.py`).
- **Caveats**: Choose $3d^1$ ($\mathrm{V}^{4+}$) rather than multi-electron $3d^n$ centers (e.g., $\mathrm{Cr}^{3+}$), where spin-flip/multiplet states are outside single-determinant collinear $\Delta\text{SCF}$.

### 5. [x] Non-Centrosymmetric Polar Wurtzite Center: AlN ($V_{\mathrm{N}}^0$)
- **Completed Run Summary (`HyDePhTest/AlN-VN0`)**:
  - Stages 1–3 (`4×4×2` wurtzite $P6_3mc$, `127` atoms): `43/43` GS and `41/43` ES converged frames (Spin UP `510 -> 511` $a_1 \to e$ with `lumo_degeneracy=2`, `gap = 0.764 eV`). Strong axial/basal anisotropy around the polar $c$-axis: axial NN Al shifts `-0.1327 Å` (`2.0175 Å -> 1.8848 Å`) along $-z$ while the 3 basal NN Al relax outward/upward (`1.851 Å -> 1.872 Å`, $\Delta z \approx +0.068\text{--}0.069\ \mathrm{Å}$); $\Delta Q_{\mathrm{DFT}} = 1.4416\ \mathrm{amu}^{1/2}\text{\AA}$, adiabatic DFT $E_{\mathrm{ZPL}} = 0.4738\ \mathrm{eV}$, $E_{\mathrm{em}} = 0.1537\ \mathrm{eV}$, $\Delta E_{\mathrm{rel,GS}} = 320.1\ \mathrm{meV}$.
  - Stages 4–5 (auto-deduced NEP profile): Both GS & ES **PASSED** all QC gates (GS test RMSE `0.56 meV/atom` / `0.0862 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `7.10 meV / 2.2%`; ES test RMSE `0.65 meV/atom` / `0.0832 eV/Å`, $\Delta E_{\mathrm{rel}}$ error `12.45 meV / 4.5%`, `Max disp = 0.0058 Å`).
  - Stage 6 (`8×8×5`, `1,279` atoms, `0` imaginary modes out of `3,834`, GPU GPUMD `"sum"` MD): $S_{\mathrm{harm}} = 9.465$ ($\mathrm{DWF}_0 = 0.01\%$); 1D CC $\Delta Q = 1.4430\ \mathrm{amu}^{1/2}\text{\AA}$, $E_{\mathrm{abs}} = 0.6907\ \mathrm{eV}$, $E_{\mathrm{em}} = 0.1370\ \mathrm{eV}$, $\Delta E_{\mathrm{Stokes}} = 553.7\ \mathrm{meV}$, $\hbar\Omega = 36.8\ \mathrm{meV}$, $S_{\mathrm{1D}} = 9.16$; $S_{\mathrm{anh}} = 8.993, 9.859, 9.376, 9.323$ and $\mathrm{FWHM} = 275.8, 276.4, 290.7, 326.6\ \mathrm{meV}$ at `10, 77, 150, 300 K` (`64` GPU trajectories completed in `465.1 s`, `~116 s` per temperature).
- **Host / Geometry**: Wurtzite AlN ($P6_3mc$ — lacks inversion symmetry, polar $c$-axis).
- **Charge / Spin**: System-dependent (`charge=0.0`, `spin_polarized=True`, `spin_multiplicity=2` for $V_{\mathrm{N}}^0$).
- **New Physics & Pipeline Stress Targets**:
  - **Polar piezoelectric/pyroelectric anisotropy**: Tests supercell embedding, acoustic sum rule, and axial vs. basal phonon decomposition in a non-centrosymmetric wurtzite crystal.
  - **Wide PBE gap ($\sim 4.1\ \mathrm{eV}$)**: Avoids the severe PBE band-gap underestimation of GaN ($\sim 1.7\ \mathrm{eV}$) or Si ($\sim 0.6\ \mathrm{eV}$) that causes spurious conduction-band state collapse during $\Delta\text{SCF}$.
