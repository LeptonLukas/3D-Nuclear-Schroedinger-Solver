
import numpy as np
from pathlib import Path
from scipy import constants as const
from Schroedinger3D import Schroedinger
from Grid3D import GRID_TYPES
from Plot3D import (Plot_orbitals, Plot_orbitals_2D, Plot_potentials,
                    Plot_energy_spectrum, Plot_grid, density_max)
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from Quantumnumber import (Orbital_angular_momentum, Total_angular_momentum,
                           Total_angular_momentum_z, Radial_quantum_number)
import time
import argparse

parser = argparse.ArgumentParser(description="3D Schrödinger solver (pseudo-spectral + LOBPCG)")
parser.add_argument("--grid", type=int, default=125,
                    help="Number of grid points per spatial dimension "
                         "(on the linear grid, sizes with small prime factors such as 24, 25, 32, 35, 45 are fastest)")
parser.add_argument("--particle", choices=("neutron", "proton"), default="proton",
                    help="Nucleon type; protons also feel the Coulomb repulsion")
parser.add_argument("--grid-type", choices=GRID_TYPES, default="ws",
                    help="Distribution of the grid points along each axis: linear (uniform), "
                         "gauss, ws (Woods-Saxon), poisson, ho (harmonic oscillator). "
                         "Parameters: GRID_PARAMS below")
parser.add_argument("--eps", type=float, default=None,
                    help="Density floor of a non-linear grid (overrides GRID_PARAMS); "
                         "largest/smallest spacing ~ (1 + eps)/eps")
parser.add_argument("--beta2", type=float, default=0.0,
                    help="Axial (quadrupole) deformation of the Woods-Saxon potential along z: "
                         "beta2 > 0 prolate, beta2 < 0 oblate, 0 spherical (realistic |beta2| < ~0.5)")

args = parser.parse_args()

# Particle
particle = args.particle
m = const.proton_mass if particle == "proton" else const.neutron_mass

# Woods-Saxon potential (Potential3D.WoodsSaxonPotential)
V0 = 50.0      # MeV
R0 = 6         # fm
a = 0.65       # fm
beta2 = args.beta2   # deformation along z, R(theta) = c R0 (1 + beta2 Y20): > 0 prolate, < 0 oblate

# Coulomb repulsion (protons only): uniformly charged sphere
Z_core = 18    # charge number seen by the proton (e.g. Z - 1 of the nucleus)
Rc = R0        # charge radius [fm]

# Physical space
r_fm = 15      # Half-width of spatial box [fm]
grid = args.grid   # Grid points along each axis

# Distribution of the grid points along each axis (Grid3D.point_density).
# Point density rho(x) = eps + shape(x), shape scaled to a maximum of 1. The
# density must change slowly compared with the grid spacing: sharp edges (e.g.
# the potential's own a = 0.65 fm) cost accuracy instead of gaining it.
# The values below were tuned for R0 = 6 fm in a +-15 fm box
# (see benchmark_grids.py); rescale R, sigma, s, b with the nucleus.
grid_type = args.grid_type
GRID_PARAMS = {
    "linear":  {},
    "gauss":   dict(eps=0.1, sigma=7.0),                    # exp(-x^2/2 sigma^2)
    "ws":      dict(eps=0.3, R=8.0, a=1.0),                 # Woods-Saxon shape, R ~ R0 + 2 fm
    "poisson": dict(eps=0.1, lam=1.0, s=4.0, delta=1.0),    # P(k; lam), k = sqrt(x^2 + delta^2)/s
    "ho":      dict(eps=0.3, b=4.0, n_max=2),               # sum_{n<=n_max} |phi_n(x/b)|^2
}
grid_params = dict(GRID_PARAMS[grid_type])
if args.eps is not None and grid_type != "linear":
    grid_params["eps"] = args.eps

# Numerical parameters
k = 30       # Number of eigenstates

# Spin-orbit parameters
spin_orbit = True
lambda_so = 0.5    # fm^2, initial test value

# Quantum-number analysis
degeneracy_tol = 1e-4    # MeV; states closer than this are treated as one level for m_j
mixed_tol = 0.1          # Jz spread above which m_j is reported as <J_z> (not a sharp value)

# Output and visualization
show_plot = False
save_results = True
plot_type = "2D"        # "2D" -> main 2x2 figure, otherwise the 3-panel 3D figure
plot_potentials = True  # neutron + proton potential structure figures
plot_grid = True        # point distribution of the grid

def main():
    clock = time.perf_counter
    run_start = clock()
    results = Schroedinger(r_fm, grid, V0, R0, a, m, k=k, spin_orbit=spin_orbit,
                           lambda_so=lambda_so, particle=particle, Z=Z_core, Rc=Rc,
                           beta2=beta2, grid_type=grid_type, grid_params=grid_params)
    timings = results["timings"]
    mesh = results["mesh"]
    potential = results["potential"]
    print(f"Grid: {mesh.describe()}")
    print(f"Potential: {potential.describe()}")
    print(f"LOBPCG: {results['solver_iterations']} iterations, "
          f"max residual {results['solver_max_residual']:.1e} MeV")

    # Rotate each degenerate level into J_z eigenstates (still eigenstates of H),
    # so every state carries a definite m_j. Done first so all later analysis and
    # the orbital plots use the m_j-resolved states.
    t = clock()
    zproj, results["wavefunctions"] = Total_angular_momentum_z(
        results["wavefunctions"], results["energies"], mesh, tol=degeneracy_tol)
    timings["Quantum numbers: J_z (m_j)"] = clock() - t

    t = clock()
    radial = [Radial_quantum_number(psi, (results["x"], results["y"], results["z"])) for psi in results["wavefunctions"]]
    timings["Quantum numbers: radial"] = clock() - t

    t = clock()
    orbital = Orbital_angular_momentum(results["wavefunctions"], mesh)
    timings["Quantum numbers: orbital L"] = clock() - t

    t = clock()
    total = Total_angular_momentum(results["wavefunctions"], mesh) if spin_orbit else None
    timings["Quantum numbers: total J"] = clock() - t

    energies = results["energies"]
    states = np.arange(1, len(energies) + 1)
    mj = np.array([z["mj_round"] for z in zproj])
    n = [r["n_r"] + 1 for r in radial]
    l = [o["l"] for o in orbital]
    j = [tj["j"] for tj in total] if spin_orbit else [np.nan]*len(energies)

    # Timing output is saved independently of the numerical-results flag.
    results_dir = Path(__file__).resolve().parent / "Results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save numerical results
    t = clock()
    if save_results:
        saved = {key: val for key, val in results.items() if key not in ("mesh", "potential")}
        saved.update(mesh.info())
        saved.update(potential.info())
        np.savez_compressed(results_dir / "results.npz", **saved, mj=mj)

        # <J_z>/hbar of the J_z-rotated states and spin-component weights
        W = mesh.weights()
        jz = [z["mj"] for z in zproj]
        w_up, w_down = [], []
        for psi in results["wavefunctions"]:
            spinor = psi if psi.ndim == 4 else psi[np.newaxis]
            w = np.array([np.sum(np.abs(c)**2*W) for c in spinor])
            w = w / w.sum()
            w_up.append(w[0])
            w_down.append(w[1] if len(w) == 2 else 0.0)

        energy_table = np.column_stack((states, n, l, j, jz, mj, energies, w_up, w_down))
        np.savetxt(results_dir / "results.csv", energy_table, delimiter=",",
                   header="state,n,l,j,jz,jz_QN,energy_MeV,w_up,w_down", comments="",
                   fmt=["%d", "%d", "%d", "%.1f", "%.4f", "%.1f", "%.10e", "%.3e", "%.3e"])

    timings["Save numerical results"] = clock() - t

    # Potential structure plots (neutron: WS, proton: WS + Coulomb)
    t = clock()
    if plot_potentials and (show_plot or save_results):
        Plot_potentials(V0, R0, a, Z_core, Rc, r_fm, beta2=beta2,
                        save_dir=results_dir if save_results else None, show=show_plot)
    timings["Plot potentials"] = clock() - t

    # Grid point distribution
    t = clock()
    if plot_grid and (show_plot or save_results):
        fig = Plot_grid(mesh, R0=R0, potential=potential,
                        save_path=results_dir / "grid.pdf" if save_results else None,
                        show=show_plot)
        plt.close(fig)
    timings["Plot grid"] = clock() - t

    # Energy spectrum plot. With beta2 != 0 only m_j (= Omega) and parity are exact
    # quantum numbers; n, l, j are those of the dominant spherical component.
    shape_text = "" if beta2 == 0 else f", $\\beta_2$ = {beta2:+.2f}, {potential.shape_name}"
    t = clock()
    if show_plot or save_results:
        fig, ax = Plot_energy_spectrum(
            energies,
            n=n,
            l=l,
            j=j if spin_orbit else None,
            m=[z["mj_round"] if z["Jz_std"] <= mixed_tol else z["mj"] for z in zproj],
            m_exact=[z["Jz_std"] <= mixed_tol for z in zproj],
            max_width=8,
            title=f"Energy spectrum of computed eigenstates ({particle}{shape_text})",
            savepath=results_dir / "energy_spectrum.pdf" if save_results else None,
            show=show_plot)
        plt.close(fig)

    timings["Plot energy spectrum"] = clock() - t

    # Orbital wavefunction plots: one main 2x2 page per eigenstate
    t = clock()
    if show_plot or save_results:
        x, y, z = results["x"], results["y"], results["z"]
        pdf = PdfPages(results_dir / "all_orbitals.pdf") if save_results else None

        try:
            for i, psi in enumerate(results["wavefunctions"]):

                state = i + 1
                energy = energies[i]
                rho_max = density_max(psi)

                if plot_type == "2D":
                    fig = Plot_orbitals_2D(x, y, z, psi, state=state, energy=energy,
                                           rho_max=rho_max, show=False, particle=particle)
                else:
                    fig = Plot_orbitals(x, y, z, psi, state=state, energy=energy,
                                        rho_max=rho_max, show=False)

                if pdf is not None:
                    pdf.savefig(fig, bbox_inches="tight")

                if show_plot:
                    plt.show()

                plt.close(fig)

        finally:
            if pdf is not None:
                pdf.close()
    timings["Plot and save orbitals"] = clock() - t
    timings["Full program (wall time)"] = clock() - run_start

    # Exclude aggregate totals from bars to avoid double counting.
    sections = [(name, seconds) for name, seconds in timings.items()
                if name not in ("Solver total (including setup)", "Full program (wall time)")]
    names, seconds = zip(*sections)
    fig, ax = plt.subplots(figsize=(12, max(6, 0.42 * len(names))))
    bars = ax.barh(names, seconds)
    ax.invert_yaxis()
    ax.set_xlabel("Elapsed time [s]")
    total_time = timings["Full program (wall time)"]
    ax.set_title(f"Execution time by section\n" f"Total runtime: {total_time:.2f} s | " f"Grid: {grid} ({grid_type}) | k: {k} | Spin-orbit: {spin_orbit} | Particle: {particle} | beta2: {beta2:+g}")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.bar_label(bars, fmt="%.3g s", padding=3)
    ax.set_xlim(0, max(seconds) * 1.18 if max(seconds) else 1)
    fig.tight_layout()
    fig.savefig(results_dir / "execution_times.pdf", bbox_inches="tight")
    if show_plot:
        plt.show()
    plt.close(fig)

    np.savetxt(results_dir / "execution_times.csv",
               np.array(sections, dtype=object), fmt="%s", delimiter=",",
               header="section,seconds", comments="")


if __name__ == "__main__":
    main()
