
import numpy as np
from pathlib import Path
from scipy import constants as const
from Schroedinger3D import Schroedinger
from Plot3D import (Plot_orbitals, Plot_orbitals_2D, Plot_potentials,
                    Plot_energy_spectrum, density_max)
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from Quantumnumber import (Orbital_angular_momentum, Total_angular_momentum,
                           Total_angular_momentum_z, Radial_quantum_number)
import time
import argparse

parser = argparse.ArgumentParser(description="3D Schrödinger solver")
parser.add_argument("--grid", type=int, default=25,
                    help="Number of grid points per spatial dimension "
                         "(with --method fft, sizes with small prime factors such as 24, 25, 32, 35, 45 are fastest)")
parser.add_argument("--particle", choices=("neutron", "proton"), default="neutron",
                    help="Nucleon type; protons also feel the Coulomb repulsion")
parser.add_argument("--method", choices=("fft", "fd"), default="fft",
                    help="Derivatives: 'fft' = pseudo-spectral, matrix-free + LOBPCG (default); "
                         "'fd' = sparse 2nd-order finite differences + eigsh (previous method)")

args = parser.parse_args()

# Particle
particle = args.particle
m = const.proton_mass if particle == "proton" else const.neutron_mass

# Woods-Saxon potential
V0 = 50.0      # MeV
R0 = 6         # fm
a = 0.65       # fm

# Coulomb repulsion (protons only): uniformly charged sphere
Z_core = 18    # charge number seen by the proton (e.g. Z - 1 of the nucleus)
Rc = R0        # charge radius [fm]

# Physical space
r_fm = 15      # Half-width of spatial box [fm]
grid = args.grid   # Grid points along each axis
method = args.method   # "fft" converges much faster with grid than "fd" (see benchmark_fft.py)

# Numerical parameters
k = 30       # Number of eigenstates

# Spin-orbit parameters
spin_orbit = True
lambda_so = 0.5    # fm^2, initial test value

# Quantum-number analysis
qn_method = "spectral"   # "spectral" (FFT derivative, accurate) or "fd" (Hamiltonian stencil)
degeneracy_tol = 1e-4    # MeV; states closer than this are treated as one level for m_j
mixed_tol = 0.1          # Jz spread above which m_j is reported as <J_z> (not a sharp value)

# Output and visualization
show_plot = False
save_results = True
plot_type = "2D"        # "2D" -> main 2x2 figure, otherwise the 3-panel 3D figure
plot_potentials = True  # neutron + proton potential structure figures

def main():
    clock = time.perf_counter
    run_start = clock()
    results = Schroedinger(r_fm, grid, V0, R0, a, m, k=k, spin_orbit=spin_orbit,
                           lambda_so=lambda_so, particle=particle, Z=Z_core, Rc=Rc,
                           method=method)
    timings = results["timings"]

    # Rotate each degenerate level into J_z eigenstates (still eigenstates of H),
    # so every state carries a definite m_j. Done first so all later analysis and
    # the orbital plots use the m_j-resolved states.
    t = clock()
    zproj, results["wavefunctions"] = Total_angular_momentum_z(
        results["wavefunctions"], results["energies"], r_fm, grid,
        tol=degeneracy_tol, method=qn_method)
    timings["Quantum numbers: J_z (m_j)"] = clock() - t

    t = clock()
    radial = [Radial_quantum_number(psi, (results["x"], results["y"], results["z"])) for psi in results["wavefunctions"]]
    timings["Quantum numbers: radial"] = clock() - t

    t = clock()
    orbital = Orbital_angular_momentum(results["wavefunctions"], r_fm, grid, method=qn_method)
    timings["Quantum numbers: orbital L"] = clock() - t

    t = clock()
    total = Total_angular_momentum(results["wavefunctions"], r_fm, grid, method=qn_method) if spin_orbit else None
    timings["Quantum numbers: total J"] = clock() - t

    energies = results["energies"]
    states = np.arange(1, len(energies) + 1)
    mj = np.array([z["mj_round"] for z in zproj])

    # Timing output is saved independently of the numerical-results flag.
    results_dir = Path(__file__).resolve().parent / "Results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save numerical results
    t = clock()
    if save_results:
        np.savez_compressed(results_dir / "results.npz", **results, mj=mj)

        energy_table = np.column_stack((states, energies, mj))
        np.savetxt(results_dir / "energies.csv", energy_table, delimiter=",",
                   header="state,energy_MeV,m", comments="", fmt=["%d", "%.10e", "%.1f"])
    timings["Save numerical results"] = clock() - t

    # Potential structure plots (neutron: WS, proton: WS + Coulomb)
    t = clock()
    if plot_potentials and (show_plot or save_results):
        Plot_potentials(V0, R0, a, Z_core, Rc, r_fm,
                        save_dir=results_dir if save_results else None, show=show_plot)
    timings["Plot potentials"] = clock() - t

    # Energy spectrum plot
    t = clock()
    if show_plot or save_results:
        fig, ax = Plot_energy_spectrum(
            energies,
            n=[r["n_r"] + 1 for r in radial],
            l=[o["l"] for o in orbital],
            j=[tj["j"] for tj in total] if spin_orbit else None,
            m=[z["mj_round"] if z["Jz_std"] <= mixed_tol else z["mj"] for z in zproj],
            m_exact=[z["Jz_std"] <= mixed_tol for z in zproj],
            max_width=8,
            title=f"Energy spectrum of computed eigenstates ({particle})",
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
    ax.set_title(f"Execution time by section\n" f"Total runtime: {total_time:.2f} s | " f"Grid: {grid} | k: {k} | Spin-orbit: {spin_orbit} | Particle: {particle} | Method: {method}")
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
