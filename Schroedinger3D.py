import numpy as np
from scipy.sparse.linalg import eigsh
from Hamilton3D import Hamiltonian, Space, SpectralHamiltonian
from Eigensolver import lobpcg, oscillator_block
from pathlib import Path
import time
from scipy import constants as const

results_dir = Path(__file__).resolve().parent / "Results"
results_dir.mkdir(parents=True, exist_ok=True)

#consts
fm = 1e-15
MeV = const.electron_volt*1e6

def Schroedinger(r_fm, grid, V0, R0, a, m, k=10, spin_orbit=False, lambda_so=0.0,
                 particle="neutron", Z=0, Rc=None, method="fft", tol=1e-6,
                 precond_shift=20.0, workers=-1):
    """Lowest k single-particle states on the Cartesian grid.

    method = "fft" : pseudo-spectral (FFT) kinetic energy and spin-orbit term,
                     matrix-free, solved with LOBPCG + k-space preconditioner
                     (see Hamilton3D.SpectralHamiltonian and Eigensolver.py).
                     tol is the LOBPCG residual tolerance in MeV.
    method = "fd"  : the original sparse 2nd-order finite differences + eigsh.
    """
    clock = time.perf_counter
    timings = {}
    t_total = clock()
    t = clock()
    # Construct spatial grid
    X, Y, Zg, _, _ = Space(r_fm, grid)
    timings["Schroedinger: spatial grid"] = clock() - t

    solver_info = {}
    if method == "fd":
        # Construct Hamiltonian (Coulomb added for protons) and collect times
        H, hamiltonian_timings = Hamiltonian(r_fm, grid, V0, R0, a, m, spin_orbit=spin_orbit,
                                             lambda_so=lambda_so, particle=particle, Z=Z, Rc=Rc)
        timings.update(hamiltonian_timings)

        # Solve eigenvalue problem
        t = clock()
        energies, eigenvectors = eigsh(H, k=k, which="SA")
        timings["Eigenvalue solver (eigsh)"] = clock() - t

        # Convert energies to MeV
        energies = energies / MeV
        eigenvectors = eigenvectors.T            # one state per row

    elif method == "fft":
        H = SpectralHamiltonian(r_fm, grid, V0, R0, a, m, spin_orbit=spin_orbit,
                                lambda_so=lambda_so, particle=particle, Z=Z, Rc=Rc,
                                workers=workers)
        timings.update(H.timings)

        # Start block: k wanted states + guard vectors (oscillator shells).
        # It is passed straight to lobpcg (not kept here) to save one block of memory.
        t = clock()
        n_block = min(k + max(8, k//4), H.shape[0] - 1)
        x = H.x
        shape = H.block_shape
        apply_H = lambda B: H.apply(B.reshape(shape(len(B)))).reshape(B.shape)
        apply_M = lambda B: H.precondition(B.reshape(shape(len(B))), precond_shift).reshape(B.shape)
        energies, eigenvectors, solver_info = lobpcg(
            apply_H, apply_M,
            oscillator_block(x, x, x, n_block, size_fm=R0, n_spin=H.n_spin, dtype=H.dtype),
            k, tol=tol)
        timings["Eigenvalue solver (LOBPCG)"] = clock() - t
        if not solver_info["converged"]:
            print(f"Warning: LOBPCG stopped after {solver_info['iterations']} iterations, "
                  f"max residual {solver_info['max_residual']:.2e} MeV (tol {tol:g})")
    else:
        raise ValueError("method must be 'fft' or 'fd'")

    # Sort states by increasing energy
    t = clock()
    order = np.argsort(energies)
    energies = energies[order]
    eigenvectors = eigenvectors[order]
    timings["Sort eigenstates"] = clock() - t

    # Reshape into 3D wavefunctions
    t = clock()
    if spin_orbit:
        wavefunctions = eigenvectors.reshape((k, 2) + X.shape)
    else:
        wavefunctions = eigenvectors.reshape((k,) + X.shape)

    timings["Reshape wavefunctions"] = clock() - t

    # Grid spacings in fm
    t = clock()
    dx = (X[1, 0, 0] - X[0, 0, 0]) / fm
    dy = (Y[0, 1, 0] - Y[0, 0, 0]) / fm
    dz = (Zg[0, 0, 1] - Zg[0, 0, 0]) / fm

    # Volume element in fm^3
    dV = dx*dy*dz

    # Normalize each eigenstate
    axes = tuple(range(1, wavefunctions.ndim))

    norms = np.sqrt(np.sum(np.abs(wavefunctions)**2, axis=axes) * dV)

    wavefunctions = wavefunctions / norms.reshape((k,) + (1,) * (wavefunctions.ndim - 1))
    timings["Normalize wavefunctions"] = clock() - t
    timings["Solver total (including setup)"] = clock() - t_total

    return {"energies": energies, "wavefunctions": wavefunctions,
            "x": X[:, 0, 0] / fm, "y": Y[0, :, 0] / fm, "z": Zg[0, 0, :] / fm,
            "V0": V0, "R0": R0, "a": a, "m": m, "grid": grid, "r_fm": r_fm,
            "spin_orbit": spin_orbit, "particle": particle, "Z": Z,
            "Rc": R0 if Rc is None else Rc, "method": method,
            "solver_iterations": solver_info.get("iterations", -1),
            "solver_max_residual": solver_info.get("max_residual", np.nan),
            "timings": timings}
