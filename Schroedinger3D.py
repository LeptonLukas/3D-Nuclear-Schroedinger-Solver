import numpy as np
from scipy.sparse.linalg import eigsh
from Hamilton3D import Hamiltonian, Space
from pathlib import Path
import time
from scipy import constants as const

results_dir = Path(__file__).resolve().parent / "Results"
results_dir.mkdir(parents=True, exist_ok=True)

#consts
fm = 1e-15
MeV = const.electron_volt*1e6

def Schroedinger(r_fm, grid, V0, R0, a, m, k=10, spin_orbit=False, lambda_so=0.0,
                 particle="neutron", Z=0, Rc=None):
    clock = time.perf_counter
    timings = {}
    t_total = clock()
    t = clock()
    # Construct spatial grid
    X, Y, Zg, _, _ = Space(r_fm, grid)
    timings["Schroedinger: spatial grid"] = clock() - t

    # Construct Hamiltonian (Coulomb added for protons) and collect times
    H, hamiltonian_timings = Hamiltonian(r_fm, grid, V0, R0, a, m, spin_orbit=spin_orbit,
                                         lambda_so=lambda_so, particle=particle, Z=Z, Rc=Rc)
    timings.update(hamiltonian_timings)

    # Solve eigenvalue problem
    t = clock()
    energies, eigenvectors = eigsh(H, k=k, which="SA")
    timings["Eigenvalue solver (eigsh)"] = clock() - t

    # Sort states by increasing energy
    t = clock()
    order = np.argsort(energies)
    energies = energies[order]
    eigenvectors = eigenvectors[:, order]

    # Convert energies to MeV
    energies = energies / MeV
    timings["Sort eigenstates"] = clock() - t

    # Reshape into 3D wavefunctions
    t = clock()
    if spin_orbit:
        wavefunctions = np.array([eigenvectors[:, i].reshape((2,) + X.shape) for i in range(k)])
    else:
        wavefunctions = np.array([eigenvectors[:, i].reshape(X.shape) for i in range(k)])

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
            "Rc": R0 if Rc is None else Rc, "timings": timings}
