import numpy as np
from Grid3D import Grid3D
from Potential3D import Potential, WoodsSaxonPotential
from Hamilton3D import SpectralHamiltonian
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
                 particle="neutron", Z=0, Rc=None, grid_type="linear", grid_params=None,
                 tol=1e-6, precond_shift=20.0, workers=-1, *, beta2=0.0, potential=None):
    """Lowest k single-particle states on the Cartesian grid.

    Pseudo-spectral (Fourier) kinetic energy and spin-orbit term, matrix-free,
    solved with LOBPCG + exact kinetic-energy preconditioner (see
    Hamilton3D.SpectralHamiltonian and Eigensolver.py).

    grid        : points per axis, or a ready Grid3D (then r_fm, grid_type and
                  grid_params are not used)
    grid_type   : distribution of the points along each axis:
                  "linear", "gauss", "ws", "poisson", "ho" (see Grid3D.point_density)
    grid_params : dict with eps and the parameters of that distribution
    tol         : LOBPCG residual tolerance in MeV

    Keyword-only (the positional order above is that of the grid version, so
    older calls keep their meaning):
    beta2       : axial (quadrupole) deformation of the Woods-Saxon well along z:
                  > 0 prolate, < 0 oblate, 0 spherical (see Potential3D.py)
    potential   : optional ready Potential3D.Potential object; it replaces the
                  Woods-Saxon built from V0, R0, a, beta2, particle, Z, Rc. Its own
                  V0, R0, a, particle, Z, Rc, beta2 (where it has them) are the
                  ones recorded in the results, and its R0 sets the size of the
                  LOBPCG start block.

    Any grid type works with any potential: the potential is evaluated at the
    grid points, and the Hamiltonian only needs the fields on the grid.

    The wavefunctions are returned as values at the grid points, normalised
    with the quadrature weights: sum |psi|^2 wx wy wz = 1 (weights in results).
    """
    clock = time.perf_counter
    timings = {}
    t_total = clock()
    t = clock()
    # Construct spatial grid
    if isinstance(grid, Grid3D):
        mesh = grid
    else:
        mesh = Grid3D.cube(r_fm, grid, grid_type, **(grid_params or {}))
    timings["Schroedinger: spatial grid"] = clock() - t

    # Potential fields on the grid (Potential3D), then the operator (Hamilton3D)
    if potential is None:
        potential = WoodsSaxonPotential(V0, R0, a, beta2=beta2, particle=particle, Z=Z, Rc=Rc)
    elif not isinstance(potential, Potential):
        raise TypeError("potential must be a Potential3D.Potential")
    # Parameters of the potential actually used (a ready `potential` may differ
    # from the V0, R0, a, particle, Z, Rc arguments)
    used = {name: getattr(potential, name, default) for name, default in
            (("V0", V0), ("R0", R0), ("a", a), ("particle", particle), ("Z", Z),
             ("Rc", R0 if Rc is None else Rc), ("beta2", np.nan))}
    fields = potential.on_grid(mesh, spin_orbit=spin_orbit, lambda_so=lambda_so)
    timings.update(fields.timings)

    H = SpectralHamiltonian(mesh, fields, m, workers=workers)
    timings.update(H.timings)

    # Start block: k wanted states + guard vectors (oscillator shells).
    # It is passed straight to lobpcg (not kept here) to save one block of memory.
    t = clock()
    n_block = min(k + max(8, k//4), H.shape[0] - 1)
    shape = H.block_shape
    weights = None if mesh.uniform else tuple(ax.w for ax in mesh.axes)
    apply_H = lambda B: H.apply(B.reshape(shape(len(B)))).reshape(B.shape)
    apply_M = lambda B: H.precondition(B.reshape(shape(len(B))), precond_shift).reshape(B.shape)
    energies, eigenvectors, solver_info = lobpcg(
        apply_H, apply_M,
        oscillator_block(mesh.x, mesh.y, mesh.z, n_block, size_fm=used["R0"], n_spin=H.n_spin,
                         dtype=H.dtype, weights=weights),
        k, tol=tol)
    timings["Eigenvalue solver (LOBPCG)"] = clock() - t
    if not solver_info["converged"]:
        print(f"Warning: LOBPCG stopped after {solver_info['iterations']} iterations, "
              f"max residual {solver_info['max_residual']:.2e} MeV (tol {tol:g})")

    # Sort states by increasing energy
    t = clock()
    order = np.argsort(energies)
    energies = energies[order]
    eigenvectors = eigenvectors[order]
    timings["Sort eigenstates"] = clock() - t

    # Reshape into 3D wavefunctions and undo the weights: psi = phi / sqrt(w)
    t = clock()
    wavefunctions = eigenvectors.reshape((k, H.n_spin) + mesh.shape) / mesh.sqrt_weights()
    if not spin_orbit:
        wavefunctions = wavefunctions[:, 0]
    timings["Reshape wavefunctions"] = clock() - t

    # Normalise each eigenstate, sum |psi|^2 w = 1 (LOBPCG vectors are already
    # orthonormal; this only removes round-off)
    t = clock()
    W = mesh.weights()
    axes = tuple(range(1, wavefunctions.ndim))
    norms = np.sqrt(np.sum(np.abs(wavefunctions)**2 * W, axis=axes))
    wavefunctions = wavefunctions / norms.reshape((k,) + (1,) * (wavefunctions.ndim - 1))
    timings["Normalize wavefunctions"] = clock() - t
    timings["Solver total (including setup)"] = clock() - t_total

    ax0 = mesh.axes[0]
    return {"energies": energies, "wavefunctions": wavefunctions,
            "x": mesh.x.copy(), "y": mesh.y.copy(), "z": mesh.z.copy(),
            "wx": mesh.axes[0].w, "wy": mesh.axes[1].w, "wz": mesh.axes[2].w,
            "mesh": mesh,                     # Grid3D object (not saved to .npz)
            "potential": potential,           # Potential3D object (not saved to .npz)
            "grid_type": ax0.kind, "grid_eps": ax0.eps,
            "grid_params": dict(ax0.params),
            "V0": used["V0"], "R0": used["R0"], "a": used["a"], "m": m,
            "grid": mesh.shape[0], "r_fm": r_fm, "beta2": used["beta2"],
            "spin_orbit": spin_orbit, "particle": used["particle"], "Z": used["Z"],
            "Rc": used["Rc"],
            "solver_iterations": solver_info.get("iterations", -1),
            "solver_max_residual": solver_info.get("max_residual", np.nan),
            "timings": timings}
