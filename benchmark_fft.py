"""Benchmark: finite-difference vs FFT (pseudo-spectral) Laplacian.

For each grid size, the lowest k states of the default test case (neutron,
Woods-Saxon + spin-orbit, box +-15 fm) are computed with

  fd        : sparse 2nd-order finite differences + scipy eigsh (previous code)
  fft       : matrix-free FFT Hamiltonian + LOBPCG (new default)
  fft-eigsh : the same FFT Hamiltonian, but solved with eigsh (optional, shows
              that the FFT operator alone does not speed up ARPACK)

Every run executes in a fresh subprocess so that wall time and peak memory
(max RSS) are measured cleanly. Energies are compared with an independent
1D radial reference. The reference exists only because this test potential
happens to be spherical; it is used to measure the error of the 3D
Cartesian solvers and plays no part in the solver itself.

Usage:
    python benchmark_fft.py                                  # default grids
    python benchmark_fft.py --fd 25 35 --fft 17 21 25 31 --fft-eigsh 25
Writes Results/benchmark_fft.csv and Results/benchmark_fft.pdf.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import constants as const
from scipy.linalg import eigh_tridiagonal
from scipy.special import expit

HERE = Path(__file__).resolve().parent
MeV = const.electron_volt*1e6
fm = 1e-15

# Test case (same physics as Exec.py, neutron)
CASE = dict(r_fm=15.0, V0=50.0, R0=6.0, a=0.65, lambda_so=0.5, k=30)


# ---------------------------------------------------------------------------
# Independent reference: radial equation for u(r) = r R(r), very fine grid
# ---------------------------------------------------------------------------

def radial_reference(V0, R0, a, m, lambda_so, k, lmax=8, r_max=40.0, h=0.004):
    """Lowest k energies (with 2j+1 multiplicity) of the spherical Woods-Saxon
    + spin-orbit problem, 2nd-order FD in r with Richardson extrapolation (h, h/2)."""
    c = const.hbar**2/(2*m)/(MeV*fm**2)

    def levels(step):
        n = int(round(r_max/step)) - 1
        r = step*np.arange(1, n + 1)
        f = expit(-(r - R0)/a)
        V = -V0*f
        dVdr = (V0/a)*f*(1 - f)
        out = {}
        for l in range(lmax + 1):
            for j in ([l + 0.5, l - 0.5] if l > 0 else [0.5]):
                ls = 0.5*(j*(j + 1) - l*(l + 1) - 0.75)
                d = 2*c/step**2 + V + c*l*(l + 1)/r**2 - lambda_so*dVdr/r*ls
                e = -c/step**2*np.ones(n - 1)
                E = eigh_tridiagonal(d, e, select="v", select_range=(-V0 - 1, 0.0), eigvals_only=True)
                for nr, En in enumerate(E):
                    out[(nr, l, j)] = En
        return out

    A, B = levels(h), levels(h/2)
    E = []
    for key, Eb in B.items():
        if key in A:
            E += [(4*Eb - A[key])/3]*int(2*key[2] + 1)
    return np.sort(E)[:k]


# ---------------------------------------------------------------------------
# One run (executed in a subprocess)
# ---------------------------------------------------------------------------

def _single_run(method, grid):
    import resource
    import time
    sys.path.insert(0, str(HERE))
    from Schroedinger3D import Schroedinger
    m = const.neutron_mass
    c = CASE
    t = time.perf_counter()
    if method == "fft-eigsh":
        from scipy.sparse.linalg import eigsh
        from Hamilton3D import SpectralHamiltonian
        H = SpectralHamiltonian(c["r_fm"], grid, c["V0"], c["R0"], c["a"], m,
                                spin_orbit=True, lambda_so=c["lambda_so"])
        E = np.sort(eigsh(H, k=c["k"], which="SA")[0])
        iterations = -1
    else:
        res = Schroedinger(c["r_fm"], grid, c["V0"], c["R0"], c["a"], m, k=c["k"],
                           spin_orbit=True, lambda_so=c["lambda_so"], method=method)
        E = res["energies"]
        iterations = int(res["solver_iterations"])
    seconds = time.perf_counter() - t
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    print(json.dumps({"method": method, "grid": grid, "seconds": seconds,
                      "peak_MB": peak_mb, "iterations": iterations, "energies": list(map(float, E))}))


def run(method, grid):
    out = subprocess.run([sys.executable, __file__, "--single", method, str(grid)],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fd", type=int, nargs="*", default=[25, 35, 45])
    p.add_argument("--fft", type=int, nargs="*", default=[17, 21, 25, 31, 35, 45])
    p.add_argument("--fft-eigsh", type=int, nargs="*", default=[25])
    p.add_argument("--single", nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.single:
        _single_run(args.single[0], int(args.single[1]))
        return

    c = CASE
    ref = radial_reference(c["V0"], c["R0"], c["a"], const.neutron_mass, c["lambda_so"], c["k"])
    rows = []
    print(f"{'method':>10} {'grid':>5} {'dx [fm]':>8} {'time [s]':>9} {'peak MB':>8} {'iter':>5} "
          f"{'max|dE| [MeV]':>14} {'mean|dE| [MeV]':>15}")
    jobs = [("fd", g) for g in args.fd] + [("fft", g) for g in args.fft] + \
           [("fft-eigsh", g) for g in args.fft_eigsh]
    for method, grid in jobs:
        r = run(method, grid)
        err = np.abs(np.array(r["energies"]) - ref)
        dx = 2*c["r_fm"]/(grid - 1)
        rows.append((method, grid, dx, r["seconds"], r["peak_MB"], r["iterations"], err.max(), err.mean()))
        print(f"{method:>10} {grid:5d} {dx:8.3f} {r['seconds']:9.2f} {r['peak_MB']:8.0f} "
              f"{r['iterations']:5d} {err.max():14.2e} {err.mean():15.2e}", flush=True)

    results_dir = HERE/"Results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir/"benchmark_fft.csv", "w") as f:
        f.write("method,grid,dx_fm,seconds,peak_MB,iterations,max_abs_error_MeV,mean_abs_error_MeV\n")
        for row in rows:
            f.write(",".join(str(v) for v in row) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    styles = {"fd": ("o-", "#D55E00", "finite differences + eigsh"),
              "fft": ("s-", "#0072B2", "FFT + LOBPCG"),
              "fft-eigsh": ("^", "#999999", "FFT + eigsh")}
    for method, (mk, col, label) in styles.items():
        sel = [r for r in rows if r[0] == method]
        if not sel:
            continue
        g = [r[1] for r in sel]
        axes[0].semilogy(g, [r[6] for r in sel], mk, color=col, label=label)
        axes[1].loglog([r[3] for r in sel], [r[6] for r in sel], mk, color=col, label=label)
        for r in sel:
            axes[1].annotate(f"{r[1]}", (r[3], r[6]), textcoords="offset points", xytext=(4, 4),
                             fontsize=8, color=col)
    axes[0].set(xlabel="grid points per axis", ylabel="max |E - E_ref| over the lowest states [MeV]",
                title="Accuracy vs grid size")
    axes[1].set(xlabel="wall time of the solve [s]", ylabel="max |E - E_ref| [MeV]",
                title="Accuracy vs run time (labels: grid size)")
    for ax in axes:
        ax.grid(which="both", alpha=0.25)
        ax.legend()
    fig.suptitle(f"Neutron, Woods-Saxon + spin-orbit, box ±{c['r_fm']:g} fm, k = {c['k']}")
    fig.tight_layout()
    fig.savefig(results_dir/"benchmark_fft.pdf")
    print(f"\nSaved {results_dir/'benchmark_fft.csv'} and {results_dir/'benchmark_fft.pdf'}")


if __name__ == "__main__":
    main()
