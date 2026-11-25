import numpy as np
from Hamilton3D import Angular_momentum, Space
from scipy.linalg import eigh
from scipy.ndimage import map_coordinates
from scipy.signal import savgol_filter, find_peaks
import time


# ---------------------------------------------------------------------------
# Angular-momentum operators used for the quantum-number ANALYSIS
# ---------------------------------------------------------------------------
#
# The second-order central-difference L from Hamilton3D underestimates
# <L^2> strongly on coarse grids (on a 25^3 grid over +-15 fm: p -> 1.75
# instead of 2, d -> 4.8 instead of 6, f -> 8.5 instead of 12). Because J^2
# was built from the same L, f states were rounded down and labelled
# "d5/2". The quantum numbers are therefore evaluated with a spectral (FFT)
# derivative, which is exact for band-limited functions and gives
# l(l+1) = 0, 2, 6, 12 to better than 1% on the same grid. The wavefunctions
# vanish at the box edge, so the periodic FFT derivative is appropriate.
# With method="fft" (Hamilton3D.SpectralHamiltonian) the Hamiltonian uses the
# same spectral derivative; with method="fd" it keeps the finite differences.

def _L_operator(r_fm, grid, method="spectral"):
    """Return a function L(f, comps) that applies the dimensionless orbital
    angular-momentum components L_i/hbar (i in comps, 0=x, 1=y, 2=z) to a
    scalar 3D array f of shape (grid, grid, grid).

    method = "spectral" : FFT derivative (recommended for labelling)
    method = "fd"       : the central-difference operators of Hamilton3D
    """
    X, Y, Z, _, _ = Space(r_fm, grid)
    shape = X.shape

    if method == "fd":
        Lmats = Angular_momentum(X, Y, Z)

        def L(f, comps=(0, 1, 2)):
            flat = f.ravel()
            return tuple((Lmats[c] @ flat).reshape(shape) for c in comps)
        return L

    if method != "spectral":
        raise ValueError("method must be 'spectral' or 'fd'")

    steps = (X[1, 0, 0] - X[0, 0, 0], Y[0, 1, 0] - Y[0, 0, 0], Z[0, 0, 1] - Z[0, 0, 0])
    wavenumbers = []
    for axis, (N, h) in enumerate(zip(shape, steps)):
        k = 2*np.pi*np.fft.fftfreq(N, d=h)
        if N % 2 == 0:
            k[N//2] = 0.0          # drop the unpaired Nyquist mode
        s = [1, 1, 1]
        s[axis] = N
        wavenumbers.append(k.reshape(s))

    def d(f, axis):
        return np.fft.ifft(1j*wavenumbers[axis]*np.fft.fft(f, axis=axis), axis=axis)

    def L(f, comps=(0, 1, 2)):
        need = set()
        for c in comps:
            need |= {0: {1, 2}, 1: {0, 2}, 2: {0, 1}}[c]
        D = {ax: d(f, ax) for ax in need}
        out = []
        for c in comps:
            if c == 0:
                out.append(-1j*(Y*D[2] - Z*D[1]))
            elif c == 1:
                out.append(-1j*(Z*D[0] - X*D[2]))
            else:
                out.append(-1j*(X*D[1] - Y*D[0]))
        return tuple(out)
    return L


def _as_spinor(psi):
    """Return psi with a leading component axis: (n_comp, N, N, N)."""
    return psi[np.newaxis, ...] if psi.ndim == 3 else psi


def _apply_J(psi, L, comp):
    """Apply J_comp/hbar = L_comp + S_comp to a spinor (2, N, N, N), or
    L_comp to a scalar wavefunction (1, N, N, N)."""
    Lpsi = np.array([L(c, (comp,))[0] for c in psi])
    if psi.shape[0] == 1:
        return Lpsi
    up, down = psi
    if comp == 0:
        S = np.array([0.5*down, 0.5*up])
    elif comp == 1:
        S = np.array([-0.5j*down, 0.5j*up])
    else:
        S = np.array([0.5*up, -0.5*down])
    return Lpsi + S


# ---------------------------------------------------------------------------
# Quantum numbers
# ---------------------------------------------------------------------------

def Orbital_angular_momentum(wavefunctions, r_fm, grid, method="spectral"):
    L = _L_operator(r_fm, grid, method)

    results = []
    for i, psi in enumerate(wavefunctions):
        spinor = _as_spinor(psi)
        norm = np.sum(np.abs(spinor)**2)

        # <L^2> = sum_i ||L_i psi||^2   (L_i Hermitian)
        L2_exp = 0.0
        for component in spinor:
            for Lpsi in L(component):
                L2_exp += np.vdot(Lpsi, Lpsi).real
        L2_exp /= norm

        # Solve l(l+1) = <L^2>/hbar^2
        l_est = (-1 + np.sqrt(1 + 4*L2_exp)) / 2
        l = int(np.rint(l_est))
        error = abs(L2_exp - l*(l+1))

        results.append({"state": i + 1, "L2": L2_exp, "l_est": l_est, "l": l, "error": error})

    return results


def Total_angular_momentum(wavefunctions, r_fm, grid, method="spectral"):
    L = _L_operator(r_fm, grid, method)

    results = []
    for i, psi in enumerate(wavefunctions):

        if psi.ndim != 4 or psi.shape[0] != 2:
            raise ValueError("Total angular momentum requires two-component spinor wavefunctions.")

        norm = np.vdot(psi, psi).real

        # J^2 psi = sum_i J_i (J_i psi)
        J2psi = np.zeros_like(psi, dtype=complex)
        for comp in (0, 1, 2):
            J2psi += _apply_J(_apply_J(psi, L, comp), L, comp)

        J2_exp = np.vdot(psi, J2psi).real / norm
        j_est = (-1 + np.sqrt(1 + 4*J2_exp)) / 2
        # Nearest allowed half-integer
        j = max(0.5, round(j_est - 0.5) + 0.5)
        error = abs(J2_exp - j*(j+1))
        variance = np.vdot(J2psi, J2psi).real / norm - J2_exp**2
        J2_std = np.sqrt(max(0.0, variance))

        results.append({"state": i + 1, "J2": J2_exp, "j_est": j_est, "j": j,
                        "error": error, "J2_std": J2_std})
    return results


def Total_angular_momentum_z(wavefunctions, energies, r_fm, grid, tol=1e-4,
                             method="spectral"):
    """z-projection of the total angular momentum, m_j = <J_z>/hbar.

    eigsh returns an arbitrary orthonormal basis inside each degenerate
    level, so <J_z> of the raw eigenvectors is generally not a good quantum
    number. Within every group of degenerate states (|E_i - E_j| < tol MeV)
    J_z is therefore diagonalised, and the eigenvectors are rotated into
    J_z eigenstates. The rotated states are still exact eigenstates of H.

    For scalar (no spin) wavefunctions this returns m_l = <L_z>/hbar instead.

    Note: the Cartesian grid has cubic, not spherical, symmetry. Levels with
    j >= 5/2 can be split (e.g. f7/2 -> 2 + 4 + 2), and a split sub-level
    may mix m_j values that differ by 4 (C4 symmetry about z). Such
    states have a non-zero Jz_std. m_j is exact when Jz_std is ~0.

    Returns
    -------
    results : list of dicts with keys
        state, mj (<J_z>), mj_round (nearest allowed value),
        Jz_std (sqrt(<J_z^2> - <J_z>^2)), group (degenerate-level index)
    rotated : array of the J_z-diagonal wavefunctions, same shape as input
    """
    L = _L_operator(r_fm, grid, method)
    wavefunctions = np.asarray(wavefunctions)
    spin = wavefunctions.ndim == 5
    energies = np.asarray(energies)

    # Group consecutive (sorted) degenerate states
    order = np.argsort(energies)
    groups, current = [], [order[0]]
    for prev, idx in zip(order[:-1], order[1:]):
        if abs(energies[idx] - energies[prev]) < tol:
            current.append(idx)
        else:
            groups.append(current)
            current = [idx]
    groups.append(current)

    rotated = wavefunctions.astype(complex).copy()
    results = [None]*len(wavefunctions)

    for g, members in enumerate(groups):
        block = np.array([_as_spinor(wavefunctions[i]) for i in members])
        Jblock = np.array([_apply_J(b, L, 2) for b in block])

        n = len(members)
        B = block.reshape(n, -1)
        JB = Jblock.reshape(n, -1)

        M = B.conj() @ JB.T          # <a|Jz|b>
        M = (M + M.conj().T) / 2     # remove round-off anti-Hermitian part
        S = B.conj() @ B.T           # overlap (handles any normalisation)
        S = (S + S.conj().T) / 2

        mj, U = eigh(M, S)

        new = U.T @ B                # rotated states, one per row
        Jnew = U.T @ JB              # J_z applied to the rotated states

        for a, idx in enumerate(members):
            v, Jv = new[a], Jnew[a]
            norm = np.vdot(v, v).real
            Jz2 = np.vdot(Jv, Jv).real / norm
            std = np.sqrt(max(0.0, Jz2 - mj[a]**2))
            if spin:
                mj_round = np.floor(mj[a]) + 0.5     # nearest half-integer
            else:
                mj_round = float(np.rint(mj[a]))     # nearest integer
            results[idx] = {"state": idx + 1, "mj": mj[a], "mj_round": mj_round,
                            "Jz_std": std, "group": g}
            rotated[idx] = v.reshape(wavefunctions[idx].shape)

    return results, rotated


def Radial_quantum_number(psi,coords,n_radial=240,n_angles=600,r_max=None,threshold=0.12):
    """
    Estimate radial quantum number from a Cartesian
    scalar wavefunction or two-component spinor.

    coords: (x, y, z) coordinate arrays in fm
    """

    x, y, z = coords

    # Spinor representation
    if psi.ndim == 3:
        psi = psi[np.newaxis, ...]

    # Stay inside the Cartesian box
    if r_max is None:
        r_max = 0.85 * min(x.max(), y.max(), z.max())

    # Radial sampling
    r = np.linspace(0.05, r_max, n_radial)
    # Approximately uniform angular directions
    i = np.arange(n_angles)
    cos_theta = 1 - 2*(i + 0.5)/n_angles
    phi = np.pi*(3 - np.sqrt(5))*i
    sin_theta = np.sqrt(1 - cos_theta**2)

    nx = sin_theta * np.cos(phi)
    ny = sin_theta * np.sin(phi)
    nz = cos_theta

    # Sample the Cartesian wavefunction on spheres
    px = r[:, None] * nx[None, :]
    py = r[:, None] * ny[None, :]
    pz = r[:, None] * nz[None, :]

    ix = (px - x[0]) / (x[1] - x[0])
    iy = (py - y[0]) / (y[1] - y[0])
    iz = (pz - z[0]) / (z[1] - z[0])

    positions = np.array([ix, iy, iz])

    sampled = []

    for component in psi:
        values = map_coordinates(component,positions,order=1,mode="nearest")
        sampled.append(values)

    # Shape: (spin, radial, angular)
    sampled = np.asarray(sampled)

    # Radial norm for choosing a reference radius
    radial_norm = np.sqrt(np.mean(np.sum(np.abs(sampled)**2, axis=0),axis=1))
    # Choose reference where r*|R(r)| is largest
    ref_index = np.argmax(r * radial_norm)
    reference = sampled[:, ref_index, :]
    reference_norm = np.sqrt(np.mean(np.sum(np.abs(reference)**2, axis=0)))

    # Project all spherical samples onto the
    # reference angular spinor
    overlap = np.mean(np.sum(np.conj(reference[:, None, :]) * sampled,axis=0),axis=1)

    # Reduced radial amplitude u(r), up to scaling
    u = r * overlap / reference_norm

    # The ideal radial amplitude has a constant
    # complex phase, which we remove
    phase = np.angle(u[ref_index])
    u = np.real(u * np.exp(-1j*phase))

    # Smooth numerical interpolation noise
    u = savgol_filter(u, 11, 3)
    if np.max(np.abs(u)) == 0:
        raise ValueError("Vanishing radial amplitude")
    u /= np.max(np.abs(u))

    # Identify significant positive and negative lobes
    positive, _ = find_peaks(u, height=threshold, distance=8)
    negative, _ = find_peaks(-u, height=threshold, distance=8)
    peaks = np.sort(np.concatenate((positive, negative)))

    # Count sign changes between significant lobes
    signs = np.sign(u[peaks])
    nodes = np.count_nonzero(signs[1:] != signs[:-1])

    return {"n_r": int(nodes),"r": r,"u": u,"peaks": peaks}
