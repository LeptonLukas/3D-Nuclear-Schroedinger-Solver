import numpy as np
from Hamilton3D import Angular_momentum, Space
from scipy.ndimage import map_coordinates
from scipy.signal import savgol_filter, find_peaks
import time

def Orbital_angular_momentum(wavefunctions, r_fm, grid):
    # Construct Cartesian grid
    X, Y, Z, _, _ = Space(r_fm, grid)
    # Dimensionless angular momentum operators
    Lx, Ly, Lz = Angular_momentum(X, Y, Z)

    results = []

    for i, psi in enumerate(wavefunctions):
        # Convert into spinor form: (2, Nx, Ny, Nz)
        if psi.ndim == 3:
            psi = psi[np.newaxis, ...]

        # Flatten each spin component
        spinor = psi.reshape(psi.shape[0], -1)
        # Expectation value of L² / hbar²
        L2_exp = 0.0
        norm = np.sum(np.abs(spinor)**2)

        for L in (Lx, Ly, Lz):
            for component in spinor:
                Lpsi = L @ component
                L2_exp += np.vdot(Lpsi, Lpsi).real
        L2_exp /= norm

        # Solve l(l+1) = <L²>/hbar²
        l_est = (-1 + np.sqrt(1 + 4*L2_exp)) / 2
        # Closest integer quantum number
        l = int(np.rint(l_est))
        # Difference from expected eigenvalue
        error = abs(L2_exp - l*(l+1))

        results.append({"state": i + 1,"L2": L2_exp,"l_est": l_est,"l": l,"error": error})

    return results


def Total_angular_momentum(wavefunctions, r_fm, grid):
    X, Y, Z, _, _ = Space(r_fm, grid)
    # Dimensionless orbital angular momentum
    Lx, Ly, Lz = Angular_momentum(X, Y, Z)

    def apply_J(spinor, L, axis):
        """
        Apply J_axis / hbar to a two-component spinor.
        spinor has shape (2, grid**3).
        """
        up, down = spinor

        if axis == "x":
            return np.array([L @ up + 0.5 * down, L @ down + 0.5 * up])
        if axis == "y":
            return np.array([L @ up - 0.5j * down, L @ down + 0.5j * up])
        if axis == "z":
            return np.array([L @ up + 0.5 * up,L @ down - 0.5 * down])
        raise ValueError("Unknown axis")

    results = []

    for i, psi in enumerate(wavefunctions):

        if psi.ndim != 4 or psi.shape[0] != 2:
            raise ValueError("Total angular momentum requires" "two-component spinor wavefunctions.")

        spinor = psi.reshape(2, -1)
        norm = np.vdot(spinor, spinor).real
        # Apply J² / hbar²
        J2psi = np.zeros_like(spinor, dtype=complex)

        for L, axis in zip((Lx, Ly, Lz), ("x", "y", "z")):
            Jpsi = apply_J(spinor, L, axis)
            J2psi += apply_J(Jpsi, L, axis)

        # Expectation value
        J2_exp = np.vdot(spinor, J2psi).real / norm
        # Numerical estimate of j
        j_est = (-1 + np.sqrt(1 + 4*J2_exp)) / 2
        # Nearest allowed half-integer
        j = max(0.5, round(j_est - 0.5) + 0.5)
        # Error relative to the theoretical eigenvalue
        error = abs(J2_exp - j*(j+1))
        # Standard deviation of J²/hbar²
        variance = (np.vdot(J2psi, J2psi).real / norm - J2_exp**2)
        J2_std = np.sqrt(max(0.0, variance))

        results.append({"state": i + 1,"J2": J2_exp,"j_est": j_est,"j": j,"error": error,"J2_std": J2_std})
    return results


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
