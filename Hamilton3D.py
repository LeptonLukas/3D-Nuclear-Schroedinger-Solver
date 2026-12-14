import numpy as np
import scipy.fft as sfft
from scipy import constants as const
from scipy.sparse.linalg import LinearOperator
import time

from Grid3D import Grid3D, apply_axis
from Potential3D import PotentialGrid
# Kept importable from here for older scripts; the potentials live in Potential3D.py.
from Potential3D import Coulomb_potential, E2_MEV_FM  # noqa: F401

#conversion constants from specified unit into SI unit
fm = 1e-15
MeV = const.electron_volt*1e6
hbar = const.hbar


# ---------------------------------------------------------------------------
# Pseudo-spectral Hamiltonian, matrix-free, on linear or mapped grids
# ---------------------------------------------------------------------------
#
# The grid comes from Grid3D.py and the potential fields from Potential3D.py;
# this file only builds the operator H = T + V + H_so from them.
#
# Linear grid: every derivative is taken in Fourier space,
#
#     T psi     = IFFT[ hbar^2 k^2 / 2m * FFT[psi] ]
#     d psi/dx  = IFFT[ i k_x * FFT[psi] ]
#
# which is exact for band-limited functions, so bound-state energies converge
# exponentially with the number of grid points. Bound states vanish at the box
# edge, so the periodic boundary condition implied by the FFT does no harm.
#
# Non-uniform grids (Grid3D.py): each axis is a smooth map x(xi) of a uniform
# coordinate xi, and the derivatives are Fourier derivatives in xi (mapped
# Fourier method). The solver works with phi = sqrt(w) psi, w = w_x w_y w_z
# the quadrature weights, so that the plain Euclidean inner product of phi is
# the integral of psi* psi and the Hamiltonian stays exactly Hermitian:
#
#     T  = hbar^2/2m (K_x + K_y + K_z)        K_a = 1D matrix of -d^2/dx_a^2
#     d/dx_a  ->  A_a                          (real antisymmetric 1D matrix)
#
# The 1D matrices are dense N x N and are applied along their axis with BLAS.
# Because T is a Kronecker sum, (T + shift)^-1 is applied exactly with the 1D
# eigenvectors of K_a, as cheap as T itself, so LOBPCG needs about as many
# iterations as on the linear grid. On a linear grid w is constant, phi is
# psi up to a factor and the FFT code below is used unchanged.
#
# Spin-orbit, two forms (chosen by Potential3D from the symmetry of V_so):
#
# * spherical V_so(r): H_so = G L.S with G(r) = -lambda (1/r) dV_so/dr. G commutes
#   with L, so G L.S = s W (L.S) W with W = sqrt(|G|), s = sign(G). That form is
#   exactly Hermitian on the grid and needs one L.S evaluation per matvec. G has
#   a single sign for a Woods-Saxon well; otherwise the code falls back to the
#   symmetrised 1/2 {G, L.S}.
#
# * general V_so(x, y, z), e.g. a deformed well: the Thomas form
#
#       H_so = -lambda (S x grad V_so) . p/hbar = i lambda S . curl(V_so grad psi)
#            = i sum_ijk eps_ijk S_i d_j U d_k,        U = lambda V_so,
#
#   which reduces to the spherical form when V_so = V_so(r). With D_j the
#   (anti-Hermitian) grid derivative, i eps_ijk S_i D_j U D_k is exactly
#   Hermitian, and it needs no derivative of the potential: any field U works.
#   A constant in U drops out exactly (D_j and D_k act on different axes and
#   commute). Cost: 6 first derivatives per spinor component and matvec,
#   against 3 for the spherical form, i.e. about 1.5x the time of H psi.

class SpectralHamiltonian(LinearOperator):
    """Matrix-free pseudo-spectral Hamiltonian in MeV (lengths in fm).

    mesh   : Grid3D (linear or mapped axes). Wavefunction layout:
             flat index = spin*Nx*Ny*Nz + (ix*Ny + iy)*Nz + iz.
    fields : Potential3D.PotentialGrid on that mesh (central potential and,
             if present, the spin-orbit field; spin-orbit on <=> 2 spin components)
    m      : particle mass [kg]

    Vectors are phi = sqrt(w) psi (w = quadrature weights of the mesh); on a
    linear grid this is psi times a constant.

    apply(phi) works on a block of shape (m, n_spin, Nx, Ny, Nz).
    precondition(phi, shift) applies (T + shift)^-1 exactly.
    The object is also a scipy LinearOperator, so H @ v works as well.

    Linear grids use FFTs, which are fastest when the grid size has only small
    prime factors (2, 3, 5, 7), e.g. 24, 25, 27, 32, 35, 45.
    """

    def __init__(self, mesh, fields, m, workers=-1):
        if not isinstance(mesh, Grid3D):
            raise TypeError("mesh must be a Grid3D (see Grid3D.Grid3D.cube)")
        if not isinstance(fields, PotentialGrid):
            raise TypeError("fields must be a Potential3D.PotentialGrid "
                            "(e.g. WoodsSaxonPotential(...).on_grid(mesh, ...))")
        clock = time.perf_counter
        self.timings = {}
        self.mesh = mesh
        self.grid_shape = mesh.shape
        spin_orbit = fields.spin_orbit
        self.n_spin = 2 if spin_orbit else 1
        self.spin_orbit = spin_orbit
        self.so_kind = fields.so_kind
        self.workers = workers
        self.uniform = mesh.uniform

        self.X, self.Y, self.Z = mesh.coords()       # broadcastable axes in fm
        if np.shape(fields.V) != tuple(self.grid_shape):
            raise ValueError("potential fields were evaluated on a different grid")
        self.V = fields.V                            # central potential [MeV]

        # Kinetic energy hbar^2/2m (-Laplacian) [MeV]
        t = clock()
        self.c = c = hbar**2/(2*m) / (MeV*fm**2)     # MeV fm^2
        if self.uniform:
            ks = [2*np.pi*sfft.fftfreq(ax.N, d=ax.h) for ax in mesh.axes]   # 1/fm
            kx2, ky2, kz2 = (k**2 for k in ks)
            self.T_k = c*(kx2[:, None, None] + ky2[None, :, None] + kz2[None, None, :])
            Nz = mesh.shape[2]
            self.T_k_half = np.ascontiguousarray(self.T_k[:, :, :Nz//2 + 1])   # for real FFTs
            # i*k for first derivatives; the unpaired Nyquist mode of an even grid
            # has no well-defined first derivative and is dropped.
            iks = []
            for k in ks:
                ik = 1j*k
                if len(k) % 2 == 0:
                    ik[len(k)//2] = 0.0
                iks.append(ik)
            self.ik = (iks[0][:, None, None], iks[1][None, :, None], iks[2][None, None, :])
        else:
            self.K = [ax.K for ax in mesh.axes]
            self.A = [ax.A for ax in mesh.axes]
            self.Q = [ax.K_vecs for ax in mesh.axes]
            self.QT = [np.ascontiguousarray(q.T) for q in self.Q]
            lx, ly, lz = (ax.K_vals for ax in mesh.axes)
            self.T_eig = c*(lx[:, None, None] + ly[None, :, None] + lz[None, None, :])
        self.timings["Hamiltonian: kinetic operator"] = clock() - t

        # Spin-orbit coupling (fields from Potential3D)
        self.G = self.W = self.U_half = None
        if self.so_kind == "spherical":
            t = clock()
            G = fields.G                             # -lambda (1/r) dV/dr [MeV]
            if np.all(G <= 0) or np.all(G >= 0):
                self.so_sign = -1.0 if G.min() < 0 else 1.0
                self.W = np.sqrt(np.abs(G))
            else:
                self.G = G
            self.timings["Hamiltonian: spin-orbit term"] = clock() - t
        elif self.so_kind == "general":
            t = clock()
            self.U_half = 0.5*fields.U               # lambda V_so / 2 [MeV fm^2]
            self.timings["Hamiltonian: spin-orbit term"] = clock() - t

        n = self.n_spin*int(np.prod(self.grid_shape))
        super().__init__(dtype=np.complex128 if spin_orbit else np.float64, shape=(n, n))

    # -- building blocks ----------------------------------------------------

    def _kinetic(self, psi):
        if not self.uniform:
            out = apply_axis(self.K[0], psi, 0)
            out += apply_axis(self.K[1], psi, 1)
            out += apply_axis(self.K[2], psi, 2)
            out *= self.c
            return out
        axes = (-3, -2, -1)
        w = self.workers
        if np.isrealobj(psi):
            return sfft.irfftn(self.T_k_half*sfft.rfftn(psi, axes=axes, workers=w),
                               s=self.grid_shape, axes=axes, workers=w)
        return sfft.ifftn(self.T_k*sfft.fftn(psi, axes=axes, workers=w), axes=axes, workers=w)

    def _derivative(self, f, axis):
        """Spectral d/dx_axis (axis 0, 1, 2 = x, y, z) of f (..., Nx, Ny, Nz)."""
        if not self.uniform:
            return apply_axis(self.A[axis], f, axis)
        ax = axis - 3
        w = self.workers
        return sfft.ifft(self.ik[axis]*sfft.fft(f, axis=ax, workers=w), axis=ax, workers=w)

    def _LS(self, f):
        """(L.S) f for spinors f of shape (m, 2, Nx, Ny, Nz); L, S in units of hbar.

        With L+- = Lx +- i Ly and (u, d) the spin-up/down components:
            up   = 1/2 (Lz u + L- d),   down = 1/2 (L+ u - Lz d)
        written out in terms of the gradients of u and d.
        """
        fx, fy, fz = (self._derivative(f, i) for i in range(3))
        X, Y, Z = self.X, self.Y, self.Z
        ux, uy, uz = fx[:, 0], fy[:, 0], fz[:, 0]
        dx, dy, dz = fx[:, 1], fy[:, 1], fz[:, 1]
        out = np.empty_like(fx)
        out[:, 0] = 0.5*((X*dz - Z*dx) + 1j*(Y*ux - X*uy + Z*dy - Y*dz))
        out[:, 1] = 0.5*((Z*ux - X*uz) + 1j*(Z*uy - Y*uz + X*dy - Y*dx))
        return out

    def _so_general(self, f):
        """H_so f = i S.curl(U grad f) for spinors f (m, 2, Nx, Ny, Nz), U = lambda V_so.

        Written as i sum_j D_j Phi_j with Phi_j = U sum_ik eps_ijk S_i (D_k f):
            Phi_x = U (Sz F_y - Sy F_z)
            Phi_y = U (Sx F_z - Sz F_x)
            Phi_z = U (Sy F_x - Sx F_y),        F_k = D_k f,
        and S = sigma/2 acting on the spinor index:
            Sx (u, d) = (d, u)/2,  Sy (u, d) = (-i d, i u)/2,  Sz (u, d) = (u, -d)/2.
        """
        Fx, Fy, Fz = (self._derivative(f, i) for i in range(3))
        Uh = self.U_half                             # U/2 (the 1/2 of S = sigma/2)
        phi = np.empty_like(Fx)
        phi[:, 0] = Fy[:, 0] + 1j*Fz[:, 1]
        phi[:, 1] = -Fy[:, 1] - 1j*Fz[:, 0]
        phi *= Uh
        out = self._derivative(phi, 0)
        phi[:, 0] = Fz[:, 1] - Fx[:, 0]
        phi[:, 1] = Fz[:, 0] + Fx[:, 1]
        phi *= Uh
        out += self._derivative(phi, 1)
        phi[:, 0] = -1j*Fx[:, 1] - Fy[:, 1]
        phi[:, 1] = 1j*Fx[:, 0] - Fy[:, 0]
        phi *= Uh
        out += self._derivative(phi, 2)
        out *= 1j
        return out

    def _chunk(self, m):
        """Vectors per pass: ~8 MB per temporary array. Smaller batches use less
        memory and were also faster here (better cache use) than whole blocks."""
        per_vector = self.shape[0]*16
        return max(1, min(m, (8 << 20)//per_vector))

    # -- public interface ---------------------------------------------------

    def apply(self, psi):
        """H phi [MeV] for a block phi of shape (m, n_spin, Nx, Ny, Nz)."""
        out = np.empty(psi.shape, dtype=np.result_type(psi, self.dtype))
        step = self._chunk(len(psi))
        for s in range(0, len(psi), step):
            p = psi[s:s + step]
            o = self._kinetic(p)
            o += self.V*p
            if self.W is not None:
                o += self.so_sign*self.W*self._LS(self.W*p)
            elif self.G is not None:
                o += 0.5*(self.G*self._LS(p) + self._LS(self.G*p))
            elif self.U_half is not None:
                o += self._so_general(p)
            out[s:s + step] = o
        return out

    def precondition(self, psi, shift):
        """(T + shift)^-1 phi, the kinetic-energy preconditioner (shift in MeV)."""
        out = np.empty_like(psi)
        step = self._chunk(len(psi))
        for s in range(0, len(psi), step):
            p = psi[s:s + step]
            if not self.uniform:
                t = apply_axis(self.QT[0], p, 0)
                t = apply_axis(self.QT[1], t, 1)
                t = apply_axis(self.QT[2], t, 2)
                t /= self.T_eig + shift
                t = apply_axis(self.Q[0], t, 0)
                t = apply_axis(self.Q[1], t, 1)
                out[s:s + step] = apply_axis(self.Q[2], t, 2)
                continue
            axes = (-3, -2, -1)
            w = self.workers
            if np.isrealobj(p):
                out[s:s + step] = sfft.irfftn(sfft.rfftn(p, axes=axes, workers=w)/(self.T_k_half + shift),
                                              s=self.grid_shape, axes=axes, workers=w)
            else:
                out[s:s + step] = sfft.ifftn(sfft.fftn(p, axes=axes, workers=w)/(self.T_k + shift),
                                             axes=axes, workers=w)
        return out

    def block_shape(self, m):
        return (m, self.n_spin) + tuple(self.grid_shape)

    def _matvec(self, v):
        return self.apply(v.reshape(self.block_shape(1))).reshape(v.shape)

    def _matmat(self, V):
        m = V.shape[1]
        psi = np.ascontiguousarray(V.T).reshape(self.block_shape(m))
        return self.apply(psi).reshape(m, -1).T

    def _adjoint(self):
        return self
