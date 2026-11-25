import numpy as np
import scipy.fft as sfft
from scipy import constants as const
from scipy.sparse import diags, eye, kron, bmat
from scipy.sparse.linalg import LinearOperator
from scipy.special import expit
import time

#conversion constants from specified unit into SI unit
fm = 1e-15
MeV = const.electron_volt*1e6
hbar = const.hbar

# Coulomb constant e^2 / (4 pi eps0) in MeV*fm  (~1.44 MeV fm)
E2_MEV_FM = const.e**2 / (4*np.pi*const.epsilon_0) / (MeV*fm)

#Create 3D matrix space
def Space(r_fm, grid):
    r = r_fm*fm

    x_coords = np.linspace(-r, r, grid)
    y_coords = np.linspace(-r, r, grid)
    z_coords = np.linspace(-r, r, grid)

    X, Y, Z = np.meshgrid(x_coords, y_coords, z_coords, indexing="ij")

    spatial_matrix = np.stack((X, Y, Z), axis=-1)
    distance_matrix = np.linalg.norm(spatial_matrix, axis=-1)

    return X , Y , Z , spatial_matrix , distance_matrix

def Potential_WS_term(dist_mat, V0_MeV, R0_fm, a_fm):
    R0 = R0_fm*fm
    a = a_fm*fm
    V0 = V0_MeV*MeV
    return -V0*expit(-(dist_mat-R0)/a)

def Coulomb_potential(r_fm, Z, Rc):
    """Coulomb potential [MeV] felt by a proton from a uniformly charged
    sphere of charge Z*e and radius Rc [fm]. r_fm is a distance in fm.

        r <  Rc :  Z e^2 (3 - r^2/Rc^2) / (2 Rc)
        r >= Rc :  Z e^2 / r
    """
    r = np.asarray(r_fm, dtype=float)
    inside = Z*E2_MEV_FM*(3.0 - (r/Rc)**2)/(2.0*Rc)
    outside = Z*E2_MEV_FM/np.maximum(r, 1e-12)
    return np.where(r < Rc, inside, outside)

def Potential_term(dist_mat, V0, R0, a, particle="neutron", Z=0, Rc=None):
    """Total central potential in SI units (J) on the grid.
    Neutron: Woods-Saxon. Proton: Woods-Saxon + uniform-sphere Coulomb."""
    V = Potential_WS_term(dist_mat, V0, R0, a)
    if particle == "proton":
        Rc = R0 if Rc is None else Rc
        V = V + Coulomb_potential(dist_mat/fm, Z, Rc)*MeV
    elif particle != "neutron":
        raise ValueError("particle must be 'neutron' or 'proton'")
    return V

def Kinetic_term(X, Y, Z, m):

    # Grid dimensions
    Nx, Ny, Nz = X.shape

    # Grid spacing in metres
    dx = X[1, 0, 0] - X[0, 0, 0]
    dy = Y[0, 1, 0] - Y[0, 0, 0]
    dz = Z[0, 0, 1] - Z[0, 0, 0]

    # One-dimensional second derivative matrices
    def D2(Grid, step):
        return diags([np.ones(Grid-1), -2*np.ones(Grid), np.ones(Grid-1)], [-1, 0, 1], format="csr") / step**2

    Dx = D2(Nx, dx)
    Dy = D2(Ny, dy)
    Dz = D2(Nz, dz)

    # Identity matrices
    Ix = eye(Nx, format="csr")
    Iy = eye(Ny, format="csr")
    Iz = eye(Nz, format="csr")

    # Three-dimensional Laplacian
    Laplacian = (kron(kron(Dx, Iy), Iz) + kron(kron(Ix, Dy), Iz) + kron(kron(Ix, Iy), Dz)).tocsr()

    #Kinetic term

    T = -hbar**2/(2*m)*Laplacian

    return T

def Angular_momentum(X, Y, Z):

    Nx, Ny, Nz = X.shape

    dx = X[1, 0, 0] - X[0, 0, 0]
    dy = Y[0, 1, 0] - Y[0, 0, 0]
    dz = Z[0, 0, 1] - Z[0, 0, 0]

    def D1(N, step):
        return diags([-np.ones(N-1), np.ones(N-1)],[-1, 1],format="csr")/(2*step)

    Dx = D1(Nx, dx)
    Dy = D1(Ny, dy)
    Dz = D1(Nz, dz)

    Ix = eye(Nx, format="csr")
    Iy = eye(Ny, format="csr")
    Iz = eye(Nz, format="csr")

    # Derivatives on the full 3D grid
    d_x = kron(kron(Dx, Iy), Iz, format="csr")
    d_y = kron(kron(Ix, Dy), Iz, format="csr")
    d_z = kron(kron(Ix, Iy), Dz, format="csr")

    # Coordinate operators
    x = diags(X.ravel(), format="csr")
    y = diags(Y.ravel(), format="csr")
    z = diags(Z.ravel(), format="csr")

    # Dimensionless orbital angular momentum: L/hbar
    Lx = -1j * (y @ d_z - z @ d_y)
    Ly = -1j * (z @ d_x - x @ d_z)
    Lz = -1j * (x @ d_y - y @ d_x)

    return Lx.tocsr(), Ly.tocsr(), Lz.tocsr()

def Spin_orbit_term(X, Y, Z, V0, R0, a, lambda_so):
    """Nuclear spin-orbit term

        H_so = -lambda * (1/r) dV/dr * L.S      (lambda > 0, L and S in units of hbar)

    with V(r) = -V0 f(r) the Woods-Saxon potential, so dV/dr >= 0.
    The minus sign makes the term attractive for j = l + 1/2 (L.S > 0),
    i.e. j = l + 1/2 lies BELOW j = l - 1/2, as in real nuclei.
    (The atomic Thomas term has the opposite sign; using it gives an
    inverted spin-orbit splitting.)
    """

    # SI units
    V0_SI = V0 * MeV
    R0_SI = R0 * fm
    a_SI = a * fm
    lambda_SI = lambda_so * fm**2

    r = np.sqrt(X**2 + Y**2 + Z**2)

    # Woods-Saxon derivative: V = -V0 f  ->  dV/dr = +(V0/a) f (1 - f) >= 0
    f = expit(-(r - R0_SI) / a_SI)

    dVdr = (V0_SI / a_SI) * f * (1 - f)

    # Radial spin-orbit coefficient (1/r) dV/dr
    g = np.zeros_like(r)
    np.divide(dVdr, r, out=g, where=r > 0)

    # Nuclear sign convention: H_so = -lambda (1/r) dV/dr L.S
    G = diags((-lambda_SI * g).ravel(), format="csr")

    # Dimensionless angular momentum matrices
    Lx, Ly, Lz = Angular_momentum(X, Y, Z)

    # Hermitian symmetrization of the discrete operators
    def sym(A):
        return (G @ A + A @ G) / 2

    Ax = sym(Lx)
    Ay = sym(Ly)
    Az = sym(Lz)

    # Spin-up and spin-down blocks
    Huu = Az / 2
    Hdd = -Az / 2

    Hud = (Ax - 1j*Ay) / 2
    Hdu = Hud.getH()
    Hso = bmat(
        [[Huu, Hud],[Hdu, Hdd]],format="csr")

    return Hso

def Hamiltonian(r, grid, V0, R0, a, m, spin_orbit=False, lambda_so=0.0,
                particle="neutron", Z=0, Rc=None):
    timings = {}
    clock = time.perf_counter
    t = clock()
    X, Y, Zg, _, dist = Space(r, grid)
    timings["Hamiltonian: spatial grid"] = clock() - t

    # Woods-Saxon (+ Coulomb for protons). The spin-orbit term below is
    # built from the nuclear Woods-Saxon part only.
    t = clock()
    V = diags(Potential_term(dist, V0, R0, a, particle, Z, Rc).ravel(), format="csr")
    timings["Hamiltonian: potential"] = clock() - t

    t = clock()
    T = Kinetic_term(X, Y, Zg, m)
    timings["Hamiltonian: kinetic operator"] = clock() - t

    t = clock()
    H0 = T + V
    timings["Hamiltonian: combine T + V"] = clock() - t

    # Without spin-orbit: scalar Hamiltonian
    if not spin_orbit:
        return H0, timings

    # With spin: double the spatial Hilbert space
    t = clock()
    I2 = eye(2, format="csr")
    H = kron(I2, H0, format="csr")
    timings["Hamiltonian: spin doubling"] = clock() - t

    # Add spin-orbit coupling
    t = clock()
    Hso = Spin_orbit_term(X, Y, Zg, V0, R0, a, lambda_so)
    timings["Hamiltonian: spin-orbit term"] = clock() - t

    t = clock()
    H = H + Hso
    timings["Hamiltonian: final assembly"] = clock() - t
    return H, timings


# ---------------------------------------------------------------------------
# Pseudo-spectral (FFT) Hamiltonian, matrix-free
# ---------------------------------------------------------------------------
#
# The sparse matrices above use second-order central differences, whose error
# grows like dx^2. On the 25^3 grid over +-15 fm (dx = 1.25 fm), that gives
# energy errors of 0.1-2 MeV. Here every derivative is taken in Fourier space:
#
#     T psi     = IFFT[ hbar^2 k^2 / 2m * FFT[psi] ]
#     d psi/dx  = IFFT[ i k_x * FFT[psi] ]
#
# This is exact for band-limited functions, so bound-state energies converge
# exponentially with the number of grid points: the same 25^3 grid gives
# ~1e-3 MeV and 35^3 ~1e-5 MeV. Bound states vanish at the box edge, so the
# periodic boundary condition implied by the FFT does no harm (the same
# argument as for the spectral L in Quantumnumber.py).
#
# The operator is applied matrix-free: nothing of size N^3 x N^3 is stored,
# only V, the spin-orbit factor and the k^2 table. Units are MeV and fm.
#
# Spin-orbit: the FD code uses H_so = 1/2 {G, L.S} with G(r) = -lambda (1/r) dV/dr.
# G depends only on r, so it commutes with L, and G L.S = s W (L.S) W with
# W = sqrt(|G|), s = sign(G). That form is exactly Hermitian on the grid and
# needs one L.S evaluation per matvec instead of two. G has a single sign for a
# Woods-Saxon well. If a future potential gives G both signs, the code falls
# back to the symmetrised 1/2 {G, L.S}.

class SpectralHamiltonian(LinearOperator):
    """Matrix-free FFT Hamiltonian in MeV (lengths in fm).

    Same grid, potential and spin-orbit term as Hamiltonian(), but all
    derivatives are spectral. Wavefunction layout matches the FD code:
    flat index = spin*N^3 + (ix*N + iy)*N + iz.

    apply(psi) works on a block of shape (m, n_spin, N, N, N).
    precondition(psi, shift) applies (T + shift)^-1 (diagonal in k-space).
    The object is also a scipy LinearOperator, so H @ v works as well.

    FFTs are fastest when the grid size has only small prime factors
    (2, 3, 5, 7), e.g. 24, 25, 27, 32, 35, 45. A prime size such as 31 works
    but is noticeably slower (31^3 took as long as 35^3 in the benchmark).
    """

    def __init__(self, r_fm, grid, V0, R0, a, m, spin_orbit=False, lambda_so=0.0,
                 particle="neutron", Z=0, Rc=None, workers=-1):
        clock = time.perf_counter
        self.timings = {}
        self.N = N = grid
        self.n_spin = 2 if spin_orbit else 1
        self.spin_orbit = spin_orbit
        self.workers = workers

        t = clock()
        x = np.linspace(-r_fm, r_fm, N)          # same points as Space(), in fm
        self.x = x
        self.h = h = x[1] - x[0]
        # Broadcastable coordinate axes (no full meshgrids needed)
        self.X = x[:, None, None]
        self.Y = x[None, :, None]
        self.Z = x[None, None, :]
        r = np.sqrt(self.X**2 + self.Y**2 + self.Z**2)
        self.timings["Hamiltonian: spatial grid"] = clock() - t

        # Central potential (Woods-Saxon, + Coulomb for protons) in MeV
        t = clock()
        self.V = Potential_term(r*fm, V0, R0, a, particle, Z, Rc) / MeV
        self.timings["Hamiltonian: potential"] = clock() - t

        # Kinetic energy hbar^2 k^2 / 2m [MeV], diagonal in k-space
        t = clock()
        c = hbar**2/(2*m) / (MeV*fm**2)          # MeV fm^2
        k = 2*np.pi*sfft.fftfreq(N, d=h)        # 1/fm
        k2 = k**2
        self.T_k = c*(k2[:, None, None] + k2[None, :, None] + k2[None, None, :])
        self.T_k_half = np.ascontiguousarray(self.T_k[:, :, :N//2 + 1])   # for real FFTs
        # i*k for first derivatives; the unpaired Nyquist mode of an even grid
        # has no well-defined first derivative and is dropped.
        ik = 1j*k
        if N % 2 == 0:
            ik[N//2] = 0.0
        self.ik = (ik[:, None, None], ik[None, :, None], ik[None, None, :])
        self.timings["Hamiltonian: kinetic operator"] = clock() - t

        # Spin-orbit factor G = -lambda (1/r) dV/dr from the Woods-Saxon part [MeV]
        self.G = self.W = None
        if spin_orbit:
            t = clock()
            f = expit(-(r - R0)/a)
            dVdr = (V0/a)*f*(1 - f)              # MeV/fm
            g = np.zeros_like(r)
            np.divide(dVdr, r, out=g, where=r > 0)
            G = -lambda_so*g                     # MeV (lambda in fm^2)
            if np.all(G <= 0) or np.all(G >= 0):
                self.so_sign = -1.0 if G.min() < 0 else 1.0
                self.W = np.sqrt(np.abs(G))
            else:
                self.G = G
            self.timings["Hamiltonian: spin-orbit term"] = clock() - t

        n = self.n_spin*N**3
        super().__init__(dtype=np.complex128 if spin_orbit else np.float64, shape=(n, n))

    # -- building blocks ----------------------------------------------------

    def _kinetic(self, psi):
        axes = (-3, -2, -1)
        w = self.workers
        if np.isrealobj(psi):
            return sfft.irfftn(self.T_k_half*sfft.rfftn(psi, axes=axes, workers=w),
                               s=(self.N,)*3, axes=axes, workers=w)
        return sfft.ifftn(self.T_k*sfft.fftn(psi, axes=axes, workers=w), axes=axes, workers=w)

    def _derivative(self, f, axis):
        """Spectral d/dx_axis (axis 0, 1, 2 = x, y, z) of f (..., N, N, N)."""
        ax = axis - 3
        w = self.workers
        return sfft.ifft(self.ik[axis]*sfft.fft(f, axis=ax, workers=w), axis=ax, workers=w)

    def _LS(self, f):
        """(L.S) f for spinors f of shape (m, 2, N, N, N); L, S in units of hbar.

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

    def _chunk(self, m):
        """Vectors per pass: ~8 MB per temporary array. Smaller batches use less
        memory and were also faster here (better cache use) than whole blocks."""
        per_vector = self.shape[0]*16
        return max(1, min(m, (8 << 20)//per_vector))

    # -- public interface ---------------------------------------------------

    def apply(self, psi):
        """H psi [MeV] for a block psi of shape (m, n_spin, N, N, N)."""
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
            out[s:s + step] = o
        return out

    def precondition(self, psi, shift):
        """(T + shift)^-1 psi, the kinetic-energy preconditioner (shift in MeV)."""
        axes = (-3, -2, -1)
        w = self.workers
        out = np.empty_like(psi)
        step = self._chunk(len(psi))
        for s in range(0, len(psi), step):
            p = psi[s:s + step]
            if np.isrealobj(p):
                out[s:s + step] = sfft.irfftn(sfft.rfftn(p, axes=axes, workers=w)/(self.T_k_half + shift),
                                              s=(self.N,)*3, axes=axes, workers=w)
            else:
                out[s:s + step] = sfft.ifftn(sfft.fftn(p, axes=axes, workers=w)/(self.T_k + shift),
                                             axes=axes, workers=w)
        return out

    def block_shape(self, m):
        return (m, self.n_spin) + (self.N,)*3

    def _matvec(self, v):
        return self.apply(v.reshape(self.block_shape(1))).reshape(v.shape)

    def _matmat(self, V):
        m = V.shape[1]
        psi = np.ascontiguousarray(V.T).reshape(self.block_shape(m))
        return self.apply(psi).reshape(m, -1).T

    def _adjoint(self):
        return self
