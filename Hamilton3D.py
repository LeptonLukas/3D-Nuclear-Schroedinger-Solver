import numpy as np
from scipy import constants as const
from scipy.sparse import diags, eye, kron, bmat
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
