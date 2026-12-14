"""Single-particle potentials evaluated on the Cartesian grid (units: MeV, fm).

Division of labour
------------------
    Grid3D.py       grid points, weights and 1D derivative matrices
    Potential3D.py  every potential FIELD on those points (this file)
    Hamilton3D.py   turns the fields into the matrix-free operator H
                    (kinetic energy, central potential, spin-orbit coupling)

A potential is an object with the interface of `Potential` below. Its
`on_grid(mesh, ...)` returns a `PotentialGrid`, which is all the Hamiltonian
needs. A new potential (triaxial, two-centre, Skyrme mean field, ...) only has
to implement `central` and `spin_orbit_field`; the Hamiltonian, the solver and
the analysis need no change.

Spin-orbit coupling
-------------------
For a general (non-spherical) potential the nuclear spin-orbit term is the
Thomas form

    H_so = -lambda (S x grad V_so) . p / hbar
         = i lambda S . curl(V_so grad psi)          (S = sigma/2, lambda in fm^2)

since curl(V grad psi) = grad V x grad psi. For a spherical V_so(r) this is
the familiar  -lambda (1/r) dV_so/dr L.S  (grad V x grad psi = (V'/r) r x grad psi
and r x grad = i L), the form used so far. A spherical potential therefore
hands the radial factor (1/r) dV_so/dr to the Hamiltonian, which keeps the
cheaper L.S implementation; a deformed one hands over the field V_so itself.

Woods-Saxon with axial deformation
----------------------------------
The nuclear surface is (symmetry axis = z):

    R(theta) = c(beta2) R0 [1 + beta2 Y20(theta)],
    Y20(theta) = sqrt(5 / 16 pi) (3 cos^2 theta - 1),     cos theta = z / r

    beta2 > 0 : prolate (stretched along z, cigar)
    beta2 < 0 : oblate  (flattened along z, disc)
    beta2 = 0 : spherical (the previous potential)

c(beta2) keeps the volume inside the surface at 4 pi R0^3 / 3. The well is

    V(r) = -V0 / (1 + exp[(r - R(theta)) / a]),

with the diffuseness a measured along the radius (the usual approximation to
the distance from the surface for moderate deformation). The spin-orbit term
uses the same deformed well. To first order, the Nilsson (Lund) deformation
is epsilon2 ~ 0.95 beta2 (Nilsson & Ragnarsson, Shapes and Shells in Nuclear
Structure, Cambridge University Press 1995, ch. 8).

Protons additionally feel the Coulomb potential of a uniformly charged SPHERE
of radius Rc; it is not deformed.
"""
import time

import numpy as np
from scipy import constants as const
from scipy.special import expit

# Coulomb constant e^2 / (4 pi eps0) in MeV*fm  (~1.44 MeV fm)
E2_MEV_FM = const.e**2 / (4*np.pi*const.epsilon_0) / (const.electron_volt*1e6*1e-15)

SQRT_5_16PI = np.sqrt(5.0/(16.0*np.pi))      # Y20 = SQRT_5_16PI (3 cos^2 - 1)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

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


def Y20(cos_theta):
    """Spherical harmonic Y_20 as a function of cos(theta)."""
    cos_theta = np.asarray(cos_theta, dtype=float)
    return SQRT_5_16PI*(3.0*cos_theta**2 - 1.0)


def volume_constant(beta2):
    """c(beta2): the surface c R0 [1 + beta2 Y20] encloses the volume 4 pi R0^3/3.

    Volume = (2 pi / 3) int_{-1}^{1} R(u)^3 du, so c^-3 = 1/2 int (1 + beta2 Y20(u))^3 du.
    The integrand is a polynomial of degree 6 in u = cos(theta); 8-point
    Gauss-Legendre integrates it exactly. c = 1 - 3 beta2^2/(4 pi) + O(beta2^3).
    """
    u, w = np.polynomial.legendre.leggauss(8)
    return (0.5*np.sum(w*(1.0 + beta2*Y20(u))**3))**(-1.0/3.0)


def _broadcast_shape(*arrays):
    return np.broadcast_shapes(*(np.shape(a) for a in arrays))


# ---------------------------------------------------------------------------
# Potential field on the grid (what the Hamiltonian receives)
# ---------------------------------------------------------------------------

class PotentialGrid:
    """Potential fields on the points of a Grid3D, ready for the Hamiltonian.

    V        central potential [MeV], shape mesh.shape
    so_kind  None (no spin-orbit), "spherical" or "general"
    G        spherical spin-orbit factor -lambda (1/r) dV_so/dr [MeV]
             (H_so = G L.S), only for so_kind == "spherical"
    U        lambda V_so [MeV fm^2] (H_so = i S.curl(U grad)), only for
             so_kind == "general"
    """

    def __init__(self, V, so_kind=None, G=None, U=None, lambda_so=0.0,
                 description="", timings=None):
        if so_kind not in (None, "spherical", "general"):
            raise ValueError("so_kind must be None, 'spherical' or 'general'")
        self.V = V
        self.so_kind = so_kind
        self.G = G
        self.U = U
        self.lambda_so = float(lambda_so)
        self.description = description
        self.timings = dict(timings or {})

    @property
    def spin_orbit(self):
        return self.so_kind is not None


# ---------------------------------------------------------------------------
# Potentials
# ---------------------------------------------------------------------------

class Potential:
    """Interface of a single-particle potential (MeV, fm).

    Subclasses implement
        central(X, Y, Z)          total central potential [MeV]
        spin_orbit_field(X, Y, Z) V_so [MeV], the field in H_so = i lambda S.curl(V_so grad)
    and, if `spherical` is True,
        spin_orbit_radial(r)      (1/r) dV_so/dr [MeV/fm^2]
    X, Y, Z are broadcastable coordinate arrays in fm (Grid3D.coords()).
    """

    spherical = False

    def central(self, X, Y, Z):
        raise NotImplementedError

    def spin_orbit_field(self, X, Y, Z):
        raise NotImplementedError

    def spin_orbit_radial(self, r):
        raise NotImplementedError

    def describe(self):
        return type(self).__name__

    def info(self):
        """Plain numbers describing the potential (saved in results.npz)."""
        return {}

    def on_grid(self, mesh, spin_orbit=False, lambda_so=0.0):
        """Evaluate the fields on the points of a Grid3D -> PotentialGrid."""
        clock = time.perf_counter
        timings = {}
        X, Y, Z = mesh.coords()

        t = clock()
        V = np.ascontiguousarray(np.broadcast_to(self.central(X, Y, Z), mesh.shape), dtype=float)
        timings["Potential: central field"] = clock() - t

        so_kind = G = U = None
        if spin_orbit:
            t = clock()
            if self.spherical:
                r = np.sqrt(X**2 + Y**2 + Z**2)
                G = -lambda_so*self.spin_orbit_radial(r)
                so_kind = "spherical"
            else:
                U = lambda_so*self.spin_orbit_field(X, Y, Z)
                U = np.ascontiguousarray(np.broadcast_to(U, mesh.shape), dtype=float)
                so_kind = "general"
            timings["Potential: spin-orbit field"] = clock() - t
        return PotentialGrid(V, so_kind=so_kind, G=G, U=U, lambda_so=lambda_so,
                             description=self.describe(), timings=timings)


class WoodsSaxonPotential(Potential):
    """Woods-Saxon well, axially deformed along z by beta2 (+ Coulomb for protons).

    V0, R0, a  depth [MeV], radius [fm], diffuseness [fm]
    beta2      quadrupole deformation: > 0 prolate, < 0 oblate, 0 spherical
    particle   "neutron" or "proton" (protons: + uniform-sphere Coulomb)
    Z, Rc      charge number seen by the proton and charge radius [fm]
               (Rc defaults to R0)
    """

    def __init__(self, V0, R0, a, beta2=0.0, particle="neutron", Z=0, Rc=None):
        if particle not in ("neutron", "proton"):
            raise ValueError("particle must be 'neutron' or 'proton'")
        if R0 <= 0 or a <= 0:
            raise ValueError("R0 and a must be positive")
        beta2 = float(beta2)
        # R(theta) > 0 needs 1 + beta2 Y20 > 0 at the poles (beta2 < 0) and at the
        # equator (beta2 > 0). Realistic nuclear shapes have |beta2| < ~0.6.
        lowest = min(1.0 + 2.0*SQRT_5_16PI*beta2, 1.0 - SQRT_5_16PI*beta2)
        if lowest <= 0.05:
            raise ValueError(f"beta2 = {beta2:g} makes the nuclear surface collapse "
                             f"(need -1.5 < beta2 < 3)")
        self.V0, self.R0, self.a = float(V0), float(R0), float(a)
        self.beta2 = beta2
        self.particle = particle
        self.Z = Z
        self.Rc = R0 if Rc is None else Rc
        self.c = 1.0 if beta2 == 0.0 else volume_constant(beta2)

    # -- shape ---------------------------------------------------------------

    @property
    def spherical(self):
        return self.beta2 == 0.0

    def surface_radius(self, cos_theta):
        """R(theta) [fm] of the half-depth surface, as a function of cos(theta)."""
        return self.c*self.R0*(1.0 + self.beta2*Y20(cos_theta))

    @property
    def R_z(self):
        """Half-depth radius along the symmetry axis z [fm]."""
        return float(self.surface_radius(1.0))

    @property
    def R_perp(self):
        """Half-depth radius perpendicular to the symmetry axis (x, y) [fm]."""
        return float(self.surface_radius(0.0))

    @property
    def shape_name(self):
        if self.beta2 > 0:
            return "prolate"
        return "oblate" if self.beta2 < 0 else "spherical"

    def form_factor(self, X, Y, Z):
        """f = 1 / (1 + exp[(r - R(theta))/a]) on broadcastable coordinates."""
        r2 = X*X + Y*Y + Z*Z
        r = np.sqrt(r2)
        if self.spherical:
            return expit(-(r - self.R0)/self.a)
        # cos^2(theta) = z^2/r^2; at r = 0 the angular average 1/3 (Y20 = 0)
        cos2 = np.full(r2.shape, 1.0/3.0)
        np.divide(np.broadcast_to(Z*Z, r2.shape), r2, out=cos2, where=r2 > 0)
        R = self.c*self.R0*(1.0 + self.beta2*SQRT_5_16PI*(3.0*cos2 - 1.0))
        R -= r
        R /= self.a
        return expit(R, out=R)                 # expit(-(r - R)/a), in place

    # -- fields --------------------------------------------------------------

    def nuclear(self, X, Y, Z):
        """Woods-Saxon part -V0 f [MeV]."""
        f = self.form_factor(X, Y, Z)
        f *= -self.V0
        return f

    def coulomb(self, X, Y, Z):
        """Uniform-sphere Coulomb potential [MeV] (0 for neutrons)."""
        if self.particle != "proton":
            return 0.0
        return Coulomb_potential(np.sqrt(X*X + Y*Y + Z*Z), self.Z, self.Rc)

    def central(self, X, Y, Z):
        V = self.nuclear(X, Y, Z)
        if self.particle == "proton":
            V = V + self.coulomb(X, Y, Z)
        return V

    def spin_orbit_field(self, X, Y, Z):
        """The deformed Woods-Saxon well, -V0 f [MeV] (no Coulomb)."""
        return self.nuclear(X, Y, Z)

    def spin_orbit_radial(self, r):
        """(1/r) dV/dr [MeV/fm^2] of the spherical well, V = -V0 f:
        dV/dr = (V0/a) f (1 - f) >= 0. Set to 0 at r = 0."""
        if not self.spherical:
            raise ValueError("spin_orbit_radial is only defined for beta2 = 0")
        f = expit(-(r - self.R0)/self.a)
        dVdr = (self.V0/self.a)*f*(1 - f)              # MeV/fm
        g = np.zeros_like(r)
        np.divide(dVdr, r, out=g, where=r > 0)
        return g

    # -- description ---------------------------------------------------------

    def describe(self):
        s = f"Woods-Saxon V0 = {self.V0:g} MeV, R0 = {self.R0:g} fm, a = {self.a:g} fm"
        if not self.spherical:
            s += (f", beta2 = {self.beta2:+g} ({self.shape_name}: R_z = {self.R_z:.2f} fm, "
                  f"R_perp = {self.R_perp:.2f} fm)")
        if self.particle == "proton":
            s += f" + Coulomb (Z = {self.Z:g}, Rc = {self.Rc:g} fm)"
        return s

    def info(self):
        return {"beta2": self.beta2, "volume_constant": self.c,
                "R_z": self.R_z, "R_perp": self.R_perp}
