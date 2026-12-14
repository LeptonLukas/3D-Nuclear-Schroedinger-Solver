"""Cartesian grids with a non-uniform distribution of points along each axis.

Every axis is a smooth monotone map x = x(xi) of a uniform reference coordinate
xi in [-L, L]. The map is fixed by a point-density function rho(x) > 0: the
number of grid points per fm is proportional to rho(x),

    xi(x) = -L + 2L F(x)/F(L),        F(x) = int_{-L}^{x} rho(t) dt,

so the grid points are x_j = x(xi_j) with xi_j uniform (both box edges are
grid points, as on the linear grid). The Jacobian J = dx/dxi = F(L)/(2L rho)
is dimensionless and J = 1 on a linear grid.

Derivatives are taken spectrally in xi (mapped Fourier method, Fattal, Baer &
Kosloff, Phys. Rev. E 53, 1217 (1996)). With phi = sqrt(J) psi the plain sum
sum_j |phi_j|^2 h equals the quadrature sum_j |psi_j|^2 w_j with weights
w_j = J_j h, and the 1D operators below are exactly (anti)symmetric:

    -d^2/dx^2  ->  K = J^-1/2 Dm^T Jm^-1 Dm J^-1/2     (symmetric, >= 0)
     d/dx      ->  A = J^-1/2 D J^-1/2                 (antisymmetric)

D is the Fourier derivative at the grid points (unpaired Nyquist mode dropped,
as before). Dm is the Fourier derivative from the grid points to the
mid-points xi_{j+1/2}, where Jm = J(xi_{j+1/2}); it keeps the Nyquist mode,
so on a linear grid K is exactly k^2 in Fourier space, also for even N.

On a linear grid the operators reduce to the FFT operators used before.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import digamma, gammaln

GRID_TYPES = ("linear", "gauss", "ws", "poisson", "ho")

# Default parameters, tuned for the test case (R0 = 6 fm, a = 0.65 fm, box
# +-15 fm, see benchmark_grids.py). They describe the GRID, not the physics:
# the density must change slowly on the scale of the grid spacing, so e.g. the
# Woods-Saxon grid uses a softer edge (a = 1 fm) than the potential.
DEFAULT_GRID_PARAMS = {
    "linear":  {},
    "gauss":   dict(eps=0.1, sigma=7.0),
    "ws":      dict(eps=0.3, R=8.0, a=1.0),
    "poisson": dict(eps=0.1, lam=1.0, s=4.0, delta=1.0),
    "ho":      dict(eps=0.3, b=4.0, n_max=2),
}


# ---------------------------------------------------------------------------
# Point densities rho(x): eps + shape(x), shape normalised to a maximum of 1,
# so the ratio of largest to smallest spacing is about (1 + eps)/eps.
# All shapes are smooth and even in x: a kink in rho (e.g. a function of |x|
# with non-zero slope at x = 0) makes the map non-smooth there and destroys the
# spectral accuracy of the mapped derivatives.
# ---------------------------------------------------------------------------

def hermite_density(u, n_max):
    """sum_{n=0}^{n_max} phi_n(u)^2 for the normalised 1D oscillator functions
    phi_n(u) = (2^n n! sqrt(pi))^-1/2 H_n(u) exp(-u^2/2), by upward recurrence."""
    u = np.asarray(u, float)
    prev = np.zeros_like(u)
    cur = np.pi**-0.25*np.exp(-0.5*u**2)
    total = cur**2
    for n in range(int(n_max)):
        prev, cur = cur, np.sqrt(2.0/(n + 1))*u*cur - np.sqrt(n/(n + 1.0))*prev
        total = total + cur**2
    return total


def point_density(kind="linear", eps=None, **p):
    """Return rho(x) (x in fm) for a grid type, or None for the linear grid.

    eps is the density floor (largest/smallest spacing ~ (1 + eps)/eps);
    eps and all other parameters default to DEFAULT_GRID_PARAMS[kind].

    linear  : uniform spacing
    gauss   : exp(-x^2 / 2 sigma^2)                                  [sigma]
    ws      : Woods-Saxon (Fermi) shape of radius R and diffuseness a   [R, a]
              written in its symmetrised form sinh(R/a)/(cosh(R/a) + cosh(x/a)),
              which equals 1/(1 + exp((|x| - R)/a)) up to ~exp(-R/a) but is
              smooth at x = 0
    poisson : continuous Poisson distribution P(k; lam) = lam^k e^-lam / Gamma(k+1)
              of k = sqrt(x^2 + delta^2)/s                          [lam, s, delta]
              (delta rounds off the cusp that P(|x|/s) would have at x = 0;
              lam <= 1 gives a centred profile, lam > 1 a maximum near
              |x| = (lam - 1/2) s)
    ho      : 1D density of the lowest n_max + 1 harmonic-oscillator states,
              sum_{n <= n_max} |phi_n(x/b)|^2, oscillator length b    [b, n_max]
              (flat out to the turning point b sqrt(2 n_max + 1), Gaussian tail;
              n_max = 0 is the ground-state Gaussian)
    """
    if callable(kind):                    # custom shape: rho = eps + kind(x)
        eps = 0.1 if eps is None else eps

        def rho_custom(x):
            return eps + kind(np.asarray(x, dtype=float))
        return rho_custom
    if kind == "linear":
        return None
    if kind not in DEFAULT_GRID_PARAMS:
        raise ValueError(f"unknown grid type {kind!r}, choose from {GRID_TYPES}")
    p = {**DEFAULT_GRID_PARAMS[kind], **p}
    eps = p.pop("eps") if eps is None else eps
    p.pop("eps", None)
    if eps <= 0:
        raise ValueError("eps must be > 0 (it is the density floor)")

    if kind == "gauss":
        sigma = float(p["sigma"])

        def shape(x):
            return np.exp(-0.5*(x/sigma)**2)

    elif kind == "ws":
        R, a = float(p["R"]), float(p["a"])
        q = np.exp(-2.0*R/a)

        def shape(x):
            ax = np.abs(x)
            with np.errstate(over="ignore"):
                return (1.0 - q)/(1.0 + q + np.exp((ax - R)/a) + np.exp(-(ax + R)/a))

    elif kind == "poisson":
        lam, s, delta = float(p["lam"]), float(p["s"]), float(p["delta"])
        if lam <= 0 or s <= 0 or delta <= 0:
            raise ValueError("poisson grid needs lam, s, delta > 0")
        k0 = delta/s
        # maximum of lam^k / Gamma(k+1) on k >= k0 (where digamma(k+1) = ln lam)
        if digamma(k0 + 1.0) >= np.log(lam):
            kmax = k0
        else:
            kmax = brentq(lambda kk: digamma(kk + 1.0) - np.log(lam), k0, k0 + lam + 10.0)
        log_max = kmax*np.log(lam) - gammaln(kmax + 1.0)

        def shape(x):
            k = np.sqrt(x**2 + delta**2)/s
            return np.exp(k*np.log(lam) - gammaln(k + 1.0) - log_max)

    elif kind == "ho":
        b, n_max = float(p["b"]), int(p["n_max"])
        u = np.linspace(0.0, np.sqrt(2*n_max + 1.0) + 3.0, 20001)
        s_max = hermite_density(u, n_max).max()

        def shape(x):
            return hermite_density(x/b, n_max)/s_max

    else:
        raise ValueError(f"unknown grid type {kind!r}, choose from {GRID_TYPES}")

    def rho(x):
        return eps + shape(np.asarray(x, dtype=float))
    return rho


def _invert_cumulative(rho, L, xi, n_panels=2048, order=8):
    """x(xi) for xi in [-L, L], i.e. solve F(x) = F(L) (xi + L)/(2L).

    F is integrated with `order`-point Gauss-Legendre on n_panels panels; the
    piecewise-linear inverse is then refined by Newton steps (dF/dx = rho)."""
    gx, gw = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(-L, L, n_panels + 1)
    mid, half = 0.5*(edges[1:] + edges[:-1]), 0.5*np.diff(edges)
    panels = (rho(mid[:, None] + half[:, None]*gx) @ gw)*half
    F = np.concatenate(([0.0], np.cumsum(panels)))
    total = F[-1]
    target = total*(np.asarray(xi, float) + L)/(2*L)
    x = np.interp(target, F, edges)
    for _ in range(20):
        i = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n_panels - 1)
        hh, mm = 0.5*(x - edges[i]), 0.5*(x + edges[i])
        Fx = F[i] + hh*(rho(mm[:, None] + hh[:, None]*gx) @ gw)
        step = (Fx - target)/rho(x)
        x = np.clip(x - step, -L, L)
        if np.max(np.abs(step)) < 1e-14*L:
            break
    return x, total


# ---------------------------------------------------------------------------
# One axis
# ---------------------------------------------------------------------------

class Axis:
    """Grid points, Jacobian, weights and spectral 1D operators of one axis.

    Attributes (lengths in fm):
        x        grid points x_j
        J        Jacobian dx/dxi at the grid points (1 on a linear grid)
        w        quadrature weights J h, so that int f dx ~ sum_j f_j w_j
        K        -d^2/dx^2 in the phi = sqrt(J) psi representation [fm^-2]
        A        d/dx in the phi representation [fm^-1]
        K_vals, K_vecs   eigen-decomposition of K (for the preconditioner)
    """

    def __init__(self, L, N, kind="linear", eps=None, **params):
        if N < 3:
            raise ValueError("need at least 3 grid points per axis")
        self.L, self.N = float(L), int(N)
        self.kind = "custom" if callable(kind) else kind
        if not callable(kind) and kind in DEFAULT_GRID_PARAMS:
            full = {**DEFAULT_GRID_PARAMS[kind], **params}
            eps = full.pop("eps", 0.0) if eps is None else eps
            full.pop("eps", None)
            params = full                         # record the parameters actually used
        eps = 0.1 if eps is None else eps
        self.eps, self.params = float(eps), dict(params)
        self.h = h = 2*self.L/(self.N - 1)               # uniform spacing in xi
        self.xi = np.linspace(-self.L, self.L, self.N)
        self.rho = point_density(kind, eps, **params)
        self.uniform = self.rho is None

        if self.uniform:
            self.total = 2*self.L
            self.x = self.xi.copy()
            self.J = np.ones(self.N)
            J_mid = np.ones(self.N)
        else:
            xi_mid = self.xi[:-1] + 0.5*h
            xx, total = _invert_cumulative(self.rho, self.L, np.concatenate((self.xi, xi_mid)))
            self.total = total
            x, x_mid = xx[:self.N], xx[self.N:]
            x[0], x[-1] = -self.L, self.L
            t = np.linspace(0.0, self.L, 513)
            if np.allclose(self.rho(t), self.rho(-t), rtol=1e-13, atol=0.0):
                x = 0.5*(x - x[::-1])                    # exact mirror symmetry
                x_mid = 0.5*(x_mid - x_mid[::-1])
            self.x = x
            self.J = total/(2*self.L*self.rho(x))
            # Last mid-point lies between x = +L and the periodic image of -L;
            # the edge density is used there (bound states vanish at the edge).
            J_mid = total/(2*self.L*self.rho(np.append(x_mid, self.L)))
        self.J_mid = J_mid
        self.w = self.J*h
        self._build_operators()

    def _build_operators(self):
        N, h = self.N, self.h
        k = 2*np.pi*np.fft.fftfreq(N, d=h)
        F = np.fft.fft(np.eye(N), axis=0)
        # Fourier derivative from the grid points to the mid-points xi + h/2
        Dm = np.fft.ifft((1j*k*np.exp(0.5j*k*h))[:, None]*F, axis=0).real
        # Fourier derivative at the grid points, unpaired Nyquist mode dropped
        ik = 1j*k
        if N % 2 == 0:
            ik[N//2] = 0.0
        D = np.fft.ifft(ik[:, None]*F, axis=0).real
        s = 1.0/np.sqrt(self.J)
        K = s[:, None]*(Dm.T @ (Dm/self.J_mid[:, None]))*s[None, :]
        self.K = 0.5*(K + K.T)
        A = s[:, None]*D*s[None, :]
        self.A = 0.5*(A - A.T)
        self.K_vals, self.K_vecs = eigh(self.K)

    def points_per_fm(self, x=None):
        """Target point density 1/(J h) of this axis at x [points per fm]."""
        if x is None:
            x = self.x
        if self.uniform:
            return np.full(np.shape(x), 1.0/self.h)
        return 2*self.L*self.rho(x)/(self.h*self.total)

    def describe(self):
        if self.uniform:
            return f"linear, N = {self.N}, h = {self.h:.3f} fm"
        pars = ", ".join(f"{k} = {v:g}" for k, v in self.params.items())
        dx = np.diff(self.x)
        return (f"{self.kind} ({pars}{', ' if pars else ''}eps = {self.eps:g}), N = {self.N}, "
                f"spacing {dx.min():.3f}-{dx.max():.3f} fm")


# ---------------------------------------------------------------------------
# Three axes
# ---------------------------------------------------------------------------

class Grid3D:
    """Tensor-product grid of three Axis objects (x, y, z)."""

    def __init__(self, axes):
        self.axes = tuple(axes)
        if len(self.axes) != 3:
            raise ValueError("Grid3D needs three axes")

    @classmethod
    def cube(cls, r_fm, N, kind="linear", eps=None, **params):
        """Same axis (box half-width r_fm, N points, point density `kind`) in x, y, z."""
        ax = Axis(r_fm, N, kind, eps, **params)
        return cls((ax, ax, ax))

    @property
    def shape(self):
        return tuple(a.N for a in self.axes)

    @property
    def uniform(self):
        return all(a.uniform for a in self.axes)

    @property
    def x(self):
        return self.axes[0].x

    @property
    def y(self):
        return self.axes[1].x

    @property
    def z(self):
        return self.axes[2].x

    def coords(self):
        """Broadcastable coordinate arrays X (N,1,1), Y (1,N,1), Z (1,1,N) in fm."""
        return (self.x[:, None, None], self.y[None, :, None], self.z[None, None, :])

    def weights(self):
        """3D quadrature weights w_x w_y w_z [fm^3], broadcastable."""
        wx, wy, wz = (a.w for a in self.axes)
        return wx[:, None, None]*wy[None, :, None]*wz[None, None, :]

    def sqrt_weights(self):
        return np.sqrt(self.weights())

    def describe(self):
        a = self.axes
        if a[0] is a[1] is a[2]:
            return a[0].describe()
        return "; ".join(f"{n}: {ax.describe()}" for n, ax in zip("xyz", a))

    def info(self):
        """Plain data describing the grid (for np.savez)."""
        out = {}
        for n, ax in zip("xyz", self.axes):
            out[f"grid_{n}_type"] = ax.kind
            out[f"grid_{n}_eps"] = ax.eps
            out[f"w{n}"] = ax.w
            for key, val in ax.params.items():
                out[f"grid_{n}_{key}"] = val
        return out


def apply_axis(M, f, axis):
    """Contract the real (n, n) matrix M with axis `axis` (0, 1, 2 = x, y, z)
    of f (..., Nx, Ny, Nz):  out[..., i, ...] = sum_j M[i, j] f[..., j, ...].
    Complex f is handled as interleaved real data (real BLAS only)."""
    f = np.ascontiguousarray(f)
    cplx = np.iscomplexobj(f)
    if axis == 2:                                         # one large GEMM
        n = f.shape[-1]
        if cplx:
            out = np.empty_like(f)
            out.real = (np.ascontiguousarray(f.real).reshape(-1, n) @ M.T).reshape(f.shape)
            out.imag = (np.ascontiguousarray(f.imag).reshape(-1, n) @ M.T).reshape(f.shape)
            return out
        return (f.reshape(-1, n) @ M.T).reshape(f.shape)
    g = f.view(np.float64) if cplx else f                 # (..., Nx, Ny, Nz[*2])
    if axis == 1:
        r = np.matmul(M, g)
    else:
        sh = g.shape
        r = np.matmul(M, g.reshape(sh[:-3] + (sh[-3], sh[-2]*sh[-1]))).reshape(sh)
    return r.view(np.complex128) if cplx else r
