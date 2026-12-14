"""Block eigensolver for the lowest eigenstates of the matrix-free pseudo-spectral
Hamiltonian (Hamilton3D.SpectralHamiltonian, linear or mapped grids).

LOBPCG is the only eigensolver of the code (the earlier ARPACK/eigsh path was
removed: for the complex Hermitian H of the spin-orbit problem it falls back to
the general Arnoldi method, and as a single-vector method it is slow on the
degenerate nuclear spectrum and can miss members of a multiplet).

LOBPCG works on a block of vectors at once, so degenerate multiplets are no
problem, and it can use a preconditioner. On a linear grid the kinetic energy
is diagonal in Fourier space, so (T + shift)^-1 costs only one FFT pair per
vector; on a mapped grid it is applied exactly with the 1D eigenvectors of the
kinetic matrices (Grid3D.Axis.K_vecs). With a harmonic-oscillator start block,
about 15-20 iterations are enough, and that number hardly depends on the grid
size or type.

Vectors are stored as ROWS of (m, n) C-contiguous arrays, so a block can be
reshaped to (m, n_spin, N, N, N) for batched FFTs without copying.
Basis selection follows Hetmaniuk & Lehoucq, J. Comput. Phys. 218 (2006) 324:
the basis [X, W, P] is kept orthonormal, the P directions are
orthonormalised in the small coefficient space, and converged states are
locked.
"""
import numpy as np
from numpy.polynomial.hermite import hermval
from scipy.linalg import eigh, qr, blas


# ---------------------------------------------------------------------------
# Dense block helpers (BLAS, no conjugated copies)
# ---------------------------------------------------------------------------

def _gemm(A):
    return blas.get_blas_funcs("gemm", (A,))


def _inner(A, B):
    """Matrix of inner products <a_i|b_j> of the rows of A (p, n) and B (q, n)."""
    trans = 2 if np.iscomplexobj(A) else 1
    return _gemm(A)(1.0, A.T, B.T, trans_a=trans)


def _combine(pairs, out):
    """out = sum_b C_b^T @ S_b (row-stored blocks), accumulated in place."""
    gemm = _gemm(out)
    o = out.T
    beta = 0.0
    for C, S in pairs:
        if S is None or S.shape[0] == 0:
            continue
        o = gemm(1.0, S.T, np.asfortranarray(C, dtype=out.dtype), beta=beta, c=o, overwrite_c=True)
        beta = 1.0
    if beta == 0.0:
        out[...] = 0
    elif not np.shares_memory(o, out):      # BLAS wrapper had to copy
        out[...] = o.T
    return out


def _herm(G):
    return 0.5 * (G + G.conj().T)


def _orthonormalize(V, drop=1e-10):
    """Orthonormalise the rows of V (SVQB); near-dependent directions are dropped."""
    G = _herm(_inner(V, V))
    d = np.sqrt(np.abs(np.diag(G)).clip(1e-300))
    s, U = eigh(G / d[:, None] / d[None, :])
    keep = s > drop * s.max()
    U = (U[:, keep] / np.sqrt(s[keep])) / d[:, None]
    return _combine([(U, V)], np.empty((U.shape[1], V.shape[1]), V.dtype))


def _project_out(W, Q):
    """W <- W - sum_i |q_i><q_i|W> for orthonormal rows Q (in place)."""
    if Q is not None and Q.shape[0]:
        coef = np.asfortranarray(_inner(Q, W))
        o = _gemm(W)(-1.0, Q.T, coef, beta=1.0, c=W.T, overwrite_c=True)
        if not np.shares_memory(o, W):
            W[...] = o.T
    return W


# ---------------------------------------------------------------------------
# LOBPCG
# ---------------------------------------------------------------------------

def lobpcg(apply_H, apply_M, X, k, tol=1e-6, maxiter=200):
    """Lowest k eigenpairs of a Hermitian operator.

    apply_H, apply_M : functions mapping a row block (w, n) -> (w, n)
                       (Hamiltonian and preconditioner)
    X     : (m, n) start block, m > k. The m - k extra "guard" vectors keep
            the gap to the unwanted part of the spectrum open.
    tol   : residual tolerance ||H x - E x|| for normalised x, in the units
            of H. Eigenvalue errors are ~tol^2/gap, eigenvector errors ~tol/gap.

    Returns energies (k,), eigenvectors as rows (k, n) and an info dict.
    """
    X = _orthonormalize(np.asarray(X))
    m, n = X.shape
    if m <= k:
        raise ValueError("start block must contain more than k vectors")
    dtype = X.dtype
    HX = apply_H(X)
    n_matvec = m
    E, C = eigh(_herm(_inner(X, HX)))
    X = _combine([(C, X)], np.empty_like(X))
    HX = _combine([(C, HX)], np.empty_like(HX))
    P = HP = PHP = None
    locked_buf = np.empty((k, n), dtype)      # converged states, filled from the bottom
    E_locked = np.empty(k)
    res_locked = np.empty(k)
    nl = 0
    converged = False

    for iteration in range(1, maxiter + 1):
        R = np.multiply(E[:, None], X)
        np.subtract(HX, R, out=R)            # residuals H x - E x
        rnorm = np.linalg.norm(R, axis=1)
        conv = rnorm < tol

        # Lock the converged lowest Ritz vectors; they leave the active basis.
        nlock = 0
        while nlock < min(len(conv), k - nl) and conv[nlock]:
            nlock += 1
        if nlock:
            locked_buf[nl:nl + nlock] = X[:nlock]
            E_locked[nl:nl + nlock] = E[:nlock]
            res_locked[nl:nl + nlock] = rnorm[:nlock]
            nl += nlock
            X, HX, R, E, rnorm, conv = (X[nlock:], HX[nlock:], R[nlock:], E[nlock:],
                                        rnorm[nlock:], conv[nlock:])
        locked = locked_buf[:nl]
        if nl >= k:
            converged = True
            break

        # Preconditioned residuals of the unconverged states, orthogonalised
        # against everything else (classical Gram-Schmidt, two passes).
        R = R[~conv] if conv.any() else R
        W = apply_M(R)
        del R
        for _ in range(2):
            _project_out(W, locked)
            _project_out(W, X)
            _project_out(W, P)
        W = _orthonormalize(W)
        HW = apply_H(W)
        n_matvec += W.shape[0]

        # Rayleigh-Ritz on the orthonormal basis S = [X, W, P].
        # X^H H X = diag(E) and X^H H P = 0 hold from the previous step.
        nx, nw = X.shape[0], W.shape[0]
        npp = 0 if P is None else P.shape[0]
        G = np.zeros((nx + nw + npp,) * 2, dtype)
        G[:nx, :nx] = np.diag(E)
        G[:nx, nx:nx + nw] = _inner(X, HW)
        G[nx:nx + nw, nx:nx + nw] = _inner(W, HW)
        if npp:
            G[nx:nx + nw, nx + nw:] = _inner(W, HP)
            G[nx + nw:, nx + nw:] = PHP
        G = np.triu(G)
        G = G + np.triu(G, 1).conj().T
        evals, Cfull = eigh(G)
        E = evals[:nx]
        C = Cfull[:, :nx]

        # New search directions P: the W/P part of the update, made orthogonal
        # to the new X inside the small coefficient space.
        Cp = C.copy()
        Cp[:nx] = 0.0
        Cp -= C @ (C.conj().T @ Cp)
        # (Cp is small near convergence but still accurate down to ~1e-15, since
        # C has orthonormal columns; only pure round-off directions are dropped.)
        Q, Rq = qr(Cp, mode="economic")
        dq = np.abs(np.diag(Rq))
        Q = Q[:, dq > 1e-13]

        parts = [(slice(0, nx), X, HX), (slice(nx, nx + nw), W, HW)]
        if npp:
            parts.append((slice(nx + nw, None), P, HP))
        Xn = _combine([(C[s], B) for s, B, _ in parts], np.empty((nx, n), dtype))
        HXn = _combine([(C[s], B) for s, _, B in parts], np.empty((nx, n), dtype))
        if Q.shape[1]:
            P = _combine([(Q[s], B) for s, B, _ in parts], np.empty((Q.shape[1], n), dtype))
            HP = _combine([(Q[s], B) for s, _, B in parts], np.empty((Q.shape[1], n), dtype))
            PHP = _herm(Q.conj().T @ G @ Q)
        else:
            P = HP = PHP = None
        X, HX = Xn, HXn
        del W, HW, Xn, HXn, parts

    rest = k - nl                             # > 0 only if maxiter was reached
    energies = np.concatenate([E_locked[:nl], E[:rest]])
    residuals = np.concatenate([res_locked[:nl], rnorm[:rest]])
    vectors = locked_buf if rest == 0 else np.concatenate([locked_buf[:nl], X[:rest]])
    order = np.argsort(energies)
    info = {"iterations": iteration, "matvecs": n_matvec, "converged": converged,
            "max_residual": float(residuals.max())}
    return energies[order], vectors[order], info


# ---------------------------------------------------------------------------
# Start block: Cartesian harmonic-oscillator states
# ---------------------------------------------------------------------------

def oscillator_block(x, y, z, n_vectors, size_fm, n_spin=1, dtype=float, noise=1e-2, seed=0,
                     weights=None):
    """Smooth, localised start vectors for LOBPCG.

    Products phi_nx(x) phi_ny(y) phi_nz(z) of 1D oscillator functions, filled
    shell by shell (nx + ny + nz = 0, 1, 2, ...), each combined with spin up
    and spin down. The oscillator length is chosen so that the outermost
    shell reaches about `size_fm` (e.g. the potential radius). This is only a
    starting point, not a basis: the solver relaxes it to the true eigenstates
    of any potential. A little random noise is added so that no symmetry
    sector is missing from the start block.

    weights : optional (wx, wy, wz) quadrature weights of a non-uniform grid.
              The vectors are then returned as phi = sqrt(w) psi, the
              representation used by Hamilton3D.SpectralHamiltonian.

    Returns an (n_vectors, n_spin*Nx*Ny*Nz) array.
    """
    n_max = 0
    while n_spin * (n_max + 1) * (n_max + 2) * (n_max + 3) // 6 < n_vectors:
        n_max += 1
    h = min(np.diff(x).min(), np.diff(y).min(), np.diff(z).min())
    half = min(abs(x[0]), abs(x[-1]), abs(y[0]), abs(y[-1]), abs(z[0]), abs(z[-1]))
    b = np.clip(size_fm / np.sqrt(2 * n_max + 3), 1.5 * h, half / np.sqrt(2 * n_max + 3))

    def phi(q):
        xi = q / b
        return [hermval(xi, [0] * n + [1]) * np.exp(-xi**2 / 2) for n in range(n_max + 1)]

    if weights is None:
        sx = sy = sz = 1.0
    else:
        sx, sy, sz = (np.sqrt(np.asarray(w, float)) for w in weights)
    px = [p * sx for p in phi(x)]
    py = [p * sy for p in phi(y)]
    pz = [p * sz for p in phi(z)]
    shape = (n_spin, len(x), len(y), len(z))
    rng = np.random.default_rng(seed)
    envelope = np.exp(-(x[:, None, None]**2 + y[None, :, None]**2 + z[None, None, :]**2)
                      / (2 * (b * np.sqrt(2 * n_max + 3))**2))
    if weights is not None:
        envelope = envelope * (sx[:, None, None] * sy[None, :, None] * sz[None, None, :])
    complex_block = np.issubdtype(np.dtype(dtype), np.complexfloating)
    block = np.zeros((n_vectors,) + shape, dtype=dtype)
    states = [(nx, ny, shell - nx - ny, s)
              for shell in range(n_max + 1)
              for nx in range(shell, -1, -1)
              for ny in range(shell - nx, -1, -1)
              for s in range(n_spin)][:n_vectors]
    for v, (nx, ny, nz, s) in zip(block, states):
        f = px[nx][:, None, None] * py[ny][None, :, None] * pz[nz][None, None, :]
        v[s] = f / np.linalg.norm(f)
        rand = rng.standard_normal(shape)
        if complex_block:
            rand = rand + 1j * rng.standard_normal(shape)
        rand *= envelope
        v += (noise / np.linalg.norm(rand)) * rand
    return block.reshape(n_vectors, -1)
