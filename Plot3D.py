"""
Plot routines for large grids.

* take the three 1D axes (x, y, z) instead of full meshgrids
* only a strided sub-sample of the wavefunction is used for the 3D clouds
  (at most ~64 points per axis by default), so a 300^3 state costs almost nothing
* the xy cross-section uses the full-resolution plane
* scatter plots and meshes are rasterised, which keeps the PDF pages small and fast
"""
import matplotlib.pyplot as plt
import numpy as np

cmap = "magma"
cmap_potential = "viridis"

def _as4d(psi):
    return psi[np.newaxis] if psi.ndim == 3 else psi


def _stride(N, target=64):
    return max(1, int(np.ceil(N / target)))


def density_max(psi, step=8):
    """max_r sum_spin |psi|^2, evaluated slab by slab (works on memmaps)."""
    psi = _as4d(psi)
    m = 0.0
    for i in range(0, psi.shape[1], step):
        c = np.asarray(psi[:, i:i + step])
        m = max(m, float(np.sum(np.abs(c) ** 2, axis=0).max()))
    return m


def _cloud_points(coords, values, mask, max_points, seed):
    idx = np.flatnonzero(mask)
    if len(idx) > max_points:
        idx = np.random.default_rng(seed).choice(idx, max_points, replace=False)
    X, Y, Z = coords
    return X.flat[idx], Y.flat[idx], Z.flat[idx], values.flat[idx]


def _format_3d(ax, x, y, z):
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(y.min(), y.max())
    ax.set_zlim(z.min(), z.max())
    ax.set_box_aspect((1, 1, 1))


def Plot_orbitals_2D(x, y, z, psi, state=None, energy=None, threshold=0.15,
                     max_points=15000, stride=None, rho_max=None,
                     save_path=None, show=True, particle=None):
    """Main 2x2 figure: 3D density | xy density cut / 3D sign | xy sign cut."""
    from matplotlib.colors import TwoSlopeNorm

    psi = _as4d(psi)
    N = psi.shape[1]
    s = stride or _stride(N)
    if rho_max is None:
        rho_max = density_max(psi)

    # Strided sample for both 3D clouds
    sub = np.asarray(psi[:, ::s, ::s, ::s])
    rho = np.sum(np.abs(sub)**2, axis=0) / rho_max
    psi_plot = np.real(sub[0])
    amp = np.max(np.abs(psi_plot))
    if amp > 0:
        psi_plot = psi_plot / amp

    xs, ys, zs = x[::s], y[::s], z[::s]
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    # Full-resolution xy cross-sections
    zi = int(np.argmin(np.abs(z)))
    plane = np.asarray(psi[:, :, :, zi])
    rho_xy = np.sum(np.abs(plane)**2, axis=0) / rho_max
    psi_xy = np.real(plane[0])
    if amp > 0:
        psi_xy = psi_xy / amp

    # Create 2x2 figure
    fig = plt.figure(figsize=(15, 13), constrained_layout=True)
    ax1 = fig.add_subplot(221, projection="3d")
    ax2 = fig.add_subplot(222)
    ax3 = fig.add_subplot(223, projection="3d")
    ax4 = fig.add_subplot(224)

    # 1. 3D probability density cloud
    px, py, pz, pv = _cloud_points((X, Y, Z), rho, rho > threshold, max_points, 0)
    ax1.scatter(px, py, pz, c=pv, cmap=cmap, s=30, alpha=0.7,
                vmin=0, vmax=1, rasterized=True)
    ax1.set_title("3D probability density")

    # 2. Full-resolution density xy-cut
    mesh = ax2.pcolormesh(x, y, rho_xy.T, cmap=cmap, shading="auto",
                          vmin=0, vmax=1, rasterized=True)
    ax2.set_title(f"xy-plane density (z = {z[zi]:.2f} fm)")
    fig.colorbar(mesh, ax=ax2, label="Relative probability density")

    # 3. 3D signed wavefunction
    for mask, colour, label in [(psi_plot > threshold, "red", "Positive"),
                                (psi_plot < -threshold, "blue", "Negative")]:
        px, py, pz, _ = _cloud_points((X, Y, Z), psi_plot, mask, max_points // 2, 2)
        ax3.scatter(px, py, pz, color=colour, s=25, alpha=0.8,
                    label=label, rasterized=True)

    ax3.set_title("3D signed wavefunction (spin-up)")
    ax3.legend()

    # 4. Full-resolution signed wavefunction xy-cut
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    sign_mesh = ax4.pcolormesh(x, y, psi_xy.T, cmap="bwr", norm=norm,
                               shading="auto", rasterized=True)
    ax4.set_title(f"xy-plane signed wavefunction (z = {z[zi]:.2f} fm)")
    fig.colorbar(sign_mesh, ax=ax4, label="Normalized real amplitude", extend="both")

    # Shared axis formatting
    for ax in (ax1, ax3):
        ax.set_xlabel("x [fm]")
        ax.set_ylabel("y [fm]")
        ax.set_zlabel("z [fm]")
        _format_3d(ax, x, y, z)

    for ax in (ax2, ax4):
        ax.set_xlabel("x [fm]")
        ax.set_ylabel("y [fm]")
        ax.set_aspect("equal")

    if state is not None and energy is not None:
        who = f"{particle.capitalize()} " if particle else ""
        fig.suptitle(f"{who}State {state} | E = {energy:.3f} MeV", fontsize=17)

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def Plot_orbitals(x, y, z, psi, state=None, energy=None, threshold=0.15,
                  max_points=15000, stride=None, rho_max=None,
                  save_path=None, show=True):
    psi = _as4d(psi)
    N = psi.shape[1]
    s = stride or _stride(N)
    if rho_max is None:
        rho_max = density_max(psi)

    sub = np.asarray(psi[:, ::s, ::s, ::s])
    rho = np.sum(np.abs(sub) ** 2, axis=0) / rho_max
    psi_plot = np.real(sub[0])
    amp = np.max(np.abs(psi_plot))
    if amp > 0:
        psi_plot = psi_plot / amp
    X, Y, Z = np.meshgrid(x[::s], y[::s], z[::s], indexing="ij")

    fig = plt.figure(figsize=(18, 6))
    if state is not None and energy is not None:
        fig.suptitle(rf"Eigenstate $n={state}$, $E_n={energy:.4f}\,\mathrm{{MeV}}$", fontsize=18, y=1.02)
    ax1 = fig.add_subplot(131, projection="3d")
    ax2 = fig.add_subplot(132, projection="3d")
    ax3 = fig.add_subplot(133, projection="3d")

    px, py, pz, pv = _cloud_points((X, Y, Z), rho, rho > threshold, max_points, 0)
    cloud = ax1.scatter(px, py, pz, c=pv, cmap=cmap, s=30, alpha=0.7, rasterized=True)
    fig.colorbar(cloud, ax=ax1, shrink=0.65, pad=0.10).set_label("Normalized probability density")
    ax1.set_title("Probability density cloud")

    tol = 0.03
    px, py, pz, _ = _cloud_points((X, Y, Z), rho, np.abs(rho - threshold) < tol, max_points, 1)
    ax2.scatter(px, py, pz, color="royalblue", s=45, rasterized=True)
    ax2.set_title("Approximate density isosurface")

    for mask, colour, label in [(psi_plot > threshold, "red", "Positive"),
                                (psi_plot < -threshold, "blue", "Negative")]:
        px, py, pz, _ = _cloud_points((X, Y, Z), psi_plot, mask, max_points // 2, 2)
        ax3.scatter(px, py, pz, color=colour, s=25, alpha=0.8, label=label, rasterized=True)
    ax3.set_title("Real part of spin-up amplitude")
    ax3.legend()

    for ax in (ax1, ax2, ax3):
        _format_3d(ax, x, y, z)
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def Plot_potentials(V0, R0, a, Z, Rc, r_fm, points=161, save_dir=None,
                    show=False):
    """3D potential wells and clear, separately scaled radial profiles.

    The 3D plots show V(x,y,z_space=0). The 1D plots show V(r), including
    the true positive Coulomb tail; no physical potentials are altered.
    """
    from pathlib import Path
    from scipy.special import expit
    from Hamilton3D import Coulomb_potential
    from matplotlib.colors import Normalize

    if a <= 0 or R0 <= 0 or r_fm <= 0 or Rc <= 0 or points < 3:
        raise ValueError("Require positive a, R0, Rc, r_fm and points >= 3")
    axis = np.linspace(-r_fm, r_fm, points)
    X, Y = np.meshgrid(axis, axis, indexing="xy")
    radius = np.hypot(X, Y)
    vn = -V0 * expit(-(radius - R0) / a)
    with np.errstate(over="ignore", divide="ignore"):
        vp = vn + Coulomb_potential(radius, Z, Rc)
    low = min(float(vn.min()), float(vp.min()), 0.0)
    high = max(float(vn.max()), float(vp.max()), 0.0)
    norm = Normalize(vmin=low, vmax=high)

    # The radial profile is independent of the mesh sampling density.
    rmax = max(r_fm * np.sqrt(2.0), 2.0 * Rc)
    r = np.linspace(0.0, rmax, 1600)
    vnr = -V0 * expit(-(r - R0) / a)
    with np.errstate(over="ignore", divide="ignore"):
        vc = Coulomb_potential(r, Z, Rc)
    vpr = vnr + vc
    outputs = {}
    for label, vxy, vr in (("neutron", vn, vnr), ("proton", vp, vpr)):
        proton = label == "proton"
        fig = plt.figure(figsize=(15, 11) if proton else (14, 6),
                         constrained_layout=True)
        gs = fig.add_gridspec(2, 2) if proton else fig.add_gridspec(1, 2)
        ax = fig.add_subplot(gs[0, 0], projection="3d")
        surf = ax.plot_surface(X, Y, vxy, cmap=cmap_potential, norm=norm,
                               linewidth=0, antialiased=True,
                               rcount=min(points, 101), ccount=min(points, 101))
        ax.set(xlabel="x [fm]", ylabel="y [fm]", zlabel="V [MeV]")
        ax.set_title("Full potential well")
        ax.set(xlim=(-r_fm, r_fm), ylim=(-r_fm, r_fm))
        ax.set_zlim(low - 2, high + 2)
        ax.set_box_aspect((1, 1, 0.8))
        ax.view_init(elev=30, azim=-55)
        fig.colorbar(surf, ax=ax, shrink=0.58, pad=0.10, label="V [MeV]")

        axr = fig.add_subplot(gs[0, 1])
        axr.plot(r, vr, color="tab:blue", linewidth=2, label="Total potential")
        if proton:
            axr.plot(r, vc, color="tab:orange", ls="--", linewidth=1.7,
                     label="Coulomb contribution")
        axr.axhline(0, color="black", lw=0.8)
        axr.axvline(R0, color="gray", lw=1, ls=":", label=r"$R_0$")
        axr.set(xlim=(0, rmax), xlabel="r [fm]", ylabel="V(r) [MeV]",
                title="Full radial potential")
        axr.grid(alpha=0.25)
        axr.legend(loc="lower right", fontsize=9)

        if proton:
            axt = fig.add_subplot(gs[1, 0], projection="3d")
            # Auxiliary surface only: clip negative energies so the small
            # positive barrier and tail are visible on a meaningful z scale.
            pos = np.maximum(vxy, 0.0)
            vmax = max(float(pos.max()), 0.1)
            ts = axt.plot_surface(X, Y, pos, cmap=cmap_potential, vmin=0,
                                   vmax=vmax, linewidth=0, antialiased=True,
                                   rcount=min(points, 101), ccount=min(points, 101))
            axt.set(xlabel="x [fm]", ylabel="y [fm]", zlabel="Positive V [MeV]")
            axt.set_title("Coulomb barrier and tail (negative V clipped)")
            axt.set(xlim=(-r_fm, r_fm), ylim=(-r_fm, r_fm))
            axt.set_zlim(0, vmax * 1.12)
            axt.set_box_aspect((1, 1, 0.65))
            axt.view_init(elev=35, azim=-55)
            fig.colorbar(ts, ax=axt, shrink=0.58, pad=0.10,
                         label="Positive V [MeV]")

            axz = fig.add_subplot(gs[1, 1])
            # Begin the zoom at the barrier maximum (not at R0, where
            # the Woods-Saxon attraction is still strongly negative).
            exterior = np.flatnonzero(r >= R0)
            barrier_idx = exterior[np.argmax(vpr[exterior])]
            barrier_r = float(r[barrier_idx])
            start = max(R0, barrier_r - 1.5)
            mask = r >= start
            axz.plot(r[mask], vpr[mask], lw=2.2, color="tab:blue",
                     label="Total potential")
            axz.plot(r[mask], vc[mask], ls="--", lw=1.6,
                     color="tab:orange", label=r"Coulomb $\propto 1/r$")
            axz.axhline(0, color="black", lw=0.8)
            axz.axvline(barrier_r, color="gray", ls=":", lw=1,
                        label=f"Barrier peak ({barrier_r:.1f} fm)")
            axz.set(xlim=(start, rmax), xlabel="r [fm]", ylabel="V(r) [MeV]",
                    title="Exterior barrier and Coulomb tail (magnified)")
            vals = vpr[mask]
            span = max(0.8, float(vals.max() - vals.min()))
            axz.set_ylim(min(0.0, float(vals.min())) - 0.13 * span,
                         max(float(vals.max()), float(vc[mask].max())) + 0.13 * span)
            axz.grid(alpha=0.25)
            axz.legend(loc="upper right", fontsize=9)

        fig.suptitle(f"{label.capitalize()} potential: " +
                     ("Woods–Saxon + Coulomb" if proton else "Woods–Saxon"),
                     fontsize=16)
        if save_dir is not None:
            destination = Path(save_dir)
            destination.mkdir(parents=True, exist_ok=True)
            path = destination / f"potential_{label}_3D.pdf"
            fig.savefig(path, bbox_inches="tight", dpi=170)
            outputs[label] = path
        if show:
            plt.show()
        plt.close(fig)
    return outputs



# ---------------------------------------------------------------------------
# Energy spectrum (level-scheme layout)
# ---------------------------------------------------------------------------
_L_LETTERS = "spdfghiklmnoq"
# Okabe-Ito colour-blind-safe palette, indexed by orbital l
_L_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
             "#E69F00", "#56B4E9", "#000000", "#999999"]


def Plot_energy_spectrum(energies, n, l, j, m, m_exact=None, *, max_width=8,
                         title="Energy spectrum of computed eigenstates",
                         show_state_range=False, mark_gaps=True,
                         gap_threshold=None, figsize=None, savepath=None,
                         show=False):
    """Level-scheme plot of the single-particle spectrum.

    * no state numbers on the x-axis (x carries no physical meaning)
    * states are grouped into n l j multiplets (n l without spin-orbit);
      each sub-level is a bar at its own energy labelled only by m_j (m_l),
      the full n l_j label is written once per multiplet
    * the diagram is `max_width` state slots wide; a multiplet is put in the
      leftmost position where it (and its labels) collides with nothing
      already placed, so higher multiplets stack above lower ones.
      Widened automatically if one multiplet has more states.
    * exact m values printed normally, <J_z> of mixed cubic sub-levels grey,
      italic with a leading "≈"; colour encodes l
    * optional dashed lines at large gaps with the number of states below

    Parameters
    ----------
    energies : (N,) energies [MeV]
    n, l     : (N,) principal (n_r + 1) and orbital quantum numbers
    j        : (N,) total j as float, or None (no spin-orbit -> label by m_l)
    m        : (N,) m_j (m_l), or <J_z> for mixed sub-levels
    m_exact  : (N,) bool, True if m is a sharp quantum number. If None:
               exact when m is within 0.05 of an allowed value.
    show_state_range : add "#13–18" under each multiplet label
    gap_threshold    : gap [MeV] marked as shell gap
                       (default 1.5 x median spacing between multiplets)
    """
    E = np.asarray(energies, float)
    n = np.asarray(n, int)
    l = np.asarray(l, int)
    spin = j is not None
    j2 = np.rint(2 * np.asarray(j, float)).astype(int) if spin else np.zeros(len(E), int)
    m = np.asarray(m, float)
    scale = 2 if spin else 1                 # m in units of 1/2 or 1
    if m_exact is None:
        m_exact = np.abs(scale * m - np.rint(scale * m)) < 0.05
    m_exact = np.asarray(m_exact, bool)

    def m_text(i):
        if not m_exact[i]:
            return f"≈{m[i]:+.1f}".replace("-", "−"), "italic", "0.45"
        v = int(np.rint(scale * m[i]))
        sign = "+" if v > 0 else ("−" if v < 0 else "")
        return (f"{sign}{abs(v)}/2" if spin else f"{sign}{abs(v)}"), "normal", "0.15"

    def group_label(nn, ll, jj2):
        return (rf"${nn}{_L_LETTERS[ll]}_{{{jj2}/2}}$" if spin
                else rf"${nn}{_L_LETTERS[ll]}$")

    # ---- group into multiplets, ordered by mean energy ---------------------
    groups = {}
    for i in np.argsort(E, kind="stable"):
        groups.setdefault((n[i], l[i], j2[i]), []).append(i)
    groups = sorted(((k, np.array(v)) for k, v in groups.items()),
                    key=lambda g: E[g[1]].mean())
    # inside a multiplet: by (near-)degenerate sub-cluster, then by m
    groups = [(k, idx[np.lexsort((m[idx], np.round(E[idx], 2)))])
              for k, idx in groups]

    W = max(max_width, max(len(idx) for _, idx in groups))

    # ---- geometry: label sizes in MeV --------------------------------------
    if figsize is None:
        figsize = (1.05 * W + 3.0, 9.0)
    fig = plt.figure(figsize=figsize)
    rect = [0.09, 0.06, 0.80, 0.88]          # right margin for gap labels
    ax = fig.add_axes(rect)
    span = max(E.max() - E.min(), 1.0)
    ylo, yhi = E.min() - 0.06 * span, E.max() + 0.10 * span
    mev_per_pt = (yhi - ylo) / (figsize[1] * 72 * rect[3])

    fs_nlj, fs_m, fs_idx = 10.5, 7.5, 7.0
    h_lab = (fs_nlj * 1.45 + (fs_idx * 1.25 if show_state_range else 0)) * mev_per_pt
    h_m = fs_m * 1.35 * mev_per_pt
    pad = 3.5 * mev_per_pt

    # ---- skyline placement --------------------------------------------------
    skyline = np.full(W, -np.inf)            # highest occupied energy per slot
    placements = []
    for key, idx in groups:
        k = len(idx)
        bottom = E[idx].min() - h_m - pad
        top = E[idx].max() + h_lab + pad
        fits = [x0 for x0 in range(W - k + 1) if np.all(skyline[x0:x0 + k] <= bottom)]
        x0 = fits[0] if fits else int(np.argmin(
            [skyline[s:s + k].max() for s in range(W - k + 1)]))
        skyline[x0:x0 + k] = top
        if x0 + k < W:                       # keep a little space to the right
            skyline[x0 + k] = max(skyline[x0 + k], top - 0.5 * h_lab)
        placements.append((key, idx, x0))

    # ---- draw ----------------------------------------------------------------
    bar_w = 0.78
    for (nn, ll, jj2), idx, x0 in placements:
        col = _L_COLORS[ll % len(_L_COLORS)]
        xs = x0 + np.arange(len(idx)) + 0.5
        for x, i in zip(xs, idx):
            ax.hlines(E[i], x - bar_w / 2, x + bar_w / 2, color=col, lw=2.4)
            txt, style, c = m_text(i)
            ax.text(x, E[i] - 1.2 * mev_per_pt, txt, ha="center", va="top",
                    fontsize=fs_m, color=c, style=style)
        xc = xs.mean()
        y_lab = E[idx].max() + 2.0 * mev_per_pt
        ax.text(xc, y_lab, group_label(nn, ll, jj2), ha="center", va="bottom",
                fontsize=fs_nlj, color=col, fontweight="bold")
        if show_state_range:
            ax.text(xc, y_lab + fs_nlj * 1.35 * mev_per_pt,
                    f"#{idx.min() + 1}–{idx.max() + 1}" if len(idx) > 1 else f"#{idx[0] + 1}",
                    ha="center", va="bottom", fontsize=fs_idx, color="0.5")
        if len(idx) > 1:                     # bracket: bars of one multiplet
            yb = E[idx].min() - h_m - 0.8 * mev_per_pt
            ax.plot([xs[0] - bar_w / 2, xs[-1] + bar_w / 2], [yb, yb],
                    color=col, lw=0.6, alpha=0.5)

    # ---- shell gaps ----------------------------------------------------------
    if mark_gaps and len(groups) > 2:
        means = np.array([E[idx].mean() for _, idx in groups])
        tops = np.array([E[idx].max() for _, idx in groups])
        bots = np.array([E[idx].min() for _, idx in groups])
        thr = (gap_threshold if gap_threshold is not None
               else 1.5 * np.median(np.diff(means)))
        counts = np.cumsum([len(idx) for _, idx in groups])
        for c, t, b in zip(counts[:-1], tops[:-1], bots[1:]):
            if b - t > thr:
                ymid = 0.5 * (t + b)
                ax.axhline(ymid, color="0.6", lw=0.8, ls=(0, (4, 4)), zorder=0)
                ax.text(1.01, ymid, f"N = {c}", transform=ax.get_yaxis_transform(),
                        ha="left", va="center", fontsize=9, color="0.3")

    # ---- cosmetics -----------------------------------------------------------
    ax.set_xlim(-0.2, W + 0.2)
    ax.set_ylim(ylo, yhi)
    ax.set_xticks([])
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_ylabel("Energy [MeV]")
    ax.minorticks_on()
    ax.tick_params(axis="x", which="both", bottom=False)
    ax.grid(axis="y", which="major", alpha=0.25)
    ax.set_title(title, fontsize=12)
    m_name = r"$m_j$" if spin else r"$m_\ell$"
    ax.text(0.0, -0.035,
            f"Bars: sub-levels, labelled by {m_name}.   "
            r"Grey $\approx$: $\langle J_z\rangle$ of a cubic-grid sub-level with mixed $m$.   "
            r"Colour: orbital $\ell$.",
            transform=ax.transAxes, fontsize=8, color="0.35", va="top")

    if savepath is not None:
        fig.savefig(savepath, bbox_inches="tight")
    if show:
        plt.show()
    return fig, ax
