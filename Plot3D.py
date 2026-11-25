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

