"""Side views of layered structures and band-path data from JARVIS archives, for the figures of the article.

Every panel is drawn from the archived cells in one style. Nothing here is fitted or chosen by hand:

  * The cell is the POSCAR of the archived OPT-Bandst run, the structure behind the band path drawn next
    to it.
  * Bonds: two atoms are bonded when their distance is below BOND_SCALE x (r_i + r_j), with r the
    covalent radii of ase.data (Cordero et al., Dalton Trans. 2008, 2832, doi:10.1039/b801115j). Atom
    colours are the Jmol colours of ase.data.colors.
  * The layer plane is found from the bonded network itself, as in the topological scaling analysis of
    Larsen et al. (Phys. Rev. Mater. 3, 034003 (2019), doi:10.1103/PhysRevMaterials.3.034003): the lattice
    translations that connect an atom to its own periodic image through bonds span the plane of the layer
    (rank 2 for a layered solid or a monolayer). The view is along one in-plane translation, with the layer
    normal vertical.
  * The band path is the explicit k list of the archived KPOINTS file with its labels; distances use the
    reciprocal lattice of the archived POSCAR; eigenvalues come from the archived vasprun.xml through
    archive.parse_vasprun.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np

BOND_SCALE = 1.15
SUPER = 2          # image offsets -SUPER..SUPER used to trace periodic connectivity


# ------------------------------------------------------------------------------------------- reading
def _member_text(zpath, name):
    with zipfile.ZipFile(zpath) as z:
        hits = sorted((n for n in z.namelist() if n.split("/")[-1] == name), key=len)
        return z.read(hits[0]).decode(errors="replace") if hits else None


def read_poscar(text):
    """VASP 5 POSCAR -> (lattice 3x3 in A, species list, fractional coordinates N x 3)."""
    lines = [l for l in text.splitlines()]
    scale = float(lines[1].split()[0])
    lat = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)]) * scale
    species = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    mode = lines[7].strip().lower()
    n = sum(counts)
    xyz = np.array([[float(x) for x in lines[8 + i].split()[:3]] for i in range(n)])
    if mode.startswith(("c", "k")):
        xyz = np.linalg.solve(lat.T, (xyz * scale).T).T
    el = [s for s, c in zip(species, counts) for _ in range(c)]
    return lat, el, xyz


def read_kpoints_path(text):
    """Explicit KPOINTS list -> (fractional k N x 3, labels list with '' where unlabelled)."""
    lines = text.splitlines()
    n = int(lines[1].split()[0])
    ks, labs = [], []
    for l in lines[3:3 + n]:
        p = l.split()
        ks.append([float(x) for x in p[:3]])
        lab = p[4] if len(p) >= 5 else ""
        labs.append(lab.replace("\\Gamma", "Γ").replace("GAMMA", "Γ").replace("\\", ""))
    return np.array(ks), labs


# --------------------------------------------------------------------------------------- structure
def bonds_periodic(lat, el, frac):
    """List of (i, j, offset) with |r_j + offset.lat - r_i| < BOND_SCALE (r_i + r_j)."""
    from ase.data import atomic_numbers, covalent_radii
    rad = np.array([covalent_radii[atomic_numbers[e]] for e in el])
    cart = frac @ lat
    out = []
    rng = range(-SUPER, SUPER + 1)
    offs = np.array([(a, b, c) for a in rng for b in rng for c in rng])
    for i in range(len(el)):
        for j in range(len(el)):
            d = np.linalg.norm(cart[j] + offs @ lat - cart[i], axis=1)
            cut = BOND_SCALE * (rad[i] + rad[j])
            for o, dd in zip(offs, d):
                if 1e-6 < dd < cut:
                    out.append((i, j, tuple(int(x) for x in o)))
    return out


def _components(lat, el, frac):
    """Bonded components of the periodic structure: for each atom its component id and the image offset at
    which it joins its component, and the lattice translations that map a component onto itself."""
    bonds = bonds_periodic(lat, el, frac)
    n = len(el)
    adj = {i: [] for i in range(n)}
    for i, j, o in bonds:
        adj[i].append((j, np.array(o)))
    seen, comp, trans = {}, {}, []
    for start in range(n):
        if start in seen:
            continue
        seen[start] = np.zeros(3, int)
        comp[start] = start
        stack = [start]
        while stack:
            i = stack.pop()
            for j, o in adj[i]:
                img = seen[i] + o
                if j not in seen:
                    seen[j] = img
                    comp[j] = start
                    stack.append(j)
                else:
                    t = img - seen[j]
                    if np.any(t):
                        trans.append(t)
    return seen, comp, trans


def layer_plane(lat, el, frac):
    """(normal unit vector, in-plane translations as integer offsets sorted by length, rank)."""
    seen, comp, trans = _components(lat, el, frac)
    if not trans:
        return None, [], 0
    T = np.unique(np.array(trans), axis=0)
    rank = int(np.linalg.matrix_rank(T.astype(float)))
    cart = T @ lat
    order = np.argsort(np.linalg.norm(cart, axis=1))
    basis = []
    for k in order:
        cand = basis + [cart[k]]
        if np.linalg.matrix_rank(np.array(cand)) == len(cand):
            basis.append(cart[k])
        if len(basis) == 2:
            break
    if len(basis) < 2:
        return None, [], rank
    nrm = np.cross(basis[0], basis[1])
    return nrm / np.linalg.norm(nrm), [T[k] for k in order], rank


def side_view_atoms(lat, el, frac, n_layers=1, width=None, view_index=0):
    """Atoms and bonds to draw for a slab of n_layers whole layers, projected on the plane spanned by the
    layer normal (vertical) and the shortest in-plane translation (horizontal); the view is along the other
    in-plane direction. A layer is a bonded component, kept whole (its atoms are unwrapped across the cell
    boundary), so no partial layer is drawn. Returns dict(h, v, depth, el, bonds, normal, h_axis, period_v)."""
    nrm, trans, rank = layer_plane(lat, el, frac)
    if nrm is None or rank != 2:
        raise ValueError(f"no layer plane found (periodic connectivity rank {rank})")
    seen, comp, _ = _components(lat, el, frac)
    tcart = [t @ lat for t in trans]
    inplane = sorted([t for t in tcart if abs(np.dot(t, nrm)) < 1e-6 * max(1.0, np.linalg.norm(t))],
                     key=np.linalg.norm)
    h_ax = inplane[0] / np.linalg.norm(inplane[0])
    if view_index:
        others = [t for t in inplane if abs(np.dot(t / np.linalg.norm(t), h_ax)) < 0.999]
        h_ax = others[0] / np.linalg.norm(others[0])
    if np.dot(np.cross(nrm, h_ax), np.cross(nrm, h_ax)) < 1e-12:
        raise ValueError("degenerate view")
    d_ax = np.cross(nrm, h_ax)
    width = width or 6 * np.linalg.norm(inplane[0])
    # unwrapped components: one copy of every layer of the cell
    unwrapped = {i: frac[i] + seen[i] for i in range(len(el))}
    comps = sorted(set(comp.values()))
    R = 4
    shifts = np.array([(a, b, c) for a in range(-R, R + 1) for b in range(-R, R + 1) for c in range(-R, R + 1)])
    layers = []                       # (centre height, list of (atom index, cartesian))
    for c0 in comps:
        members = [i for i in range(len(el)) if comp[i] == c0]
        base = np.array([unwrapped[i] for i in members]) @ lat
        for s in shifts:
            off = s @ lat
            layers.append((float(np.mean((base + off) @ nrm)), members, base + off))
    centres = sorted({round(c, 4) for c, _, _ in layers})
    ref = min(centres, key=lambda c: abs(c))
    k0 = centres.index(ref)
    chosen = set(centres[k0:k0 + n_layers])
    pos, idx = [], []
    for c, members, P in layers:
        if round(c, 4) in chosen:
            pos.extend(P)
            idx.extend(members)
    pos = np.array(pos)
    idx = np.array(idx)
    h, v, dd = pos @ h_ax, pos @ nrm, pos @ d_ax
    dper = sorted([abs(np.dot(t, d_ax)) for t in inplane if abs(np.dot(t, d_ax)) > 1e-3])
    period_d = dper[0] if dper else 1.0
    d0 = dd.min()
    h0 = np.median(h) - width / 2
    keep = (h >= h0 - 1e-3) & (h <= h0 + width + 1e-3) & (dd >= d0 - 1e-3) & (dd < d0 + period_d - 1e-3)
    hk, vk, dk, ik, P = h[keep] - h0, v[keep], dd[keep], idx[keep], pos[keep]
    from ase.data import atomic_numbers, covalent_radii
    rad = np.array([covalent_radii[atomic_numbers[el[i]]] for i in ik])
    bonds = []
    for k in range(len(P)):
        d = np.linalg.norm(P - P[k], axis=1)
        for l in np.where((d > 1e-6) & (d < BOND_SCALE * (rad + rad[k])))[0]:
            if l > k:
                bonds.append((k, int(l)))
    period_v = (np.diff(sorted(chosen)).min() if len(chosen) > 1 else float("nan"))
    return dict(h=hk, v=vk - vk.min(), depth=dk, el=[el[i] for i in ik], bonds=bonds, normal=nrm, h_axis=h_ax,
                period_v=period_v, rank=rank, n_layers=len(chosen))


def draw_side_view(ax, sv, atom_scale=0.42, bond_color="#8A8A8A", bond_width=2.0):
    from ase.data import atomic_numbers, covalent_radii
    from ase.data.colors import jmol_colors
    from matplotlib.patches import Circle
    h, v, d, el = sv["h"], sv["v"], sv["depth"], sv["el"]
    for k, l in sv["bonds"]:
        ax.plot([h[k], h[l]], [v[k], v[l]], color=bond_color, lw=bond_width, zorder=1, solid_capstyle="round")
    order = np.argsort(d)[::-1]          # far atoms first
    dmin, dmax = d.min(), d.max() if d.max() > d.min() else d.min() + 1
    for k in order:
        z = atomic_numbers[el[k]]
        r = atom_scale * covalent_radii[z] + 0.12
        shade = 0.75 + 0.25 * (dmax - d[k]) / (dmax - dmin)
        col = np.clip(np.array(jmol_colors[z]) * shade, 0, 1)
        ax.add_patch(Circle((h[k], v[k]), r, facecolor=col, edgecolor="#272727", lw=0.8, zorder=2 + (dmax - d[k])))
    ax.set_aspect("equal")
    ax.set_xlim(h.min() - 1.0, h.max() + 1.0)
    ax.set_ylim(v.min() - 1.0, v.max() + 1.0)
    ax.axis("off")


def legend_elements(ax, elements, loc="lower left"):
    from ase.data import atomic_numbers
    from ase.data.colors import jmol_colors
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker="o", ms=11, mfc=jmol_colors[atomic_numbers[e]], mec="#272727", label=e)
          for e in elements]
    ax.legend(handles=hs, loc=loc, ncol=len(hs), handletextpad=0.2, columnspacing=0.8, borderaxespad=0.0)


# ------------------------------------------------------------------------------------------ bands
def band_path(zpath, parse_vasprun):
    """Band-path data of an OPT-Bandst archive: x distances, tick positions and labels, eigenvalues per
    channel [spin][k][band] (eV), occupied band count per channel, and the archive's NELECT and ISPIN."""
    lat, el, frac = read_poscar(_member_text(zpath, "POSCAR"))
    ks, labs = read_kpoints_path(_member_text(zpath, "KPOINTS"))
    with zipfile.ZipFile(zpath) as z:
        name = sorted((n for n in z.namelist() if n.split("/")[-1] == "vasprun.xml"), key=len)[0]
    v = parse_vasprun((str(zpath), name))
    if v.get("error"):
        raise RuntimeError(v["error"])
    eig = v["eig"]
    nk = len(eig[0])
    if nk != len(ks):
        raise RuntimeError(f"KPOINTS has {len(ks)} points, vasprun {nk}")
    B = 2 * np.pi * np.linalg.inv(lat).T
    kc = ks @ B
    x = [0.0]
    ticks, tlabs, breaks = [], [], []
    for i in range(1, nk):
        jump = bool(labs[i - 1] and labs[i] and np.linalg.norm(kc[i] - kc[i - 1]) > 1e-8)
        if jump:
            breaks.append(i)                  # a new path segment starts at k point i
        x.append(x[-1] + (0.0 if jump else float(np.linalg.norm(kc[i] - kc[i - 1]))))
    for i, lab in enumerate(labs):
        if not lab:
            continue
        if ticks and abs(ticks[-1] - x[i]) < 1e-9:
            if tlabs[-1].split("|")[-1] != lab:
                tlabs[-1] = f"{tlabs[-1]}|{lab}"
            continue
        ticks.append(x[i])
        tlabs.append(lab)
    E = np.array([[[e for e, _ in kk] for kk in s] for s in eig])          # spin, k, band
    occ = np.array([[[o for _, o in kk] for kk in s] for s in eig])
    nocc = []
    for s in range(E.shape[0]):
        counts = (occ[s] > 0.5).sum(axis=1)
        vals, n = np.unique(counts, return_counts=True)
        nocc.append(int(vals[np.argmax(n)]))
    segs = list(zip([0] + breaks, breaks + [nk]))
    return dict(x=np.array(x), ticks=ticks, tlabels=tlabs, segments=segs, E=E, nocc=nocc, nelect=v.get("nelect"),
                ispin=v.get("ispin"), lattice=lat, elements=el, frac=frac, kcart=kc, klabels=list(labs))


def inplane_path(bp, normal, tol=0.25):
    """Band path of a monolayer cell restricted to its in-plane legs.

    A slab cell with vacuum has no physical dispersion along the layer normal, but the archived k path of
    such a cell (generated for its 3D lattice) contains legs along c*. A step is out of plane when its
    in-plane component is below tol times its length; those steps are not drawn and do not advance x, so
    labels joined by an out-of-plane leg share one tick ('G,Z'). Distances along the drawn legs are the
    in-plane projection of the step. Returns dict(x, segments, ticks, tlabels, n_dropped) with segments
    as (start, stop) index ranges into the archive's k list (each at least two points long)."""
    kc, labs = bp["kcart"], bp["klabels"]
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    nk = len(kc)
    x = [0.0]
    draw = [False] * nk                       # draw[i]: step i-1 -> i is drawn
    kind = [""] * nk                          # "jump", "oop" or "in"
    for i in range(1, nk):
        dk = kc[i] - kc[i - 1]
        L = float(np.linalg.norm(dk))
        dk_in = dk - (dk @ n) * n
        Lin = float(np.linalg.norm(dk_in))
        if labs[i - 1] and labs[i] and L > 1e-8:
            kind[i] = "jump"
        elif L > 1e-8 and Lin < tol * L:
            kind[i] = "oop"
        else:
            kind[i] = "in"
        draw[i] = kind[i] == "in"
        x.append(x[-1] + (Lin if draw[i] else 0.0))
    segs, a = [], 0
    for i in range(1, nk + 1):
        if i == nk or not draw[i]:
            if i - a >= 2:
                segs.append((a, i))
            a = i
    used = set()
    for a_, b_ in segs:
        used.update(range(a_, b_))
    ticks, tlabs, last_i = [], [], None
    for i, lab in enumerate(labs):
        if not lab:
            continue
        if ticks and abs(ticks[-1] - x[i]) < 1e-9:
            sep = "|" if any(kind[k] == "jump" for k in range(last_i + 1, i + 1)) else ","
            if tlabs[-1].replace(",", "|").split("|")[-1] != lab:
                tlabs[-1] = f"{tlabs[-1]}{sep}{lab}"
        else:
            ticks.append(x[i])
            tlabs.append(lab)
        last_i = i
    return dict(x=np.array(x), segments=segs, ticks=ticks, tlabels=tlabs, n_dropped=nk - len(used))


def path_edges(bp, n_per_channel):
    """VBM (max over channels and k of band n-1) and the path CBM (min of band n), per channel and overall."""
    E = bp["E"]
    vb = [E[s][:, n_per_channel - 1].max() for s in range(E.shape[0])]
    cb = [E[s][:, n_per_channel].min() for s in range(E.shape[0])]
    return max(vb), min(cb), vb, cb


def tick_clusters(ticks, labels, min_frac=0.05):
    """Merge path labels closer than min_frac of the path length (segments along the vacuum direction of a
    monolayer cell, or very short ones, are nearly zero long); the merged label lists them in path order."""
    if not ticks:
        return [], []
    span = (ticks[-1] - ticks[0]) or 1.0
    out_t, out_l = [ticks[0]], [[labels[0]]]
    for t, l in zip(ticks[1:], labels[1:]):
        if t - out_t[-1] < min_frac * span:
            for part in l.split("|"):
                if part != out_l[-1][-1].split("|")[-1]:
                    out_l[-1].append(part)
        else:
            out_t.append(t)
            out_l.append([l])
    return out_t, [x[0] if len(x) == 1 else (",".join(x) if len(x) == 2 else f"{x[0]}…{x[-1]}") for x in out_l]
