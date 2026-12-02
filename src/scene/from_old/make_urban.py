"""
tmp/urban/make_urban.py

Scena urbana sintetica, solo come banco di prova (fuori dalla pipeline): terreno piano e una griglia di isolati
in cemento, poi uno smoke di ray tracing per misurare quanti link udibili NON hanno linea di vista (LoS).
Stessa fisica degli scenari veri (28 GHz, 200 MHz, array 4 x 4, dipoli, 20 dBm, F 6 dB, solver dello scenario 2:
riflessioni speculari e diffrazione nell'ombra), stesso volo (20 m sul suolo, righe ogni 20 m, waypoint ogni 10 m),
stessa densità di sorgenti (0.1 per m2), sorgenti solo nelle strade (almeno 1 m dagli edifici).

Scena: area AREA x AREA m, NB x NB isolati quadrati di lato BLOCK separati da strade larghe STREET, altezze uniformi
in [H_BLD_MIN, H_BLD_MAX] (seme 11). Tutto in tmp/urban/scenes/<nome>/, niente fuori da tmp/urban.

Smoke: le prime N_SMOKE sorgenti su tutti i waypoint. Udibilità approssimata con l'SNR vero (eq. 8 del system model)
sopra eta = -12 dB; la stessa stima sullo scenario 2 serve da controllo (là la quota usabile vera è 48.8%).
Per ogni caso: quota di link in LoS, quota stimata udibile, quota di link udibili senza LoS, e per i link senza LoS
quanti dB mancano alla soglia (diventerebbero udibili con +10 / +20 dB?).

Uso dalla root della repo:
    PYTHONPATH=. python -u tmp/urban/make_urban.py scene              # crea la scena e la figura del layout
    PYTHONPATH=. python -u tmp/urban/make_urban.py smoke              # ray tracing delle prime N_SMOKE sorgenti
    PYTHONPATH=. python -u tmp/urban/make_urban.py stats              # quote LoS / udibili, anche sullo scenario 2
    PYTHONPATH=. python -u tmp/urban/make_urban.py full traj=center density=0.25   # dataset completo + file received
Varianti: argomenti nome=valore, ad esempio  smoke street=8  oppure  scene hmax=30  (vedi PARAMS).
Volo: traj = lawn | perimeter | center | half | circle | streets | roofs | diagonal (vedi trajectory()),
line = distanza tra le righe, wp = tra i waypoint, voff = spostamento delle righe in y, inset, csize, radius.
Esempi:  smoke traj=perimeter   smoke traj=roofs   smoke traj=circle radius=35   scene traj=center csize=50
"""
import os
import sys
from pathlib import Path

import numpy as np

PARAMS = dict(area=120.0, nb=4, block=20.0, street=10.0, hmin=6.0, hmax=16.0, nsmoke=50, line=20.0, wp=10.0, voff=0.0,
              traj="lawn", inset=5.0, csize=60.0, radius=40.0, density=0.1)
for a in sys.argv[2:]:
    k, v = a.split("=")
    assert k in PARAMS, f"unknown parameter {k}"
    PARAMS[k] = v if isinstance(PARAMS[k], str) else type(PARAMS[k])(float(v))
MODE = sys.argv[1] if len(sys.argv) > 1 else "scene"
P = PARAMS
NAME = (f"urban_b{P['block']:g}_s{P['street']:g}_h{P['hmin']:g}-{P['hmax']:g}"
        + ("" if (P["line"], P["wp"], P["voff"]) == (20.0, 10.0, 0.0) else f"_l{P['line']:g}_w{P['wp']:g}_o{P['voff']:g}")
        + ("" if P["traj"] == "lawn" else f"_{P['traj']}")
        + ("" if P["density"] == 0.1 else f"_d{P['density']:g}"))
ROOT = Path("tmp/urban").resolve()
SCENE = ROOT / "scenes" / NAME
ETA_DB = -12.0
LINE_SPACING, WAYPOINT_SPACING, DENSITY, MARGIN = P["line"], P["wp"], P["density"], 1.0


def write_ply(path, V, F):
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\n"
            f"property float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
    faces = np.zeros(len(F), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    faces["n"], faces["i"] = 3, F
    with open(path, "wb") as f:
        f.write(head.encode())
        f.write(np.asarray(V, "<f4").tobytes())
        f.write(faces.tobytes())


def box(x0, y0, x1, y1, h):
    """Walls and roof of a box on z = 0, outward normals (no floor)."""
    V = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0],
                  [x0, y0, h], [x1, y0, h], [x1, y1, h], [x0, y1, h]], float)
    F = np.array([[4, 5, 6], [4, 6, 7],                     # roof, +z
                  [0, 1, 5], [0, 5, 4],                     # south, -y
                  [2, 3, 7], [2, 7, 6],                     # north, +y
                  [1, 2, 6], [1, 6, 5],                     # east, +x
                  [3, 0, 4], [3, 4, 7]])                    # west, -x
    return V, F


XML = """<scene version="3.0.0">
    <integrator type="path"/>
    <bsdf type="itu-radio-material" id="buildings_material">
        <string name="type" value="concrete"/>
        <rgb name="color" value="0.75, 0.68, 0.6"/>
    </bsdf>
    <bsdf type="radio-material" id="ground_material">
        <float name="relative_permittivity" value="10.7492"/>
        <float name="conductivity" value="7.9972"/>
        <rgb name="color" value="0.45, 0.5, 0.25"/>
    </bsdf>
    <shape type="ply" id="buildings_concrete">
        <string name="filename" value="meshes/buildings_concrete.ply"/>
        <boolean name="face_normals" value="true"/>
        <ref id="buildings_material"/>
    </shape>
    <shape type="ply" id="terrain_ground">
        <string name="filename" value="meshes/terrain_ground.ply"/>
        <ref id="ground_material"/>
    </shape>
</scene>
"""


def make_scene():
    (SCENE / "meshes").mkdir(parents=True, exist_ok=True)
    L, nb, b, st = P["area"], P["nb"], P["block"], P["street"]
    span = nb * b + (nb - 1) * st
    off = (L - span) / 2
    rng = np.random.default_rng(11)
    Vs, Fs, rects = [], [], []
    for i in range(nb):
        for j in range(nb):
            x0, y0 = off + i * (b + st), off + j * (b + st)
            h = rng.uniform(P["hmin"], P["hmax"])
            V, F = box(x0, y0, x0 + b, y0 + b, h)
            Fs.append(F + sum(len(v) for v in Vs))
            Vs.append(V)
            rects.append((x0, y0, x0 + b, y0 + b, h))
    write_ply(SCENE / "meshes" / "buildings_concrete.ply", np.vstack(Vs), np.vstack(Fs))
    G = np.array([[0, 0, 0], [L, 0, 0], [L, L, 0], [0, L, 0]], float)
    write_ply(SCENE / "meshes" / "terrain_ground.ply", G, np.array([[0, 1, 2], [0, 2, 3]]))
    (SCENE / "scene.xml").write_text(XML)
    np.savez(SCENE / "terrain_grid.npz", x0=0.0, y0=0.0, step=1.0, Z=np.zeros((int(L) + 1, int(L) + 1), np.float32))

    # sources: uniform in the streets, at least MARGIN from every building (seed 42), heights as the real scenarios
    R = np.array(rects)
    n_free = int(round(DENSITY * (L * L - nb * nb * (b + 2 * MARGIN) ** 2)))
    rs = np.random.default_rng(42)
    src = []
    while len(src) < n_free:
        c = rs.uniform(0.5, L - 0.5, 2)
        inside = ((c[0] > R[:, 0] - MARGIN) & (c[0] < R[:, 2] + MARGIN) & (c[1] > R[:, 1] - MARGIN)
                  & (c[1] < R[:, 3] + MARGIN)).any()
        if not inside:
            src.append(c)
    heights = np.random.default_rng(43).uniform(0.2, 10.0, n_free)
    wp = trajectory(L, off, b, st, nb)
    np.savez(SCENE / "layout.npz", sources=np.c_[np.array(src), heights], heights=heights, waypoints=np.array(wp),
             buildings=R, params=np.array(list(P.items()), dtype=object))
    print(f"{NAME}: {nb * nb} buildings (heights {R[:, 4].min():.1f}-{R[:, 4].max():.1f} m), {n_free} sources, "
          f"{len(wp)} waypoints at 20 m -> {SCENE}", flush=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 7))
        for x0, y0, x1, y1, h in R:
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#bfa87a", ec="0.3"))
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, f"{h:.0f} m", ha="center", va="center", fontsize=8)
        s = np.array(src)
        ax.scatter(s[:, 0], s[:, 1], s=3, c=heights)
        w = np.array(wp)
        ax.plot(w[:, 0], w[:, 1], "-o", color="#e8590c", ms=3, lw=1)
        ax.set_aspect("equal"); ax.set_xlim(0, L); ax.set_ylim(0, L)
        ax.set_title(f"{NAME}: {n_free} sources, {len(wp)} waypoints")
        fig.savefig(ROOT / f"{NAME}_layout.png", dpi=130, bbox_inches="tight")
        print(f"figure {ROOT / f'{NAME}_layout.png'}")
    except Exception as e:
        print("figure skipped:", e)


def lawn(x0, x1, y0, y1, voff=0.0):
    """Serpentine with the usual spacings over the rectangle [x0, x1] x [y0, y1], centred on it."""
    Lx, Ly = x1 - x0, y1 - y0
    n_lines, n_pts = int(Ly // LINE_SPACING) + 1, int(Lx // WAYPOINT_SPACING) + 1
    sv = y0 + (Ly - (n_lines - 1) * LINE_SPACING) / 2 + voff
    su = x0 + (Lx - (n_pts - 1) * WAYPOINT_SPACING) / 2
    return [(su + j * WAYPOINT_SPACING, sv + i * LINE_SPACING)
            for i in range(n_lines) for j in (range(n_pts) if i % 2 == 0 else range(n_pts - 1, -1, -1))]


def snake(xs, ys):
    """Grid points visited row by row, alternating direction (an ordered flight)."""
    return [(x, y) for i, y in enumerate(ys) for x in (xs if i % 2 == 0 else xs[::-1])]


def trajectory(L, off, b, st, nb):
    """Waypoints (x, y, 20 m) of the flight chosen with traj=:
      lawn       serpentine over the whole area (default, as the real scenarios)
      perimeter  closed loop at inset m from the border: sources in the middle seen only from far and from outside
      center     serpentine over a central square of side csize: sources near the border seen only from far
      half       serpentine over the left half: the right half seen only from one side
      circle     orbit of radius radius around the centre (the flight of Viet and Romero)
      streets    only above the street centrelines: the drone looks down the canyons (easy case, a lot of LoS)
      roofs      only above the blocks (4 points per block): the streets seen at a slant (more blocked links)
      diagonal   one straight pass from corner to corner"""
    T, s = P["traj"], WAYPOINT_SPACING
    if T == "lawn":
        pts = lawn(0, L, 0, L, P["voff"])
    elif T == "perimeter":
        a, c = P["inset"], L - P["inset"]
        side = c - a
        n = max(int(round(4 * side / s)), 4)
        pts = []
        for k in range(n):
            d = 4 * side * k / n
            e, r = int(d // side), d % side
            pts.append([(a + r, a), (c, a + r), (c - r, c), (a, c - r)][e])
    elif T == "center":
        h = P["csize"] / 2
        pts = lawn(L / 2 - h, L / 2 + h, L / 2 - h, L / 2 + h, P["voff"])
    elif T == "half":
        pts = lawn(0, L / 2, 0, L, P["voff"])
    elif T == "circle":
        n = max(int(round(2 * np.pi * P["radius"] / s)), 8)
        pts = [(L / 2 + P["radius"] * np.cos(2 * np.pi * k / n), L / 2 + P["radius"] * np.sin(2 * np.pi * k / n))
               for k in range(n)]
    elif T == "streets":
        cl = [off / 2] + [off + i * (b + st) - st / 2 for i in range(1, nb)] + [L - off / 2]
        grid = np.arange(s / 2, L, s)
        pts = snake(list(grid), cl) + [(x, y) for i, x in enumerate(cl[::-1])
                                       for y in (grid[::-1] if i % 2 == 0 else grid)]
        pts = list(dict.fromkeys((round(x, 3), round(y, 3)) for x, y in pts))
    elif T == "roofs":
        c = [off + i * (b + st) + b / 2 for i in range(nb)]
        q = [v + d for v in c for d in (-b / 4, b / 4)]
        pts = snake(q, q)
    elif T == "diagonal":
        n = int(np.hypot(L, L) // s) + 1
        pts = [(L * k / (n - 1), L * k / (n - 1)) for k in range(n)]
    else:
        raise ValueError(f"unknown trajectory {T}")
    return [(float(x), float(y), 20.0) for x, y in pts]


def register():
    import src.dataset.scenarios as SC
    SC.SCENARIOS[NAME] = dict(SC.SCENARIOS["scenario2"], scene=os.path.relpath(SCENE, SC.ROOT / "scenes"),
                              eta_db=ETA_DB)
    return SC


def smoke():
    register()
    import src.dataset.generate as G
    G.OUT_DIR = ROOT / "data"
    G.OUT_DIR.mkdir(parents=True, exist_ok=True)
    G.main(NAME, n_sources=int(P["nsmoke"]), out_name=NAME + "_smoke")


def stats_of(path, label):
    from src.common.config import P_TX_DBM, noise_floor_w
    d = np.load(path)
    nint, npth, g = d["path_ninter"], d["num_paths"], d["rx_gain"].astype(float)
    valid = np.arange(nint.shape[1])[None] < npth[:, None]
    los = (valid & (nint == 0)).any(1)
    gl = 10 ** (g / 10) if np.nanmedian(g) < 0 else g                     # rx_gain in dB or linear
    snr = 10 * np.log10(np.maximum(10 ** (P_TX_DBM / 10) * 1e-3 * gl / noise_floor_w(6.0), 1e-30))
    aud = snr > ETA_DB
    nlos = ~los
    print(f"\n{label}: {len(los)} links; rx_gain median {np.nanmedian(g):.3g}")
    print(f"  LoS {los.mean():.1%}; audible (true SNR > {ETA_DB:g} dB) {aud.mean():.1%}; "
          f"audible without LoS {(aud & nlos).sum() / max(aud.sum(), 1):.1%} of the audible links")
    if nlos.any():
        m = ETA_DB - snr[nlos]
        print(f"  links without LoS ({nlos.sum()}): audible {np.mean(m <= 0):.1%}, with +10 dB {np.mean(m <= 10):.1%}, "
              f"with +20 dB {np.mean(m <= 20):.1%}; median dB below the threshold {np.median(m):.1f}")
    src = d["source_idx"]
    per = [(aud[src == s] & nlos[src == s]).sum() for s in np.unique(src)]
    na = [aud[src == s].sum() for s in np.unique(src)]
    print(f"  per source: audible waypoints median {np.median(na):.0f}, audible without LoS median {np.median(per):.0f}, "
          f"sources with fewer than 4 audible {np.mean(np.array(na) < 4):.1%}")
    top = []
    for s in np.unique(src):
        k = np.flatnonzero((src == s) & aud)
        k = k[np.argsort(snr[k])[::-1][:4]]
        top.append(los[k].sum() if k.size == 4 else -1)
    top = np.array(top)
    print("  the 4 strongest audible links (those of MUSIC), how many in LoS: "
          + ", ".join(f"{j} of 4 {np.mean(top == j):.0%}" for j in range(5)) + f", not localized {np.mean(top < 0):.0%}")


if MODE == "scene":
    make_scene()
elif MODE == "smoke":
    if not (SCENE / "layout.npz").exists():
        make_scene()
    smoke()
    stats_of(ROOT / "data" / f"{NAME}_smoke.npz", f"{NAME} (smoke, {int(P['nsmoke'])} sources)")
elif MODE == "full":
    # whole dataset of the scene and its received file (N = 1, F = 6 dB), as tmp/flight_study/gen.py; nothing outside tmp/urban
    if not (SCENE / "layout.npz").exists():
        make_scene()
    register()
    import src.dataset.generate as G
    import src.receiver.make_received as M
    G.OUT_DIR = ROOT / "data" / "datasets"
    G.OUT_DIR.mkdir(parents=True, exist_ok=True)
    G.main(NAME)
    M.IN_DIR, M.OUT_DIR = G.OUT_DIR, ROOT / "data" / "received"
    M.OUT_DIR.mkdir(parents=True, exist_ok=True)
    M.main(NAME, n_acq=1)
    print(f"{NAME}: dataset and received file done ({M.out_path(NAME, 1)})", flush=True)
    stats_of(G.OUT_DIR / f"{NAME}.npz", f"{NAME} (full)")
elif MODE == "stats":
    stats_of(Path("data/datasets/scenario2.npz"), "scenario 2 (check: true usable share 48.8%)")
    f = ROOT / "data" / f"{NAME}_smoke.npz"
    if f.exists():
        stats_of(f, f"{NAME} (smoke)")