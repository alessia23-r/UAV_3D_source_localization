"""
Dataset generation: for every pair of source and drone waypoint of a scenario,
trace the paths with Sionna RT and store the clean IQ of the link (channel.py)
with its metadata. Rows are written in shards of CHECKPOINT pairs, so an
interrupted run restarts where it stopped, then merged into one file.

Run from the repo root, inside tmux:
    python -m src.dataset.generate plain_circle
    python -m src.dataset.generate plain_circle --n-sources 20 --name plain_circle_test
The layout (and the scene, if missing) is built first (src/scene/layout.py).
Output: data/datasets/<name>.npz

On several GPUs: one process per GPU, each with its own block of consecutive sources (0 <= part < parts),
    python -m src.dataset.generate urbandlr_lawn --part 3 --parts 20
Every pair is traced on its own, so the rows are the same as with one process, up to the small differences that Sionna
has between two equal runs. The shards of a part are in
data/datasets/<name>_shards/part_<part>_of_<parts>/; a pair already traced by any part is not traced again, so after a
stop the number of parts can change. When every part is done,
    python -m src.dataset.generate urbandlr_lawn --collect
checks that no pair is missing and writes data/datasets/<name>.npz without the IQ: the signals stay in the shards, and the
receiver reads them from there (src/receiver/make_received.py).
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import sionna.rt as rt

from src.common.config import TX_ORIENTATION, RX_ORIENTATION, MAX_PATHS
from src.dataset.scenarios import SCENARIOS, scene_dir, layout_path, build_scene
from src.dataset.terrain import Terrain
from src.dataset.channel import zc_preamble, link_iq

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "datasets"
CHECKPOINT = 1000
KEYS = ("iq", "source_idx", "waypoint_idx", "source_pos", "drone_pos", "num_paths",
        "path_power", "path_delays", "path_ninter", "rx_gain", "toa", "dropped")


def positions(name, n_sources=None):
    """Absolute source and drone positions (scene frame) and source heights above ground."""
    lay = np.load(layout_path(name))
    src, wp = np.asarray(lay["sources"], float), np.asarray(lay["waypoints"], float)
    if n_sources is not None:
        src = src[:n_sources]
    terrain = Terrain(scene_dir(name) / "terrain_grid.npz")
    ref = terrain.ground_z(wp[0, 0], wp[0, 1])            # planar flight: ground under the first waypoint
    S = np.array([[x, y, terrain.ground_z(x, y) + h] for x, y, h in src])
    W = np.c_[wp[:, :2], ref + wp[:, 2]]
    return S, W, src[:, 2]


def pairs(S, W, max_dist):
    """All (source, waypoint) pairs, source by source, or only those within max_dist."""
    d = np.linalg.norm(S[:, None, :] - W[None, :, :], axis=2)
    ok = np.ones(d.shape, bool) if max_dist is None else d <= max_dist
    return [(int(i), int(j)) for i, j in zip(*np.nonzero(ok))]


def _pad(rows):
    out = np.full((len(rows), MAX_PATHS), np.nan)
    for k, r in enumerate(rows):
        m = min(len(r), MAX_PATHS)
        out[k, :m] = np.asarray(r)[:m]
    return out


def save_shard(shard_dir, index, buf):
    """One shard, written to a temporary file and renamed, so a crash never leaves half a shard."""
    tmp, final = shard_dir / f".tmp_{index:05d}.npz", shard_dir / f"shard_{index:05d}.npz"
    np.savez(tmp, **{k: _pad(v) if k.startswith("path_") else np.array(v) for k, v in buf.items()})
    os.replace(tmp, final)


def block(n, part, parts):
    """Sources of a part: consecutive ones, the same number in every part (or one less)."""
    if not 0 <= part < parts:
        raise ValueError(f"part {part}: it goes from 0 to {parts - 1}")
    return n * part // parts, n * (part + 1) // parts


def pairs_done(shard_dir):
    """Pairs in the shards of every part."""
    done = set()
    for f in shard_dir.rglob("shard_*.npz"):
        with np.load(f) as z:
            done |= set(zip(z["source_idx"].tolist(), z["waypoint_idx"].tolist()))
    return done


def merge(shard_dir, out_path, heights, name):
    files = sorted(shard_dir.rglob("shard_*.npz"))
    parts = [dict(np.load(f)) for f in files]
    data = {k: np.concatenate([p[k] for p in parts]) for k in KEYS}
    np.savez(out_path, **data, heights_agl=heights, scenario=name)
    print(f"merged {len(files)} shards, {len(data['iq'])} links -> {out_path}")


def collect(name, n_sources=None, out_name=None):
    """Everything but the IQ of all the parts in one file, source by source, in the order of the waypoints."""
    out_name = out_name or name
    S, W, heights = positions(name, n_sources)
    keys = [k for k in KEYS if k != "iq"]
    rows = {k: [] for k in keys}
    files = sorted((OUT_DIR / f"{out_name}_shards").rglob("shard_*.npz"))
    for f in files:
        with np.load(f) as z:
            for k in keys:
                rows[k].append(z[k])
    data = {k: np.concatenate(v) for k, v in rows.items()} if files else {"source_idx": np.zeros(0, int), "waypoint_idx": np.zeros(0, int)}
    link, first = np.unique(data["source_idx"].astype(np.int64) * len(W) + data["waypoint_idx"], return_index=True)
    want = np.array([s * len(W) + w for s, w in pairs(S, W, SCENARIOS[name]["max_dist"])], np.int64)
    missing = np.setdiff1d(want, link)
    if len(missing):
        raise SystemExit(f"{out_name}: {len(missing)} of {len(want)} pairs are missing (first source {missing[0] // len(W)}), "
                         "run the parts again")
    np.savez(OUT_DIR / f"{out_name}.npz", **{k: v[first] for k, v in data.items()}, heights_agl=heights, scenario=name)
    print(f"{out_name}: {len(link)} links from {len(files)} shards, IQ left in the shards")


def main(name, n_sources=None, out_name=None, part=None, parts=None, max_new=None):
    cfg = SCENARIOS[name]
    out_name = out_name or name
    root = OUT_DIR / f"{out_name}_shards"
    shard_dir = root if part is None else root / f"part_{part:03d}_of_{parts:03d}"
    shard_dir.mkdir(parents=True, exist_ok=True)

    S, W, heights = positions(name, n_sources)
    todo = pairs(S, W, cfg["max_dist"])
    if part is not None:
        first, last = block(len(S), part, parts)
        todo = [p for p in todo if first <= p[0] < last]
        print(f"part {part} of {parts}: sources {first} to {last - 1}", flush=True)
    done = pairs_done(root) & set(todo)
    n_shard = len(list(shard_dir.glob("shard_*.npz")))
    print(f"{name}: {len(S)} sources x {len(W)} waypoints, {len(todo)} pairs, {len(done)} already done", flush=True)

    scene, solver, preamble = build_scene(name), rt.PathSolver(), zc_preamble()
    buf, n_new, failed, t0 = {k: [] for k in KEYS}, 0, 0, time.time()
    for s, w in todo:
        if (s, w) in done:
            continue
        tx, rx = S[s].tolist(), W[w].tolist()
        scene.add(rt.Transmitter(name="tx", position=tx, orientation=TX_ORIENTATION))
        scene.add(rt.Receiver(name="rx", position=rx, orientation=RX_ORIENTATION))
        try:
            r = link_iq(solver(scene, **cfg["solver"]), tx, rx, preamble)
        except Exception as e:
            print(f"  pair ({s}, {w}) failed: {e}", flush=True)
            failed += 1
            continue
        finally:
            scene.remove("tx")
            scene.remove("rx")
        r["iq"] = r["iq"].astype(np.complex64)
        for k, v in dict(r, source_idx=s, waypoint_idx=w, source_pos=tx, drone_pos=rx).items():
            buf[k].append(v)
        n_new += 1
        if len(buf["iq"]) >= CHECKPOINT:
            save_shard(shard_dir, n_shard, buf)
            n_shard, buf = n_shard + 1, {k: [] for k in KEYS}
            rate = n_new / (time.time() - t0)
            left = len(todo) - len(done) - n_new
            print(f"  {n_new} pairs, {rate:.1f} pairs/s, about {left / rate / 60:.0f} min left", flush=True)
            if max_new and n_new >= max_new:
                print(f"  stop after {n_new} new pairs: the memory of Sionna grows, a new process starts from zero", flush=True)
                raise SystemExit(3)
    if buf["iq"]:
        save_shard(shard_dir, n_shard, buf)
    if part is None:
        merge(root, OUT_DIR / f"{out_name}.npz", heights, name)
        return
    print(f"part {part} of {parts}: {n_new} new pairs, {failed} failed", flush=True)
    if failed:
        raise SystemExit("some pairs failed: the same command tries them again")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", choices=list(SCENARIOS))
    ap.add_argument("--n-sources", type=int, default=None, help="test runs: only the first N sources")
    ap.add_argument("--name", default=None, help="output name, default the scenario name")
    ap.add_argument("--part", type=int, default=None, help="block of sources of this process, from 0")
    ap.add_argument("--parts", type=int, default=None, help="number of blocks, one per GPU")
    ap.add_argument("--max-new", type=int, default=None, help="exit with code 3 after this many new pairs (memory), then run again")
    ap.add_argument("--collect", action="store_true", help="after the parts: one file with everything but the IQ")
    a = ap.parse_args()
    if (a.part is None) != (a.parts is None):
        ap.error("--part and --parts go together")
    if a.collect:
        collect(a.scenario, a.n_sources, a.name)
    else:
        main(a.scenario, a.n_sources, a.name, a.part, a.parts, a.max_new)