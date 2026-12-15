# Scenarios

A scenario is a scene plus a flight: `<scene>_<trajectory>`, for example `rural_lawn` or `urbandlr_lawn100`. Everything
about them is in `configs/scenarios.json`; `notebooks/00_scenes.ipynb` draws them.

## Scenes

| Scene | What it is | Raw data | Sources |
|---|---|---|---|
| `plain` | 100 x 100 m of real terrain at the DLR site, no buildings | DGM1 terrain tile 669/5328 and ATKIS roads | 10000 |
| `rural` | the DLR building on its terrain | `dlr_site_v4.obj`, the Fusion export from DLR | 13898 |
| `urbandlr` | the DLR campus, 12 buildings and a tower, about 308 x 286 m, 110 glass windows on 4 buildings | `DLR_Geom_3.stl` from DLR | 55229 |

The raw files go in `data/raw/` and are not in git (the OBJ alone is 728 MB). The sources are spread with a density of
one per square metre of free terrain, never inside a building, at a height above the ground drawn per source. The same
sources are used by every flight of a scene. This density is close to the one of Taner et al. (2024), about 1.4 per
square metre; here the roles are swapped (the receiver moves, the sources stand still), so it is a choice of the
dataset, with the uplink of phones seen from a drone as the natural application.

## Flights

The drone flies a serpentine (`lawn`): lines along y, 20 m apart, a waypoint every 20 m, at 20 m above the ground
under the first waypoint. Over a building that is too tall the drone goes around it, and the detour adds waypoints that
are not on the grid. That happens only in `urbandlr`.

`lawn100` is the same grid at 100 m: the grid nodes of `lawn20x20` of `lawn`, in the same order, without the detours,
because at 100 m nothing is in the way. So `lawn` and `lawn100` differ only in height.

| Scene | `lawn20x20` at 20 m | `lawn100` | `lawn40x40` |
|---|---|---|---|
| `plain` | 36 | 36 | 9 |
| `rural` | 60 | 60 | 15 |
| `urbandlr` | 190 (5 of them detours) | 185 | 53 at 20 m, 48 at 100 m |

The tuning uses `lawn20x20` at 20 m in every scene (`experiments/tuning.json`).

`circle` (radius a third of the area, a waypoint every 10 m of arc) was used only for the screening before the tuning;
its data are in `old/preliminary/` and `notebooks/preliminary/` reads them there.

## Subsets

A subset switches some waypoints off. It needs no new ray tracing: the links of the other waypoints are simply not used,
by MUSIC4 or by the network (`src/common/waypoints.py`). The same subset name means the same idea in every scene.

| Name | Waypoints kept | Scenes |
|---|---|---|
| `lawn<L>x<S>` | one line every L m, one waypoint every S m along it, flown again as a serpentine | all |
| `half` | the west half of `lawn20x20` | all |
| `square` | the 4 corners of the 20 m square of the grid nearest to the centre | all |
| `corners` | the 4 corners of `lawn20x20` | all |
| `street` | `rural`: a ring around the building; `urbandlr`: one pass from south west to north east along the streets, never over a building, without the last 4 waypoints on the east border | rural, urbandlr |
| `lshape` | the east and north sides of the ring of `street` (more links blocked) | rural |
| `cross` | one pass from west to east along the streets north of the centre, without its first 2 and last 6 waypoints | urbandlr |
| `around6` | a ring around building 6, the tall one (the low buildings near it may be flown over) | urbandlr |
| `perimeter` | the waypoints of `lawn20x20` along the border of the flown area | urbandlr |
| `first<k>` | the first k waypoints of `lawn20x20` (ablation on the length of the flight) | all |
| `thin<k>` | the nodes of the 20 m grid halved k times, nested and spread evenly (ablation on the number of waypoints) | all, at 20 m |

The routes are defined in `configs/scenarios.json` (`subsets`) and saved as indices in the layout. `lawn<L>x<S>`,
`first<k>` and `thin<k>` are computed from the waypoints, not saved.

## Ablation on the number of waypoints

`thin<k>` keeps the nodes of the 20 m grid of `lawn20x20` halved k times: `thin1` a checkerboard of the grid, `thin2`
every other node along both axes, `thin3` a checkerboard of those, and so on, each level inside the one before, in the
order of `lawn20x20`; the detours around buildings are left out. The levels go on while they keep more than 4 waypoints
(`thin_levels`) and the ablation ends on `corners`. Halving along the flight instead (one waypoint every 2) would leave
the last levels all on one side of the area.

| Scene | `lawn20x20` | `thin1` | `thin2` | `thin3` | `thin4` | `thin5` | `corners` |
|---|---|---|---|---|---|---|---|
| `plain` | 36 | 18 | 9 (= `lawn40x40`) | 5 | | | 4 |
| `rural` | 60 | 30 | 15 (= `lawn40x40`) | 8 | 6 | | 4 |
| `urbandlr` | 190 | 93 | 48 | 25 | 14 | 6 | 4 |

MUSIC4 runs on every level (`receiver.sh`, notebook `03_music` section 9) and so does every network on the validation
sources before the choice ([tuning.md](tuning.md)).

`lawn100` has the same named subsets on the same points (`node_subsets` in `src/scene/layout.py`). A waypoint of a subset
at 20 m that is a detour has no node at 100 m and is dropped: only `around6` of `urbandlr` loses one (13 at 20 m, 12 at
100 m). In `rural` the square lies over the roof of the building.

## Line of sight

`src/scene/nlos.py` tests every link with a straight ray before the ray tracing, in seconds. Notebook 00 shows the share
of blocked links and of sources with fewer than 4 waypoints in line of sight (MUSIC4 needs 4), for every subset at both
heights. At 20 m about 38% of the links are blocked in `rural` and about 46% in `urbandlr`; at 100 m 5% and 8%.
`plain` has no buildings and no blocked links.
