# Documentation

Notes on how the repository works, one topic per file. The top level README is the short reference with every command;
these files explain the reasons and the details behind it.

| File | What it covers |
|---|---|
| [pipeline.md](pipeline.md) | From the raw scene to the final numbers, step by step, with the files each step reads and writes |
| [scenarios.md](scenarios.md) | The three scenes, the sources, the flights at 20 m and 100 m and their subsets |
| [music.md](music.md) | MUSIC4, the baseline: directions at every waypoint, then one 3D point |
| [charting.md](charting.md) | Channel charting: the two inputs, the networks, the triplets, the calibration |
| [tuning.md](tuning.md) | Tuning, cross validation, every model on every flight, complexity and profiler, the choice, the final models, kNN and the centroid |
| [power.md](power.md) | The side study on sources that transmit at another power |
| [cara.md](cara.md) | Running on the CARA cluster, and the memory problems we met on the way |
| [code.md](code.md) | What every module does, folder by folder |
| [tests.md](tests.md) | What every test file checks |
| [folders.md](folders.md) | What every folder of the repository holds |

The physics and the notation follow the system model of the thesis; the docstrings at the top of every module say which
section they implement.
