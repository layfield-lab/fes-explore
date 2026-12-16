![FES Explore · Layfield Lab at the University of St. Thomas](.github/cover.png)

[Run the example](#try-a-two-well-surface) &nbsp; · &nbsp; [Analyze a trajectory](#connect-basins-to-structures) &nbsp; · &nbsp; [Source](fes_analysis.py) &nbsp; · &nbsp; [Layfield Lab](https://layfield-lab.github.io/)

**Which molecular structures occupy each minimum on a free-energy surface?** FES Explore locates minima on a two-dimensional PLUMED grid and assigns regions around them to basins. Add a COLVAR file to identify the frames in each basin or extract separate GROMACS trajectories for structural analysis.

![Synthetic free-energy surface and its two watershed basins](examples/fes_basins.png)

*The [synthetic example](examples/two-wells.dat) has two minima separated in free energy by 2 kJ/mol. The left panel shows the smoothed surface and the right panel shows the basin assignments.*

## Try a two-well surface

From the repository root, run these commands in a Python 3.10+ environment.

```bash
python -m pip install numpy scipy pandas scikit-image matplotlib
python fes_analysis.py --fes examples/two-wells.dat --threshold 10 --mep
```

Open `fes_results/fes_basins.png` and compare it with the figure above. The default watershed calculation finds minima near (−1, −0.4) and (1, 0.4). The threshold is measured in kJ/mol above the global minimum. The example uses dimensionless coordinates and the model surface F = 7(x² − 1)² + 10(y − 0.42x)² + x + 1.02 in kJ/mol.

| Output in `fes_results/` | What it tells you |
| --- | --- |
| `basin_labels_watershed.dat` | Which basin each grid point belongs to |
| `mep_paths.png` | Where the path between minima crosses the grid |
| `mep_barriers.csv` | Estimated barriers in each direction, about 7.91 and 5.91 kJ/mol in this example |

The path follows the sampled free-energy grid. Its barrier depends on the coordinates, resolution and smoothing.

## Connect basins to structures

Use a rectangular grid with a `#! FIELDS` line and the two collective variables followed by free energy in the first three columns. Include PLUMED periodicity flags for torsions. Use matching coordinate names in the COLVAR file or pass `--cv1` and `--cv2`.

```bash
python -m pip install MDAnalysis
python fes_analysis.py --fes fes.dat --threshold 10 --colvar COLVAR \
  --xtc traj.xtc --tpr topol.tpr --output-dir trajectory_results
```

For frame tables alone, omit `--xtc` and `--tpr`. Inspect `basin_summary.csv` and `colvar_assigned.csv`. Each XTC frame uses its nearest COLVAR time, so check the reported maximum time difference. The default centering selection is `protein`. Use `--center-group` for another selection or `--no-center` to leave coordinates unchanged.

Run `python fes_analysis.py --help` for smoothing, contour assignment and energy-window options.
