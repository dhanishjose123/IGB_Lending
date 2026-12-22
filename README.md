# IGB reproducibility package

Code and compact results behind the IGB paper (information-gain bound rate search for lenders in agricultural supply-chain finance). The manuscript is not part of this folder.

## Contents

- `code/igb/`: simulator, the IGB rule (`rl_move/igb_v1.py` to `igb_v5.py` on `rl_move/cb14.py`, `cb11.py`), comparison methods, experiment launchers and analysis scripts. The project layout is kept, so run every command from `code/igb/`.
- `code/figure_scripts/`: scripts that make the figures and rate-tracking tables of the paper.
- `results/`: compact summaries and per-run tables for the experiments (`summary.txt`, `runs.csv`). Raw run folders are not included.
- `MANIFEST.md`: experiment map (E1-E11), seeds and runners.

## Notes

- Scripts read and write the project's `rl_move/results` and `stage_results` folders by relative or absolute path; set `ROOT`/`RES` at the top of a script to run it elsewhere.
- Seeds are fixed per experiment (see `MANIFEST.md`). Do not reuse them for new tests.
- Run a one-seed smoke test before any full batch (`run_igb5_cell.py` runs one cell).
- Not included: the manuscript and its figures, raw run output, trained models other than the IGB rate table, and the Hyperledger Fabric prototype.
