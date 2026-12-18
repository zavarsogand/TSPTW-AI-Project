# TSPTW Project - Artificial Intelligence

AI course project (Dr. Dehghanpour, University of Guilan) on the Traveling Salesman Problem with Time Windows (TSPTW, n = 50).

## Project Files

- `data/050_medium/` and `data/050_hard/`: benchmark instances (20 files each, 50 customers + depot 0)
- `solutions_reference/lkh3_benchmarks.json`: reference LKH3 tour lengths for gap calculation
- `utils.py`: data loader, distance matrix, `is_feasible`, and evaluation helpers (do not modify)
- `phase1.py`: Phase 1 - Greedy-C heuristic
- `phase2.py`: Phase 2 - CSP Backtracking with Forward Checking and MRV/Slack
- `phase3.py`: Phase 3 - Local Search (2-Opt, Swap, Relocate) and Simulated Annealing
- `solve.py` & `ablation.py`: Phase 4 (optional) - hybrid solver and ablation script
- `test_starter_kit.py`: basic unit tests

## Requirements

- Python 3.8+
- Allowed libraries: Python built-ins (`math`, `time`, `random`, `heapq`, `copy`, `json`, `argparse`), `numpy`, `pandas`, `matplotlib`
- External solvers (`ortools`, `scipy.optimize`, `pulp`, `z3`, `lkh`, etc.) are not allowed.

Check the setup with:

```bash
python test_starter_kit.py
```

## How to Run

Phase 1 (Greedy-C):
```bash
python phase1.py
```

Phase 2 (CSP Backtracking + Forward Checking + MRV):
```bash
python phase2.py --time_limit 2.0
```

Phase 3 (Local Search & Simulated Annealing, add `--plot` to save `phase3_convergence.png`):
```bash
python phase3.py --method sa --time_limit 2.0 --seed 42 --plot
```

Phase 4 (Optional - Ablation Study):
```bash
python ablation.py --split 050_hard --time_limit 2.0 --seeds 42 123 2026
```

## Input Format

Each `.txt` file has header lines followed by 51 nodes (`0` is the depot, `1..50` are customers) with columns:
`NODE_ID  X_COORD  Y_COORD  READY_TIME(l_i)  DUE_DATE(u_i)`
