# Graph_Pathfinding_Agent

A Python graph-search project comparing Dijkstra's algorithm and A* search on a 10×10 grid maze.

## Features
- Grid-maze graph representation with four-direction movement
- Dijkstra shortest-path search
- A* search with Manhattan-distance heuristic
- Path-length, expanded-node and runtime comparison
- Automatically generated maze visualization and performance report

## Run locally
```bash
python -m pip install -r requirements.txt
python main.py
```

## Run in Google Colab
Upload the repository files or ZIP, install dependencies with `!pip install -r requirements.txt`, then run `!python main.py`.

## Outputs
Running the program creates:
- `outputs/pathfinding_comparison.png`
- `outputs/performance.txt`

## Methodology
Each valid move costs 1. Dijkstra prioritizes accumulated path cost. A* prioritizes accumulated cost plus Manhattan distance to the goal. Both should return an optimal path for this four-direction, unit-cost maze.

## Interpretation
Visited-node counts and execution time depend on the maze and runtime environment. On a small maze, measured runtimes are extremely short and should not be treated as a general benchmark. This project demonstrates classical search algorithms; it is not a trained machine-learning model.

## Dependencies
See `requirements.txt`.
