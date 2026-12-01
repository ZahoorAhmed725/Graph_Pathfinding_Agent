"""Graph_Pathfinding_Agent: compare Dijkstra and A* on a grid maze."""
from pathlib import Path
import heapq
import time
import matplotlib.pyplot as plt
import numpy as np

MAZE = [
    "S000000000", "0111101100", "0000100000", "0110101110",
    "0000000010", "0111110010", "0000010010", "0111010000",
    "0000011110", "000000000G",
]
ROWS, COLS = len(MAZE), len(MAZE[0])
START, GOAL = (0, 0), (ROWS - 1, COLS - 1)
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

def neighbors(node):
    r, c = node
    for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS and MAZE[nr][nc] != "1":
            yield nr, nc

def reconstruct(parent):
    path, current = [], GOAL
    while current in parent:
        path.append(current)
        current = parent[current]
    path.append(START)
    return path[::-1]

def dijkstra():
    queue, dist, parent, expanded = [(0, START)], {START: 0}, {}, 0
    while queue:
        cost, node = heapq.heappop(queue)
        if cost != dist[node]:
            continue
        expanded += 1
        if node == GOAL:
            return reconstruct(parent), expanded
        for nxt in neighbors(node):
            new = cost + 1
            if new < dist.get(nxt, float("inf")):
                dist[nxt], parent[nxt] = new, node
                heapq.heappush(queue, (new, nxt))
    return [], expanded

def astar():
    h = lambda p: abs(p[0]-GOAL[0]) + abs(p[1]-GOAL[1])
    queue, dist, parent, expanded = [(h(START), 0, START)], {START: 0}, {}, 0
    while queue:
        _, cost, node = heapq.heappop(queue)
        if cost != dist[node]:
            continue
        expanded += 1
        if node == GOAL:
            return reconstruct(parent), expanded
        for nxt in neighbors(node):
            new = cost + 1
            if new < dist.get(nxt, float("inf")):
                dist[nxt], parent[nxt] = new, node
                heapq.heappush(queue, (new + h(nxt), new, nxt))
    return [], expanded

def main():
    results = []
    for name, fn in (("Dijkstra", dijkstra), ("A*", astar)):
        start = time.perf_counter()
        path, expanded = fn()
        elapsed = time.perf_counter() - start
        results.append((name, path, expanded, elapsed))
        print(f"{name}: path length={len(path)-1 if path else None}, "
              f"expanded nodes={expanded}, runtime={elapsed:.8f}s")

    if not all(row[1] for row in results):
        raise RuntimeError("No path found.")
    if len(results[0][1]) != len(results[1][1]):
        raise RuntimeError("Algorithms returned different path lengths.")

    grid = np.array([[1 if ch == "1" else 0 for ch in row] for row in MAZE])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (name, path, expanded, _) in zip(axes, results):
        ax.imshow(grid, cmap="Greys", vmin=0, vmax=1)
        y, x = zip(*path)
        ax.plot(x, y, marker="o", linewidth=2.5)
        ax.scatter([START[1]], [START[0]], marker="s", s=120, label="Start")
        ax.scatter([GOAL[1]], [GOAL[0]], marker="*", s=180, label="Goal")
        ax.set_title(f"{name} | path={len(path)-1} | expanded={expanded}")
        ax.set_xticks(range(COLS)); ax.set_yticks(range(ROWS))
        ax.grid(alpha=.25); ax.legend()
    fig.suptitle("Graph Pathfinding Agent — Dijkstra vs A*")
    fig.tight_layout()
    fig.savefig(OUT / "pathfinding_comparison.png", dpi=180, bbox_inches="tight")
    plt.show()

    lines = ["Graph Pathfinding Agent — Performance Report", "=" * 48,
             f"Maze dimensions: {ROWS} x {COLS}", f"Start: {START}", f"Goal: {GOAL}", ""]
    for name, path, expanded, elapsed in results:
        lines.append(f"{name}: path length={len(path)-1}, expanded nodes={expanded}, "
                     f"runtime={elapsed:.8f} seconds")
    (OUT / "performance.txt").write_text("\\n".join(lines), encoding="utf-8")
    print("\\n".join(lines))

if __name__ == "__main__":
    main()
