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
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS and MAZE[nr][nc] != "1":
            yield nr, nc


def reconstruct(parent):
    path = []
    current = GOAL
    while current in parent:
        path.append(current)
        current = parent[current]
    path.append(START)
    return path[::-1]


def dijkstra():
    queue = [(0, START)]
    distances = {START: 0}
    parent = {}
    explored = []

    while queue:
        cost, node = heapq.heappop(queue)
        if cost != distances[node]:
            continue

        explored.append(node)
        if node == GOAL:
            return reconstruct(parent), explored

        for nxt in neighbors(node):
            new_cost = cost + 1
            if new_cost < distances.get(nxt, float("inf")):
                distances[nxt] = new_cost
                parent[nxt] = node
                heapq.heappush(queue, (new_cost, nxt))

    return [], explored


def astar():
    def heuristic(point):
        return abs(point[0] - GOAL[0]) + abs(point[1] - GOAL[1])

    queue = [(heuristic(START), 0, START)]
    distances = {START: 0}
    parent = {}
    explored = []

    while queue:
        _, cost, node = heapq.heappop(queue)
        if cost != distances[node]:
            continue

        explored.append(node)
        if node == GOAL:
            return reconstruct(parent), explored

        for nxt in neighbors(node):
            new_cost = cost + 1
            if new_cost < distances.get(nxt, float("inf")):
                distances[nxt] = new_cost
                parent[nxt] = node
                heapq.heappush(
                    queue, (new_cost + heuristic(nxt), new_cost, nxt)
                )

    return [], explored


def main():
    results = []
    for name, algorithm in (("Dijkstra", dijkstra), ("A*", astar)):
        start_time = time.perf_counter()
        path, explored = algorithm()
        elapsed = time.perf_counter() - start_time
        results.append((name, path, explored, elapsed))
        print(
            f"{name}: path length={len(path) - 1 if path else 'No path'}, "
            f"expanded nodes={len(explored)}, runtime={elapsed:.8f}s"
        )

    if not all(result[1] for result in results):
        raise RuntimeError("At least one algorithm did not find a path.")

    grid = np.array([[1 if cell == "1" else 0 for cell in row] for row in MAZE])
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    for ax, (name, path, explored, _) in zip(axes, results):
        ax.imshow(grid, cmap="Greys", vmin=0, vmax=1)

        if explored:
            ey, ex = zip(*explored)
            ax.scatter(ex, ey, s=55, alpha=0.45, marker=".",
                       label="Explored nodes")

        py, px = zip(*path)
        ax.plot(px, py, marker="o", linewidth=3, label="Final path")
        ax.scatter(START[1], START[0], marker="s", s=140, label="Start")
        ax.scatter(GOAL[1], GOAL[0], marker="*", s=200, label="Goal")
        ax.set_title(
            f"{name}\nPath: {len(path) - 1} steps | Explored: {len(explored)}"
        )
        ax.set_xticks(range(COLS))
        ax.set_yticks(range(ROWS))
        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle("Dijkstra vs A*: Explored Nodes and Final Paths")
    fig.tight_layout()
    fig.savefig(OUT / "pathfinding_comparison.png", dpi=180,
                bbox_inches="tight")
    plt.close(fig)

    report = [
        "Graph Pathfinding Agent — Performance Report",
        "=" * 48,
        f"Maze dimensions: {ROWS} x {COLS}",
        f"Start: {START}",
        f"Goal: {GOAL}",
        "",
    ]
    for name, path, explored, elapsed in results:
        report.append(
            f"{name}: path length={len(path) - 1}, "
            f"expanded nodes={len(explored)}, runtime={elapsed:.8f} seconds"
        )

    (OUT / "performance.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
