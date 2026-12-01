"""Graph_Pathfinding_Agent: compare Dijkstra and A*."""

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
    dist = {START: 0}
    parent = {}
    expanded = []

    while queue:
        cost, node = heapq.heappop(queue)

        if cost != dist[node]:
            continue

        expanded.append(node)

        if node == GOAL:
            return reconstruct(parent), expanded

        for nxt in neighbors(node):
            new = cost + 1

            if new < dist.get(nxt, float("inf")):
                dist[nxt] = new
                parent[nxt] = node
                heapq.heappush(queue, (new, nxt))

    return [], expanded


def astar():
    heuristic = lambda p: abs(p[0] - GOAL[0]) + abs(p[1] - GOAL[1])

    queue = [(heuristic(START), 0, START)]
    dist = {START: 0}
    parent = {}
    expanded = []

    while queue:
        _, cost, node = heapq.heappop(queue)

        if cost != dist[node]:
            continue

        expanded.append(node)

        if node == GOAL:
            return reconstruct(parent), expanded

        for nxt in neighbors(node):
            new = cost + 1

            if new < dist.get(nxt, float("inf")):
                dist[nxt] = new
                parent[nxt] = node
                heapq.heappush(
                    queue,
                    (new + heuristic(nxt), new, nxt)
                )

    return [], expanded


def main():
    results = []

    for name, fn in (("Dijkstra", dijkstra), ("A*", astar)):
        start = time.perf_counter()
        path, explored = fn()
        elapsed = time.perf_counter() - start

        results.append((name, path, explored, elapsed))

        print(
            f"{name}: path length={len(path)-1 if path else None}, "
            f"expanded nodes={len(explored)}, "
            f"runtime={elapsed:.8f}s"
        )

    grid = np.array([
        [1 if ch == "1" else 0 for ch in row]
        for row in MAZE
    ])

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    for ax, (name, path, explored, _) in zip(axes, results):
        ax.imshow(grid, cmap="Greys", vmin=0, vmax=1)

        if explored:
            ey, ex = zip(*explored)
            ax.scatter(
                ex, ey,
                s=55,
                alpha=0.45,
                marker=".",
                label="Explored nodes"
            )

        if path:
            py, px = zip(*path)
            ax.plot(
                px, py,
                marker="o",
                linewidth=3,
                label="Final path"
            )

        ax.scatter(START[1], START[0], marker="s", s=140, label="Start")
        ax.scatter(GOAL[1], GOAL[0], marker="*", s=200, label="Goal")

        ax.set_title(
            f"{name}\nPath: {len(path)-1} steps | Explored: {len(explored)}"
        )

        ax.set_xticks(range(COLS))
        ax.set_yticks(range(ROWS))
        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle("Dijkstra vs A*: Explored Nodes and Final Paths")
    fig.tight_layout()

    fig.savefig(
        OUT / "pathfinding_comparison.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.show()

    print("\nComparison completed successfully.")


if __name__ == "__main__":
    main()
