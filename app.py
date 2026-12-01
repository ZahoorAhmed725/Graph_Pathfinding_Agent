import time

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from main import MAZE, START, GOAL, ROWS, COLS, dijkstra, astar

st.set_page_config(
    page_title="Graph Pathfinding Agent",
    page_icon="🧭",
    layout="wide",
)

st.title("🧭 Graph Pathfinding Agent")
st.write(
    "Compare Dijkstra's algorithm and A* search. "
    "The visualizations show explored nodes and each algorithm's final path."
)

algorithm_choice = st.selectbox(
    "Choose a search algorithm",
    ["Dijkstra", "A*", "Compare both"],
)


def run_algorithm(name, function):
    start_time = time.perf_counter()
    path, explored_result = function()
    elapsed = time.perf_counter() - start_time

    # Supports both the new coordinate-list return value and the older
    # integer count, preventing the previous zip(*explored) TypeError.
    if isinstance(explored_result, int):
        explored_nodes = []
        expanded_count = explored_result
    else:
        explored_nodes = list(explored_result or [])
        expanded_count = len(explored_nodes)

    return {
        "name": name,
        "path": path or [],
        "explored": explored_nodes,
        "expanded_count": expanded_count,
        "runtime": elapsed,
    }


def draw_path(result):
    grid = np.array([
        [1 if cell == "1" else 0 for cell in row]
        for row in MAZE
    ])

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(grid, cmap="Greys", vmin=0, vmax=1)

    explored = result["explored"]
    if explored:
        ey, ex = zip(*explored)
        ax.scatter(
            ex, ey,
            s=55,
            alpha=0.45,
            marker=".",
            label="Explored nodes",
        )

    path = result["path"]
    if path:
        py, px = zip(*path)
        ax.plot(px, py, marker="o", linewidth=3, label="Final path")

    ax.scatter(START[1], START[0], marker="s", s=150, label="Start")
    ax.scatter(GOAL[1], GOAL[0], marker="*", s=200, label="Goal")
    ax.set_title(f'{result["name"]}: Explored Nodes and Final Path')
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


if st.button("Run Pathfinding", type="primary"):
    algorithms = {
        "Dijkstra": dijkstra,
        "A*": astar,
    }

    selected_names = (
        list(algorithms)
        if algorithm_choice == "Compare both"
        else [algorithm_choice]
    )

    results = [
        run_algorithm(name, algorithms[name])
        for name in selected_names
    ]

    if algorithm_choice == "Compare both":
        columns = st.columns(2)
        for column, result in zip(columns, results):
            with column:
                st.subheader(result["name"])
                if result["path"]:
                    figure = draw_path(result)
                    st.pyplot(figure)
                    plt.close(figure)
                    st.metric("Path Length", len(result["path"]) - 1)
                    st.metric("Expanded Nodes", result["expanded_count"])
                    st.metric("Runtime", f'{result["runtime"]:.8f} s')
                else:
                    st.warning("No path found.")
    else:
        result = results[0]
        st.subheader(result["name"])
        if result["path"]:
            figure = draw_path(result)
            st.pyplot(figure)
            plt.close(figure)
            col1, col2, col3 = st.columns(3)
            col1.metric("Path Length", len(result["path"]) - 1)
            col2.metric("Expanded Nodes", result["expanded_count"])
            col3.metric("Runtime", f'{result["runtime"]:.8f} s')
        else:
            st.warning("No path found.")

    st.success("Pathfinding completed.")

st.divider()
st.caption(
    "Built with Python, Dijkstra's Algorithm, A* Search, NumPy and Matplotlib."
)
