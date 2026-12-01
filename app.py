import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import time

from main import MAZE, START, GOAL, ROWS, COLS, dijkstra, astar

st.set_page_config(
    page_title="Graph Pathfinding Agent",
    page_icon="🧭",
    layout="wide"
)

st.title("🧭 Graph Pathfinding Agent")
st.write(
    "Compare Dijkstra's algorithm and A* search. "
    "Each visualization displays explored nodes and the final path."
)

algorithm = st.selectbox(
    "Choose a search algorithm",
    ["Dijkstra", "A*", "Compare both"]
)


def run_algorithm(name, function):
    start_time = time.perf_counter()
    path, explored = function()
    elapsed = time.perf_counter() - start_time

    return {
        "name": name,
        "path": path,
        "explored": explored,
        "runtime": elapsed
    }


def draw_path(result):
    grid = np.array([
        [1 if cell == "1" else 0 for cell in row]
        for row in MAZE
    ])

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(grid, cmap="Greys", vmin=0, vmax=1)

    explored = result["explored"]

    if explored:
        ey, ex = zip(*explored)
        ax.scatter(
            ex, ey,
            s=55,
            alpha=0.45,
            marker=".",
            label="Explored nodes"
        )

    path = result["path"]

    if path:
        py, px = zip(*path)
        ax.plot(
            px, py,
            marker="o",
            linewidth=3,
            label="Final path"
        )

    ax.scatter(START[1], START[0], marker="s", s=150, label="Start")
    ax.scatter(GOAL[1], GOAL[0], marker="*", s=200, label="Goal")

    ax.set_title(f'{result["name"]}: Explored Nodes and Final Path')
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    return fig


if st.button("Run Pathfinding"):

    algorithms = {
        "Dijkstra": dijkstra,
        "A*": astar
    }

    selected = (
        list(algorithms)
        if algorithm == "Compare both"
        else [algorithm]
    )

    results = [
        run_algorithm(name, algorithms[name])
        for name in selected
    ]

    if algorithm == "Compare both":

        columns = st.columns(2)

        for column, result in zip(columns, results):

            with column:
                st.subheader(result["name"])

                if result["path"]:
                    st.pyplot(draw_path(result))

                    st.metric(
                        "Path Length",
                        len(result["path"]) - 1
                    )

                    st.metric(
                        "Expanded Nodes",
                        len(result["explored"])
                    )

                    st.metric(
                        "Runtime",
                        f'{result["runtime"]:.8f} s'
                    )

                else:
                    st.warning("No path found.")

    else:

        result = results[0]
        st.subheader(result["name"])

        if result["path"]:
            st.pyplot(draw_path(result))

            c1, c2, c3 = st.columns(3)

            c1.metric("Path Length", len(result["path"]) - 1)
            c2.metric("Expanded Nodes", len(result["explored"]))
            c3.metric("Runtime", f'{result["runtime"]:.8f} s')

        else:
            st.warning("No path found.")

    st.success("Pathfinding completed.")

st.divider()

st.caption(
    "Built with Python, Dijkstra's Algorithm, A* Search, "
    "NumPy and Matplotlib."
)
