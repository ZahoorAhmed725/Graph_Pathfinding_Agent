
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
st.write("Compare Dijkstra's algorithm and A* search on a grid maze.")

algorithm = st.selectbox(
    "Choose a search algorithm",
    ["Dijkstra", "A*", "Compare both"]
)

def run_algorithm(name, function):
    start_time = time.perf_counter()
    path, expanded = function()
    elapsed = time.perf_counter() - start_time
    return {
        "name": name,
        "path": path,
        "expanded": expanded,
        "runtime": elapsed
    }

def draw_path(result):
    grid = np.array([
        [1 if cell == "1" else 0 for cell in row]
        for row in MAZE
    ])

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(grid, cmap="Greys", vmin=0, vmax=1)

    if result["path"]:
        y, x = zip(*result["path"])
        ax.plot(x, y, marker="o", linewidth=2.5)

    ax.scatter(START[1], START[0], marker="s", s=150, label="Start")
    ax.scatter(GOAL[1], GOAL[0], marker="*", s=200, label="Goal")

    ax.set_title(result["name"] + " Path")
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.grid(alpha=0.3)
    ax.legend()
    return fig

if st.button("Run Pathfinding"):
    algorithms = {
        "Dijkstra": dijkstra,
        "A*": astar
    }

    selected = list(algorithms) if algorithm == "Compare both" else [algorithm]

    results = []

    for name in selected:
        result = run_algorithm(name, algorithms[name])
        results.append(result)

    for result in results:
        st.subheader(result["name"])

        if result["path"]:
            st.pyplot(draw_path(result))
            c1, c2, c3 = st.columns(3)

            c1.metric("Path Length", len(result["path"]) - 1)
            c2.metric("Expanded Nodes", result["expanded"])
            c3.metric("Runtime", f"{result['runtime']:.8f} s")
        else:
            st.warning("No path found.")

    st.success("Pathfinding completed.")

st.divider()
st.caption("Built with Python, Dijkstra's Algorithm, A* Search, NumPy and Matplotlib.")
