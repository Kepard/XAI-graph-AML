"""Draw the selected transactions and the target as they appear in the graph."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx


def draw_explanation(context, selected, path, title):
    target = int(context.target_pos)
    graph = nx.MultiDiGraph()
    for i in [target] + list(selected):
        u, v = context.edge_index[:, i].cpu().tolist()
        graph.add_edge(u, v, key=i)
    positions = nx.spring_layout(graph, seed=42)
    fig, ax = plt.subplots(figsize=(8, 5))
    nx.draw_networkx_nodes(graph, positions, ax=ax, node_color="#dce9f7", node_size=600)
    nx.draw_networkx_labels(graph, positions, ax=ax, font_size=9)
    for u, v, key in graph.edges(keys=True):
        siblings = sorted(graph[u][v])
        radius = 0.15 * (siblings.index(key) - (len(siblings) - 1) / 2)
        nx.draw_networkx_edges(
            graph, positions, edgelist=[(u, v, key)], ax=ax, arrows=True,
            edge_color="#d23b3b" if key == target else "#2469ac",
            width=2.5 if key == target else 1.7, connectionstyle=f"arc3,rad={radius}",
            node_size=600,
        )
    ax.set_title(title + "\nRed: target transaction | Blue: selected context", fontsize=10)
    ax.set_axis_off()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
