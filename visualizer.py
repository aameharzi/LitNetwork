"""Visualization layer for LitNetwork — HTML (pyvis) and PNG (matplotlib)."""

import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from pyvis.network import Network
from pathlib import Path


class GraphVisualizer:
    """Wraps pyvis and matplotlib exports for a character interaction graph.

    Node sizes are scaled by PageRank, edge thickness by interaction weight.
    """

    def __init__(
        self, graph: nx.Graph, pagerank_scores: dict[str, float]
    ) -> None:
        self.graph: nx.Graph = graph
        self.pagerank_scores: dict[str, float] = pagerank_scores

    def export_interactive_html(
        self,
        output_path: str = "character_network.html",
        height: str = "750px",
        width: str = "100%",
        bgcolor: str = "#222222",
        font_color: str = "white",
    ) -> str:
        """Generates an interactive force-directed graph and saves it as HTML.

        Returns the absolute path to the output file.
        """
        net: Network = Network(
            height=height,
            width=width,
            bgcolor=bgcolor,
            font_color=font_color,
            notebook=False,
        )

        max_pr: float = max(self.pagerank_scores.values()) if self.pagerank_scores else 1.0
        min_pr: float = min(self.pagerank_scores.values()) if self.pagerank_scores else 0.0
        pr_range: float = max_pr - min_pr if max_pr != min_pr else 1.0

        for node in self.graph.nodes():
            pr_score: float = self.pagerank_scores.get(node, 0.0)
            normalized_size: float = (pr_score - min_pr) / pr_range
            node_size: float = 10 + normalized_size * 50

            net.add_node(
                node,
                label=node,
                size=node_size,
                title=f"{node}\nPageRank: {pr_score:.4f}",
                color="#97c2fc",
            )

        max_weight: float = max(
            (data["weight"] for _, _, data in self.graph.edges(data=True)),
            default=1.0,
        )

        for source, target, data in self.graph.edges(data=True):
            weight: int = data["weight"]
            edge_width: float = 1 + (weight / max_weight) * 8

            net.add_edge(
                source,
                target,
                value=edge_width,
                title=f"Interactions: {weight}",
            )

        net.set_options("""
        {
            "physics": {
                "forceAtlas2Based": {
                    "gravitationalConstant": -50,
                    "centralGravity": 0.01,
                    "springLength": 200,
                    "springConstant": 0.08
                },
                "solver": "forceAtlas2Based",
                "stabilization": {
                    "iterations": 150
                }
            },
            "interaction": {
                "hover": true,
                "tooltipDelay": 200
            }
        }
        """)

        net.save_graph(output_path)
        return str(Path(output_path).resolve())

    def export_static_plot(
        self,
        output_path: str = "character_network.png",
        figsize: tuple[int, int] = (14, 10),
        dpi: int = 150,
    ) -> str:
        """Renders a static PNG of the graph.

        Returns the absolute path to the output file.
        """
        fig: Figure
        fig, ax = plt.subplots(figsize=figsize)

        pos: dict[str, tuple[float, float]] = nx.spring_layout(
            self.graph, k=2, iterations=50, seed=42
        )

        max_pr: float = max(self.pagerank_scores.values()) if self.pagerank_scores else 1.0
        node_sizes: list[float] = [
            300 + (self.pagerank_scores.get(node, 0.0) / max_pr) * 2700
            for node in self.graph.nodes()
        ]

        weights: list[int] = [
            data["weight"] for _, _, data in self.graph.edges(data=True)
        ]
        max_weight: float = max(weights) if weights else 1.0
        edge_widths: list[float] = [0.5 + (w / max_weight) * 5 for w in weights]

        nx.draw_networkx_edges(
            self.graph, pos, width=edge_widths, alpha=0.4,
            edge_color="#888888", ax=ax,
        )
        nx.draw_networkx_nodes(
            self.graph, pos, node_size=node_sizes,
            node_color="#4a90d9", alpha=0.9, edgecolors="#2a5a8a",
            linewidths=1.5, ax=ax,
        )
        nx.draw_networkx_labels(
            self.graph, pos, font_size=9, font_weight="bold",
            font_color="black", ax=ax,
        )

        ax.set_title("Character Interaction Network", fontsize=16, fontweight="bold", pad=20)
        ax.axis("off")
        fig.tight_layout()

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)

        return str(Path(output_path).resolve())