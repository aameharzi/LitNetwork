"""Graph construction and centrality analysis for LitNetwork."""

import networkx as nx
from itertools import combinations


class NetworkBuilder:
    """Undirected weighted graph of character co-occurrences.

    Edge weights reflect interaction frequency within a sliding sentence window.
    """

    def __init__(self, window_size: int = 3) -> None:
        if window_size < 1:
            raise ValueError("Window size must be at least 1.")
        self.graph: nx.Graph = nx.Graph()
        self.window_size: int = window_size

    def build_graph(
        self, sentences_with_entities: list[tuple[str, list[str]]]
    ) -> nx.Graph:
        """Builds the interaction graph using a sliding window over sentences.

        For each window of N sentences, creates or increments an edge between
        every pair of co-occurring characters.
        """
        total_sentences: int = len(sentences_with_entities)

        for i in range(total_sentences):
            window_end: int = min(i + self.window_size, total_sentences)

            characters_in_window: set[str] = set()
            for j in range(i, window_end):
                _, entities = sentences_with_entities[j]
                characters_in_window.update(entities)

            for char_a, char_b in combinations(sorted(characters_in_window), 2):
                if self.graph.has_edge(char_a, char_b):
                    self.graph[char_a][char_b]["weight"] += 1
                else:
                    self.graph.add_edge(char_a, char_b, weight=1)

        return self.graph

    def calculate_metrics(self) -> dict[str, dict[str, float]]:
        """Computes degree, betweenness, and PageRank centrality for all nodes."""
        if self.graph.number_of_nodes() == 0:
            raise ValueError("Cannot calculate metrics on an empty graph.")

        return {
            "degree": nx.degree_centrality(self.graph),
            "betweenness": nx.betweenness_centrality(self.graph, weight="weight"),
            "pagerank": nx.pagerank(self.graph, weight="weight"),
        }

    def get_top_characters(
        self, metric: str = "pagerank", top_n: int = 5
    ) -> list[tuple[str, float]]:
        """Returns the top N characters ranked by a centrality metric.

        Args:
            metric: One of 'degree', 'betweenness', or 'pagerank'.
            top_n: Number of characters to return.
        """
        valid_metrics: set[str] = {"degree", "betweenness", "pagerank"}
        if metric not in valid_metrics:
            raise ValueError(f"Unknown metric '{metric}'. Choose from: {valid_metrics}")

        scores: dict[str, float] = self.calculate_metrics()[metric]
        return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_n]