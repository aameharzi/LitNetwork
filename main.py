"""LitNetwork — Entry point for the character interaction pipeline."""

import argparse
import sys

from nlp_processor import TextProcessor
from graph_builder import NetworkBuilder
from visualizer import GraphVisualizer


def parse_arguments() -> argparse.Namespace:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Extract and visualize character interaction networks from literary texts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "filepath",
        type=str,
        help="Path to the input .txt file.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=3,
        help="Sliding window size in sentences (default: 3).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=5,
        help="Number of top characters to display (default: 5).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="en_core_web_sm",
        help="spaCy language model to use (default: en_core_web_sm).",
    )
    parser.add_argument(
        "--output-html",
        type=str,
        default="character_network.html",
        help="Output path for the interactive HTML graph.",
    )
    parser.add_argument(
        "--output-png",
        type=str,
        default="character_network.png",
        help="Output path for the static PNG graph.",
    )

    return parser.parse_args()


def run_pipeline(
    filepath: str,
    window_size: int = 3,
    top_n: int = 5,
    model_name: str = "en_core_web_sm",
    output_html: str = "character_network.html",
    output_png: str = "character_network.png",
) -> None:
    """Runs the full extraction and visualization pipeline."""

    print("=" * 60)
    print("  LitNetwork: Character Interaction Graph Extraction")
    print("=" * 60)
    print(f"\n Loading text from: {filepath}")

    processor: TextProcessor = TextProcessor(model_name=model_name)
    text: str = processor.read_text(filepath)
    print(f"   > Loaded {len(text):,} characters of text.")

    print("\n Extracting character entities with spaCy...")
    sentences_with_entities: list[tuple[str, list[str]]] = (
        processor.get_sentences_with_entities(text)
    )

    all_characters: set[str] = set()
    for _, entities in sentences_with_entities:
        all_characters.update(entities)

    print(f"   > Found {len(all_characters)} unique characters "
          f"across {len(sentences_with_entities)} sentences.")

    if not all_characters:
        print("\n No character entities found. Exiting.")
        sys.exit(0)

    print(f"\n Building interaction graph (window size = {window_size})...")
    builder: NetworkBuilder = NetworkBuilder(window_size=window_size)
    graph = builder.build_graph(sentences_with_entities)

    print(f"   > Graph built: {graph.number_of_nodes()} nodes, "
          f"{graph.number_of_edges()} edges.")

    print("\n Computing centrality metrics...")
    metrics: dict[str, dict[str, float]] = builder.calculate_metrics()

    print(f"\n Top {top_n} Most Central Characters :")
    print("-" * 45)
    print(f"  {'Rank':<6}{'Character':<25}{'PageRank':>10}")
    print("-" * 45)

    top_characters: list[tuple[str, float]] = builder.get_top_characters(
        metric="pagerank", top_n=top_n
    )

    for rank, (name, score) in enumerate(top_characters, start=1):
        print(f"  {rank:<6}{name:<25}{score:>10.4f}")

    print("-" * 45)

    print("\n Generating visualizations...")
    visualizer: GraphVisualizer = GraphVisualizer(
        graph=graph, pagerank_scores=metrics["pagerank"]
    )

    html_path: str = visualizer.export_interactive_html(output_path=output_html)
    print(f"   > Interactive HTML graph -> {html_path}")

    png_path: str = visualizer.export_static_plot(output_path=output_png)
    print(f"   > Static PNG graph       -> {png_path}")

    print("\n" + "=" * 60)
    print("  Analysis complete.")
    print("=" * 60)


if __name__ == "__main__":
    args: argparse.Namespace = parse_arguments()

    run_pipeline(
        filepath=args.filepath,
        window_size=args.window,
        top_n=args.top,
        model_name=args.model,
        output_html=args.output_html,
        output_png=args.output_png,
    )