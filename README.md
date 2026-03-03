# LitNetwork
Given a .txt file, it detects characters via spaCy NER, maps their co-occurrences using a sliding sentence window, and builds a weighted graph with NetworkX. Outputs a PageRank-ranked character list, an interactive HTML graph, and a static PNG.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Mathematical Context](#mathematical-context)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Example Output](#example-output)
- [Configuration](#configuration)
- [License](#license)

---

## Overview

Given a literary text (novel, play, screenplay) in `.txt` format, it:

1. **Extracts characters** using Named Entity Recognition (NER) powered by [spaCy](https://spacy.io/).
2. **Identifies interactions** based on character co-occurrences within a configurable sliding window of sentences.
3. **Builds a weighted graph** of these interactions using [NetworkX](https://networkx.org/).
4. **Analyzes centrality** to determine the most important characters by Degree, Betweenness, and PageRank metrics.
5. **Generates visualizations** — an interactive HTML graph (pyvis) and a static PNG plot (matplotlib).

---

## Features

- **Named Entity Recognition** — Automatic character detection using spaCy's pre-trained models.
- **Sliding Window Co-occurrence** — Configurable window size `N` for edge detection between characters.
- **Centrality Metrics** — Degree Centrality, Betweenness Centrality, and PageRank.
- **Interactive Visualization** — Force-directed HTML graph with hover tooltips (pyvis).
- **Static Plot** — Publication-quality PNG export (matplotlib).
- **CLI Interface** — Full command-line argument support for batch processing.
- **Strict Type Hinting** — Every function and method is fully type-annotated.

---

## Mathematical Context

LitNetwork uses **PageRank** as its primary centrality measure. Originally developed by Larry Page and Sergey Brin for ranking web pages, PageRank is particularly well-suited for character networks because it considers not just the number of connections, but also the *importance* of connected characters.

### PageRank Centrality

The PageRank of a node $i$ is defined by the following recursive formula:

$$P(i) = (1-d) + d \sum_{j \in M(i)} \frac{P(j)}{L(j)}$$

Where:

| Symbol   | Description                                                              |
|----------|--------------------------------------------------------------------------|
| $P(i)$   | The PageRank score of character $i$                                      |
| $d$      | The **damping factor** (typically 0.85), representing the probability of continuing to follow connections vs. jumping to a random node |
| $M(i)$   | The set of characters that interact with character $i$                   |
| $P(j)$   | The PageRank score of a connected character $j$                          |
| $L(j)$   | The total number of interactions (outgoing links) of character $j$       |

**Interpretation**: A character's importance is derived not just from how many other characters they interact with, but from the importance of those characters themselves. A protagonist who interacts with many other central figures will naturally have a higher PageRank than a character who only appears in isolated scenes.

---

## Project Structure

```
litnetwork/
├── main.py              # Main
├── nlp_processor.py     # Text ingestion and NER with spaCy
├── graph_builder.py     # NetworkX graph construction and centrality metrics
├── visualizer.py        # Pyvis (HTML) and Matplotlib (PNG) visualization
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

---

## Setup & Installation

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)

### Download/Clone... Create a Venv (recommended)

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Download the spaCy Language Model

For **English** texts:

```bash
python -m spacy download en_core_web_sm
```

## Usage

### Basic Usage

```bash
python main.py path/to/your_novel.txt
```

### With Options

```bash
python main.py path/to/your_novel.txt \
    --window 5 \
    --top 10 \
    --model en_core_web_sm \
    --output-html output/graph.html \
    --output-png output/graph.png
```

### Command-Line Arguments

| Argument          | Default                    | Description                                 |
|-------------------|----------------------------|---------------------------------------------|
| `filepath`        | *(required)*               | Path to the input `.txt` file               |
| `--window`        | `3`                        | Sliding window size (in sentences)          |
| `--top`            | `5`                        | Number of top characters to display         |
| `--model`          | `en_core_web_sm`           | spaCy model name                            |
| `--output-html`   | `character_network.html`   | Output path for the interactive HTML graph  |
| `--output-png`    | `character_network.png`    | Output path for the static PNG graph        |
