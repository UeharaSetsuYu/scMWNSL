"""Clustering metrics."""

from __future__ import annotations

from heapq import heappop, heappush

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.special import entr
from sklearn import config_context, metrics
from sklearn.neighbors import NearestNeighbors


METRIC_LABELS = {
    "nmi": "NMI",
    "ari": "ARI",
    "acc": "ACC",
    "cell_type_asw": "Cell-type ASW",
    "macro_f1": "Macro-F1",
    "graph_clisi": "Graph cLISI",
}


def format_scores(scores: dict[str, float]) -> str:
    return " ".join(f"{label}={scores[key]:.4f}" for key, label in METRIC_LABELS.items())


def align_cluster_labels(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Map cluster identifiers to class labels with the Hungarian algorithm."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    if y_true.size != y_pred.size:
        raise ValueError(f"Label counts differ: {y_true.size} true vs {y_pred.size} predicted")
    true_labels = np.unique(y_true)
    predicted_labels = np.unique(y_pred)

    contingency = np.zeros((len(true_labels), len(predicted_labels)), dtype=np.int64)
    true_index = {label: index for index, label in enumerate(true_labels)}
    pred_index = {label: index for index, label in enumerate(predicted_labels)}
    for true_label, predicted_label in zip(y_true, y_pred):
        contingency[true_index[true_label], pred_index[predicted_label]] += 1

    row_indices, column_indices = linear_sum_assignment(-contingency)
    mapping = {
        predicted_labels[column]: true_labels[row]
        for row, column in zip(row_indices, column_indices)
    }
    fallback = true_labels[0]
    return np.asarray([mapping.get(label, fallback) for label in y_pred])


def cell_type_asw(y_true: np.ndarray, embeddings: np.ndarray) -> float:
    """Mean Euclidean silhouette by true cell type, scaled from [-1, 1] to [0, 1]."""
    if not 1 < np.unique(y_true).size < len(y_true):
        return float("nan")
    with config_context(working_memory=128):
        asw = metrics.silhouette_score(embeddings, y_true, metric="euclidean")
    return float((asw + 1.0) / 2.0)


def _connectivity_graph(embeddings: np.ndarray) -> csr_matrix:
    """Build UMAP-style fuzzy connectivities with 15 neighbors including self."""
    count = len(embeddings)
    neighbors = min(15, count)
    search = NearestNeighbors(n_neighbors=neighbors - 1, metric="euclidean").fit(embeddings)
    distances, indices = search.kneighbors()
    distances = distances.astype(np.float64)
    radius = np.min(distances, axis=1, where=distances > 0, initial=np.inf)
    offsets = np.maximum(distances - radius[:, None], 0.0)
    target = np.log2(neighbors)
    lower = np.zeros(count)
    upper = np.maximum(1.0, distances.max(axis=1) * neighbors)
    for _ in range(40):
        width = (lower + upper) / 2.0
        mass = np.exp(-offsets / width[:, None]).sum(axis=1)
        lower = np.where(mass < target, width, lower)
        upper = np.where(mass < target, upper, width)
    width = np.maximum(width, 1e-3 * distances.mean(axis=1))
    weights = np.exp(-offsets / width[:, None])
    rows = np.repeat(np.arange(count), neighbors - 1)
    graph = csr_matrix((weights.ravel(), (rows, indices.ravel())), shape=(count, count))
    return (graph + graph.T - graph.multiply(graph.T)).tocsr()


def _graph_neighbors(graph: csr_matrix, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """Run truncated Dijkstra searches using scIB's additive connectivity weights."""
    count = graph.shape[0]
    edges = list(zip(graph.indices.tolist(), graph.data.tolist()))
    adjacency = [edges[start:end] for start, end in zip(graph.indptr[:-1], graph.indptr[1:])]
    indices = np.zeros((count, limit), dtype=np.intp)
    distances = np.full((count, limit), np.inf)
    for source in range(count):
        queue = [(0.0, source)]
        best = {source: 0.0}
        found = 0
        while queue:
            distance, node = heappop(queue)
            if distance > best[node]:
                continue
            if node != source:
                indices[source, found] = node
                distances[source, found] = distance
                found += 1
                if found == limit:
                    break
            for neighbor, weight in adjacency[node]:
                candidate = distance + weight
                if candidate < best.get(neighbor, np.inf):
                    best[neighbor] = candidate
                    heappush(queue, (candidate, neighbor))
    return distances, indices


def _lisi_probabilities(distances: np.ndarray) -> np.ndarray:
    """Fit an exponential kernel per cell, using only reachable neighbors."""
    available = np.isfinite(distances).sum(axis=1)
    target = np.log(np.maximum(1, available // 3))
    offsets = distances - distances[:, :1]
    lower = np.zeros(len(distances))
    upper = np.full(len(distances), np.inf)
    beta = np.ones(len(distances))
    for _ in range(50):
        probabilities = np.exp(-offsets * beta[:, None])
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        error = entr(probabilities).sum(axis=1) - target
        if np.all(np.abs(error) <= 1e-5):
            break
        lower = np.where(error > 1e-5, beta, lower)
        upper = np.where(error < -1e-5, beta, upper)
        mid = np.where(np.isinf(upper), 2.0 * beta, (lower + upper) / 2.0)
        beta = np.where(np.abs(error) > 1e-5, mid, beta)
    return probabilities


def graph_clisi(y_true: np.ndarray, embeddings: np.ndarray) -> float:
    """Scaled median graph cLISI: 90 shortest-path neighbors, perplexity 30.

    Smaller components use all reachable neighbors and adjust perplexity to
    one third of their count. The graph is built from the evaluated embedding.
    """
    classes, codes = np.unique(y_true, return_inverse=True)
    count = len(embeddings)
    if len(classes) < 2:
        return float("nan")
    graph = _connectivity_graph(embeddings)
    distances, indices = _graph_neighbors(graph, min(90, count - 1))
    probabilities = _lisi_probabilities(distances)
    mass = np.zeros((count, len(classes)))
    np.add.at(mass, (np.arange(count)[:, None], codes[indices]), probabilities)
    median_lisi = np.median(1.0 / np.sum(mass ** 2, axis=1))
    return float(np.clip((len(classes) - median_lisi) / (len(classes) - 1), 0.0, 1.0))


def clustering_scores(
    y_true: np.ndarray, y_pred: np.ndarray, embeddings: np.ndarray
) -> dict[str, float]:
    """Score K-means labels and the same fused embedding used to obtain them."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2 or len(embeddings) != len(y_true):
        raise ValueError("Expected one embedding row per cell label")
    aligned = align_cluster_labels(y_true, y_pred)
    return {
        "nmi": float(metrics.normalized_mutual_info_score(y_true, y_pred)),
        "ari": float(metrics.adjusted_rand_score(y_true, y_pred)),
        "acc": float(metrics.accuracy_score(y_true, aligned)),
        "cell_type_asw": cell_type_asw(y_true, embeddings),
        "macro_f1": float(metrics.f1_score(y_true, aligned, average="macro", zero_division=0)),
        "graph_clisi": graph_clisi(y_true, embeddings),
    }
