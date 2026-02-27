"""
interpret.py — Interpretability tools for Chessmate.
Includes saliency maps and probing classifier experiments.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.linear_model  import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics       import accuracy_score, r2_score
import pandas as pd

from src.board import board_to_tensor


# ────────────────────────────────
#  Saliency Maps
# ────────────────────────────────

def saliency_map(model, board):
    """
    Compute a per-square saliency map using input gradients.

    Returns an (8, 8) array where higher values indicate squares
    the network weighted most heavily in its evaluation.
    """
    tensor      = board_to_tensor(board)
    board_input = tf.Variable(tensor[np.newaxis], dtype=tf.float32)

    with tf.GradientTape() as tape:
        prediction = model(board_input)

    grads    = tape.gradient(prediction, board_input)
    saliency = tf.reduce_sum(tf.abs(grads), axis=-1)[0].numpy()
    return saliency


def normalize_saliency(saliency):
    """Normalize saliency to [0, 1] range."""
    return saliency / (saliency.max() + 1e-8)


# ────────────────────────────────
#  Layer Extractors
# ────────────────────────────────

def build_extractors(model, layer_names):
    """
    Build intermediate activation extractor models.

    Args:
        model:       Trained Keras model
        layer_names: List of layer name strings

    Returns:
        dict of { layer_name: extractor_model }
    """
    return {
        name: keras.Model(
            inputs  = model.input,
            outputs = model.get_layer(name).output,
            name    = f'extractor_{name}',
        )
        for name in layer_names
    }


# ────────────────────────────────
#  Probing Classifiers
# ────────────────────────────────

def build_probe_dataset(X_tensors, boards, extractors, concept_fn, concept_name):
    """
    Build a dataset of (hidden_representation, concept_label) pairs.

    Args:
        X_tensors:    Array of board tensors (N, 8, 8, 12)
        boards:       List of corresponding chess.Board objects
        extractors:   Dict of layer extractors from build_extractors()
        concept_fn:   Function that takes a board and returns concept dict
        concept_name: Which concept to extract labels for

    Returns:
        reps:   dict of { layer_name: np.array of shape (N, hidden_dim) }
        labels: np.array of shape (N,)
    """
    reps   = {name: [] for name in extractors}
    labels = []

    for i, (tensor, board) in enumerate(zip(X_tensors, boards)):
        t = tensor[np.newaxis].astype(np.float32)

        for name, extractor in extractors.items():
            rep = extractor.predict(t, verbose=0)
            reps[name].append(rep.flatten())

        concepts = concept_fn(board)
        value, _ = concepts[concept_name]
        labels.append(value)

        if i % 1000 == 0:
            print(f'  Processing {i}/{len(X_tensors)}...')

    return {k: np.array(v) for k, v in reps.items()}, np.array(labels)


def run_probing_experiment(reps, labels, concept_type):
    """
    Train a linear probe on hidden representations for one concept.

    Args:
        reps:         dict of { layer_name: np.array }
        labels:       np.array of ground truth labels
        concept_type: 'classification' or 'regression'

    Returns:
        pd.DataFrame with columns [Layer, Score, Metric]
    """
    results = []

    for layer_name, X_probe in reps.items():
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_probe, labels, test_size=0.2, random_state=42
        )

        scaler = StandardScaler()
        X_tr   = scaler.fit_transform(X_tr)
        X_te   = scaler.transform(X_te)

        if concept_type == 'classification':
            if len(np.unique(y_tr)) < 2:
                score = 0.0
            else:
                probe = LogisticRegression(max_iter=500)
                probe.fit(X_tr, y_tr)
                score = accuracy_score(y_te, probe.predict(X_te))
            metric = 'accuracy'
        else:
            probe = Ridge()
            probe.fit(X_tr, y_tr)
            score  = max(0.0, r2_score(y_te, probe.predict(X_te)))
            metric = 'r2_score'

        results.append({
            'Layer':  layer_name,
            'Score':  round(score, 4),
            'Metric': metric,
        })
        print(f'  {layer_name:15} | {metric}: {score:.4f}')

    return pd.DataFrame(results)
