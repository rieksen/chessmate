"""
train.py — Training pipeline for the Chessmate CNN evaluation model.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.utils import shuffle

from src.data  import parse_pgn
from src.model import build_model


def train(
    pgn_path,
    model_save_path = 'models/chessmate.keras',
    max_games       = 5000,
    epochs          = 20,
    batch_size      = 512,
    val_split       = 0.15,
):
    """
    Full training pipeline:
      1. Parse PGN data
      2. Shuffle dataset
      3. Build and train CNN
      4. Save best model

    Args:
        pgn_path:        Path to .pgn file (e.g. Lichess export)
        model_save_path: Where to save the best model
        max_games:       Number of games to parse
        epochs:          Max training epochs (early stopping may stop sooner)
        batch_size:      Training batch size
        val_split:       Fraction of data used for validation
    """
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    # ── 1. Load data ──
    print('=' * 50)
    print('CHESSMATE — Training Pipeline')
    print('=' * 50)
    print(f'\nLoading data from: {pgn_path}')
    X, y = parse_pgn(pgn_path, max_games=max_games)

    print(f'\nShuffling {len(X)} positions...')
    X, y = shuffle(X, y, random_state=42)

    # ── 2. Build model ──
    print('\nBuilding model...')
    model = build_model()
    model.summary()

    # ── 3. Train ──
    print(f'\nTraining on {int(len(X)*(1-val_split))} samples, '
          f'validating on {int(len(X)*val_split)} samples...\n')

    history = model.fit(
        X, y,
        epochs          = epochs,
        batch_size      = batch_size,
        validation_split= val_split,
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                model_save_path, save_best_only=True, verbose=1
            ),
            keras.callbacks.EarlyStopping(
                patience=5, restore_best_weights=True, verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                patience=2, factor=0.5, verbose=1
            ),
        ],
    )

    print(f'\nModel saved to: {model_save_path}')
    return model, history


if __name__ == '__main__':
    train(
        pgn_path        = 'data/games.pgn',
        model_save_path = 'models/chessmate.keras',
        max_games       = 5000,
    )
