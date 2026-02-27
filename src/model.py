"""
model.py — Chessmate CNN evaluation model definition.
"""

import tensorflow as tf
from tensorflow import keras


def build_model():
    """
    Build and compile the Chessmate CNN.

    Input:  (batch, 8, 8, 12) — board tensor
    Output: (batch, 1)        — evaluation score in range [-1, 1]
                                 +1 = white winning, -1 = black winning
    """
    inputs = keras.Input(shape=(8, 8, 12), name='board_input')

    # ── Convolutional layers ──
    # Learn spatial patterns: piece clusters, attacks, center control
    x = keras.layers.Conv2D(32, 3, padding='same', activation='relu', name='conv2d_1')(inputs)
    x = keras.layers.BatchNormalization(name='bn_1')(x)

    x = keras.layers.Conv2D(64, 3, padding='same', activation='relu', name='conv2d_2')(x)
    x = keras.layers.BatchNormalization(name='bn_2')(x)
    x = keras.layers.Dropout(0.4, name='drop_1')(x)

    x = keras.layers.Conv2D(64, 3, padding='same', activation='relu', name='conv2d_3')(x)
    x = keras.layers.BatchNormalization(name='bn_3')(x)
    x = keras.layers.Dropout(0.4, name='drop_2')(x)

    # ── Dense layers ──
    # Combine spatial features into a single evaluation score
    x = keras.layers.Flatten(name='flatten')(x)
    x = keras.layers.Dense(
        128, activation='relu',
        kernel_regularizer=keras.regularizers.l2(0.001),
        name='dense_1'
    )(x)
    x = keras.layers.Dropout(0.5, name='drop_3')(x)
    x = keras.layers.Dense(
        64, activation='relu',
        kernel_regularizer=keras.regularizers.l2(0.001),
        name='dense_2'
    )(x)

    output = keras.layers.Dense(1, activation='tanh', name='evaluation')(x)

    model = keras.Model(inputs, output, name='chessmate')
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0005),
        loss='mse',
        metrics=['mae'],
    )
    return model


def load_model(path='models/chessmate.keras'):
    """Load a saved Chessmate model from disk."""
    return keras.models.load_model(path)


def get_layer_names(model):
    """Return names of all layers — useful for probing experiments."""
    return [layer.name for layer in model.layers]
