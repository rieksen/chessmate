"""
board.py — Chess board tensor encoding and visualization utilities.
"""

import chess
import numpy as np

PIECES = {
    'P': '♙', 'N': '♘', 'B': '♗', 'R': '♖', 'Q': '♕', 'K': '♔',
    'p': '♟', 'n': '♞', 'b': '♝', 'r': '♜', 'q': '♛', 'k': '♚',
}

PIECE_MAP = {
    (chess.PAWN,   chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK,   chess.WHITE): 3,
    (chess.QUEEN,  chess.WHITE): 4,
    (chess.KING,   chess.WHITE): 5,
    (chess.PAWN,   chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK,   chess.BLACK): 9,
    (chess.QUEEN,  chess.BLACK): 10,
    (chess.KING,   chess.BLACK): 11,
}

PIECE_MAP_INV = {v: k for k, v in PIECE_MAP.items()}


def board_to_tensor(board):
    """
    Convert a python-chess Board to an (8, 8, 12) float32 numpy tensor.
    Each channel represents one piece type for one color.
    A 1.0 means that piece is present on that square.
    """
    tensor = np.zeros((8, 8, 12), dtype=np.float32)
    for square, piece in board.piece_map().items():
        row     = chess.square_rank(square)
        col     = chess.square_file(square)
        channel = PIECE_MAP[(piece.piece_type, piece.color)]
        tensor[row][col][channel] = 1.0
    return tensor


def tensor_to_board(tensor):
    """
    Reconstruct a python-chess Board from an (8, 8, 12) tensor.
    Note: turn, castling rights, and en passant are not encoded.
    """
    board = chess.Board(fen=None)
    board.clear()
    for rank in range(8):
        for file in range(8):
            for channel in range(12):
                if tensor[rank][file][channel] == 1.0:
                    piece_type, color = PIECE_MAP_INV[channel]
                    square = chess.square(file, rank)
                    board.set_piece_at(square, chess.Piece(piece_type, color))
    return board


def board_to_dict(board):
    """
    Serialize a board to a JSON-friendly dict:
    { "file,rank": { "type": "P", "color": "white" }, ... }
    """
    pieces = {}
    for square, piece in board.piece_map().items():
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        pieces[f"{file},{rank}"] = {
            'type':  piece.symbol(),
            'color': 'white' if piece.color == chess.WHITE else 'black',
        }
    return pieces
