"""
engine.py — Minimax search engine with alpha-beta pruning.
Uses the trained CNN as the evaluation function.
"""

import chess
import numpy as np
from src.board import board_to_tensor


class ChessmateEngine:
    """
    Minimax search engine powered by the Chessmate CNN evaluator.

    Usage:
        engine = ChessmateEngine(model, depth=3)
        best_move = engine.get_best_move(board)
    """

    def __init__(self, model, depth=3):
        self.model = model
        self.depth = depth
        self.nodes_searched = 0

    def evaluate(self, board):
        """
        Evaluate a board position using the CNN.
        Returns a score in [-1, 1] from white's perspective.
        """
        if board.is_checkmate():
            return -1.0 if board.turn == chess.WHITE else 1.0
        if board.is_stalemate() or board.is_insufficient_material():
            return 0.0

        tensor = board_to_tensor(board)
        tensor = tensor[np.newaxis].astype(np.float32)
        return float(self.model.predict(tensor, verbose=0)[0][0])

    def minimax(self, board, depth, alpha, beta, maximizing):
        """Alpha-beta pruning minimax search."""
        self.nodes_searched += 1

        if depth == 0 or board.is_game_over():
            return self.evaluate(board)

        if maximizing:
            max_eval = -np.inf
            for move in board.legal_moves:
                board.push(move)
                eval_score = self.minimax(board, depth-1, alpha, beta, False)
                board.pop()
                max_eval = max(max_eval, eval_score)
                alpha    = max(alpha, eval_score)
                if beta <= alpha:
                    break
            return max_eval
        else:
            min_eval = np.inf
            for move in board.legal_moves:
                board.push(move)
                eval_score = self.minimax(board, depth-1, alpha, beta, True)
                board.pop()
                min_eval = min(min_eval, eval_score)
                beta     = min(beta, eval_score)
                if beta <= alpha:
                    break
            return min_eval

    def get_best_move(self, board):
        """
        Search for the best move from the current position.
        Returns a chess.Move object.
        """
        self.nodes_searched = 0
        best_move  = None
        best_score = -np.inf
        maximizing = board.turn == chess.WHITE

        for move in board.legal_moves:
            board.push(move)
            score = self.minimax(
                board,
                self.depth - 1,
                -np.inf, np.inf,
                not maximizing
            )
            board.pop()

            if maximizing and score > best_score:
                best_score = score
                best_move  = move
            elif not maximizing and score < best_score:
                best_score = score
                best_move  = move

        return best_move, best_score
