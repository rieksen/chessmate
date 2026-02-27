"""
data.py — PGN parsing and dataset construction for Chessmate.
"""

import chess
import chess.pgn
import numpy as np
from src.board import board_to_tensor


OUTCOME_MAP = {'1-0': 1.0, '0-1': -1.0, '1/2-1/2': 0.0}


def parse_pgn(pgn_path, max_games=5000, skip_opening_moves=5, verbose=True):
    """
    Parse a PGN file and extract (board_tensor, outcome) pairs.

    Args:
        pgn_path:            Path to .pgn file
        max_games:           Maximum number of games to parse
        skip_opening_moves:  Skip first N moves (opening theory, less informative)
        verbose:             Print progress

    Returns:
        X: np.ndarray of shape (N, 8, 8, 12)
        y: np.ndarray of shape (N,) with values in {-1.0, 0.0, 1.0}
    """
    positions    = []
    outcomes     = []
    games_parsed = 0

    with open(pgn_path) as f:
        while games_parsed < max_games:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            result = game.headers.get('Result')
            if result not in OUTCOME_MAP:
                continue

            outcome    = OUTCOME_MAP[result]
            board      = game.board()
            move_count = 0

            for move in game.mainline_moves():
                board.push(move)
                move_count += 1
                if move_count <= skip_opening_moves:
                    continue
                positions.append(board_to_tensor(board))
                outcomes.append(outcome)

            games_parsed += 1
            if verbose and games_parsed % 500 == 0:
                print(f'Parsed {games_parsed} games — {len(positions)} positions so far...')

    if verbose:
        print(f'\nDone! {games_parsed} games → {len(positions)} positions')
        whites = sum(1 for o in outcomes if o == 1.0)
        blacks = sum(1 for o in outcomes if o == -1.0)
        draws  = sum(1 for o in outcomes if o == 0.0)
        print(f'Labels → White wins: {whites}, Black wins: {blacks}, Draws: {draws}')

    return np.array(positions, dtype=np.float32), np.array(outcomes, dtype=np.float32)


def extract_concepts(board):
    """
    Extract named chess concepts from a board position.
    Used as labels for probing classifier experiments.

    Returns dict of { concept_name: (value, type) }
    where type is 'classification' or 'regression'.
    """
    piece_values = {
        chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
        chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0,
    }

    white_mat = sum(v for p, v in piece_values.items() for _ in board.pieces(p, chess.WHITE))
    black_mat = sum(v for p, v in piece_values.items() for _ in board.pieces(p, chess.BLACK))

    center    = [chess.D4, chess.D5, chess.E4, chess.E5]
    w_center  = sum(1 for sq in center if board.piece_at(sq) and board.piece_at(sq).color == chess.WHITE)
    b_center  = sum(1 for sq in center if board.piece_at(sq) and board.piece_at(sq).color == chess.BLACK)

    def is_passed(board, sq, color):
        file, rank = chess.square_file(sq), chess.square_rank(sq)
        enemy      = not color
        for f in [f for f in [file-1, file, file+1] if 0 <= f <= 7]:
            ranks = range(rank+1, 8) if color == chess.WHITE else range(0, rank)
            for r in ranks:
                p = board.piece_at(chess.square(f, r))
                if p and p.piece_type == chess.PAWN and p.color == enemy:
                    return False
        return True

    white_passed = sum(
        1 for sq in board.pieces(chess.PAWN, chess.WHITE)
        if is_passed(board, sq, chess.WHITE)
    )

    return {
        'material_balance':   (white_mat - black_mat,                                       'regression'),
        'center_control':     (w_center - b_center,                                         'regression'),
        'white_in_check':     (int(board.is_check() and board.turn == chess.WHITE),         'classification'),
        'black_in_check':     (int(board.is_check() and board.turn == chess.BLACK),         'classification'),
        'white_can_castle':   (int(board.has_castling_rights(chess.WHITE)),                  'classification'),
        'black_can_castle':   (int(board.has_castling_rights(chess.BLACK)),                  'classification'),
        'white_passed_pawns': (white_passed,                                                 'regression'),
        'mobility':           (board.legal_moves.count(),                                    'regression'),
    }
