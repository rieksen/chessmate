from flask import Flask, render_template, request, jsonify
import chess
import numpy as np
import tensorflow as tf
from tensorflow import keras
import base64
import io
import os

app = Flask(__name__)

# ── Load model (comment out if testing without a trained model) ──
# model = keras.models.load_model('models/chessmate.keras')

# ── Mock model for testing ──
class MockModel:
    def predict(self, x, verbose=0):
        return np.array([[np.random.uniform(-0.3, 0.3)]])
    def __call__(self, x):
        import tensorflow as tf
        return tf.constant([[np.random.uniform(-0.3, 0.3)]], dtype=tf.float32)
    def get_layer(self, name):
        return None

model = MockModel()

PIECE_MAP = {
    (chess.PAWN,   chess.WHITE): 0, (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2, (chess.ROOK,   chess.WHITE): 3,
    (chess.QUEEN,  chess.WHITE): 4, (chess.KING,   chess.WHITE): 5,
    (chess.PAWN,   chess.BLACK): 6, (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8, (chess.ROOK,   chess.BLACK): 9,
    (chess.QUEEN,  chess.BLACK): 10,(chess.KING,   chess.BLACK): 11,
}

def board_to_tensor(board):
    tensor = np.zeros((8, 8, 12), dtype=np.float32)
    for square, piece in board.piece_map().items():
        row = chess.square_rank(square)
        col = chess.square_file(square)
        channel = PIECE_MAP[(piece.piece_type, piece.color)]
        tensor[row][col][channel] = 1.0
    return tensor

def evaluate_position(board):
    tensor = board_to_tensor(board)
    tensor_input = tensor[np.newaxis].astype(np.float32)
    score = float(model.predict(tensor_input, verbose=0)[0][0])
    return round(score, 4)

def get_saliency(board):
    try:
        tensor = board_to_tensor(board)
        board_input = tf.Variable(tensor[np.newaxis], dtype=tf.float32)
        with tf.GradientTape() as tape:
            prediction = model(board_input)
        grads = tape.gradient(prediction, board_input)
        saliency = tf.reduce_sum(tf.abs(grads), axis=-1)[0].numpy()
        sal_norm = saliency / (saliency.max() + 1e-8)
        return sal_norm.tolist()
    except:
        return [[0]*8 for _ in range(8)]

def board_to_dict(board):
    pieces = {}
    for square, piece in board.piece_map().items():
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        pieces[f"{file},{rank}"] = {
            'type':  piece.symbol(),
            'color': 'white' if piece.color == chess.WHITE else 'black'
        }
    return pieces

# In-memory game sessions
games = {}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/new_game', methods=['POST'])
def new_game():
    data     = request.json or {}
    game_id  = data.get('game_id', 'default')
    games[game_id] = chess.Board()
    board    = games[game_id]
    score    = evaluate_position(board)
    saliency = get_saliency(board)
    return jsonify({
        'success':  True,
        'fen':      board.fen(),
        'pieces':   board_to_dict(board),
        'turn':     'white' if board.turn == chess.WHITE else 'black',
        'score':    score,
        'saliency': saliency,
        'status':   'ongoing'
    })

@app.route('/api/move', methods=['POST'])
def make_move():
    data    = request.json
    game_id = data.get('game_id', 'default')
    from_sq = data.get('from')
    to_sq   = data.get('to')

    if game_id not in games:
        games[game_id] = chess.Board()

    board = games[game_id]

    try:
        from_square = chess.square(from_sq[0], from_sq[1])
        to_square   = chess.square(to_sq[0],   to_sq[1])
        move        = chess.Move(from_square, to_square)

        # Auto promote to queen
        piece = board.piece_at(from_square)
        if (piece and piece.piece_type == chess.PAWN and
                chess.square_rank(to_square) in [0, 7]):
            move = chess.Move(from_square, to_square, promotion=chess.QUEEN)

        if move not in board.legal_moves:
            return jsonify({'success': False, 'error': 'Illegal move'})

        board.push(move)
        score    = evaluate_position(board)
        saliency = get_saliency(board)

        status = 'ongoing'
        if board.is_checkmate():
            winner = 'black' if board.turn == chess.WHITE else 'white'
            status = f'checkmate_{winner}'
        elif board.is_stalemate():
            status = 'stalemate'
        elif board.is_check():
            status = 'check'

        return jsonify({
            'success':  True,
            'fen':      board.fen(),
            'pieces':   board_to_dict(board),
            'turn':     'white' if board.turn == chess.WHITE else 'black',
            'score':    score,
            'saliency': saliency,
            'status':   status,
            'last_move': {'from': from_sq, 'to': to_sq}
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/legal_moves', methods=['POST'])
def legal_moves():
    data    = request.json
    game_id = data.get('game_id', 'default')
    from_sq = data.get('from')

    if game_id not in games:
        return jsonify({'moves': []})

    board       = games[game_id]
    from_square = chess.square(from_sq[0], from_sq[1])
    moves       = [
        [chess.square_file(m.to_square), chess.square_rank(m.to_square)]
        for m in board.legal_moves if m.from_square == from_square
    ]
    return jsonify({'moves': moves})

@app.route('/api/undo', methods=['POST'])
def undo_move():
    data    = request.json or {}
    game_id = data.get('game_id', 'default')

    if game_id not in games or not games[game_id].move_stack:
        return jsonify({'success': False, 'error': 'Nothing to undo'})

    board = games[game_id]
    board.pop()
    score    = evaluate_position(board)
    saliency = get_saliency(board)

    return jsonify({
        'success':  True,
        'fen':      board.fen(),
        'pieces':   board_to_dict(board),
        'turn':     'white' if board.turn == chess.WHITE else 'black',
        'score':    score,
        'saliency': saliency,
        'status':   'ongoing'
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
