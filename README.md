# ♟ Chessmate

> A self-learning chess engine with CNN-based position evaluation and interpretability analysis.

Built as a final year project for BSc AI & ML at ISBAT University.

---

## Overview

Chessmate trains a Convolutional Neural Network on real Lichess games to evaluate chess positions,
then uses saliency maps and probing classifiers to understand what strategic concepts the network
learned — without being explicitly programmed with chess knowledge.

---

## Project Structure

```
chessmate/
│
├── app.py                  # Flask web application (entry point)
├── requirements.txt        # Python dependencies
├── .gitignore
│
├── src/                    # Core source code
│   ├── __init__.py
│   ├── board.py            # Board tensor encoding & serialization
│   ├── model.py            # CNN architecture definition
│   ├── data.py             # PGN parsing & dataset construction
│   ├── train.py            # Training pipeline
│   ├── engine.py           # Minimax search with alpha-beta pruning
│   └── interpret.py        # Saliency maps & probing classifiers
│
├── templates/
│   └── index.html          # Frontend (single-page chess app)
│
├── static/
│   ├── css/                # Additional stylesheets
│   ├── js/                 # Additional scripts
│   └── img/                # Images and icons
│
├── models/                 # Saved .keras model files (not tracked by git)
│   └── chessmate.keras
│
├── data/                   # PGN game files from Lichess (not tracked by git)
│   └── games.pgn
│
├── notebooks/              # Colab/Jupyter notebooks for experiments
│   ├── 01_data_pipeline.ipynb
│   ├── 02_training.ipynb
│   └── 03_interpretability.ipynb
│
├── results/                # Output charts, heatmaps, probing results
│   ├── training_curves.png
│   ├── saliency_maps/
│   └── probing_heatmap.png
│
└── tests/                  # Unit tests
    ├── test_board.py
    └── test_engine.py
```

---

## Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/chessmate.git
cd chessmate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download training data (Lichess open database)
wget -O data/games.pgn.zst https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst
# Then decompress — see notebooks/01_data_pipeline.ipynb

# 4. Train the model
python src/train.py

# 5. Run the web app
python app.py
# Open http://localhost:5000
```

---

## Key Features

- **Board Encoding** — positions represented as (8, 8, 12) tensors, one channel per piece type
- **CNN Evaluator** — trained on 300k+ positions from Lichess open database
- **Minimax Search** — alpha-beta pruned game tree search using the CNN for leaf evaluation
- **Saliency Maps** — gradient-based heatmaps showing which squares influenced each evaluation
- **Probing Classifiers** — linear probes test whether chess concepts emerge in hidden layers
- **Web Interface** — full interactive two-player chess with neural evaluation overlay

---

## Interpretability Experiments

The core research question:

> *Do CNNs trained on chess outcome prediction spontaneously develop internal representations
> that correspond to human-defined strategic concepts, and at which layer depth do these emerge?*

Concepts probed:
- Material balance
- Center control
- King safety (check detection)
- Castling rights
- Passed pawns
- Piece mobility

---

## Tech Stack

| Component     | Technology                          |
|---------------|-------------------------------------|
| ML Framework  | TensorFlow 2.x / Keras              |
| Chess Logic   | python-chess                        |
| Data          | Lichess Open Database (PGN)         |
| Web Framework | Flask                               |
| Frontend      | Vanilla JS + CSS (no frameworks)    |
| Testing       | pytest                              |

---

## Author

**Wacal Gideon**  
BSc Artificial Intelligence & Machine Learning  
ISBAT University · Semester 6  
gideonwacal33@gmail.com
