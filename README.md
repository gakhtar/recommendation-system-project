# Hybrid Movie Recommendation System

This educational project recommends movies by combining:

- **Content-based filtering:** TF-IDF vectors created from movie genres.
- **Collaborative filtering:** item-to-item cosine similarity from user ratings.
- **Hybrid ranking:** 60% content score and 40% collaborative score.

## Modifications and original contribution

The project was created from standard recommender-system concepts described in the cited literature, rather than copied from a single code repository. The implementation adds a hybrid scoring method, partial-title search, a command-line interface, input validation, and sample data that can be replaced.

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Interactive mode:

```bash
python main.py
```

Direct query:

```bash
python main.py --title "Matrix" --top 5
```

## Files

- `main.py`: recommendation logic and interface
- `movies.csv`: movie metadata
- `ratings.csv`: sample user ratings
- `requirements.txt`: dependencies

## GitHub repository

Replace this line after upload:

`https://github.com/YOUR-USERNAME/recommendation-system-project`

## Academic credit

The design uses established content-based, collaborative-filtering, hybrid-recommender, TF-IDF, and cosine-similarity concepts. Sources are credited in the accompanying APA report.
