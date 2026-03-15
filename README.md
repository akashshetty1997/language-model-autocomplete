# Language Model Autocomplete

An N-gram based auto-complete system implemented in Python using NLTK. It includes data preprocessing, n-gram counting, add-k smoothing probability estimation, perplexity evaluation, and next-word suggestion. Part II contains Kneser-Ney smoothing analysis.

## Project Structure
```
language-model-autocomplete/
    ├── README.md
    ├── requirements.txt
    ├── .gitignore
    ├── data/
    │   └── en_US.twitter.txt
    ├── src/
    │   ├── part1.py             # N-gram auto-complete system
    │   ├── part2.py             # Kneser-Ney smoothing calculations
    │   ├── test_part1.py        # Unit tests for Part I
    │   └── test_part2.py        # Unit tests for Part II
    └── report/
        ├── report.pdf            # Methodology report
        └── part2_solution.pdf    # Kneser-Ney step-by-step solution
```

## Setup

1. Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate        
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the NLTK tokenizer data:
```bash
python3 -c "import nltk; nltk.download('punkt_tab')"
```

## Dataset

Place `en_US.twitter.txt` in the `data/` directory. The file is not included in the repository due to its size (~164MB).

## Usage
```bash
# Run the full auto-complete pipeline
python3 src/part1.py

# Run Kneser-Ney calculations
python3 src/part2.py

# Run unit tests
python3 src/test_part1.py
python3 src/test_part2.py
```

## Dependencies

- Python 3.8+
- NumPy
- Pandas
- NLTK
- Matplotlib