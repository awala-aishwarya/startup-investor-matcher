
# Startup–Investor Matching Model

A lightweight AI-powered recommendation system that matches
startups with relevant investors based on semantic similarity
and investment compatibility.

## Overview

The system uses pandas for data cleaning, sentence-transformers
for semantic embeddings, and scikit-learn for cosine similarity.
It ranks investors and recommends the top 3 matches for each startup.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Sentence-transformers (all-MiniLM-L6-v2)

## Dataset

The project uses reproducible synthetic data generated with
a fixed random seed.

- 40 unique startups
- 25 unique investors
- 8 business sectors
- 3 funding stages
- All funding amounts are in INR

Startup fields include sector, stage, location, ask amount,
and business description.

Investor fields include sector focus, stage, check size,
geography, and investment thesis.

The raw datasets intentionally contain duplicates, missing
values, inconsistent casing, whitespace, and currency formats.

## Data Cleaning

- Remove duplicate records using unique IDs.
- Normalize text casing and whitespace.
- Convert formatted currency values into numeric amounts.
- Handle missing descriptions and geographic information.
- Impute missing funding amounts using stage-wise medians.
- Preserve flags indicating imputed funding values.

Raw and cleaned datasets are stored separately.

## Matching Algorithm

Startup descriptions and investor theses are converted into
semantic embeddings using all-MiniLM-L6-v2.

Scikit-learn computes cosine similarity between startup and
investor embeddings. The final score combines semantic
similarity with structured investment criteria.

| Matching criterion | Weight |
|--------------------|--------|
| Semantic similarity | 40% |
| Sector compatibility | 20% |
| Funding stage compatibility | 15% |
| Investment amount compatibility | 15% |
| Geographic compatibility | 10% |

Final Score = 100 × (0.40 × Semantic + 0.20 × Sector
+ 0.15 × Stage + 0.15 × Amount + 0.10 × Geography)

### Component Scoring

- Semantic: Cosine similarity clipped to the 0–1 range.
- Sector: Exact sector compatibility.
- Stage: Exact match receives 1, adjacent stages receive 0.5,
  and distant stages receive 0.
- Amount: Ratio of the smaller funding amount to the larger.
  The score is reduced by 50% when an amount is imputed.
- Geography: Rewards matching cities or nationwide investment
  coverage. Unknown locations receive 0.

Investors are ranked by their final weighted scores, and the
top 3 are selected for each startup.

## Project Structure

    startup-investor-matcher/
    ├── data/
    │   ├── startups.csv
    │   ├── investors.csv
    │   ├── startups_cleaned.csv
    │   └── investors_cleaned.csv
    ├── src/
    │   ├── __init__.py
    │   ├── generate_data.py
    │   ├── clean_data.py
    │   └── matcher.py
    ├── outputs/
    │   └── top_matches.csv
    ├── main.py
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## How to Run

Create a virtual environment:

    python -m venv venv

Activate it on Windows PowerShell:

    .\venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements.txt

Generate the synthetic dataset (optional, as CSV files
are already included):

    python src/generate_data.py

Run the complete matching pipeline:

    python main.py

The sentence-transformer model is downloaded automatically
on the first execution. No API key is required.

## Results

| Metric | Result |
|--------|--------|
| Raw startup records | 42 |
| Cleaned startups | 40 |
| Raw investor records | 26 |
| Cleaned investors | 25 |
| Startup–investor pairs evaluated | 1,000 |
| Recommendations per startup | 3 |
| Total recommendations | 120 |
| Validation checks | 7/7 passed |

### Sample Recommendations

| Startup | Rank | Investor | Match Score |
|---------|------|----------|-------------|
| AI Venture 1 | 1 | AI Capital 9 | 66.90 |
| AI Venture 1 | 2 | AI Capital 17 | 61.36 |
| AI Venture 1 | 3 | AI Capital 25 | 53.47 |
| AI Venture 2 | 1 | AI Capital 17 | 71.77 |
| AI Venture 2 | 2 | AI Capital 9 | 69.81 |
| AI Venture 2 | 3 | AI Capital 1 | 57.88 |

The complete recommendations are available in
[outputs/top_matches.csv](outputs/top_matches.csv).

The output also includes individual component scores for
better interpretability.

## Validation

The pipeline validates:

- Correct dataset sizes and unique IDs.
- Exactly three recommendations per startup.
- Scores within the 0–100 range.
- Valid startup and investor references.
- No duplicate recommendations.
- Correct ranking and descending scores.

## Limitations

The dataset is synthetic, and scoring weights are
heuristically selected rather than learned from historical
investment outcomes. The match score represents relative
compatibility, not the probability of receiving investment.

Real-world effectiveness would require evaluation using
actual startup–investor matching data.

## Author

Awala Aishwarya
