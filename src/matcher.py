
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

MODEL_NAME = "all-MiniLM-L6-v2"

WEIGHTS = {
    "semantic": 0.40,
    "sector": 0.20,
    "stage": 0.15,
    "amount": 0.15,
    "geography": 0.10
}

STAGE_ORDER = {
    "pre-seed": 0,
    "seed": 1,
    "series a": 2
}


def sector_score(startup_sector, investor_sector):
    """Reward matching business sectors."""
    if "unknown" in (startup_sector, investor_sector):
        return 0.0

    return float(startup_sector == investor_sector)


def stage_score(startup_stage, investor_stage):
    """Reward exact and adjacent funding stages."""
    if (
        startup_stage not in STAGE_ORDER
        or investor_stage not in STAGE_ORDER
    ):
        return 0.0

    distance = abs(
        STAGE_ORDER[startup_stage]
        - STAGE_ORDER[investor_stage]
    )

    return max(0.0, 1.0 - 0.5 * distance)


def amount_score(ask_amount, check_size):
    """Measure compatibility between ask and check size."""
    if ask_amount <= 0 or check_size <= 0:
        return 0.0

    return min(ask_amount, check_size) / max(
        ask_amount, check_size
    )


def geography_score(location, geography):
    """Reward city-level and nationwide compatibility."""
    if "unknown" in (location, geography):
        return 0.0

    if location == geography:
        return 1.0

    if geography == "india":
        return 1.0

    return 0.0


def build_startup_text(row):
    """Combine sector and business description."""
    return (
        f"Sector: {row['sector']}. "
        f"Business: {row['description']}"
    )


def build_investor_text(row):
    """Combine sector focus and investment thesis."""
    return (
        f"Sector: {row['sector_focus']}. "
        f"Investment focus: {row['thesis']}"
    )


def match_startups(startups, investors, top_k=3):
    startups = startups.copy().reset_index(drop=True)
    investors = investors.copy().reset_index(drop=True)

    startups["description"] = (
        startups["description"].fillna("")
    )

    investors["thesis"] = (
        investors["thesis"].fillna("")
    )

    print(f"\nLoading model: {MODEL_NAME}")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    startup_texts = startups.apply(
        build_startup_text, axis=1
    ).tolist()

    investor_texts = investors.apply(
        build_investor_text, axis=1
    ).tolist()

    print("Generating startup embeddings...")

    startup_embeddings = model.encode(
        startup_texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    print("Generating investor embeddings...")

    investor_embeddings = model.encode(
        investor_texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    # Scikit-learn computes pairwise cosine similarity.
    similarity_matrix = cosine_similarity(
        startup_embeddings,
        investor_embeddings
    )

    # Keep semantic scores within the 0-1 range.
    similarity_matrix = np.clip(
        similarity_matrix, 0.0, 1.0
    )

    print(
        f"Similarity matrix shape: "
        f"{similarity_matrix.shape}"
    )

    results = []

    for i, startup in startups.iterrows():
        candidates = []

        for j, investor in investors.iterrows():

            semantic = float(similarity_matrix[i, j])

            sector = sector_score(
                startup["sector"],
                investor["sector_focus"]
            )

            stage = stage_score(
                startup["stage"],
                investor["stage"]
            )

            amount = amount_score(
                startup["ask_amount"],
                investor["check_size"]
            )

            # Reduce confidence in estimated funding values.
            if (
                startup["ask_amount_imputed"]
                or investor["check_size_imputed"]
            ):
                amount *= 0.5

            geography = geography_score(
                startup["location"],
                investor["geography"]
            )

            final_score = (
                WEIGHTS["semantic"] * semantic
                + WEIGHTS["sector"] * sector
                + WEIGHTS["stage"] * stage
                + WEIGHTS["amount"] * amount
                + WEIGHTS["geography"] * geography
            )

            candidates.append({
                "startup_id": startup["startup_id"],
                "startup_name": startup["startup_name"],
                "startup_sector": startup["sector"],
                "startup_stage": startup["stage"],
                "startup_location": startup["location"],
                "ask_amount": startup["ask_amount"],
                "ask_amount_imputed": startup["ask_amount_imputed"],

                "investor_id": investor["investor_id"],
                "investor_name": investor["investor_name"],
                "investor_sector": investor["sector_focus"],
                "investor_stage": investor["stage"],
                "investor_geography": investor["geography"],
                "check_size": investor["check_size"],
                "check_size_imputed": investor["check_size_imputed"],

                "semantic_score": round(semantic, 4),
                "sector_score": round(sector, 4),
                "stage_score": round(stage, 4),
                "amount_score": round(amount, 4),
                "geography_score": round(geography, 4),

                "match_score": final_score * 100
            })

        # Rank investors by weighted score.
        candidates.sort(
            key=lambda item: (
                -item["match_score"],
                item["investor_id"]
            )
        )

        for rank, candidate in enumerate(
            candidates[:top_k], start=1
        ):
            candidate["rank"] = rank
            candidate["match_score"] = round(
                candidate["match_score"], 2
            )
            results.append(candidate)

    matches = pd.DataFrame(results)

    columns = [
        "startup_id",
        "startup_name",
        "rank",
        "investor_id",
        "investor_name",
        "match_score"
    ]

    remaining = [
        col for col in matches.columns
        if col not in columns
    ]

    return matches[columns + remaining]


def run_matching():
    startups = pd.read_csv(
        DATA_DIR / "startups_cleaned.csv"
    )

    investors = pd.read_csv(
        DATA_DIR / "investors_cleaned.csv"
    )

    matches = match_startups(
        startups, investors, top_k=3
    )

    OUTPUT_DIR.mkdir(exist_ok=True)

    output_path = OUTPUT_DIR / "top_matches.csv"

    matches.to_csv(output_path, index=False)

    print("\n===== MATCHING REPORT =====")

    print(f"Total startups: {len(startups)}")
    print(f"Total investors: {len(investors)}")

    print(
        f"Total combinations evaluated: "
        f"{len(startups) * len(investors)}"
    )

    print(f"Total recommendations: {len(matches)}")

    print("\nSample recommendations:\n")

    print(
        matches[
            [
                "startup_name",
                "rank",
                "investor_name",
                "match_score"
            ]
        ].head(9).to_string(index=False)
    )

    print(f"\nResults saved to: {output_path}")

    return matches


if __name__ == "__main__":
    run_matching()
