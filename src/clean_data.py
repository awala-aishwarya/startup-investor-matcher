
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def clean_text(series):
    """Normalize text formatting."""
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .replace("", pd.NA)
    )


def clean_amount(series):
    """Convert formatted INR amounts into numeric values."""
    cleaned = (
        series.astype("string")
        .str.replace(r"(?i)INR", "", regex=True)
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    amounts = pd.to_numeric(cleaned, errors="coerce")
    return amounts.where(amounts > 0)


def fill_missing_amounts(df, column):
    """Impute missing amounts using stage-wise medians."""
    stage_medians = df.groupby("stage")[column].transform(
        "median"
    )

    df[column] = (
        df[column]
        .fillna(stage_medians)
        .fillna(df[column].median())
    )

    return df


def clean_startups(df):
    df = df.copy()

    df = df.drop_duplicates(
        subset="startup_id"
    ).reset_index(drop=True)

    for column in ["sector", "stage", "location"]:
        df[column] = clean_text(df[column])

    df["location"] = df["location"].fillna("unknown")
    df["sector"] = df["sector"].fillna("unknown")
    df["stage"] = df["stage"].fillna("unknown")

    df["description"] = (
        df["description"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("")
    )

    df["ask_amount"] = clean_amount(df["ask_amount"])

    # Preserve whether funding information was missing.
    df["ask_amount_imputed"] = df["ask_amount"].isna()

    df = fill_missing_amounts(df, "ask_amount")

    return df


def clean_investors(df):
    df = df.copy()

    df = df.drop_duplicates(
        subset="investor_id"
    ).reset_index(drop=True)

    for column in ["sector_focus", "stage", "geography"]:
        df[column] = clean_text(df[column])

    df["geography"] = df["geography"].fillna("unknown")
    df["sector_focus"] = df["sector_focus"].fillna("unknown")
    df["stage"] = df["stage"].fillna("unknown")

    df["thesis"] = (
        df["thesis"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("")
    )

    df["check_size"] = clean_amount(df["check_size"])

    # Preserve whether check size was missing.
    df["check_size_imputed"] = df["check_size"].isna()

    df = fill_missing_amounts(df, "check_size")

    return df


def run_cleaning():
    startups_raw = pd.read_csv(DATA_DIR / "startups.csv")
    investors_raw = pd.read_csv(DATA_DIR / "investors.csv")

    startups = clean_startups(startups_raw)
    investors = clean_investors(investors_raw)

    startups.to_csv(
        DATA_DIR / "startups_cleaned.csv", index=False
    )

    investors.to_csv(
        DATA_DIR / "investors_cleaned.csv", index=False
    )

    print("\n===== DATA CLEANING REPORT =====")

    print(f"\nRaw startups: {len(startups_raw)}")
    print(f"Cleaned startups: {len(startups)}")
    print(
        f"Startup duplicates removed: "
        f"{len(startups_raw) - len(startups)}"
    )

    print(f"\nRaw investors: {len(investors_raw)}")
    print(f"Cleaned investors: {len(investors)}")
    print(
        f"Investor duplicates removed: "
        f"{len(investors_raw) - len(investors)}"
    )

    print(
        f"\nMissing startup amounts imputed: "
        f"{startups['ask_amount_imputed'].sum()}"
    )

    print(
        f"Missing investor check sizes imputed: "
        f"{investors['check_size_imputed'].sum()}"
    )

    print(
        f"Remaining startup null values: "
        f"{startups.isna().sum().sum()}"
    )

    print(
        f"Remaining investor null values: "
        f"{investors.isna().sum().sum()}"
    )

    print("\nCleaned datasets saved successfully!")

    return startups, investors


if __name__ == "__main__":
    run_cleaning()
