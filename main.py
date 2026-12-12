
from src.clean_data import run_cleaning
from src.matcher import run_matching


def validate_results(startups, investors, matches):
    """Validate the generated recommendations."""

    assert len(startups) == 40, "Incorrect startup count"
    assert len(investors) == 25, "Incorrect investor count"

    assert startups["startup_id"].is_unique
    assert investors["investor_id"].is_unique

    assert len(matches) == len(startups) * 3

    assert matches["match_score"].between(0, 100).all()

    assert set(matches["startup_id"]) == set(
        startups["startup_id"]
    )

    assert matches["investor_id"].isin(
        investors["investor_id"]
    ).all()

    assert not matches.duplicated(
        subset=["startup_id", "investor_id"]
    ).any()

    for startup_id, group in matches.groupby("startup_id"):
        assert len(group) == 3, (
            f"Incorrect match count for {startup_id}"
        )

        assert group["rank"].tolist() == [1, 2, 3]

        assert group["match_score"].is_monotonic_decreasing

    print("\n===== VALIDATION REPORT =====")
    print("[PASS] Correct startup and investor counts")
    print("[PASS] Unique startup and investor IDs")
    print("[PASS] Exactly 3 matches per startup")
    print("[PASS] All scores between 0 and 100")
    print("[PASS] All recommendation IDs are valid")
    print("[PASS] No duplicate recommendations")
    print("[PASS] Correct ranking and descending scores")
    print("\nAll validation checks passed!")


def main():
    print("=" * 50)
    print("STARTUP-INVESTOR MATCHING MODEL")
    print("=" * 50)

    startups, investors = run_cleaning()

    matches = run_matching()

    validate_results(startups, investors, matches)

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
