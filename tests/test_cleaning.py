"""Unit tests for src/cleaning.py.

Small hand-made DataFrames check each function in isolation. A few
checks at the end run the full pipeline on the real dataset and are
skipped if the CSV is not present.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import cleaning

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "titanic.csv"
needs_data = pytest.mark.skipif(not DATA_PATH.exists(), reason="dataset not found")


@pytest.fixture
def sample():
    """Eight passengers with known gaps in Age, Embarked and Cabin."""
    return pd.DataFrame({
        "PassengerId": range(1, 9),
        "Survived": [0, 1, 1, 0, 1, 0, 0, 1],
        "Pclass": [3, 1, 3, 3, 1, 3, 2, 2],
        "Name": [
            "Braund, Mr. Owen Harris",
            "Cumings, Mrs. John Bradley (Florence Briggs Thayer)",
            "Heikkinen, Miss. Laina",
            "Palsson, Master. Gosta Leonard",
            "Futrelle, Mrs. Jacques Heath (Lily May Peel)",
            "Moran, Mr. James",
            "Rothes, the Countess. of (Lucy Noel Martha Dyer-Edwards)",
            "Dupont, Mlle. Anna",
        ],
        "Sex": ["male", "female", "female", "male", "female", "male", "female", "female"],
        "Age": [22.0, 38.0, 26.0, 2.0, np.nan, np.nan, 33.0, np.nan],
        "SibSp": [1, 1, 0, 3, 1, 0, 0, 0],
        "Parch": [0, 0, 0, 1, 0, 0, 0, 0],
        "Ticket": list("abcdefgh"),
        "Fare": [7.25, 71.28, 7.92, 21.07, 53.10, 8.46, 86.50, 13.00],
        "Cabin": [None, "C85", None, None, "C123", None, "B77", None],
        "Embarked": ["S", "C", "S", "S", None, "Q", "S", "S"],
    })


def test_load_data_rejects_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"PassengerId": [1], "Survived": [0]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="Missing expected columns"):
        cleaning.load_data(bad)


def test_missing_summary_counts_and_order(sample):
    summary = cleaning.missing_summary(sample)
    assert summary.loc["Cabin", "missing"] == 5
    assert summary.loc["Age", "missing"] == 3
    assert summary.loc["Embarked", "missing"] == 1
    assert summary.loc["Cabin", "percent"] == 62.5
    # Largest count comes first.
    assert summary.index[0] == "Cabin"


@pytest.mark.parametrize("name, expected", [
    ("Braund, Mr. Owen Harris", "Mr"),
    ("Cumings, Mrs. John Bradley (Florence Briggs Thayer)", "Mrs"),
    ("Heikkinen, Miss. Laina", "Miss"),
    ("Palsson, Master. Gosta Leonard", "Master"),
    ("Simonius-Blumer, Col. Alfons", "Rare"),
    ("Rothes, the Countess. of (Lucy Noel Martha Dyer-Edwards)", "Rare"),
    ("Dupont, Mlle. Anna", "Miss"),
    ("Peuchen, Ms. Someone", "Miss"),
    ("Spencer, Mme. Someone", "Mrs"),
])
def test_extract_title(name, expected):
    assert cleaning.extract_title(pd.Series([name])).iloc[0] == expected


def test_extract_title_without_title_becomes_rare():
    assert cleaning.extract_title(pd.Series(["no title here"])).iloc[0] == "Rare"


def test_add_missing_flags(sample):
    flagged = cleaning.add_missing_flags(sample)
    assert flagged["Age_missing"].sum() == 3
    assert flagged["Embarked_missing"].sum() == 1
    assert set(flagged["Age_missing"].unique()) <= {0, 1}


def test_add_features_values(sample):
    out = cleaning.add_features(sample)
    # Passenger 4 travels with 3 siblings and 1 parent: family of 5.
    assert out.loc[3, "FamilySize"] == 5
    assert out.loc[3, "IsAlone"] == 0
    assert out.loc[5, "IsAlone"] == 1
    assert out.loc[3, "FarePerPerson"] == pytest.approx(21.07 / 5)
    assert out.loc[1, "HasCabin"] == 1
    assert out.loc[0, "HasCabin"] == 0
    assert out.loc[0, "Title"] == "Mr"


def test_impute_age_uses_group_median(sample):
    out = cleaning.impute_age(cleaning.add_features(sample))
    # Passenger 5 is a first-class Mrs. The only known first-class Mrs is
    # passenger 2 (age 38), so that is the group median.
    assert out.loc[4, "Age"] == 38.0


def test_impute_age_keeps_known_ages_and_fills_all(sample):
    featured = cleaning.add_features(sample)
    out = cleaning.impute_age(featured)
    known = featured["Age"].notna()
    assert out["Age"].isna().sum() == 0
    assert (out.loc[known, "Age"] == featured.loc[known, "Age"]).all()


def test_impute_age_falls_back_when_group_has_no_ages():
    df = pd.DataFrame({
        "Pclass": [1, 1, 3],
        "Sex": ["male", "male", "female"],
        "Title": ["Mr", "Mr", "Rare"],
        "Age": [40.0, np.nan, np.nan],
    })
    out = cleaning.impute_age(df)
    # The third-class female has no group at all, so the overall median is used.
    assert out["Age"].tolist() == [40.0, 40.0, 40.0]


def test_impute_embarked_uses_most_common_port(sample):
    out = cleaning.impute_embarked(sample)
    assert out["Embarked"].isna().sum() == 0
    assert out.loc[4, "Embarked"] == "S"


def test_clean_titanic_does_not_modify_input(sample):
    before = sample.copy()
    cleaning.clean_titanic(sample)
    pd.testing.assert_frame_equal(sample, before)


def test_clean_titanic_output(sample):
    out = cleaning.clean_titanic(sample)
    assert out[["Age", "Embarked"]].isna().sum().sum() == 0
    # Flags still record where values were missing before imputation.
    assert out["Age_missing"].sum() == 3
    assert out["Embarked_missing"].sum() == 1
    for col in ["Title", "FamilySize", "IsAlone", "FarePerPerson", "HasCabin"]:
        assert col in out.columns
    assert len(out) == len(sample)


def test_before_after_summary_shape(sample):
    after = cleaning.clean_titanic(sample)
    summary = cleaning.before_after_summary(sample, after)
    assert list(summary.columns) == ["before", "after"]
    assert summary.loc["count", "before"] == 5
    assert summary.loc["count", "after"] == 8


@needs_data
def test_real_data_is_loaded_and_cleaned():
    raw = cleaning.load_data(DATA_PATH)
    assert raw.shape == (891, 12)
    clean = cleaning.clean_titanic(raw)
    assert clean.shape == (891, 19)
    assert clean["Age"].isna().sum() == 0
    assert clean["Age_missing"].sum() == 177
    assert clean["Embarked_missing"].sum() == 2
    assert (clean["FamilySize"] >= 1).all()
    assert clean["Age"].between(0, 100).all()


@needs_data
def test_age_strategy_comparison_is_reproducible_and_ranked():
    featured = cleaning.add_features(cleaning.load_data(DATA_PATH))
    first = cleaning.compare_age_strategies(featured, n_repeats=30)
    second = cleaning.compare_age_strategies(featured, n_repeats=30)
    pd.testing.assert_frame_equal(first, second)
    errors = first.set_index("strategy")["mean_mae"]
    # More specific groups should predict held-out ages better.
    assert errors["Class + Sex + Title"] < errors["Class + Sex"] < errors["Overall median"]
