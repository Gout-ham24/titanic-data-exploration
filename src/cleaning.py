"""Cleaning and feature functions for the Titanic dataset.

Every function takes a DataFrame and returns a new one, so the raw data
loaded in the notebook is never modified in place.
"""

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = [
    "PassengerId", "Survived", "Pclass", "Name", "Sex", "Age",
    "SibSp", "Parch", "Ticket", "Fare", "Cabin", "Embarked",
]

# Titles frequent enough to keep as their own group. Everything else
# (Dr, Rev, Col, Lady, ...) is pooled into "Rare" so no group is tiny.
COMMON_TITLES = ["Mr", "Mrs", "Miss", "Master"]

# Different spellings of a common title.
TITLE_ALIASES = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}

# Age is imputed from the median of passengers who share these traits.
AGE_GROUP_KEYS = ["Pclass", "Sex", "Title"]


def load_data(path):
    """Read the CSV and check that every expected column is present."""
    df = pd.read_csv(path)
    absent = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if absent:
        raise ValueError(f"Missing expected columns: {absent}")
    return df


def missing_summary(df):
    """Count and percentage of missing values per column, largest first."""
    counts = df.isna().sum()
    summary = pd.DataFrame({
        "missing": counts,
        "percent": (counts / len(df) * 100).round(1),
    })
    return summary.sort_values("missing", ascending=False)


def extract_title(names):
    """Pull the title (Mr, Mrs, ...) out of names like 'Braund, Mr. Owen'."""
    raw = names.str.extract(r",\s*[^.]*?([A-Za-z]+)\.", expand=False)
    raw = raw.replace(TITLE_ALIASES)
    return raw.where(raw.isin(COMMON_TITLES), "Rare")


def add_missing_flags(df, columns=("Age", "Embarked")):
    """Add a 0/1 column per input recording which values were missing.

    Run this before imputing, otherwise the gaps are already filled and
    the flag would always be 0.
    """
    out = df.copy()
    for col in columns:
        out[f"{col}_missing"] = out[col].isna().astype(int)
    return out


def add_features(df):
    """Add five engineered features derived from existing columns."""
    out = df.copy()
    out["Title"] = extract_title(out["Name"])
    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1  # +1 counts the passenger
    out["IsAlone"] = (out["FamilySize"] == 1).astype(int)
    out["FarePerPerson"] = out["Fare"] / out["FamilySize"]
    out["HasCabin"] = out["Cabin"].notna().astype(int)
    return out


def _fill_by_group_median(df, column, key_levels):
    """Fill gaps with a group median, trying finer groups before coarser ones.

    key_levels is a list of key lists, ordered from finest to coarsest.
    Medians come from the observed values only, and the overall median is
    the last resort if a passenger belongs to no usable group.
    """
    filled = df[column].copy()
    for keys in key_levels:
        group_median = df.groupby(keys)[column].transform("median")
        filled = filled.fillna(group_median)
    return filled.fillna(df[column].median())


def impute_age(df, keys=None):
    """Fill missing ages with the median age of similar passengers.

    Needs the Title column, so call add_features first.
    """
    keys = list(keys) if keys else AGE_GROUP_KEYS
    out = df.copy()
    # Fall back to class and sex if a finer group has no known ages.
    levels = [keys, ["Pclass", "Sex"]]
    out["Age"] = _fill_by_group_median(out, "Age", levels)
    return out


def impute_embarked(df):
    """Fill the few missing ports with the most common one."""
    out = df.copy()
    out["Embarked"] = out["Embarked"].fillna(out["Embarked"].mode().iloc[0])
    return out


def clean_titanic(df):
    """Run the full pipeline. The order matters.

    1. Flag the gaps while they still exist.
    2. Build features, because age imputation uses Title.
    3. Fill Age and Embarked.
    """
    out = add_missing_flags(df)
    out = add_features(out)
    out = impute_age(out)
    out = impute_embarked(out)
    return out


def before_after_summary(before, after, column="Age"):
    """Side-by-side summary statistics to show what imputation changed."""
    stats = pd.DataFrame({
        "before": before[column].describe(),
        "after": after[column].describe(),
    })
    return stats.round(2)


def _predict_age(train, test, keys):
    """Predict ages for test rows using medians learned from train rows."""
    overall = train["Age"].median()
    if not keys:
        return np.full(len(test), overall)
    medians = train.groupby(keys)["Age"].median().rename("median_age")
    merged = test[keys].merge(medians, left_on=keys, right_index=True, how="left")
    return merged["median_age"].fillna(overall).to_numpy()


def compare_age_strategies(df, n_repeats=200, test_fraction=0.2, seed=42):
    """Check how well each grouping predicts ages that are actually known.

    Known ages are repeatedly split into a fitting part and a held-out part.
    Medians are learned from the fitting part only, then used to predict the
    held-out ages. Because the true answers are known, the mean absolute
    error (MAE) shows which grouping is least biased, and its spread across
    repeats shows how stable (low variance) the estimate is.

    Pass data that still has its original gaps (after add_features, before
    impute_age). Imputed ages are not real observations and must not be
    used as the answers.
    """
    known = df[df["Age"].notna()].reset_index(drop=True)
    strategies = {
        "Overall median": [],
        "Class + Sex": ["Pclass", "Sex"],
        "Class + Sex + Title": ["Pclass", "Sex", "Title"],
    }
    rng = np.random.default_rng(seed)
    errors = {name: [] for name in strategies}

    for _ in range(n_repeats):
        order = rng.permutation(len(known))
        cut = int(len(known) * (1 - test_fraction))
        train = known.iloc[order[:cut]]
        test = known.iloc[order[cut:]]
        for name, keys in strategies.items():
            predicted = _predict_age(train, test, keys)
            errors[name].append(np.abs(test["Age"].to_numpy() - predicted).mean())

    return pd.DataFrame({
        "strategy": list(errors),
        "mean_mae": [np.mean(v) for v in errors.values()],
        "std_mae": [np.std(v) for v in errors.values()],
    }).round(3)
