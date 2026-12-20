# Titanic Data Exploration

A reproducible exploratory data analysis of the Titanic passenger dataset in Python. The project covers data documentation, missing-value treatment, feature engineering, visualization and statistical hypothesis testing, with the cleaning logic packaged as tested, reusable functions.

**Status:** complete.

## Objectives

1. Document every column and every missing-value pattern in the dataset.
2. Treat missing values with justified strategies and show their effect on summary statistics.
3. Engineer at least four new features and test their usefulness.
4. Produce eight well-labelled charts, each with a written interpretation.
5. Run three hypothesis tests with assumption checks, effect sizes and p-values.
6. Package the cleaning steps as reusable functions with unit tests, so the notebook reruns end to end without manual edits.

## Dataset

The dataset contains 891 passengers and 12 columns. It is the public Titanic training set originally distributed through the Kaggle Titanic competition. This project uses a copy hosted in the [datasciencedojo/datasets](https://github.com/datasciencedojo/datasets) repository, stored at `data/titanic.csv`.

### Data dictionary

| Column | Description | Missing values |
|---|---|---|
| PassengerId | Unique row identifier | 0 |
| Survived | Survival outcome: 0 = No, 1 = Yes | 0 |
| Pclass | Ticket class: 1 = first, 2 = second, 3 = third | 0 |
| Name | Passenger name, including title | 0 |
| Sex | Passenger sex (male or female) | 0 |
| Age | Age in years | 177 |
| SibSp | Number of siblings or spouses aboard | 0 |
| Parch | Number of parents or children aboard | 0 |
| Ticket | Ticket number | 0 |
| Fare | Ticket price | 0 |
| Cabin | Cabin number | 687 |
| Embarked | Port of embarkation: C = Cherbourg, Q = Queenstown, S = Southampton | 2 |

## Project structure

```
titanic-data-exploration/
|-- README.md
|-- requirements.txt
|-- pytest.ini
|-- data/
|   `-- titanic.csv
|-- notebooks/
|   `-- exploration.ipynb
|-- src/
|   |-- __init__.py
|   `-- cleaning.py
|-- tests/
|   `-- test_cleaning.py
|-- reports/
|   |-- exploration.html
|   |-- insights_summary.md
|   |-- description.txt
|   `-- report.docx
`-- figures/
    `-- 01 to 08 chart images (png)
```

| Path | Purpose |
|---|---|
| `notebooks/exploration.ipynb` | Main analysis: documentation, cleaning, features, charts and tests |
| `src/cleaning.py` | Reusable cleaning and feature functions used by the notebook |
| `tests/test_cleaning.py` | 23 unit tests for the functions in `src/cleaning.py` |
| `reports/exploration.html` | Exported HTML copy of the executed notebook |
| `reports/insights_summary.md` | One-page summary of findings, choices and limitations |
| `reports/report.docx` | Word report with all charts and results |
| `reports/description.txt` | Short written description of the project |
| `figures/` | Saved chart images |

## Setup

Requirements: Python 3.10 or newer and Git.

```powershell
git clone https://github.com/Gout-ham24/titanic-data-exploration.git
cd titanic-data-exploration
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate` instead.

## Usage

Open the notebook in VS Code or Jupyter and select the `.venv` interpreter, then use Restart and Run All:

```powershell
jupyter notebook notebooks/exploration.ipynb
```

Run the unit tests from the project root:

```powershell
pytest
```

Re-run the notebook from the command line and export it to HTML:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/exploration.ipynb
jupyter nbconvert --to html notebooks/exploration.ipynb --output-dir reports --output exploration
```

## Methodology

- **Missing values:** Age is imputed with the group-wise median (grouped by ticket class, sex and title), with indicator columns recording which values were imputed. The grouping was chosen by hiding known ages and measuring how well each option predicts them. Summary statistics are compared before and after imputation to quantify the effect.
- **Feature engineering:** five features are derived from existing columns (title, family size, alone flag, fare per person and cabin flag) and tested with correlation and group comparisons.
- **Visualization:** charts use pandas, Matplotlib and Seaborn, with labelled axes, titles and a written interpretation for each.
- **Hypothesis testing:** three tests are planned in advance, with a Bonferroni-corrected threshold of 0.0167. The choice between parametric and non-parametric tests is made after checking test assumptions. Every result reports an effect size alongside the p-value.
- **Reproducibility:** cleaning logic lives in `src/cleaning.py` and is covered by unit tests, so the notebook runs from top to bottom without manual edits. Random choices use a fixed seed (42).

## Results

Full detail is in `reports/insights_summary.md`, the executed notebook and `reports/report.docx`.

- Sex and class dominate survival: women survived 74.2% of the time and men 18.9%. Survival fell from 63.0% in first class to 47.3% in second and 24.2% in third.
- Groups of two to four travelled with 55% to 72% survival, lone travellers 30.4% and groups of five or more 16.1%.
- Children under 10 survived 61.3% of the time, but the average age gap between survivors and non-survivors is small and was not significant after correcting for three tests.
- Grouping the age imputation by class, sex and title cut the average error on held-out ages from 11.3 years (overall median) and 10.4 years (class and sex) to 8.9 years.

| Test | Comparison | Result | Effect size | Significant at 0.0167 |
|---|---|---|---|---|
| Chi-square | Survival vs sex | p = 3.71e-59 | Cramer's V = 0.54 (large) | Yes |
| Welch t-test | Age, survivors vs others | p = 0.041 | Cohen's d = -0.16 (small) | No |
| Mann-Whitney U | Fare, survivors vs others | p = 4.55e-22 | Rank-biserial = 0.38 (medium) | Yes |

## Limitations

- The data describes the passengers in this file, not an experiment. Associations found here must not be read as causes.
- The dataset is a single historical sample of 891 passengers, so small subgroups produce unstable estimates. Group sizes are reported alongside every comparison.
- Imputation fills gaps with plausible values and cannot recover the true ages. Its effect is measured, not assumed to be harmless.
- Cabin is missing for most passengers, so it is used only for coarse features.
- Passengers are not independent observations, because families shared tickets, so p-values are somewhat optimistic.

## Author

Goutham
