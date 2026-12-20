# Insights Summary: Titanic Data Exploration

**Data:** 891 Titanic passengers, 12 columns (public Kaggle training set). **Code:** `src/cleaning.py`, `tests/test_cleaning.py`, `notebooks/exploration.ipynb`.

## Key findings

1. **Sex and class dominate survival.** Women survived 74.2% of the time, men 18.9%. By class, survival was 63.0% in first, 47.3% in second and 24.2% in third. First- and second-class women survived more than 92% of the time; third-class men 13.5%.
2. **Family travel has a sweet spot.** Groups of two to four survived at 55% to 72%, lone travellers at 30.4%, groups of five or more at 16.1%.
3. **Age matters mostly at the extremes.** Children under 10 survived 61.3% of the time (n=62). The difference in average age between survivors (28.3) and non-survivors (30.6) is small and did not hold up after correcting for multiple tests.
4. **Fare mostly mirrors class.** Median fare was 26.00 for survivors and 10.50 for non-survivors, but fare and class are strongly linked (correlation -0.55).
5. **Engineered features add detail, not new signal.** `Title` and `HasCabin` separate passengers well but largely repeat sex, age and class.

## Choices made

| Issue | Decision | Why |
|---|---|---|
| Age missing (177, 19.9%) | Median of passengers with the same class, sex and title, plus a flag column | Tested by hiding known ages: average error fell from 11.3 years (overall median) to 10.4 (class and sex) to 8.9 (class, sex and title), and was steadier across splits |
| Embarked missing (2) | Most common port, plus a flag column | Negligible effect with two values |
| Cabin missing (687, 77.1%) | Not filled; converted to `HasCabin` | Filling would mostly be invention; the gaps depend on class |
| Fare of 0 (15 passengers) | Kept | The data does not explain it |

## Hypothesis tests (3 planned, Bonferroni level 0.0167)

| Test | Comparison | Result | Effect size | Significant |
|---|---|---|---|---|
| Chi-square | Survival vs sex | chi2 = 263.05, p = 3.71e-59 | Cramer's V = 0.54 (large) | Yes |
| Welch t-test | Age, survivors vs others | t = -2.05, p = 0.041 (Mann-Whitney p = 0.160) | Cohen's d = -0.16 (small) | No |
| Mann-Whitney U | Fare, survivors vs others | p = 4.55e-22 | Rank-biserial = 0.38 (medium) | Yes |

## Limitations

- Observational data: all findings are associations, not causes.
- Small groups (rare titles, large families) give unstable rates.
- About 20% of ages are estimates with a typical error near 9 years; age tests use observed ages only.
- Passengers are not independent (families shared tickets), so p-values are somewhat optimistic.
