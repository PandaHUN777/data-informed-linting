"""
Generates the synthetic datasets used by the demo notebooks.

Every dataset is generated from a fixed seed, so the notebooks always analyze the same data. The data is synthetic
but shaped like the real thing; each dataset deliberately contains the characteristics that a demo is about (e.g.,
rare loan defaults, an ID column, or missing values).

Run `python make_datasets.py` from the `demos` folder, or call `ensure_datasets()` (the notebooks do this for you).
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATASET_DIR = Path(__file__).parent / "datasets"


def make_loan_population(size: int = 40_000) -> pd.DataFrame:
    """Loan applications; roughly 8% of the applicants default."""
    rng = np.random.default_rng(seed=7)
    age = rng.integers(21, 71, size)
    years_employed = np.minimum(rng.integers(0, 41, size), age - 18)
    income = np.round(rng.lognormal(mean=10.8, sigma=0.35, size=size), -3)
    loan_amount = np.round(rng.uniform(2_000, 45_000, size), -3)
    credit_score = np.clip(rng.normal(680, 60, size), 350, 850).round()
    # Defaults are driven by the loan-to-income ratio, credit score, and job stability, plus a lot of luck.
    logit = (
        -5.3 + 4.5 * (loan_amount / income) - 0.025 * (credit_score - 680) - 0.06 * years_employed + rng.normal(0, 1.2, size)
    )
    defaulted = (rng.random(size) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame(
        {
            "age": age,
            "income": income.astype(int),
            "loan_amount": loan_amount.astype(int),
            "credit_score": credit_score.astype(int),
            "years_employed": years_employed,
            "defaulted": defaulted,
        }
    )


def make_loans(population: pd.DataFrame) -> pd.DataFrame:
    """A random sample of all loan applications: defaults are rare."""
    return population.sample(n=2_500, random_state=1).reset_index(drop=True)


def make_balanced_loans(population: pd.DataFrame) -> pd.DataFrame:
    """A curated sample with as many defaulters as non-defaulters."""
    defaulters = population[population["defaulted"] == 1].sample(n=600, random_state=2)
    payers = population[population["defaulted"] == 0].sample(n=600, random_state=3)
    return pd.concat([defaulters, payers]).sample(frac=1, random_state=4).reset_index(drop=True)


def make_apartments(size: int = 1_200) -> pd.DataFrame:
    """Rental listings, scraped from a (fictional) housing website."""
    rng = np.random.default_rng(seed=11)
    listing_id = rng.choice(np.arange(100_000, 999_999), size=size, replace=False)
    size_m2 = np.clip(rng.gamma(shape=6, scale=12, size=size), 18, 180).round()
    size_sqft = (size_m2 * 10.764).round()
    rooms = np.clip(np.round(size_m2 / 28 + rng.normal(0, 0.9, size)), 1, 6)
    year_built = rng.integers(1900, 2024, size).astype(float)
    distance_km = np.round(rng.uniform(0.3, 15, size), 1)
    rent = (350 + 9 * size_m2 - 45 * distance_km + 2.5 * (year_built - 1900) + 60 * rooms + rng.normal(0, 260, size)).round()
    rent = np.clip(rent, 300, None)
    rent_band = pd.qcut(rent, q=3, labels=["low", "mid", "high"]).astype(str)
    # The construction year of some listings is unknown.
    year_built[rng.random(size) < 0.12] = np.nan
    return pd.DataFrame(
        {
            "listing_id": listing_id,
            "size_m2": size_m2.astype(int),
            "size_sqft": size_sqft.astype(int),
            "rooms": rooms.astype(int),
            "year_built": year_built,
            "distance_km": distance_km,
            "rent": rent.astype(int),
            "rent_band": rent_band,
        }
    )


def make_churn(size: int = 2_000) -> pd.DataFrame:
    """Customers of a (fictional) telecom provider, and whether they cancelled their subscription."""
    rng = np.random.default_rng(seed=13)
    tenure_months = rng.integers(1, 73, size)
    monthly_charges = np.round(rng.uniform(20, 120, size))
    support_calls = rng.poisson(2.0, size)
    data_usage_gb = np.round(rng.gamma(shape=2, scale=8, size=size))
    num_products = rng.integers(1, 6, size)
    age = rng.integers(18, 81, size)
    logit = (
        1.4
        - 0.045 * tenure_months
        + 0.018 * (monthly_charges - 70)
        + 0.35 * (support_calls - 2)
        - 0.2 * (num_products - 3)
        + rng.normal(0, 0.8, size)
    )
    churned = (rng.random(size) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "support_calls": support_calls,
            "data_usage_gb": data_usage_gb.astype(int),
            "num_products": num_products,
            "age": age,
            "churned": churned,
        }
    )


def make_sensor_readings(size: int) -> pd.DataFrame:
    """Readings of (fictional) machine sensors, and whether the machine failed within a day."""
    rng = np.random.default_rng(seed=17)
    temperature = np.round(rng.normal(70, 8, size), 1)
    vibration = np.round(rng.gamma(shape=3, scale=0.4, size=size), 2)
    pressure = np.round(rng.normal(30, 4, size), 1)
    logit = 0.08 * (temperature - 70) + 0.9 * (vibration - 1.2) - 0.05 * (pressure - 30) + rng.normal(0, 1, size)
    failed = (logit > 0).astype(int)
    return pd.DataFrame(
        {
            "temperature": temperature,
            "vibration": vibration,
            "pressure": pressure,
            "failed": failed,
        }
    )


def _datasets() -> dict:
    """Maps every dataset's file name to a function that generates it."""
    population = make_loan_population()
    return {
        "loans.csv": lambda: make_loans(population),
        "loans_balanced.csv": lambda: make_balanced_loans(population),
        "apartments.csv": make_apartments,
        "churn.csv": make_churn,
        "sensors_small.csv": lambda: make_sensor_readings(size=2_000),
        "sensors_large.csv": lambda: make_sensor_readings(size=150_000),
    }


def ensure_datasets(overwrite: bool = False) -> None:
    """Generates every dataset that does not exist yet."""
    DATASET_DIR.mkdir(exist_ok=True)
    for file_name, generate in _datasets().items():
        path = DATASET_DIR / file_name
        if path.exists() and not overwrite:
            continue
        generate().to_csv(path, index=False)


if __name__ == "__main__":
    ensure_datasets(overwrite=True)
    for csv in sorted(DATASET_DIR.glob("*.csv")):
        print(f"{csv.name}: {len(pd.read_csv(csv)):,} rows")
