from __future__ import annotations

import numpy as np
import pandas as pd


def make_customer_dataset(n_samples: int = 1800, random_state: int = 7) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(random_state)
    tenure_months = rng.integers(1, 61, size=n_samples)
    monthly_spend = rng.normal(68, 18, size=n_samples).clip(15, 130)
    active_days_30d = rng.integers(0, 31, size=n_samples)
    support_tickets_90d = rng.poisson(1.2, size=n_samples)
    plan = rng.choice(["starter", "growth", "enterprise"], size=n_samples, p=[0.50, 0.35, 0.15])

    plan_risk = np.select([plan == "starter", plan == "growth", plan == "enterprise"], [0.55, -0.10, -0.45])
    logit = (
        -0.80
        - 0.030 * tenure_months
        + 0.018 * monthly_spend
        - 0.080 * active_days_30d
        + 0.50 * support_tickets_90d
        + plan_risk
        + rng.normal(0, 0.45, n_samples)
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probability)

    features = pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_spend": monthly_spend.round(2),
            "active_days_30d": active_days_30d,
            "support_tickets_90d": support_tickets_90d,
            "plan": plan,
        }
    )
    return features, pd.Series(churn, name="churn")
