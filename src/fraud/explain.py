"""SHAP explanations for flagged transactions.

Values are contributions to the model's LOG-ODDS. Positive pushes towards fraud. V1..V28 are
anonymised principal components, so they identify influential inputs but have no business meaning.
"""
from __future__ import annotations

import pandas as pd
import shap


class Explainer:
    def __init__(self, model) -> None:
        self.explainer = shap.TreeExplainer(model)

    def top_reasons(self, row: pd.DataFrame, k: int = 5) -> list[dict]:
        values = self.explainer.shap_values(row)[0]
        ranked = sorted(zip(row.columns, row.iloc[0], values), key=lambda x: -abs(x[2]))[:k]
        return [{"feature": f, "value": round(float(v), 4), "shap": round(float(s), 4)}
                for f, v, s in ranked]
