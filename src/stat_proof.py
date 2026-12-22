"""Feature 5: Statistical Proof module for InsightIQ.

Runs rigorous hypothesis tests (Welch's t-test, one-way ANOVA, or Chi-square)
using scipy.stats to verify whether observed differences between groups are
statistically real or just random noise, returning p-value, effect size, and a
plain-language verdict in English or Roman Urdu.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
from scipy import stats


def _interpret_effect(effect_name: str, val: float) -> str:
    """Classify effect size magnitude using standard Cohen / Eta-squared thresholds."""
    if effect_name == "Cohen's d":
        av = abs(val)
        return "large" if av >= 0.8 else ("medium" if av >= 0.5 else "small")
    if effect_name == "Eta-squared":
        return "large" if val >= 0.14 else ("medium" if val >= 0.06 else "small")
    # Cramér's V
    return "large" if val >= 0.5 else ("medium" if val >= 0.3 else "small")


def run_statistical_proof(
    df: pd.DataFrame,
    *,
    group_col: str,
    target_col: str,
    alpha: float = 0.05,
    lang: str = "en",
) -> dict[str, Any]:
    """Run t-test, ANOVA, or Chi-square comparing `target_col` across `group_col`."""
    if df.empty or group_col not in df.columns or target_col not in df.columns:
        return {
            "supported": False,
            "reason": (
                "Selected group or target column was not found in the dataset."
                if lang == "en"
                else "Chuna gaya group ya target column dataset mein nahi mila."
            ),
        }

    if group_col == target_col:
        return {
            "supported": False,
            "reason": (
                "Group column and target column must be different."
                if lang == "en"
                else "Group aur target column alag alag hone chahiye."
            ),
        }

    work = df[[group_col, target_col]].dropna().copy()
    work[group_col] = work[group_col].astype(str).str.strip()
    groups_unique = work[group_col].nunique()
    if groups_unique < 2:
        return {
            "supported": False,
            "reason": (
                f"Need at least 2 distinct groups in '{group_col}' to compare."
                if lang == "en"
                else f"'{group_col}' mein kam az kam 2 mukhtalif groups hone chahiye."
            ),
        }

    is_numeric_target = pd.api.types.is_numeric_dtype(df[target_col])

    # Numeric target -> Welch's t-test (2 groups) or One-Way ANOVA (3+ groups)
    if is_numeric_target:
        work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
        work = work.dropna(subset=[target_col])

        # Keep top 8 groups by count so noisy 1-row categories don't distort ANOVA
        top_groups = work[group_col].value_counts().head(8).index.tolist()
        work = work[work[group_col].isin(top_groups)]

        samples = [
            grp[target_col].to_numpy(dtype=float)
            for _, grp in work.groupby(group_col)
            if len(grp) >= 2
        ]
        if len(samples) < 2:
            return {
                "supported": False,
                "reason": (
                    "Each compared group needs at least 2 observations."
                    if lang == "en"
                    else "Har group mein kam az kam 2 observations honi chahiye."
                ),
            }

        summary_df = (
            work.groupby(group_col)[target_col]
            .agg(Count="count", Mean="mean", Std="std", Median="median")
            .round(3)
            .sort_values("Mean", ascending=False)
            .reset_index()
        )

        if len(samples) == 2:
            test_name = "Welch's t-test"
            stat, p_val = stats.ttest_ind(samples[0], samples[1], equal_var=False)
            n1, n2 = len(samples[0]), len(samples[1])
            s1, s2 = float(np.var(samples[0], ddof=1)), float(np.var(samples[1], ddof=1))
            pooled = math.sqrt(max(((n1 - 1) * s1 + (n2 - 1) * s2) / max(n1 + n2 - 2, 1), 1e-12))
            effect_val = float((np.mean(samples[0]) - np.mean(samples[1])) / pooled)
            effect_name = "Cohen's d"
        else:
            test_name = "One-way ANOVA"
            stat, p_val = stats.f_oneway(*samples)
            all_vals = np.concatenate(samples)
            grand_mean = float(np.mean(all_vals))
            ss_between = sum(len(s) * ((float(np.mean(s)) - grand_mean) ** 2) for s in samples)
            ss_total = float(np.sum((all_vals - grand_mean) ** 2))
            effect_val = float(ss_between / ss_total) if ss_total > 0 else 0.0
            effect_name = "Eta-squared"

        fig = px.box(
            work,
            x=group_col,
            y=target_col,
            color=group_col,
            title=f"{target_col} by {group_col} ({test_name})",
        )
    else:
        # Categorical target -> Chi-square test of independence
        test_name = "Chi-square test"
        top_g = work[group_col].value_counts().head(8).index
        top_t = work[target_col].astype(str).value_counts().head(8).index
        sub = work[work[group_col].isin(top_g) & work[target_col].astype(str).isin(top_t)]
        ct = pd.crosstab(sub[group_col], sub[target_col].astype(str))
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            return {
                "supported": False,
                "reason": "Need at least 2x2 categories for Chi-square test.",
            }
        stat, p_val, _, _ = stats.chi2_contingency(ct)
        n_total = float(ct.to_numpy().sum())
        min_dim = max(min(ct.shape[0] - 1, ct.shape[1] - 1), 1)
        effect_val = math.sqrt(float(stat) / (n_total * min_dim)) if n_total > 0 else 0.0
        effect_name = "Cramér's V"
        summary_df = ct.reset_index()
        fig = px.bar(
            sub.groupby([group_col, target_col]).size().reset_index(name="Count"),
            x=group_col,
            y="Count",
            color=target_col,
            barmode="group",
            title=f"{group_col} vs {target_col} ({test_name})",
        )

    p_val_f = float(p_val) if not math.isnan(float(p_val)) else 1.0
    stat_f = float(stat) if not math.isnan(float(stat)) else 0.0
    effect_f = round(float(effect_val), 4)
    is_real = p_val_f < alpha
    magnitude = _interpret_effect(effect_name, effect_f)

    if is_real:
        verdict = (
            f"This difference is real, not luck (p = {p_val_f:.4g} < {alpha}, {effect_name} = {effect_f:.3f} [{magnitude} effect])."
            if lang == "en"
            else f"Yeh farq asli hai, sirf ittefaq nahi (p = {p_val_f:.4g} < {alpha}, {effect_name} = {effect_f:.3f} [{magnitude} asar])."
        )
    else:
        verdict = (
            f"No statistically proven difference — this gap could be random chance (p = {p_val_f:.4g} >= {alpha})."
            if lang == "en"
            else f"Yeh farq statistically sabit nahi hua — yeh sirf ittefaq ho sakta hai (p = {p_val_f:.4g} >= {alpha})."
        )

    return {
        "supported": True,
        "test_name": test_name,
        "group_col": group_col,
        "target_col": target_col,
        "statistic": round(stat_f, 4),
        "p_value": round(p_val_f, 6),
        "alpha": alpha,
        "is_significant": is_real,
        "effect_size_name": effect_name,
        "effect_size": effect_f,
        "effect_magnitude": magnitude,
        "verdict": verdict,
        "summary_df": summary_df,
        "figure": fig,
    }
