"""Feature 4 (Batch 2): RFM + K-Means Customer Segmentation for InsightIQ.

Computes Recency, Frequency, and Monetary (RFM) metrics per customer in pandas,
standardizes features, selects optimal cluster count k in [3..6] via silhouette
score, labels segments (Champions, Loyal, At Risk, Lost) by RFM profile, and
produces a win-back list of top At Risk customers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px

from src.analytics import _detect_date_col, _detect_financial_cols, _find_col


def _kmeans_numpy(x_scaled: np.ndarray, k: int, seed: int = 42, n_init: int = 10, max_iter: int = 100) -> np.ndarray:
    """Pure-NumPy Lloyd's K-Means fallback when sklearn DLLs are blocked by OS policy."""
    rng = np.random.default_rng(seed)
    n_samples = len(x_scaled)
    best_inertia = float("inf")
    best_labels = np.zeros(n_samples, dtype=int)

    for _ in range(n_init):
        init_idx = rng.choice(n_samples, size=k, replace=False)
        centroids = x_scaled[init_idx].copy()
        labels = np.zeros(n_samples, dtype=int)
        for _ in range(max_iter):
            dists = np.linalg.norm(x_scaled[:, None, :] - centroids[None, :, :], axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c in range(k):
                mask = labels == c
                if np.any(mask):
                    centroids[c] = x_scaled[mask].mean(axis=0)
        inertia = float(np.sum((x_scaled - centroids[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    return best_labels


def _silhouette_numpy(x_scaled: np.ndarray, labels: np.ndarray) -> float:
    """Compute mean silhouette coefficient using Euclidean distances in NumPy."""
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return -1.0
    dist_mat = np.linalg.norm(x_scaled[:, None, :] - x_scaled[None, :, :], axis=2)
    scores: list[float] = []
    for i in range(len(x_scaled)):
        own = labels[i]
        own_mask = labels == own
        if np.sum(own_mask) <= 1:
            scores.append(0.0)
            continue
        a_i = float(np.sum(dist_mat[i, own_mask]) / (np.sum(own_mask) - 1))
        b_i = float("inf")
        for other in unique_labels:
            if other == own:
                continue
            other_mask = labels == other
            b_i = min(b_i, float(np.mean(dist_mat[i, other_mask])))
        denom = max(a_i, b_i)
        scores.append((b_i - a_i) / denom if denom > 0 else 0.0)
    return float(np.mean(scores))


def _fit_kmeans_with_silhouette(features: np.ndarray, max_k: int) -> tuple[int, float, np.ndarray]:
    """Scale features and pick k in [3..max_k] maximizing silhouette score."""
    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import StandardScaler

        scaled = StandardScaler().fit_transform(features)
        best_k = min(4, max_k)
        best_score = -1.0
        best_labels = None
        for k in range(3, max_k + 1):
            labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(scaled)
            if len(set(labels)) < 2:
                continue
            score = float(silhouette_score(scaled, labels))
            if score > best_score:
                best_score = score
                best_k = k
                best_labels = labels
        if best_labels is None:
            best_labels = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit_predict(scaled)
            best_score = 0.0
        return int(best_k), float(best_score), np.asarray(best_labels)
    except Exception:
        means = features.mean(axis=0)
        stds = np.where(features.std(axis=0) > 1e-9, features.std(axis=0), 1.0)
        scaled = (features - means) / stds
        best_k = min(4, max_k)
        best_score = -1.0
        best_labels = None
        for k in range(3, max_k + 1):
            labels = _kmeans_numpy(scaled, k=k, seed=42)
            if len(set(labels)) < 2:
                continue
            score = _silhouette_numpy(scaled, labels)
            if score > best_score:
                best_score = score
                best_k = k
                best_labels = labels
        if best_labels is None:
            best_labels = _kmeans_numpy(scaled, k=best_k, seed=42)
            best_score = 0.0
        return int(best_k), float(best_score), best_labels


def _assign_rfm_labels(cluster_stats: pd.DataFrame) -> dict[int, str]:
    """Map K-Means cluster IDs to Champions, Loyal, At Risk, and Lost by RFM profile."""
    stats_df = cluster_stats.copy()
    stats_df["score"] = (
        stats_df["Monetary"].rank(pct=True)
        + stats_df["Frequency"].rank(pct=True)
        - stats_df["Recency"].rank(pct=True)
    )
    ordered = stats_df.sort_values("score", ascending=False)["Cluster"].tolist()
    n = len(ordered)
    mapping: dict[int, str] = {}
    if n == 1:
        mapping[ordered[0]] = "Champions"
    elif n == 2:
        mapping[ordered[0]] = "Champions"
        mapping[ordered[1]] = "At Risk"
    elif n == 3:
        mapping[ordered[0]] = "Champions"
        mapping[ordered[1]] = "Loyal"
        mapping[ordered[2]] = "At Risk"
    else:
        mapping[ordered[0]] = "Champions"
        mapping[ordered[-1]] = "Lost"
        mapping[ordered[-2]] = "At Risk"
        for cid in ordered[1:-2]:
            mapping[cid] = "Loyal"
    return mapping


def segment_customers(
    df: pd.DataFrame,
    *,
    date_columns: list[str] | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Run RFM + K-Means customer segmentation with silhouette-based k selection."""
    if df.empty:
        return {
            "supported": False,
            "reason": "Dataset is empty." if lang == "en" else "Dataset khali hai.",
        }

    cust_col = _find_col(
        df,
        ("Customer_ID", "Customer ID", "Customer Name", "Customer_Name", "Customer", "Client"),
        ("customer", "client"),
    )
    date_col = _detect_date_col(df, date_columns)
    fin = _detect_financial_cols(df)
    sales_col = fin["sales"]
    order_col = _find_col(
        df,
        ("Order ID", "Transaction_ID", "Transaction ID", "Invoice ID", "Order"),
        ("order_id", "transaction_id", "invoice"),
    )

    if not cust_col or not date_col or not sales_col:
        return {
            "supported": False,
            "reason": (
                "Customer Segmentation (RFM) requires Customer, Date, and Sales/Revenue columns."
                if lang == "en"
                else "Customer Segmentation (RFM) ke liye dataset mein Customer, Date, aur Sales columns hona zaroori hai."
            ),
        }

    work = df[[c for c in {cust_col, date_col, sales_col, order_col} if c is not None]].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work[sales_col] = pd.to_numeric(work[sales_col], errors="coerce").fillna(0.0)
    work = work.dropna(subset=[cust_col, date_col])

    if work.empty or work[cust_col].nunique() < 4:
        return {
            "supported": False,
            "reason": (
                "Need at least 4 distinct customers with valid dates for RFM clustering."
                if lang == "en"
                else "RFM clustering ke liye kam az kam 4 mukhtalif customers zaroori hain."
            ),
        }

    ref_date = work[date_col].max() + pd.Timedelta(days=1)
    freq_agg = (order_col, "nunique") if order_col else (date_col, "count")
    rfm = (
        work.groupby(cust_col)
        .agg(
            Last_Purchase=(date_col, "max"),
            Frequency=freq_agg,
            Monetary=(sales_col, "sum"),
        )
        .reset_index()
    )
    rfm["Recency"] = (ref_date - rfm["Last_Purchase"]).dt.days.astype(int)
    rfm["Monetary"] = rfm["Monetary"].round(2)

    features = rfm[["Recency", "Frequency", "Monetary"]].to_numpy(dtype=float)
    n_customers = len(rfm)
    max_k = min(6, n_customers - 1)
    best_k, best_score, best_labels = _fit_kmeans_with_silhouette(features, max_k=max_k)

    rfm["Cluster"] = best_labels
    cluster_stats = (
        rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]]
        .mean()
        .reset_index()
    )
    label_map = _assign_rfm_labels(cluster_stats)
    rfm["Segment"] = rfm["Cluster"].map(label_map)

    total_rev = float(rfm["Monetary"].sum()) or 1.0
    segments_df = (
        rfm.groupby("Segment")
        .agg(
            Customers=(cust_col, "count"),
            Revenue=("Monetary", "sum"),
            Avg_Recency_Days=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean"),
        )
        .reset_index()
    )
    segments_df["Revenue_Share_Pct"] = (segments_df["Revenue"] / total_rev * 100.0).round(2)
    segments_df = segments_df.round(2).sort_values("Revenue", ascending=False).reset_index(drop=True)

    win_back_df = (
        rfm[rfm["Segment"] == "At Risk"]
        .sort_values("Monetary", ascending=False)
        .head(25)
        .drop(columns=["Cluster"])
        .reset_index(drop=True)
    )

    fig = px.scatter(
        rfm,
        x="Recency",
        y="Monetary",
        size="Frequency",
        color="Segment",
        hover_data=[cust_col, "Frequency", "Recency", "Monetary"],
        title=f"RFM Customer Segments (k={best_k}, silhouette={best_score:.2f})",
    )

    if lang == "en":
        explanation = (
            f"Segmented {n_customers:,} customers into {best_k} RFM clusters (silhouette={best_score:.2f}). "
            f"Identified {len(win_back_df)} high-priority At Risk customers for win-back campaigns."
        )
    else:
        explanation = (
            f"{n_customers:,} customers ko {best_k} RFM segments mein taqseem kiya gaya (silhouette={best_score:.2f}). "
            f"{len(win_back_df)} At Risk customers wapas lane (win-back) ke liye nishan-zad kiye gaye hain."
        )

    return {
        "supported": True,
        "customer_col": cust_col,
        "best_k": int(best_k),
        "silhouette_score": round(float(best_score), 4),
        "total_customers": int(n_customers),
        "segments_df": segments_df,
        "win_back_df": win_back_df,
        "customer_rfm_df": rfm.drop(columns=["Cluster"]),
        "figure": fig,
        "explanation": explanation,
    }
