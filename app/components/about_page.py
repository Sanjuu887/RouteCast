"""About & Model Information page — clear overview with optional technical details."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.components import ui_theme


def render_about_page(
    pipeline: dict[str, Any],
    full_metrics: dict[str, Any] | None = None,
    full_stats: dict[str, Any] | None = None,
) -> None:
    """Render About & Model Info with plain-English summary and expandable technical specs."""
    ui_theme.render(
        ui_theme.header(
            eyebrow="About & Model Info",
            headline="How RouteCast is built",
            summary=(
                "Overview of the architecture, dataset, modeling approach, and limitations. "
                "Detailed technical settings are grouped in optional sections below."
            ),
        )
    )

    st.markdown("## Architecture")
    st.markdown(
        """
RouteCast uses **Hexagonal Architecture**, which keeps core business rules
separate from machine learning libraries and the web interface:

- **`domain/`** — Pure Python order entities, risk categories, and feature extraction.
- **`adapters/`** — CSV loading, encoding, Logistic Regression, XGBoost, SHAP, MLflow, K-Means, model storage, and Plotly charts.
- **`application/`** — Training, prediction, batch CSV scoring, overview filtering, and data profiling workflows.
- **`app/`** — The 8-page Streamlit interface.
        """
    )

    st.markdown("## Technology stack")
    st.markdown(
        """
| Layer | Tools |
|---|---|
| Language & data | Python 3.12, pandas, scikit-learn, XGBoost |
| Explainability & grouping | SHAP, K-Means, PCA |
| Experiment tracking | MLflow (local SQLite) |
| Web interface & charts | Streamlit, Plotly |
| Testing & packaging | pytest, Hypothesis, mypy, Docker |
        """
    )

    st.markdown("## Dataset and data preparation")
    ds = (full_stats or {}).get("dataset", {})
    eval_s = pipeline.get("eval_summary") or {}
    st.markdown(
        f"""
RouteCast uses the public **DataCo SMART Supply Chain** dataset (2015–2018):

| Path | Contents | Status |
|---|---|---|
| `data/dashboard/order_cube.csv` | {ds.get('total_orders', 65752):,} unique orders ({ds.get('total_rows', 180519):,} order lines) | Loaded |
| `data/metrics/full_run_metrics.json` | Precomputed full-dataset temporal results and top-10 SHAP importances | Loaded |
| `reports/model_comparison.json` | Frozen comparison report (full 37-feature shipping-mode SHAP share: `72.7%`) | Loaded |
| `data/sample/sample.csv` | 1,000 PII-stripped order lines ({len(pipeline.get('orders', [])):,} unique orders) | Loaded |
| `artifacts/` | Saved sample model bundles and evaluation summary | {pipeline.get('artifact_status', 'Loaded')} |
| `data/raw/DataCoSupplyChainDataset.csv` | Full ~95 MB Kaggle CSV | Not bundled locally |

Line items sharing the same `Order Id` are merged into one order before splitting.
Post-shipment columns (`Days for shipping (real)`, `Delivery Status`, `shipping date (DateOrders)`,
and `Order Status`) are excluded so the models never see outcome clues.
        """
    )

    st.markdown("## Model training and evaluation approach")
    xgb_full = (full_metrics or {}).get("models", {}).get("XGBoost", {})
    lr_full = (full_metrics or {}).get("models", {}).get("LogisticRegression", {})
    st.markdown(
        f"""
- **Chronological evaluation:** Orders are sorted by date so models train on older orders and are tested on newer orders.
- **Validation-only threshold tuning:** The recommended cutoff is chosen on validation data only (`0.30` on the sample); the default operating threshold is `0.35`.
- **Headline precomputed full-dataset results:** Logistic Regression F1 `{lr_full.get('f1', 0.6531):.4f}`, XGBoost F1 `{xgb_full.get('f1', 0.6648):.4f}`.
- **Calibration note:** Raw full-dataset XGBoost probabilities have a Brier score of `0.2028` (moderately uncalibrated). Live scores are labeled as uncalibrated estimates.
        """
    )

    # Optional advanced technical details
    with st.expander("Advanced details: Raw feature names and encoding", expanded=False):
        st.markdown(
            """
- **Categorical (one-hot encoded):** `shipping_mode`, `order_region`
- **Numeric (standard-scaled on training data only):** `days_for_shipment_scheduled`, `order_month`, `order_day_of_week`, `benefit_per_order`, `sales_per_customer`, `order_profit_per_order`, `item_count`, `total_quantity`, `total_discount`, `avg_unit_price`
- **Excluded identifiers / high-cardinality / sparse columns:** `Order Country`, `Order City`, `Order Zipcode` (85.8% missing in sample)
- **Target column (kept separate):** `Late_delivery_risk`
- **Total encoded features (sample bundle):** `37`
            """
        )

    with st.expander("Advanced details: Model hyperparameters and training parameters", expanded=False):
        st.markdown(
            f"""
- **Logistic Regression:** `solver="lbfgs"`, `max_iter=1000`, `random_state=42`
- **XGBoost Classifier:** `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`, `scale_pos_weight=0.82`, `eval_metric="logloss"`, `random_state=42`
- **Sample 3-way temporal split:** `{eval_s.get('n_train', 646)}` train / `{eval_s.get('n_val', 149)}` validation / `{eval_s.get('n_test', 199)}` test unique orders
- **Tracking backend:** Local MLflow SQLite (`sqlite:///mlflow.db`) — no external server required to run the app
- **Optional calibration adapter:** `adapters/ml/calibration.py` (`IsotonicRegression` or Platt scaling; not wired into live serving)
            """
        )

    with st.expander("Advanced details: Technical configuration and persistence", expanded=False):
        st.markdown(
            """
- Saved bundles live under `artifacts/` as `routecast_{xgb,logreg}_{model,encoder}.joblib` plus `metadata.json` (`schema_version: "1.0"`).
- `load_model_bundle()` validates schema version and encoded feature names before serving.
- Dashboard startup loads persisted bundles directly and falls back to live sample training only if `artifacts/` is missing.
            """
        )

    st.markdown("## Limitations")
    st.markdown(
        """
RouteCast is a pre-shipment decision-support tool. It does not provide live GPS
tracking, vehicle tracking, exact delivery dates or ETAs, live courier API
integration, or guaranteed delivery outcomes.
        """
    )

    st.markdown("## Dataset")
    st.markdown("DataCo SMART Supply Chain for Big Data Analysis — Kaggle.")
