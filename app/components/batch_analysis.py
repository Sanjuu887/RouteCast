"""Batch Risk Analysis page (Page 3).

Supports CSV upload, schema validation, missing-value handling through the
fitted preprocessing pipeline, batch scoring using the persisted model,
risk prioritization filtering/sorting, and CSV download.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from adapters.visualization.plotly_charts import risk_distribution_bar
from app.components import ui_theme
from application.batch_prediction import (
    BATCH_TEMPLATE_COLUMNS,
    build_batch_template,
    score_batch,
)
from domain.models import RiskThresholds
from domain.services import DEFAULT_RISK_THRESHOLD


def render_batch_analysis_page(
    pipeline: dict[str, Any],
    *,
    threshold: float = DEFAULT_RISK_THRESHOLD,
    risk_thresholds: RiskThresholds | None = None,
) -> None:
    """Render Page 3 — Batch Risk Analysis."""
    ui_theme.render(
        ui_theme.header(
            eyebrow="Batch Risk Analysis",
            headline="Score multiple orders from a CSV file",
            summary=(
                "Upload a CSV, validate its columns, score every order with the saved model, "
                "and download the prioritized results."
            ),
        )
    )

    sample_df = pipeline.get("sample_raw_df")
    template_df = build_batch_template()

    st.markdown("### 1. Upload a CSV file")
    c1, c2 = st.columns([1.3, 1.0], gap="large")
    with c1:
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
        use_demo = st.checkbox(
            "Preview using the bundled sample dataset (994 unique orders)",
            value=uploaded is None,
        )
    with c2:
        st.markdown(
            "Download the template to get started quickly, or upload a raw DataCo-format CSV. "
            "Post-shipment columns are ignored automatically."
        )
        st.download_button(
            "Download CSV template",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="routecast_batch_template.csv",
            mime="text/csv",
        )
        with st.expander("Technical column requirements", expanded=False):
            st.caption(
                "**Simplified template:** `" + "`, `".join(BATCH_TEMPLATE_COLUMNS) + "`\n\n"
                "**Raw DataCo format:** `Shipping Mode`, `Days for shipment (scheduled)`, "
                "`Order Region`, `Benefit per order`, `Sales per customer`, "
                "`Order Profit Per Order` (optional `Order Id`)."
            )

    input_df: pd.DataFrame | None = None
    source_label = ""
    if uploaded is not None:
        try:
            input_df = pd.read_csv(uploaded)
            source_label = f"Uploaded file: {uploaded.name}"
        except UnicodeDecodeError:
            uploaded.seek(0)
            try:
                input_df = pd.read_csv(uploaded, encoding="latin-1")
                source_label = f"Uploaded file (latin-1): {uploaded.name}"
            except Exception as exc:
                st.error(f"Could not decode CSV file: {exc}")
                return
        except Exception as exc:
            st.error(
                f"Failed to read uploaded CSV: {exc}. Ensure the file is a valid comma-separated CSV."
            )
            return
    elif use_demo and sample_df is not None and not sample_df.empty:
        input_df = sample_df.copy()
        source_label = "Sample dataset preview (data/sample/sample.csv)"

    if input_df is None:
        st.info(
            "Upload a CSV file above, or enable the sample preview checkbox to explore batch risk prioritization."
        )
        return

    with st.expander(f"Input data preview — {source_label} ({len(input_df):,} rows)", expanded=False):
        st.dataframe(input_df.head(15), width="stretch", hide_index=True)

    output = score_batch(
        input_df,
        encoder=pipeline["encoder"],
        model=pipeline["xgb_model"],
        threshold=threshold,
        risk_thresholds=risk_thresholds,
        historical_mode_rates=pipeline.get("mode_rates_train")
        or pipeline.get("full_mode_rates"),
    )
    val = output.validation

    # Validation summary
    if not val.is_valid:
        st.error("Batch validation failed. Please fix the issues below and re-upload:")
        for err in val.errors:
            st.markdown(f"- {err}")
        return

    ui_theme.render(
        ui_theme.source_note(
            f"Validated {val.row_count:,} order(s) using '{val.schema_detected}' schema · "
            f"Model: {pipeline.get('model_name', 'XGBoostPredictor')} · "
            f"Decision threshold: {threshold:.2f} (probabilities remain unchanged)."
        )
    )

    if val.warnings:
        with st.expander(f"Validation notes ({len(val.warnings)})", expanded=False):
            for w in val.warnings:
                st.markdown(f"- {w}")

    results_df = output.results_df
    if results_df.empty:
        st.warning("No records were scored.")
        return

    # KPI tiles
    total_scored = len(results_df)
    flagged = int((results_df["predicted_late"] == "Late").sum())
    cat_counts = results_df["risk_category"].value_counts().to_dict()
    high_plus_crit = int(
        cat_counts.get("High Risk", 0) + cat_counts.get("Critical Risk", 0)
    )
    investigate_n = int((results_df["needs_investigation"] == "Yes").sum())

    ui_theme.render(
        ui_theme.tiles(
            [
                ui_theme.tile("Orders Scored", f"{total_scored:,}"),
                ui_theme.tile(
                    f"Flagged Late (≥{threshold:.2f})",
                    f"{flagged:,}",
                    sub=f"{flagged / total_scored:.1%} of batch",
                    tone="caution" if flagged else "good",
                ),
                ui_theme.tile(
                    "High / Critical Risk",
                    f"{high_plus_crit:,}",
                    sub=f"{high_plus_crit / total_scored:.1%} of batch",
                    tone="problem" if high_plus_crit else "good",
                ),
                ui_theme.tile(
                    "Needs Investigation",
                    f"{investigate_n:,}",
                    sub="Flagged or disagrees ≥15pp vs mode history",
                    tone="gold",
                ),
            ],
            variant="four",
        )
    )

    # Chart + interactive filters
    chart_col, filter_col = st.columns([5, 5], gap="medium")
    with (
        chart_col,
        ui_theme.card(
            "Batch risk distribution",
            "Order counts grouped into non-overlapping probability categories.",
        ),
    ):
        st.plotly_chart(
            risk_distribution_bar(cat_counts),
            width="stretch",
            config={"displayModeBar": False},
        )

    with (
        filter_col,
        ui_theme.card(
            "Filter & sort priority queue",
            "Narrow down shipments requiring operational review.",
        ),
    ):
        f1, f2 = st.columns(2)
        all_cats = sorted(results_df["risk_category"].unique().tolist())
        sel_cats = f1.multiselect("Risk category", options=all_cats, default=all_cats)
        all_modes = sorted(results_df["shipping_mode"].unique().tolist())
        sel_modes = f2.multiselect("Shipping mode", options=all_modes, default=all_modes)

        f3, f4 = st.columns(2)
        all_regions = sorted(results_df["order_region"].unique().tolist())
        sel_regions = f3.multiselect(
            "Region (optional)", options=all_regions, default=[]
        )
        sort_col = f4.selectbox(
            "Sort by",
            options=[
                "late_probability",
                "delta_vs_mode",
                "sales_per_customer",
                "scheduled_days",
            ],
            index=0,
        )
        only_flagged = st.checkbox("Show only orders flagged Late", value=False)
        sort_asc = st.checkbox("Sort ascending", value=False)

    filtered = results_df[
        results_df["risk_category"].isin(sel_cats)
        & results_df["shipping_mode"].isin(sel_modes)
    ].copy()
    if sel_regions:
        filtered = filtered[filtered["order_region"].isin(sel_regions)]
    if only_flagged:
        filtered = filtered[filtered["predicted_late"] == "Late"]
    filtered = filtered.sort_values(by=sort_col, ascending=sort_asc, na_position="last")

    # Priority Table + Download
    with ui_theme.card(
        f"Order priority table ({len(filtered):,} of {total_scored:,} orders)",
        "Sorted queue combining model late-delivery probability, historical shipping-mode rate, and divergence flag.",
    ):
        st.dataframe(
            filtered,
            width="stretch",
            hide_index=True,
            column_config={
                "late_probability": st.column_config.ProgressColumn(
                    "Late probability",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
                "historical_mode_late_rate": st.column_config.NumberColumn(
                    "Hist. mode rate", format="%.2f"
                ),
                "delta_vs_mode": st.column_config.NumberColumn(
                    "Model - mode", format="%+.2f"
                ),
                "sales_per_customer": st.column_config.NumberColumn(
                    "Sales ($)", format="$%.2f"
                ),
            },
        )
        dl1, dl2 = st.columns([1, 2.5])
        with dl1:
            st.download_button(
                "Download scored results (CSV)",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name="routecast_batch_predictions.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )
        with dl2:
            st.caption(
                "Predictions are uncalibrated model scores for prioritization and review — not delivery guarantees."
            )
