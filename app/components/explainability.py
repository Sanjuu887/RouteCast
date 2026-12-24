"""Explainability page (Page 5) — Global, Local, and Feature Impact SHAP views."""

from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from adapters.visualization.labels import feature_label
from adapters.visualization.plotly_charts import (
    shap_dependence_scatter,
    shap_importance_bar,
    shap_summary_beeswarm,
    shap_waterfall,
)
from app.components import ui_theme


def _full_vector_mode_share(
    pipeline: dict[str, Any],
    importances: dict[str, float],
    showing_full: bool,
) -> tuple[float, float, str]:
    """Return (shipping_mode_share, top10_share, explanation_note).

    Reconciles the exact difference between the full 37-feature vector share
    reported in reports/model_comparison.json (0.7272) and the top-10 subset
    saved inside data/metrics/full_run_metrics.json (1.2570 / 1.4837 = 0.8472).
    """
    sorted_top10 = dict(
        sorted(importances.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
    )
    t10_total = sum(abs(v) for v in sorted_top10.values()) or 1.0
    t10_mode = sum(
        abs(v) for k, v in sorted_top10.items() if k.startswith("shipping_mode_")
    )
    top10_share = t10_mode / t10_total

    if showing_full:
        report = pipeline.get("model_report") or {}
        xgb_rep = report.get("models", {}).get("xgboost_default_temporal", {})
        reported_full = xgb_rep.get("shipping_mode_share_of_mean_abs_shap")
        if isinstance(reported_full, (int, float)):
            note = (
                f"Share across all 37 encoded features is {reported_full:.1%} (~73%), "
                "matching Model Performance and reports/model_comparison.json. "
                f"(Among only the top 10 saved features in full_run_metrics.json, "
                f"shipping mode accounts for {top10_share:.1%}.)"
            )
            return float(reported_full), top10_share, note
        note = (
            "Computed from the top 10 saved features in full_run_metrics.json "
            "(the remaining 27 features are not stored in that JSON file)."
        )
        return top10_share, top10_share, note

    # Sample dataset: evaluation_summary stores all 37 features
    all_total = sum(abs(v) for v in importances.values()) or 1.0
    all_mode = sum(
        abs(v) for k, v in importances.items() if k.startswith("shipping_mode_")
    )
    sample_share = all_mode / all_total
    note = (
        f"Computed across all {len(importances)} encoded features on the sample dataset "
        "(646 training orders). With fewer training rows, XGBoost splits more often on "
        "numeric fields than it does on the full 52,601-order training set."
    )
    return sample_share, top10_share, note


def render_explainability_page(
    pipeline: dict[str, Any],
    full_metrics: dict[str, Any] | None = None,
    use_full: bool = True,
) -> None:
    """Render Page 5 — Global, Local, and Feature Impact SHAP views."""
    ui_theme.render(
        ui_theme.header(
            eyebrow="Explainability",
            headline="Why did the model produce these predictions?",
            summary=(
                "Overall feature importance, single-order explanations, and how individual "
                "values influence the score. Positive pushes toward Late; negative toward On-Time. "
                "Explanations reflect model behavior, not proven causation."
            ),
        )
    )

    view_a, view_b, view_c = st.tabs(
        ["Global Importance", "Single Order Explanation", "Feature Impact"]
    )

    # --- A. Global explainability ---
    with view_a:
        showing_full = bool(
            use_full and full_metrics and "XGBoost" in full_metrics.get("models", {})
        )
        if showing_full and full_metrics:
            importances = full_metrics["models"]["XGBoost"]["feature_importances"]
            source_msg = (
                "Bar chart shows the top 10 precomputed full-dataset SHAP features (13,151 test orders). "
                "The beeswarm plot on the right uses live SHAP values computed on the 994 unique sample orders."
            )
        else:
            importances = pipeline["xgb_result"].feature_importances
            source_msg = (
                "Showing live SHAP feature importances from the sample dataset "
                "(199 held-out test orders from 994 unique sample orders)."
            )

        ui_theme.render(ui_theme.source_note(source_msg, warn=not showing_full))

        mode_share, top10_share, share_note = _full_vector_mode_share(
            pipeline, importances, showing_full
        )
        top_name = max(importances.items(), key=lambda kv: abs(kv[1]))[0]

        ui_theme.render(
            ui_theme.tiles(
                [
                    ui_theme.tile("Top Feature", feature_label(top_name), tone="neutral"),
                    ui_theme.tile(
                        "Shipping Mode Share (All 37 Features)",
                        f"{mode_share:.1%}",
                        sub=(
                            f"top-10 subset: {top10_share:.1%}"
                            if showing_full
                            else f"all {len(importances)} features"
                        ),
                        tone="gold",
                        tip=share_note,
                    ),
                    ui_theme.tile(
                        "Other Features Share",
                        f"{1 - mode_share:.1%}",
                        sub="schedule, price, region, timing",
                    ),
                ],
                variant="small",
            )
        )
        st.caption(share_note)

        left, right = st.columns(2, gap="medium")
        with (
            left,
            ui_theme.card(
                "Global feature ranking (mean |SHAP|)",
                "Longer bars mean a larger average effect on the model's score.",
            ),
        ):
            st.plotly_chart(
                shap_importance_bar(importances, top_n=14),
                width="stretch",
                config={"displayModeBar": False},
            )

        with (
            right,
            ui_theme.card(
                "Distribution across sample orders (beeswarm)",
                "Each dot is one sample order. Teal means a low feature value; red means high.",
            ),
        ):
            st.plotly_chart(
                shap_summary_beeswarm(
                    pipeline["xgb_shap_values"],
                    pipeline["X_full_encoded"].values,
                    pipeline["feature_names"],
                    top_n=12,
                ),
                width="stretch",
                config={"displayModeBar": False},
            )

    # --- B. Local explainability ---
    with view_b:
        orders = pipeline["orders"]
        X_full = pipeline["X_full_encoded"]
        explainer = pipeline["xgb_explainer"]
        model = pipeline["xgb_model"]

        probs = np.asarray(model.predict_proba(X_full.values), dtype=float)
        options = list(range(len(orders)))

        def _fmt_order(idx: int) -> str:
            o = orders[idx]
            return (
                f"Order #{o.order_id} | {o.shipping_mode} | {o.order_region} | "
                f"score {probs[idx]:.1%}"
            )

        sel_idx = st.selectbox(
            "Choose a sample order to explain",
            options=options,
            index=0,
            format_func=_fmt_order,
        )

        local = explainer.explain_local(X_full.values, index=sel_idx)
        pred_prob = float(probs[sel_idx])
        log_odds_sum = local.expected_value + sum(local.shap_values.values())
        order_obj = orders[sel_idx]
        pos_contrib = sum(v for v in local.shap_values.values() if v > 0)
        neg_contrib = sum(v for v in local.shap_values.values() if v < 0)

        ui_theme.render(
            ui_theme.tiles(
                [
                    ui_theme.tile(
                        "Predicted Probability",
                        f"{pred_prob:.1%}",
                        tone=ui_theme.tone_for_probability(pred_prob),
                    ),
                    ui_theme.tile(
                        "Base Value",
                        f"{local.expected_value:+.3f}",
                        sub="avg model log-odds",
                        tip="Starting prediction before looking at this order's features.",
                    ),
                    ui_theme.tile(
                        "Pushes Toward Late",
                        f"{pos_contrib:+.3f}",
                        tone="problem",
                        sub="sum of positive SHAP",
                    ),
                    ui_theme.tile(
                        "Pushes Toward On-Time",
                        f"{neg_contrib:+.3f}",
                        tone="neutral",
                        sub="sum of negative SHAP",
                    ),
                    ui_theme.tile(
                        "Final Output",
                        f"{log_odds_sum:+.3f}",
                        tone="gold",
                        sub=f"actual: {'Late' if order_obj.late_delivery_risk == 1 else 'On-Time'}",
                    ),
                ],
                variant="five",
            )
        )

        with ui_theme.card(
            f"Waterfall — Order #{order_obj.order_id} ({order_obj.shipping_mode})",
            "Read top to bottom: start at the base value, add each feature's push, and land on the final log-odds output.",
        ):
            st.plotly_chart(
                shap_waterfall(local.shap_values, local.expected_value, top_n=10),
                width="stretch",
                config={"displayModeBar": False},
            )

        sorted_items = sorted(
            local.shap_values.items(), key=lambda kv: abs(kv[1]), reverse=True
        )
        pos_col, neg_col = st.columns(2, gap="medium")
        with pos_col, ui_theme.card("Features pushing toward Late"):
            pos = [(k, v) for k, v in sorted_items if v > 0][:5]
            if pos:
                for k, v in pos:
                    st.markdown(f"- **{feature_label(k)}**: `{v:+.4f}`")
            else:
                st.caption("No features pushed this prediction toward Late.")
        with neg_col, ui_theme.card("Features pushing toward On-Time"):
            neg = [(k, v) for k, v in sorted_items if v < 0][:5]
            if neg:
                for k, v in neg:
                    st.markdown(f"- **{feature_label(k)}**: `{v:+.4f}`")
            else:
                st.caption("No features pushed this prediction toward On-Time.")

    # --- C. Feature impact analysis ---
    with view_c:
        feature_names: list[str] = pipeline["feature_names"]
        shap_matrix: np.ndarray = pipeline["xgb_shap_values"]
        X_encoded = pipeline["X_full_encoded"]

        mean_abs = np.abs(shap_matrix).mean(axis=0)
        ordered_feats = [feature_names[i] for i in np.argsort(mean_abs)[::-1]]

        chosen_feat = st.selectbox(
            "Select a feature to inspect against predicted risk",
            options=ordered_feats,
            index=0,
            format_func=feature_label,
        )
        feat_idx = feature_names.index(chosen_feat)
        feat_vals = X_encoded.iloc[:, feat_idx].astype(float).tolist()
        feat_shaps = shap_matrix[:, feat_idx].astype(float).tolist()

        with ui_theme.card(
            f"Feature impact: {feature_label(chosen_feat)}",
            "Points above zero push toward Late; points below zero push toward On-Time.",
        ):
            st.plotly_chart(
                shap_dependence_scatter(chosen_feat, feat_vals, feat_shaps),
                width="stretch",
                config={"displayModeBar": False},
            )
            st.caption(
                "Numeric features are standardized (mean 0, std 1) using the training-set scaler. "
                "One-hot category indicators take values 0 or 1. "
                "Feature attribution reflects model behavior, not proven causation."
            )
