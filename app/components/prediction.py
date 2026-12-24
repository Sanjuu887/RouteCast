"""Risk Predictor page — clean full-width form with results displayed below."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from adapters.ml.shap_explainer import ShapExplainer
from adapters.visualization.labels import feature_label
from adapters.visualization.plotly_charts import risk_gauge, shap_waterfall
from app.components import ui_theme
from application.use_cases import PredictSingleOrderUseCase
from domain.models import Order, OrderItem, RiskThresholds
from domain.services import (
    DEFAULT_RISK_THRESHOLD,
    classify_risk_category,
    compute_mode_delta,
    extract_features,
    predict_class,
)


def _build_order_from_form(
    shipping_mode: str,
    days: int,
    region: str,
    benefit: float,
    sales: float,
    profit: float,
    *,
    order_month: int = 6,
    order_dow: int = 2,
    item_count: int = 1,
    total_qty: int = 1,
    total_discount: float = 0.0,
) -> Order:
    """Construct a domain Order from form inputs."""
    qty_per_item = max(1, total_qty // max(1, item_count))
    avg_price = sales / max(1, total_qty)
    disc_per_item = total_discount / max(1, item_count)
    items = [
        OrderItem(
            order_item_id=i + 1,
            product_card_id=f"INPUT-{i + 1:04d}",
            quantity=(
                qty_per_item
                if i < item_count - 1
                else max(1, total_qty - qty_per_item * (item_count - 1))
            ),
            unit_price=avg_price,
            discount=disc_per_item,
            discount_rate=(total_discount / sales) if sales > 0 else 0.0,
            profit_ratio=(profit / sales) if sales > 0 else 0.0,
            sales=sales / max(1, item_count),
            item_total=(sales - total_discount) / max(1, item_count),
        )
        for i in range(max(1, item_count))
    ]
    base = datetime(2025, order_month, 1)
    day_offset = (order_dow - base.weekday()) % 7
    order_dt = datetime(2025, order_month, 1 + day_offset)

    return Order(
        order_id=0,
        order_date=order_dt,
        order_customer_id=0,
        order_region=region,
        order_country="N/A",
        order_state="N/A",
        order_status="NEW",
        order_city="N/A",
        order_zipcode="",
        shipping_mode=shipping_mode,
        days_for_shipment_scheduled=days,
        benefit_per_order=benefit,
        sales_per_customer=sales,
        order_profit_per_order=profit,
        items=items,
        late_delivery_risk=None,
    )


_EXPLANATION_BY_CAT = {
    "Critical Risk": "This score falls in the highest risk band. Consider reviewing the shipment before dispatch.",
    "High Risk": "This order looks more likely than most to arrive late based on historical patterns.",
    "Medium Risk": "Risk is moderate. Monitoring the shipment is reasonable if capacity allows.",
    "Low Risk": "Historical patterns suggest a lower chance of delay for this order.",
}


def render_prediction_tab(
    pipeline: dict[str, Any],
    *,
    threshold: float = DEFAULT_RISK_THRESHOLD,
    risk_thresholds: RiskThresholds | None = None,
) -> None:
    """Render Risk Predictor with wide grouped form and results below."""
    ui_theme.render(
        ui_theme.header(
            eyebrow="Risk Predictor",
            headline="Estimate late-delivery risk for one order",
            summary=(
                "Enter details known before shipment to get a late-delivery probability, "
                f"a decision at the current threshold ({threshold:.2f}), and the factors behind the score."
            ),
        )
    )

    region_options = sorted({o.order_region for o in pipeline["orders"]})
    mode_rates: dict[str, float] = (
        pipeline.get("full_mode_rates") or pipeline.get("mode_rates_train") or {}
    )

    # Full-width, spacious grouped form
    st.markdown("### Shipping details")
    s1, s2 = st.columns(2, gap="large")
    with s1:
        shipping_mode = st.selectbox(
            "Shipping mode",
            options=["Standard Class", "First Class", "Second Class", "Same Day"],
            index=0,
            help=(
                "Full-dataset late rates: First Class 95.3%, Second Class 76.7%, "
                "Same Day 46.2%, Standard Class 38.1%."
            ),
        )
    with s2:
        region = st.selectbox(
            "Order region",
            options=region_options,
            index=(
                region_options.index("Western Europe")
                if "Western Europe" in region_options
                else 0
            ),
            format_func=lambda r: " ".join(r.split()),
        )
    days = st.slider(
        "Scheduled shipment days",
        min_value=0,
        max_value=10,
        value=4,
        help="Planned days between order placement and dispatch.",
    )

    st.markdown("### Order financial details")
    f1, f2 = st.columns(2, gap="large")
    with f1:
        sales = st.number_input(
            "Sales per customer ($)",
            min_value=0.0,
            max_value=20000.0,
            value=200.0,
            step=10.0,
        )
        benefit = st.number_input(
            "Benefit per order ($)",
            min_value=-5000.0,
            max_value=10000.0,
            value=30.0,
            step=5.0,
        )
    with f2:
        profit = st.number_input(
            "Order profit ($)",
            min_value=-5000.0,
            max_value=10000.0,
            value=30.0,
            step=5.0,
        )
        total_discount = st.number_input(
            "Total discount ($)",
            min_value=0.0,
            max_value=5000.0,
            value=10.0,
            step=2.0,
        )

    st.markdown("### Order timing and size")
    t1, t2, t3, t4 = st.columns(4, gap="medium")
    with t1:
        order_month = int(
            st.selectbox("Order month", options=list(range(1, 13)), index=5)
        )
    with t2:
        order_dow = int(
            st.selectbox(
                "Order weekday",
                options=list(range(7)),
                index=2,
                format_func=lambda d: [
                    "Monday",
                    "Tuesday",
                    "Wednesday",
                    "Thursday",
                    "Friday",
                    "Saturday",
                    "Sunday",
                ][d],
            )
        )
    with t3:
        item_count = int(
            st.number_input("Distinct line items", min_value=1, max_value=20, value=1)
        )
    with t4:
        total_qty = int(
            st.number_input("Total quantity", min_value=1, max_value=50, value=1)
        )

    if sales == 0.0:
        st.warning("Sales is $0.00. Confirm this is intended before scoring.")
    if total_discount > sales and sales > 0:
        st.warning("Total discount is higher than total sales.")

    st.markdown("")
    predict_clicked = st.button("Predict risk", type="primary")

    st.markdown("---")
    st.markdown("## Prediction result")

    if not predict_clicked:
        st.caption(
            "Fill in the order details above and select **Predict risk**. "
            "Scores come from the sample-trained XGBoost model (uncalibrated probabilities)."
        )
        return

    order = _build_order_from_form(
        shipping_mode=shipping_mode,
        days=days,
        region=region,
        benefit=benefit,
        sales=sales,
        profit=profit,
        order_month=order_month,
        order_dow=order_dow,
        item_count=item_count,
        total_qty=total_qty,
        total_discount=total_discount,
    )

    encoder = pipeline["encoder"]
    model = pipeline["xgb_model"]
    feature_names = pipeline["feature_names"]
    explainer = pipeline.get("xgb_explainer") or ShapExplainer(
        model.model, feature_names
    )

    use_case = PredictSingleOrderUseCase(
        feature_encoder=encoder,
        model=model,
        explainer=explainer,
        risk_threshold=threshold,
    )
    result = use_case.execute(order)
    prob = result.probability
    pred_late = predict_class(prob, threshold=threshold)
    category = classify_risk_category(prob, thresholds=risk_thresholds)
    hist_rate = mode_rates.get(shipping_mode)
    delta = compute_mode_delta(prob, hist_rate)

    local_result = explainer.explain_local(
        encoder.transform([extract_features(order)]).values,
        index=0,
    )
    sorted_shap = sorted(
        local_result.shap_values.items(), key=lambda kv: abs(kv[1]), reverse=True
    )
    top_name, top_value = sorted_shap[0]

    # Straightforward summary + comparison row
    ui_theme.render(
        ui_theme.bottom_line(
            question="Estimated late-delivery risk",
            answer=(
                f"{category} · {prob:.1%} probability "
                f"({'Flagged Late' if pred_late else 'On-Time'} at {threshold:.2f})"
            ),
            tone=ui_theme.tone_for_category(category),
            sentences=[
                (
                    f"For a {shipping_mode} order scheduled to ship in {days} "
                    f"{'day' if days == 1 else 'days'}, the model estimates a {prob:.1%} "
                    "probability of late delivery. "
                    + _EXPLANATION_BY_CAT.get(category, "")
                ),
                (
                    f"The largest single factor is {feature_label(top_name)} "
                    f"({top_value:+.3f} on the log-odds scale, pushing "
                    f"{'toward Late' if top_value > 0 else 'toward On-Time'})."
                ),
            ],
        )
    )

    ui_theme.render(
        ui_theme.tiles(
            [
                ui_theme.tile(
                    "Model Score",
                    f"{prob:.1%}",
                    tone=ui_theme.tone_for_category(category),
                    sub=f"Decision at {threshold:.2f}: {'Late' if pred_late else 'On-Time'}",
                ),
                ui_theme.tile(
                    "Risk Category",
                    category,
                    sub="Based on probability band",
                ),
                ui_theme.tile(
                    f"Historical {shipping_mode}",
                    f"{hist_rate:.1%}" if hist_rate is not None else "N/A",
                    sub="Full-dataset late rate",
                ),
                ui_theme.tile(
                    "Difference vs Mode",
                    f"{delta:+.1%}" if delta is not None else "N/A",
                    sub="Model minus historical average",
                ),
            ],
            variant="four",
        )
    )

    st.caption(
        "This score is an uncalibrated estimate from the sample-trained model, not a guaranteed outcome. "
        "Adjusting the threshold in the sidebar changes the Late / On-Time decision without changing the probability."
    )

    g_col, f_col = st.columns([1.0, 1.0], gap="large")
    with g_col:
        st.markdown("### Probability gauge")
        st.plotly_chart(
            risk_gauge(prob, threshold=threshold),
            width="stretch",
            config={"displayModeBar": False},
        )
    with f_col:
        st.markdown("### Main factors influencing this score")
        pos_sum = sum(v for v in local_result.shap_values.values() if v > 0)
        neg_sum = sum(v for v in local_result.shap_values.values() if v < 0)
        final_lo = local_result.expected_value + pos_sum + neg_sum
        st.markdown(
            f"""
- Starting average (base log-odds): `{local_result.expected_value:+.3f}`
- Factors pushing toward Late: `{pos_sum:+.3f}`
- Factors pushing toward On-Time: `{neg_sum:+.3f}`
- Final model output (log-odds): `{final_lo:+.3f}`
            """
        )
        for feat, val in sorted_shap[:5]:
            direction = "toward Late" if val > 0 else "toward On-Time"
            st.markdown(f"- **{feature_label(feat)}** (`{val:+.3f}`) — {direction}")

    st.markdown("### Local SHAP waterfall")
    st.caption(
        "Reads top to bottom from the average output to this order's final log-odds score. "
        "Feature contributions describe model behavior, not proven causation."
    )
    st.plotly_chart(
        shap_waterfall(
            local_result.shap_values, local_result.expected_value, top_n=10
        ),
        width="stretch",
        config={"displayModeBar": False},
    )
