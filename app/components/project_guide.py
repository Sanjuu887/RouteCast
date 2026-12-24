"""Project Guide page (default landing page).

Written as a calm, readable document so a first-time visitor understands
RouteCast without reading source code or wading through cards.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

from app.components import ui_theme


def render_project_guide(
    *,
    navigate_to: Callable[[str], None] | None = None,
    full_stats: dict[str, Any] | None = None,
) -> None:
    """Render Page 1 — Project Guide (default landing page)."""
    ds = (full_stats or {}).get("dataset", {})
    total_rows = int(ds.get("total_rows", 180519))
    total_orders = int(ds.get("total_orders", 65752))
    late_rate = float(ds.get("late_rate", 0.5482))

    ui_theme.render(
        ui_theme.header(
            eyebrow="Project Guide",
            headline="RouteCast",
            summary=(
                "A machine learning application that estimates whether an e-commerce "
                "order is likely to arrive late before it ships, and explains which "
                "details influenced each prediction."
            ),
        )
    )

    # 1. What is RouteCast?
    st.markdown("## What is RouteCast?")
    st.markdown(
        """
RouteCast uses historical e-commerce order information to estimate whether an
order is likely to arrive late before shipment. It helps operations teams
identify potentially risky orders and understand why the model produced a
particular prediction.
        """
    )

    # 2. What problem does it solve?
    st.markdown("## What problem does it solve?")
    st.markdown(
        """
An e-commerce company receives hundreds of orders every day. The operations
team cannot manually investigate every order before carrier pickup. Without a
way to prioritize, every pending order looks the same until a customer reports
a delay.

RouteCast highlights orders that look riskier based on past delivery patterns
so the team can decide which ones may need closer attention.
        """
    )

    # 3. How does it work?
    st.markdown("## How does it work?")
    st.markdown(
        """
The project follows seven straightforward steps:
        """
    )
    ui_theme.render(
        """
<div class="pg-steps">
  <div class="pg-step-row"><strong>1. Historical order data</strong><span>Past e-commerce orders are loaded from CSV, with known late or on-time outcomes.</span></div>
  <div class="pg-step-row"><strong>2. Data preparation</strong><span>Post-shipment columns that would reveal the outcome are removed, and line items belonging to the same order are grouped together.</span></div>
  <div class="pg-step-row"><strong>3. Feature extraction</strong><span>Twelve pre-shipment details are extracted for each order, including shipping mode, scheduled days, region, value, and order size.</span></div>
  <div class="pg-step-row"><strong>4. Model training</strong><span>Orders are split chronologically so models learn from older orders and are evaluated on newer ones.</span></div>
  <div class="pg-step-row"><strong>5. Risk prediction</strong><span>For a new order, the model outputs a probability between 0% and 100% and compares it against the chosen threshold.</span></div>
  <div class="pg-step-row"><strong>6. Prediction explanation</strong><span>SHAP breaks down which features pushed the prediction higher or lower than average.</span></div>
  <div class="pg-step-row"><strong>7. Operational review</strong><span>Teams inspect individual orders or upload a CSV batch to prioritize shipments that may need attention.</span></div>
</div>
        """
    )

    # 4. Dataset
    st.markdown("## Dataset")
    st.markdown(
        f"""
RouteCast uses the public **DataCo SMART Supply Chain** dataset (2015–2018),
which records historical retail orders across global regions, shipping modes,
and product categories.

Each row in the raw file is an **order-line record** — one product inside a
checkout. If a customer buys two products in one order, the file contains two
rows sharing the same `Order Id`. RouteCast groups those rows into one
**unique order** before modeling so items from the same order never split across
training and test sets.

| Data scope | Order-line rows | Unique orders | Late rate | How it is used |
|---|---|---|---|---|
| Full dataset (precomputed) | {total_rows:,} | {total_orders:,} | {late_rate:.1%} | Precomputed historical charts and headline evaluation results |
| Sample CSV (local) | 1,000 | 994 | 54.6% (order-level) | Locally reproduced training, live predictions, batch demo, and quality checks |

The full raw CSV (~95 MB) is not bundled inside this repository. Precomputed
full-dataset results and locally reproduced sample results are clearly labeled
throughout the app.
        """
    )

    # 5. Machine learning
    st.markdown("## Machine learning")
    st.markdown(
        """
Three approaches are compared on the same data:

- **Shipping-mode baseline:** A simple rule with no machine learning. It assigns
  each shipping mode its historical average late rate (for example, First Class
  orders were late about 95% of the time in the full dataset). This sets a
  practical benchmark to check whether ML adds value.
- **Logistic Regression:** A straightforward statistical model that combines
  weighted order details into a probability. It is easy to interpret and serves
  as our baseline classifier.
- **XGBoost:** A tree-based model that can learn combinations of features (for
  example, how shipping mode interacts with order value or region).

Because shipping mode carries most of the signal in this dataset, XGBoost only
slightly outperforms Logistic Regression on the full data.
        """
    )

    # 6. How predictions work
    st.markdown("## How predictions work")
    st.markdown(
        """
A prediction has two separate parts:

- **Probability:** The model outputs a score from `0%` to `100%` estimating how
  likely the order is to arrive late.
- **Decision threshold:** A cutoff chosen in the sidebar (default `0.35`).
  Orders at or above the cutoff are flagged **Late**; orders below are marked
  **On-Time**.

**Example:** Suppose an order receives a **30%** probability.
- At a threshold of **0.35**, it is marked **On-Time** (`30% < 35%`).
- If you lower the threshold to **0.25** to catch more possible delays, that
  same order is flagged **Late** (`30% ≥ 25%`).

Changing the threshold changes the *decision*, not the underlying probability.
        """
    )

    # 7. Explainability
    st.markdown("## Explainability")
    st.markdown(
        """
RouteCast uses **SHAP** to show why the model produced a prediction:

- **Global importance** shows which features matter most across many orders.
- **Individual explanations** show why a single order scored higher or lower
  than the average order.

A positive contribution pushes the score toward **Late**; a negative
contribution pushes it toward **On-Time**. SHAP describes how the model behaves
on historical data — it does **not** prove real-world cause and effect.
        """
    )

    # 8. Other project functionality
    st.markdown("## Customer segmentation")
    st.markdown(
        """
The **Data Explorer** page also includes **K-Means segmentation**, which groups
similar orders by shipping mode, scheduled days, value, profit, discount, and
size. Segmentation does **not** predict late delivery — it runs without the
late-delivery label, and historical late rates are shown afterwards only to
describe each group.
        """
    )

    # 9. How to use the application
    st.markdown("## How to use the application")
    page_rows = [
        ("Overview", "Historical late rates, shipping-mode patterns, regional differences, and monthly trends."),
        ("Risk Predictor", "Score a single order before shipment and read its SHAP explanation."),
        ("Batch Risk Analysis", "Upload a CSV of orders, validate it, score every row, and download the results."),
        ("Model Performance", "Compare the baseline, Logistic Regression, and XGBoost, and explore thresholds."),
        ("Explainability", "Inspect overall important features, individual order explanations, and feature impact."),
        ("Data Explorer", "Explore category and region breakdowns, data quality checks, correlations, and K-Means groups."),
        ("About & Model Info", "Technical reference covering architecture, preprocessing, configuration, and limitations."),
    ]
    st.markdown(
        "| Page | When to use it |\n|---|---|\n"
        + "\n".join(f"| **{name}** | {desc} |" for name, desc in page_rows)
    )
    if navigate_to is not None:
        st.caption("Jump directly to a page:")
        row1 = st.columns(4, gap="small")
        row2 = st.columns(3, gap="small")
        for idx, (name, _) in enumerate(page_rows):
            col = row1[idx] if idx < 4 else row2[idx - 4]
            with col:
                st.button(
                    name,
                    key=f"pg_jump_{idx}",
                    on_click=navigate_to,
                    args=(name,),
                    width="stretch",
                )

    # 10. Limitations
    st.markdown("## Limitations")
    st.markdown(
        """
RouteCast is a pre-shipment decision-support tool based on historical data. It does not provide:

- Live GPS tracking.
- Vehicle tracking.
- Exact delivery dates or ETAs.
- Live courier API integration.
- Guaranteed delivery outcomes.
        """
    )

    with st.expander("Glossary", expanded=False):
        st.markdown(
            """
| Term | Meaning |
|---|---|
| Pre-shipment feature | Order information known before the package leaves the warehouse. |
| Data leakage | Including clues from after shipment (like actual shipping days), which produces unrealistic scores. |
| Order-line record | One product row in a checkout; several rows can share one `Order Id`. |
| Probability | Model estimate from `0%` to `100%` for how likely late delivery is. |
| Decision threshold | Cutoff converting a probability into a Late or On-Time decision. |
| Risk category | Triage band based on probability: Low (`<40%`), Medium (`40–69%`), High (`≥70%`), optional Critical (`≥85%`). |
| Temporal split | Training on earlier orders and testing on later orders to reflect real use. |
| Precision | Share of Late flags that actually arrived late. |
| Recall | Share of actual late orders that were caught. |
| F1-score | Balance between precision and recall (`0` to `1`, higher is better). |
| ROC-AUC | How well late orders are ranked above on-time orders (`0.5` is random). |
| Log-odds | Internal number scale used before converting to a `0–100%` probability. |
            """
        )
