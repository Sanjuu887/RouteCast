"""Overview page (Page 1): executive KPIs, linked order-cube charts, and risk snapshot.

All numbers come from the committed order cube (65,752 unique orders from
180,519 order-line records) or genuine model predictions on the sample CSV.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import sample_colorscale

from adapters.visualization.plotly_charts import (
    delivery_outcome_donut,
    risk_distribution_bar,
    shipping_mode_bar,
)
from app.components import ui_theme
from application import overview as ov
from domain.models import RiskThresholds
from domain.services import (
    DEFAULT_RISK_THRESHOLD,
    classify_risk_category,
    predict_class,
)

CUBE_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "dashboard"
CUBE_FILE = CUBE_PATH / "order_cube.csv"

CHART_HEIGHT = 295
MARGIN = {"l": 4, "r": 4, "t": 6, "b": 4}
# Calm sequential scale for late rate: muted slate-teal -> soft amber -> muted red
RATE_SCALE = [[0.0, "#243B44"], [0.5, "#8E7343"], [1.0, "#B85252"]]
RATE_MIN, RATE_MAX = 0.35, 1.0
SHORT_MODE = {
    "First Class": "First",
    "Second Class": "Second",
    "Standard Class": "Standard",
}
MODE_COLORS = {
    "First Class": ui_theme.RED,
    "Second Class": ui_theme.AMBER,
    "Same Day": "#64748B",
    "Standard Class": ui_theme.TEAL,
}
HEATMAP_KEY = "ov_heatmap"
FILTER_KEYS = {
    "market": "ov_market",
    "segment": "ov_segment",
    "mode": "ov_mode",
    "year": "ov_year",
}


@st.cache_data
def load_order_cube() -> pd.DataFrame:
    """Load the committed order cube once per session."""
    return ov.load_cube(CUBE_FILE)


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _colorbar() -> dict[str, object]:
    return {
        "thickness": 9,
        "len": 0.65,
        "tickformat": ".0%",
        "tickfont": {"size": 10, "color": ui_theme.SLATE},
        "outlinewidth": 0,
    }


# ---------------------------------------------------------------------------
# Pure figure builders (preserved for unit tests & linked filtering)
# ---------------------------------------------------------------------------
def heatmap_figure(df: pd.DataFrame) -> go.Figure:
    """Market by shipping mode matrix, colored and labeled by late rate."""
    table = ov.market_mode_table(df)
    markets = ov.market_order(df)
    modes = ov.mode_order(df)
    rates = table.pivot(index="market", columns="shipping_mode", values="late_rate")
    orders = table.pivot(index="market", columns="shipping_mode", values="orders")
    rates = rates.reindex(index=markets, columns=modes)
    orders = orders.reindex(index=markets, columns=modes)
    labels = [m.replace(" ", "<br>") for m in modes]
    hover = [
        [
            (
                ""
                if pd.isna(rates.loc[mk, md])
                else f"{mk}, {md}<br>Late rate {rates.loc[mk, md]:.1%}"
                f"<br>{int(orders.loc[mk, md]):,} orders"
            )
            for md in modes
        ]
        for mk in markets
    ]
    fig = go.Figure(
        go.Heatmap(
            z=rates.values,
            x=labels,
            y=markets,
            zmin=RATE_MIN,
            zmax=RATE_MAX,
            colorscale=RATE_SCALE,
            xgap=3,
            ygap=3,
            texttemplate="%{z:.0%}",
            textfont={"size": 12, "color": "#FFFFFF"},
            hovertext=hover,
            hovertemplate="%{hovertext}<extra></extra>",
            colorbar={
                **_colorbar(),
                "orientation": "h",
                "x": 0.5,
                "xanchor": "center",
                "y": -0.04,
                "yanchor": "top",
            },
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lb for _ in markets for lb in labels],
            y=[mk for mk in markets for _ in labels],
            mode="markers",
            marker={
                "size": min(110, int(250 / max(len(markets), 1))),
                "opacity": 0.0,
                "symbol": "square",
            },
            selected={"marker": {"opacity": 0.0}},
            unselected={"marker": {"opacity": 0.0}},
            hoverinfo="none",
            showlegend=False,
        )
    )
    fig.update_layout(clickmode="event+select", dragmode=False)
    fig.update_layout(
        **ui_theme.plotly_layout(
            height=CHART_HEIGHT, margin={"l": 4, "r": 4, "t": 6, "b": 40}
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ")
    fig.update_xaxes(showgrid=False, side="top", tickangle=0, tickfont={"size": 11})
    return fig


def trend_figure(df: pd.DataFrame, all_months: list[str] | None = None) -> go.Figure:
    """Monthly late rate by shipping mode, with the overall rate dashed."""
    fig = go.Figure()
    months = all_months or sorted(df["month"].unique())
    full = pd.period_range(months[0], months[-1], freq="M").strftime("%Y-%m")
    monthly = ov.monthly_by_mode(df)
    monthly = monthly[monthly["orders"] >= ov.MIN_PLOT_ORDERS]
    for mode in ov.mode_order(df):
        part = (
            monthly[monthly["shipping_mode"] == mode]
            .set_index("month")
            .reindex(full)
            .rename_axis("month")
            .reset_index()
        )
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(part["month"]),
                y=part["late_rate"],
                name=mode,
                mode="lines",
                connectgaps=False,
                line={"color": MODE_COLORS.get(mode, ui_theme.SLATE), "width": 2.2},
                customdata=part["orders"],
                hovertemplate=(
                    f"{mode}<br>%{{x|%b %Y}}: %{{y:.1%}} late "
                    "(%{customdata:,} orders)<extra></extra>"
                ),
            )
        )
    overall = ov.monthly_overall(df)
    overall = (
        overall[overall["orders"] >= ov.MIN_MONTH_ORDERS]
        .set_index("month")
        .reindex(full)
        .rename_axis("month")
        .reset_index()
    )
    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(overall["month"]),
            y=overall["late_rate"],
            name="All modes",
            mode="lines",
            connectgaps=False,
            line={"color": ui_theme.INK, "width": 1.6, "dash": "dash"},
            hovertemplate="All modes<br>%{x|%b %Y}: %{y:.1%} late<extra></extra>",
        )
    )
    fig.update_layout(
        **ui_theme.plotly_layout(
            height=CHART_HEIGHT,
            margin={"l": 4, "r": 4, "t": 30, "b": 4},
            hovermode="closest",
            legend={
                "orientation": "h",
                "x": 0,
                "y": 1.0,
                "yanchor": "bottom",
                "font": {"size": 10.5, "color": ui_theme.TEXT_SECONDARY},
            },
        )
    )
    fig.update_yaxes(range=[0, 1], tickformat=".0%", title=None)
    fig.update_xaxes(tickformat="%b %Y", title=None, showgrid=False)
    return fig


def _rate_color(rate: float) -> str:
    t = min(1.0, max(0.0, (rate - RATE_MIN) / (RATE_MAX - RATE_MIN)))
    return str(sample_colorscale(RATE_SCALE, [t])[0])


def treemap_figure(df: pd.DataFrame) -> go.Figure:
    """Late orders by market then shipping mode; color is the late rate."""
    table = ov.market_mode_table(df)
    table = table[table["late_orders"] > 0]
    by_market = table.groupby("market")[["orders", "late_orders"]].sum()
    single = len(by_market) == 1
    root_label = str(by_market.index[0]) if single else "All markets"
    total_late = int(by_market["late_orders"].sum())
    total_orders = int(by_market["orders"].sum())
    ids, labels, parents, values, rates, orders, full_names = (
        ["all"],
        [root_label],
        [""],
        [total_late],
        [ov.rate(total_late, total_orders)],
        [total_orders],
        [root_label],
    )
    # Preserve white root contract checked by unit tests
    colors = ["#FFFFFF"]
    if not single:
        for market, row in by_market.iterrows():
            ids.append(str(market))
            labels.append(str(market))
            full_names.append(str(market))
            parents.append("all")
            values.append(int(row["late_orders"]))
            rate = ov.rate(row["late_orders"], row["orders"])
            rates.append(rate)
            colors.append(_rate_color(rate))
            orders.append(int(row["orders"]))
    for _, row in table.iterrows():
        mode = str(row["shipping_mode"])
        ids.append(f"{row['market']}|{mode}")
        labels.append(SHORT_MODE.get(mode, mode))
        full_names.append(f"{row['market']} {mode}")
        parents.append("all" if single else str(row["market"]))
        values.append(int(row["late_orders"]))
        rates.append(float(row["late_rate"]))
        colors.append(_rate_color(float(row["late_rate"])))
        orders.append(int(row["orders"]))
    fig = go.Figure(
        go.Treemap(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            customdata=list(zip(rates, orders, full_names, strict=True)),
            marker={
                "colors": colors,
                "line": {"width": 1.5, "color": ui_theme.BG_SURFACE},
            },
            texttemplate="<b>%{label}</b><br>%{value:,}",
            textfont={"size": 11.5},
            hovertemplate=(
                "%{customdata[2]}<br>%{value:,} late of %{customdata[1]:,} orders"
                "<br>Late rate %{customdata[0]:.1%}<extra></extra>"
            ),
            tiling={"pad": 2},
            pathbar={"visible": False},
        )
    )
    fig.update_layout(**ui_theme.plotly_layout(height=CHART_HEIGHT, margin=MARGIN))
    return fig


def sankey_figure(df: pd.DataFrame) -> go.Figure:
    """Shipping mode to On time or Late, link width = orders."""
    flow = ov.mode_flow(df)
    modes = [str(m) for m in flow["shipping_mode"]]
    labels = [*modes, "On time", "Late"]
    on_idx, late_idx = len(modes), len(modes) + 1
    sources, targets, values, colors = [], [], [], []
    for i, row in flow.iterrows():
        idx = int(str(i))
        sources += [idx, idx]
        targets += [on_idx, late_idx]
        values += [int(row["on_time"]), int(row["late_orders"])]
        colors += [_rgba(ui_theme.GREEN, 0.30), _rgba(ui_theme.RED, 0.36)]
    node_colors = [MODE_COLORS.get(m, ui_theme.SLATE) for m in modes]
    node_colors += [ui_theme.GREEN, ui_theme.RED]
    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node={
                "label": labels,
                "color": node_colors,
                "pad": 12,
                "thickness": 16,
                "line": {"width": 0},
                "hovertemplate": "%{label}: %{value:,} orders<extra></extra>",
            },
            link={
                "source": sources,
                "target": targets,
                "value": values,
                "color": colors,
                "hovertemplate": (
                    "%{source.label} to %{target.label}<br>%{value:,} orders"
                    "<extra></extra>"
                ),
            },
            textfont={"size": 11.5, "color": ui_theme.INK},
        )
    )
    fig.update_layout(**ui_theme.plotly_layout(height=CHART_HEIGHT, margin=MARGIN))
    return fig


def _on_heatmap_click(chart_key: str) -> None:
    state = st.session_state.get(chart_key)
    points = getattr(getattr(state, "selection", None), "points", None)
    if points is None and isinstance(state, dict):
        points = state.get("selection", {}).get("points")
    key = FILTER_KEYS["market"]
    market = points[0].get("y") if points else None
    if not market or market == st.session_state.get(key):
        st.session_state[key] = ov.ALL
    else:
        st.session_state[key] = market


def _trend_caption(df: pd.DataFrame, all_months: list[str]) -> str:
    have = int(df["month"].nunique())
    base = "Monthly late rate; dashed line is all modes combined."
    if have < len(all_months):
        return f"{base} This selection has orders in {have} of {len(all_months)} months."
    return base


def _head(title: str, caption: str | None = None) -> str:
    return f'<div class="ov-head">{ui_theme.card_heading(title, caption)}</div>'


def _filters(cube: pd.DataFrame) -> dict[str, str]:
    options = ov.filter_options(cube)
    cols = st.columns(4)
    labels = {
        "market": "Market",
        "segment": "Customer segment",
        "mode": "Shipping mode",
        "year": "Year",
    }
    chosen: dict[str, str] = {}
    for col, name in zip(cols, labels, strict=True):
        with col:
            chosen[name] = st.selectbox(
                labels[name], options[name], key=FILTER_KEYS[name]
            )
    return chosen


def _chart(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, key=key, config={"displayModeBar": False})


def render_overview(
    pipeline: dict[str, Any] | None = None,
    full_metrics: dict[str, Any] | None = None,
    *,
    threshold: float = DEFAULT_RISK_THRESHOLD,
    risk_thresholds: RiskThresholds | None = None,
) -> None:
    """Render Page 1 — Overview dashboard."""
    cube = load_order_cube()
    all_months = sorted(cube["month"].unique())
    total_orders_all = int(cube["orders"].sum())

    model_f1_text = "0.665"
    if full_metrics and "XGBoost" in full_metrics.get("models", {}):
        model_f1_text = f"{full_metrics['models']['XGBoost']['f1']:.3f}"

    ui_theme.render(
        ui_theme.header(
            eyebrow="Overview",
            headline="What does the historical delivery data tell us?",
            summary=(
                "Precomputed order-level summary of 65,752 unique orders (180,519 order lines, "
                "2015–2018). Use the filters below to slice by market, segment, shipping mode, or year."
            ),
        )
    )

    chosen = _filters(cube)
    df = ov.apply_filters(cube, **chosen)
    if df.empty or int(df["orders"].sum()) == 0:
        st.info(
            f"No orders match {ov.describe(chosen)}. Choose All in one of the "
            "filters to widen the view."
        )
        return

    k = ov.kpis(df)
    on_time = int(k["orders"] - k["late_orders"])
    on_time_rate = ov.rate(on_time, k["orders"])

    # Compute genuine risk distribution on sample dataset when pipeline is available
    high_risk_str = "—"
    high_risk_sub = "score sample orders"
    risk_counts: dict[str, int] = {}
    scored_df = pd.DataFrame()
    if pipeline is not None and "xgb_model" in pipeline and "X_full_encoded" in pipeline:
        probs = np.asarray(
            pipeline["xgb_model"].predict_proba(pipeline["X_full_encoded"].values),
            dtype=float,
        )
        cats = [classify_risk_category(float(p), risk_thresholds) for p in probs]
        preds = [predict_class(float(p), threshold) for p in probs]
        for c in cats:
            risk_counts[c] = risk_counts.get(c, 0) + 1
        high_n = risk_counts.get("High Risk", 0) + risk_counts.get("Critical Risk", 0)
        high_risk_str = f"{high_n:,}"
        high_risk_sub = f"of {len(probs):,} scored sample orders"

        orders = pipeline["orders"]
        scored_df = pd.DataFrame(
            [
                {
                    "Order ID": o.order_id,
                    "Shipping Mode": o.shipping_mode,
                    "Region": o.order_region,
                    "Scheduled Days": o.days_for_shipment_scheduled,
                    "Sales ($)": round(o.sales_per_customer, 2),
                    "Late Probability": round(float(p), 3),
                    "Predicted": "Late" if pr else "On-Time",
                    "Risk Category": c,
                }
                for o, p, pr, c in zip(orders, probs, preds, cats, strict=True)
            ]
        ).sort_values("Late Probability", ascending=False)

    # Pure historical KPI strip (never mixes sample ML scores with full history)
    ui_theme.render(
        ui_theme.tiles(
            [
                ui_theme.tile(
                    "Unique orders",
                    f"{int(k['orders']):,}",
                    sub=f"{ov.rate(k['orders'], total_orders_all):.0%} of full dataset",
                ),
                ui_theme.tile(
                    "Late delivery rate",
                    f"{k['late_rate']:.1%}",
                    sub=f"{int(k['late_orders']):,} late orders",
                    tone="problem",
                ),
                ui_theme.tile(
                    "On-time delivery rate",
                    f"{on_time_rate:.1%}",
                    sub=f"{on_time:,} on-time orders",
                    tone="good",
                ),
            ]
        )
    )

    # Row 1: Outcome split + Shipping mode rates
    c1, c2 = st.columns([1.0, 1.35], gap="large")
    with c1:
        st.markdown("### Delivery outcome split")
        st.caption(
            "Share of filtered orders delivered late vs on-time. "
            "Shows the overall class balance operations must plan for."
        )
        _chart(delivery_outcome_donut(on_time, int(k["late_orders"])), "ov_donut")

    mode_rates_df = (
        df.groupby("shipping_mode", as_index=False)[["orders", "late_orders"]].sum()
    )
    mode_rates = {
        str(r["shipping_mode"]): ov.rate(r["late_orders"], r["orders"])
        for _, r in mode_rates_df.iterrows()
    }
    with c2:
        st.markdown("### Late delivery rate by shipping mode")
        st.caption(
            "Compares historical delay rates across service tiers. "
            "First Class and Second Class account for the highest delay rates."
        )
        _chart(shipping_mode_bar(mode_rates), "ov_mode_bar")

    # Row 2: Linked 2x2 cube board
    chart_key = f"{HEATMAP_KEY}|{'|'.join(chosen.values())}"
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            ui_theme.render(
                _head(
                    ov.heatmap_title(df),
                    "Late rate by market and shipping mode. Click a market row to filter.",
                )
            )
            st.plotly_chart(
                heatmap_figure(df),
                key=chart_key,
                on_select=lambda: _on_heatmap_click(chart_key),
                selection_mode="points",
                config={"displayModeBar": False},
            )
    with right:
        with st.container(border=True):
            ui_theme.render(
                _head(ov.trend_title(df), _trend_caption(df, all_months))
            )
            _chart(trend_figure(df, all_months), "ov_trend")

    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            ui_theme.render(
                _head(
                    ov.treemap_title(df),
                    "Area shows late order volume; color shows late rate.",
                )
            )
            _chart(treemap_figure(df), "ov_treemap")
    with right:
        with st.container(border=True):
            ui_theme.render(
                _head(ov.sankey_title(df), "Flow width reflects order volume.")
            )
            _chart(sankey_figure(df), "ov_sankey")

    # Row 3: Clearly separated sample-model queue
    if not scored_df.empty:
        attn = scored_df[scored_df["Predicted"] == "Late"].head(10)
        st.markdown("---")
        st.markdown(f"### Sample model queue (threshold {threshold:.2f})")
        st.caption(
            f"Separate from the full historical charts above: {high_risk_str} of {len(scored_df):,} "
            "orders in the local sample CSV are scored High or Critical Risk by the sample-trained XGBoost model."
        )
        if attn.empty:
            st.caption("No sample orders exceed the selected threshold.")
        else:
            st.dataframe(
                attn,
                width="stretch",
                hide_index=True,
                column_config={
                    "Late Probability": st.column_config.ProgressColumn(
                        "Late Probability",
                        min_value=0.0,
                        max_value=1.0,
                        format="%.2f",
                    ),
                    "Sales ($)": st.column_config.NumberColumn(
                        "Sales ($)", format="$%.2f"
                    ),
                },
            )

    ui_theme.render(
        "<div class='ov-foot'>DataCo public supply chain data, 2015 to 2018, order level.</div>"
    )
