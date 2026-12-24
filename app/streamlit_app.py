"""RouteCast — E-Commerce Delivery Risk Prediction.

8-page Streamlit application built on Hexagonal Architecture:
  01. Project Guide (default landing page)
  02. Overview
  03. Risk Predictor
  04. Batch Risk Analysis
  05. Model Performance
  06. Explainability
  07. Data Explorer
  08. About & Model Info

Loads persisted model bundles from artifacts/ without retraining on startup
(falls back cleanly to training on the committed sample if bundles are missing).

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from adapters.data.csv_repository import DataCoCSVRepository  # noqa: E402
from adapters.ml.feature_encoder import FeatureEncoder  # noqa: E402
from adapters.ml.kmeans_clusterer import KMeansClusterer  # noqa: E402
from adapters.ml.model_store import (  # noqa: E402
    DEFAULT_ARTIFACTS_DIR,
    ArtifactLoadError,
    load_model_bundle,
)
from adapters.ml.shap_explainer import ShapExplainer  # noqa: E402
from adapters.ml.sklearn_predictor import (  # noqa: E402
    LogisticRegressionPredictor,
    XGBoostPredictor,
)
from app.components import ui_theme  # noqa: E402
from application.use_cases import (  # noqa: E402
    FitClustersUseCase,
    ProfileClustersUseCase,
    TrainAndEvaluateUseCase,
)
from domain.models import RiskCohort, RiskThresholds  # noqa: E402
from domain.ports import ExperimentTrackerPort  # noqa: E402
from domain.services import DEFAULT_RISK_THRESHOLD, extract_features  # noqa: E402

PAGES: tuple[str, ...] = (
    "Project Guide",
    "Overview",
    "Risk Predictor",
    "Batch Risk Analysis",
    "Model Performance",
    "Explainability",
    "Data Explorer",
    "About & Model Info",
)

PAGE_LABELS: dict[str, str] = {
    "Project Guide": "Project Guide",
    "Overview": "Overview",
    "Risk Predictor": "Risk Predictor",
    "Batch Risk Analysis": "Batch Risk Analysis",
    "Model Performance": "Model Performance",
    "Explainability": "Explainability",
    "Data Explorer": "Data Explorer",
    "About & Model Info": "About & Model Info",
}

NAV_KEY = "rc_page"


class _NoOpTracker(ExperimentTrackerPort):
    """No-op experiment tracker used only when sample fallback training runs."""

    def start_run(self, run_name: str) -> None:
        pass

    def log_params(self, params: dict[str, Any]) -> None:
        pass

    def log_metrics(self, metrics: dict[str, float]) -> None:
        pass

    def log_model(self, model: Any, artifact_path: str) -> None:
        pass

    def log_artifact(self, artifact: Any, artifact_path: str) -> None:
        pass

    def load_model(self, model_name: str, stage: str = "Production") -> Any:
        return None

    def load_artifact(self, run_id: str, artifact_path: str) -> Any:
        return None

    def register_model(self, model_name: str) -> None:
        pass

    def end_run(self) -> None:
        pass


@st.cache_data
def load_full_metrics() -> dict[str, Any] | None:
    """Load precomputed metrics from the full dataset."""
    path = _PROJECT_ROOT / "data" / "metrics" / "full_run_metrics.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


@st.cache_data
def load_full_stats() -> dict[str, Any] | None:
    """Load precomputed dataset statistics and cohorts from the full dataset."""
    path = _PROJECT_ROOT / "data" / "metrics" / "full_dataset_stats.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


@st.cache_data
def load_eval_summary() -> dict[str, Any] | None:
    """Load persisted 3-way temporal evaluation summary (if generated)."""
    path = DEFAULT_ARTIFACTS_DIR / "evaluation_summary.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


@st.cache_data
def load_model_report() -> dict[str, Any] | None:
    """Load frozen model comparison report (source of truth for full-dataset SHAP share)."""
    path = _PROJECT_ROOT / "reports" / "model_comparison.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


@st.cache_resource(show_spinner="Loading RouteCast models and sample analytics...")
def load_pipeline() -> dict[str, Any]:
    """Load persisted model bundles (no retraining) and prepare sample analytics."""
    sample_csv = _PROJECT_ROOT / "data" / "sample" / "sample.csv"
    data_repo = DataCoCSVRepository(str(sample_csv))
    orders = data_repo.get_orders()
    sample_raw_df = pd.read_csv(sample_csv)

    full_stats = load_full_stats()
    full_mode_rates = (
        full_stats["dataset"]["late_rate_by_mode"] if full_stats else {}
    )
    eval_summary = load_eval_summary()

    artifact_status = "loaded from artifacts/"
    xgb_result = None
    logreg_result = None
    mode_rates_train: dict[str, float] = {}

    try:
        xgb_bundle = load_model_bundle(
            artifact_dir=DEFAULT_ARTIFACTS_DIR, prefix="routecast_xgb"
        )
        lr_bundle = load_model_bundle(
            artifact_dir=DEFAULT_ARTIFACTS_DIR, prefix="routecast_logreg"
        )
        xgb_model = xgb_bundle.model
        logreg_model = lr_bundle.model
        encoder = xgb_bundle.encoder
        feature_names = xgb_bundle.feature_names
        mode_rates_train = xgb_bundle.metadata.get("shipping_mode_rates_train", {})
    except ArtifactLoadError:
        artifact_status = "trained live on sample (artifacts missing)"
        tracker = _NoOpTracker()

        encoder = FeatureEncoder()
        xgb_model = XGBoostPredictor()
        xgb_result = TrainAndEvaluateUseCase(
            data_repo=data_repo,
            feature_encoder=encoder,
            model=xgb_model,
            explainer_factory=ShapExplainer,
            tracker=tracker,
        ).execute(run_name="xgb-dashboard", split_strategy="temporal")

        lr_encoder = FeatureEncoder()
        logreg_model = LogisticRegressionPredictor()
        logreg_result = TrainAndEvaluateUseCase(
            data_repo=data_repo,
            feature_encoder=lr_encoder,
            model=logreg_model,
            explainer_factory=ShapExplainer,
            tracker=tracker,
        ).execute(run_name="lr-dashboard", split_strategy="temporal")
        feature_names = encoder.get_feature_names()

    raw_features = [extract_features(o) for o in orders]
    X_full = encoder.transform(raw_features)

    xgb_explainer = ShapExplainer(xgb_model.model, feature_names)
    xgb_global = xgb_explainer.explain_global(X_full.values)

    if xgb_result is None and eval_summary is not None:
        from domain.models import MetricsResult, TrainingResult

        xm = eval_summary["models"]["XGBoost"]["test_at_0_5"]
        lm = eval_summary["models"]["LogisticRegression"]["test_at_0_5"]
        xgb_result = TrainingResult(
            model_name="XGBoostPredictor",
            metrics=MetricsResult(
                f1=xm["f1"],
                precision=xm["precision"],
                recall=xm["recall"],
                auc_roc=xm["auc_roc"],
                confusion_matrix=tuple(tuple(r) for r in xm["confusion_matrix"]),
            ),
            feature_importances=eval_summary["models"]["XGBoost"]["feature_importances"],
        )
        logreg_result = TrainingResult(
            model_name="LogisticRegressionPredictor",
            metrics=MetricsResult(
                f1=lm["f1"],
                precision=lm["precision"],
                recall=lm["recall"],
                auc_roc=lm["auc_roc"],
                confusion_matrix=tuple(tuple(r) for r in lm["confusion_matrix"]),
            ),
            feature_importances={},
        )

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_full.values)

    cluster_sel = FitClustersUseCase(
        data_repo=data_repo, feature_encoder=FeatureEncoder()
    ).execute(k_range=range(2, 7))

    clusterer = KMeansClusterer(n_clusters=4, random_state=42)
    cohorts: list[RiskCohort] = ProfileClustersUseCase(
        data_repo=data_repo,
        feature_encoder=FeatureEncoder(),
        clusterer=clusterer,
    ).execute()
    cluster_labels = clusterer.get_labels()
    cohort_labels_map = {c.cluster_id: c.label for c in cohorts}

    return {
        "orders": orders,
        "sample_raw_df": sample_raw_df,
        "xgb_model": xgb_model,
        "logreg_model": logreg_model,
        "encoder": encoder,
        "xgb_result": xgb_result,
        "logreg_result": logreg_result,
        "xgb_explainer": xgb_explainer,
        "eval_summary": eval_summary,
        "mode_rates_train": mode_rates_train,
        "full_mode_rates": full_mode_rates,
        "model_name": "XGBoostPredictor",
        "artifact_status": artifact_status,
        "cohorts": cohorts,
        "cluster_selection": cluster_sel,
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
        "X_pca": X_pca,
        "cluster_labels": cluster_labels,
        "cohort_labels": cohort_labels_map,
        "feature_names": feature_names,
        "X_full_encoded": X_full,
        "xgb_shap_values": xgb_global.shap_values,
    }


def _navigate_to(page_name: str) -> None:
    """Safely update active page from button callbacks."""
    if page_name in PAGES:
        st.session_state[NAV_KEY] = page_name


def _render_sidebar(
    eval_summary: dict[str, Any] | None,
) -> tuple[str, bool, float, RiskThresholds]:
    """Render RouteCast 8-page sidebar navigation and global controls."""
    if NAV_KEY not in st.session_state or st.session_state[NAV_KEY] not in PAGES:
        st.session_state[NAV_KEY] = PAGES[0]  # Default: Project Guide

    with st.sidebar:
        ui_theme.render(ui_theme.brand_mark())
        ui_theme.render(ui_theme.side_title("Navigation"))
        page = st.radio(
            "Navigate",
            options=list(PAGES),
            key=NAV_KEY,
            format_func=lambda p: PAGE_LABELS.get(p, p),
            label_visibility="collapsed",
        )

        st.markdown("---")
        ui_theme.render(ui_theme.side_title("Decision Settings"))
        default_th = DEFAULT_RISK_THRESHOLD
        rec_th = (
            float(eval_summary["threshold_analysis_val"]["recommended_threshold"])
            if eval_summary and "threshold_analysis_val" in eval_summary
            else default_th
        )
        threshold = st.slider(
            "Decision threshold",
            min_value=0.10,
            max_value=0.90,
            value=default_th,
            step=0.05,
            help=(
                "Cutoff converting a late-delivery probability into a Late / On-Time flag. "
                f"Default: 0.35. Sample validation max-F1: {rec_th:.2f}."
            ),
        )
        enable_critical = st.checkbox(
            "Add Critical Risk tier (≥85%)",
            value=False,
            help="Splits High Risk into High (70–84%) and Critical (≥85%).",
        )
        risk_thresholds = RiskThresholds(
            medium_min=0.40,
            high_min=0.70,
            critical_min=0.85 if enable_critical else None,
        )

        st.markdown("---")
        ui_theme.render(ui_theme.side_title("Dataset Scope"))
        data_source = st.radio(
            "Metrics source",
            options=["Full dataset (180K lines)", "Sample (1K lines)"],
            index=0,
            help=(
                "Full dataset shows precomputed 65,752-order metrics. "
                "Sample shows live results from the bundled 994 unique orders."
            ),
        )
        use_full = data_source == "Full dataset (180K lines)"

    return page, use_full, float(threshold), risk_thresholds


def _reset_scroll_if_page_changed(page: str) -> None:
    """Reset main scroll container to top only when navigating to a different page."""
    last_page = st.session_state.get("rc_last_page")
    if last_page == page:
        return
    st.session_state["rc_last_page"] = page
    if last_page is None:
        return
    import streamlit.components.v1 as components

    components.html(
        """
        <script>
        (function() {
            const doc = window.parent.document;
            const targets = [
                doc.querySelector('[data-testid="stMain"]'),
                doc.querySelector('[data-testid="stAppViewContainer"]'),
                doc.querySelector('section.main'),
                doc.documentElement,
                doc.body
            ];
            for (const el of targets) {
                if (el) { el.scrollTop = 0; }
            }
            window.parent.scrollTo(0, 0);
        })();
        </script>
        """,
        height=0,
    )


def main() -> None:
    """Entry point for the 8-page RouteCast Streamlit application."""
    st.set_page_config(
        page_title="RouteCast — Delivery Risk Prediction",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    ui_theme.inject_css()

    full_metrics = load_full_metrics()
    full_stats = load_full_stats()
    eval_summary = load_eval_summary()
    model_report = load_model_report()

    page, use_full, threshold, risk_thresholds = _render_sidebar(eval_summary)

    # Project Guide renders immediately without waiting for ML bundle loading
    if page == "Project Guide":
        from app.components.project_guide import render_project_guide

        render_project_guide(
            navigate_to=_navigate_to,
            full_stats=full_stats,
        )
        ui_theme.render(
            ui_theme.author_footer("DataCo public supply chain dataset, 2015–2018.")
        )
        _reset_scroll_if_page_changed(page)
        return

    pipeline = load_pipeline()
    pipeline["model_report"] = model_report

    if page == "Overview":
        from app.components.overview import render_overview

        render_overview(
            pipeline=pipeline,
            full_metrics=full_metrics,
            threshold=threshold,
            risk_thresholds=risk_thresholds,
        )
    elif page == "Risk Predictor":
        from app.components.prediction import render_prediction_tab

        render_prediction_tab(
            pipeline,
            threshold=threshold,
            risk_thresholds=risk_thresholds,
        )
    elif page == "Batch Risk Analysis":
        from app.components.batch_analysis import render_batch_analysis_page

        render_batch_analysis_page(
            pipeline,
            threshold=threshold,
            risk_thresholds=risk_thresholds,
        )
    elif page == "Model Performance":
        from app.components.model_comparison import render_model_tab

        render_model_tab(
            pipeline,
            full_metrics=full_metrics,
            use_full=use_full,
            selected_threshold=threshold,
        )
    elif page == "Explainability":
        from app.components.explainability import render_explainability_page

        render_explainability_page(
            pipeline,
            full_metrics=full_metrics,
            use_full=use_full,
        )
    elif page == "Data Explorer":
        from app.components.dataset_overview import render_dataset_tab

        render_dataset_tab(
            pipeline,
            full_stats=full_stats,
            use_full=use_full,
        )
    elif page == "About & Model Info":
        from app.components.about_page import render_about_page

        render_about_page(
            pipeline,
            full_metrics=full_metrics,
            full_stats=full_stats,
        )

    ui_theme.render(
        ui_theme.author_footer("DataCo public supply chain dataset, 2015–2018.")
    )
    _reset_scroll_if_page_changed(page)


if __name__ == "__main__":
    main()
