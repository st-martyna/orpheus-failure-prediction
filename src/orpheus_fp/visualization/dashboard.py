"""Interactive dashboard for failure prediction monitoring.

Provides a Plotly Dash-based web dashboard for real-time
visualization of sensor health and failure predictions.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, html, dcc, callback, Output, Input, State
from dash.exceptions import PreventUpdate

from ..detection.ensemble import FailurePrediction, AlertLevel
from ..models.system_graph import SystemGraph
from ..online.stream_processor import StreamProcessor

logger = logging.getLogger(__name__)


def create_dashboard(
    processor: StreamProcessor | None = None,
    system_graph: SystemGraph | None = None,
    port: int = 8050,
    debug: bool = False,
) -> Dash:
    """Create and configure the dashboard.

    Args:
        processor: Optional StreamProcessor for live data.
        system_graph: Optional SystemGraph for configuration.
        port: Port to run dashboard on.
        debug: Enable debug mode.

    Returns:
        Configured Dash app.
    """
    app = Dash(__name__, title="Orpheus Failure Prediction")

    # Store for data (in production, use a proper store)
    app.processor = processor
    app.system_graph = system_graph or SystemGraph.default()
    app.predictions_history: list[dict] = []
    app.alerts_history: list[dict] = []

    # Layout
    app.layout = create_layout()

    # Register callbacks
    register_callbacks(app)

    return app


def create_layout() -> html.Div:
    """Create the dashboard layout."""
    return html.Div(
        [
            # Header
            html.Div(
                [
                    html.H1("Orpheus Failure Prediction Dashboard"),
                    html.Div(id="system-status", className="status-badge"),
                ],
                className="header",
            ),
            # Interval for updates
            dcc.Interval(id="interval-component", interval=1000, n_intervals=0),
            # Main content
            html.Div(
                [
                    # Left panel - Overview
                    html.Div(
                        [
                            html.H3("System Overview"),
                            html.Div(id="overview-content"),
                            html.Hr(),
                            html.H3("Recent Alerts"),
                            html.Div(id="alerts-list"),
                        ],
                        className="left-panel",
                    ),
                    # Center panel - Visualizations
                    html.Div(
                        [
                            # Score timeline
                            html.Div(
                                [
                                    html.H3("Failure Scores Over Time"),
                                    dcc.Graph(id="scores-timeline"),
                                ],
                                className="chart-container",
                            ),
                            # Topic scores
                            html.Div(
                                [
                                    html.H3("Topic Health"),
                                    dcc.Graph(id="topic-health"),
                                ],
                                className="chart-container",
                            ),
                        ],
                        className="center-panel",
                    ),
                    # Right panel - Details
                    html.Div(
                        [
                            html.H3("Topic Details"),
                            dcc.Dropdown(
                                id="topic-selector",
                                placeholder="Select topic...",
                            ),
                            html.Div(id="topic-details"),
                            html.Hr(),
                            html.H3("Detector Breakdown"),
                            dcc.Graph(id="detector-breakdown"),
                        ],
                        className="right-panel",
                    ),
                ],
                className="main-content",
            ),
            # Hidden stores
            dcc.Store(id="predictions-store"),
            dcc.Store(id="alerts-store"),
        ],
        className="dashboard",
        style={
            "fontFamily": "Arial, sans-serif",
            "padding": "20px",
            "backgroundColor": "#f5f5f5",
        },
    )


def register_callbacks(app: Dash) -> None:
    """Register all dashboard callbacks."""

    @app.callback(
        Output("predictions-store", "data"),
        Output("alerts-store", "data"),
        Output("topic-selector", "options"),
        Input("interval-component", "n_intervals"),
    )
    def update_data(n_intervals):
        """Fetch latest data."""
        if app.processor is None:
            # Demo data
            return _get_demo_data()

        # Get live data
        predictions = app.processor.get_latest_predictions()
        status = app.processor.get_current_status()

        # Convert to serializable format
        pred_data = {
            topic: pred.to_dict() for topic, pred in predictions.items()
        }

        # Get topics
        topics = list(predictions.keys()) or list(status.get("topics", {}).keys())
        topic_options = [{"label": t, "value": t} for t in sorted(topics)]

        return pred_data, app.alerts_history[-50:], topic_options

    @app.callback(
        Output("system-status", "children"),
        Output("system-status", "style"),
        Input("predictions-store", "data"),
    )
    def update_system_status(predictions):
        """Update system status badge."""
        if not predictions:
            return "No Data", {"backgroundColor": "#999", "color": "white", "padding": "10px", "borderRadius": "5px"}

        # Determine overall status
        max_score = max(p.get("overall_score", 0) for p in predictions.values())

        if max_score >= 0.6:
            return "CRITICAL", {"backgroundColor": "#dc3545", "color": "white", "padding": "10px", "borderRadius": "5px", "fontWeight": "bold"}
        elif max_score >= 0.3:
            return "WARNING", {"backgroundColor": "#ffc107", "color": "black", "padding": "10px", "borderRadius": "5px", "fontWeight": "bold"}
        else:
            return "HEALTHY", {"backgroundColor": "#28a745", "color": "white", "padding": "10px", "borderRadius": "5px", "fontWeight": "bold"}

    @app.callback(
        Output("overview-content", "children"),
        Input("predictions-store", "data"),
    )
    def update_overview(predictions):
        """Update overview panel."""
        if not predictions:
            return html.P("No data available")

        n_topics = len(predictions)
        n_healthy = sum(1 for p in predictions.values() if p.get("overall_score", 0) < 0.3)
        n_warning = sum(1 for p in predictions.values() if 0.3 <= p.get("overall_score", 0) < 0.6)
        n_critical = sum(1 for p in predictions.values() if p.get("overall_score", 0) >= 0.6)

        return html.Div(
            [
                html.P(f"Total Topics: {n_topics}"),
                html.P(f"Healthy: {n_healthy}", style={"color": "green"}),
                html.P(f"Warning: {n_warning}", style={"color": "orange"}),
                html.P(f"Critical: {n_critical}", style={"color": "red"}),
            ]
        )

    @app.callback(
        Output("alerts-list", "children"),
        Input("alerts-store", "data"),
    )
    def update_alerts_list(alerts):
        """Update alerts list."""
        if not alerts:
            return html.P("No recent alerts")

        alert_items = []
        for alert in reversed(alerts[-10:]):
            level = alert.get("alert_level", "info")
            color = {"critical": "red", "warning": "orange", "info": "gray"}.get(level, "gray")

            alert_items.append(
                html.Div(
                    [
                        html.Span(f"[{level.upper()}]", style={"color": color, "fontWeight": "bold"}),
                        html.Span(f" {alert.get('topic', 'Unknown')}"),
                        html.Br(),
                        html.Small(f"Score: {alert.get('overall_score', 0):.2f}"),
                    ],
                    style={"marginBottom": "10px", "padding": "5px", "backgroundColor": "white", "borderRadius": "3px"},
                )
            )

        return alert_items

    @app.callback(
        Output("scores-timeline", "figure"),
        Input("predictions-store", "data"),
    )
    def update_scores_timeline(predictions):
        """Update scores timeline chart."""
        if not predictions:
            return go.Figure()

        # Create timeline data
        data = []
        for topic, pred in predictions.items():
            data.append({
                "topic": topic.split("/")[-1],  # Short name
                "overall_score": pred.get("overall_score", 0),
                "corruption_score": pred.get("corruption_score", 0),
                "dropout_score": pred.get("dropout_score", 0),
                "drift_score": pred.get("drift_score", 0),
            })

        df = pd.DataFrame(data)

        fig = px.bar(
            df,
            x="topic",
            y=["corruption_score", "dropout_score", "drift_score"],
            title="Detector Scores by Topic",
            labels={"value": "Score", "variable": "Detector"},
            barmode="stack",
        )

        fig.update_layout(
            xaxis_tickangle=-45,
            showlegend=True,
            height=300,
        )

        return fig

    @app.callback(
        Output("topic-health", "figure"),
        Input("predictions-store", "data"),
    )
    def update_topic_health(predictions):
        """Update topic health heatmap."""
        if not predictions:
            return go.Figure()

        # Prepare data
        topics = list(predictions.keys())
        short_names = [t.split("/")[-1] for t in topics]
        scores = [predictions[t].get("overall_score", 0) for t in topics]

        # Create color scale
        colors = ["green" if s < 0.3 else "orange" if s < 0.6 else "red" for s in scores]

        fig = go.Figure(
            data=[
                go.Bar(
                    x=short_names,
                    y=scores,
                    marker_color=colors,
                    text=[f"{s:.2f}" for s in scores],
                    textposition="auto",
                )
            ]
        )

        fig.update_layout(
            title="Overall Health Score by Topic",
            xaxis_title="Topic",
            yaxis_title="Score",
            yaxis_range=[0, 1],
            xaxis_tickangle=-45,
            height=300,
        )

        # Add threshold lines
        fig.add_hline(y=0.3, line_dash="dash", line_color="orange", annotation_text="Warning")
        fig.add_hline(y=0.6, line_dash="dash", line_color="red", annotation_text="Critical")

        return fig

    @app.callback(
        Output("topic-details", "children"),
        Input("topic-selector", "value"),
        Input("predictions-store", "data"),
    )
    def update_topic_details(selected_topic, predictions):
        """Update topic details panel."""
        if not selected_topic or not predictions:
            return html.P("Select a topic to view details")

        pred = predictions.get(selected_topic, {})

        details = [
            html.H4(selected_topic),
            html.P(f"Overall Score: {pred.get('overall_score', 0):.3f}"),
            html.P(f"Alert Level: {pred.get('alert_level', 'N/A')}"),
            html.Hr(),
            html.H5("Detector Scores:"),
            html.Ul([
                html.Li(f"Corruption: {pred.get('corruption_score', 0):.3f}"),
                html.Li(f"Dropout: {pred.get('dropout_score', 0):.3f}"),
                html.Li(f"Drift: {pred.get('drift_score', 0):.3f}"),
            ]),
        ]

        # Add alert counts
        n_corruption = len(pred.get("corruption_alerts", []))
        n_dropout = len(pred.get("dropout_alerts", []))
        n_drift = len(pred.get("drift_alerts", []))

        details.extend([
            html.Hr(),
            html.H5("Active Alerts:"),
            html.Ul([
                html.Li(f"Corruption: {n_corruption}"),
                html.Li(f"Dropout: {n_dropout}"),
                html.Li(f"Drift: {n_drift}"),
            ]),
        ])

        return details

    @app.callback(
        Output("detector-breakdown", "figure"),
        Input("topic-selector", "value"),
        Input("predictions-store", "data"),
    )
    def update_detector_breakdown(selected_topic, predictions):
        """Update detector breakdown chart."""
        if not selected_topic or not predictions:
            return go.Figure()

        pred = predictions.get(selected_topic, {})

        fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Corruption", "Dropout", "Drift"],
                    values=[
                        pred.get("corruption_score", 0),
                        pred.get("dropout_score", 0),
                        pred.get("drift_score", 0),
                    ],
                    hole=0.4,
                )
            ]
        )

        fig.update_layout(
            title=f"Score Breakdown: {selected_topic.split('/')[-1]}",
            height=250,
        )

        return fig


def _get_demo_data():
    """Generate demo data for testing."""
    demo_topics = [
        "/orpheus/sensors/imu",
        "/orpheus/sensors/heading",
        "/orpheus/sensors/dvl_velocity",
        "/orpheus/sensors/dvl_altitude",
        "/orpheus/environment/sensors/ctd_data",
    ]

    predictions = {}
    for topic in demo_topics:
        score = np.random.uniform(0, 0.5)
        predictions[topic] = {
            "topic": topic,
            "timestamp": datetime.now().timestamp(),
            "overall_score": score,
            "alert_level": "critical" if score > 0.6 else "warning" if score > 0.3 else "info",
            "corruption_score": np.random.uniform(0, 0.3),
            "dropout_score": np.random.uniform(0, 0.3),
            "drift_score": np.random.uniform(0, 0.3),
            "corruption_alerts": [],
            "dropout_alerts": [],
            "drift_alerts": [],
        }

    topic_options = [{"label": t, "value": t} for t in demo_topics]
    alerts = []

    return predictions, alerts, topic_options


def main():
    """Run the dashboard."""
    import argparse

    parser = argparse.ArgumentParser(description="Orpheus Failure Prediction Dashboard")
    parser.add_argument("--port", type=int, default=8050, help="Port to run on")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    args = parser.parse_args()

    print(f"Starting dashboard on http://localhost:{args.port}")
    app = create_dashboard(port=args.port, debug=args.debug)
    app.run(debug=args.debug, port=args.port)


if __name__ == "__main__":
    main()
