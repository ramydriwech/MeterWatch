"""Plotly figures. Thin marks, recessive grid, one colour per job, status colours only for verdicts."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.graph_objects as go

from .theme import GRID, INK, MUTED, SERIES, STATUS

FONT = dict(family="Manrope, system-ui, sans-serif", size=12, color=INK)


def _layout(fig: go.Figure, *, height: int, title: str | None = None, **kwargs) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=40 if title else 8, b=8),
        title=dict(text=title, font=dict(size=14, color=INK), x=0, xanchor="left") if title else None,
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=FONT,
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(family=FONT["family"], color=INK)),
        **kwargs,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
    return fig


def _shade_windows(fig: go.Figure, windows: list[tuple[datetime, datetime, str]], *, annotate: bool = True) -> None:
    for start, end, scenario in windows:
        if start.year < 2015:  # clock-rollback events carry an invalid 2000 timestamp
            continue
        if end <= start:
            end = start + pd.Timedelta(hours=1)
        fig.add_vrect(
            x0=start, x1=end, fillcolor=STATUS["anomaly"]["color"], opacity=0.08, line_width=0,
            annotation_text=scenario.replace("_", " ") if annotate else None,
            annotation_position="top left", annotation_font=dict(size=10, color=MUTED),
        )


def event_timeline(events: pd.DataFrame, windows: list[tuple[datetime, datetime, str]]) -> go.Figure:
    """Strip plot: one row per log, one dot per event; injected anomaly windows shaded."""
    data = events.dropna(subset=["timestamp"])
    data = data[data["timestamp"].dt.year >= 2015]  # invalid-clock events (year 2000) would squash the axis
    fig = go.Figure(
        go.Scatter(
            x=data["timestamp"], y=data["log"], mode="markers",
            marker=dict(size=8, color=SERIES, opacity=0.75, line=dict(width=1.5, color="white")),
            customdata=data[["code", "event"]],
            hovertemplate="<b>%{customdata[0]} · %{customdata[1]}</b><br>%{y}<br>%{x|%d %b %Y %H:%M:%S}<extra></extra>",
            name="Events",
        )
    )
    _shade_windows(fig, windows)
    fig.update_yaxes(categoryorder="array", categoryarray=sorted(data["log"].unique(), reverse=True), gridcolor=GRID)
    return _layout(fig, height=320, showlegend=False)


def voltage_profile(frame: pd.DataFrame, windows: list[tuple[datetime, datetime, str]]) -> go.Figure:
    fig = go.Figure()
    if "Max voltage L1 (V)" in frame:
        fig.add_trace(go.Scatter(
            x=frame["Clock"], y=frame["Max voltage L1 (V)"], mode="lines", line=dict(width=2, color=SERIES),
            name="Max voltage L1", hovertemplate="%{x|%d %b %H:%M}<br>Max L1: %{y:.1f} V<extra></extra>",
        ))
    for limit, label in ((253, "253 V upper limit"), (207, "207 V lower limit")):
        fig.add_hline(y=limit, line=dict(color=MUTED, width=1, dash="dot"), annotation_text=label,
                      annotation_position="top right", annotation_font=dict(size=10, color=MUTED))
    _shade_windows(fig, [w for w in windows if "voltage" in w[2]], annotate=False)
    fig.update_yaxes(title_text="V", range=[180, 275])
    return _layout(fig, height=260, showlegend=False)


def verdict_bar(counts: dict[str, int]) -> go.Figure:
    """One horizontal segmented bar of final verdicts (status colours + labels)."""
    order = ["anomaly", "needs_review", "non_anomaly", "dl_below", "not_analyzed"]
    total = sum(counts.get(k, 0) for k in order) or 1
    fig = go.Figure()
    for key in order:
        value = counts.get(key, 0)
        if not value:
            continue
        spec = STATUS[key]
        fig.add_trace(go.Bar(
            x=[value], y=[""], orientation="h", name=f'{spec["icon"]} {spec["label"]}',
            marker=dict(color=spec["color"], line=dict(color="white", width=2)),
            text=f'{spec["label"]} · {value}' if value / total > 0.12 else "", textposition="inside",
            insidetextanchor="middle", textfont=dict(color="white" if key in ("anomaly", "needs_review", "non_anomaly") else INK, size=12),
            hovertemplate=f'{spec["label"]}: {value} unit(s)<extra></extra>',
        ))
    fig.update_layout(barmode="stack", legend=dict(orientation="h", y=-0.35, x=0, font=dict(size=11)))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig, height=120)


def dl_scores(units: pd.DataFrame, threshold: float | None) -> go.Figure:
    """DL reconstruction error per log sequence (log scale) with the decision threshold."""
    data = units.dropna(subset=["dl_score"]).copy()
    data["dl_plot"] = data["dl_score"].clip(lower=1e-3)
    fig = go.Figure()
    labels = data["display_label"] if "display_label" in data else data["final_label"].fillna("not_analyzed")
    for key in ("dl_below", "not_analyzed", "non_anomaly", "needs_review", "anomaly"):
        part = data[labels == key]
        if part.empty:
            continue
        spec = STATUS[key]
        fig.add_trace(go.Scatter(
            x=part["unit_id"], y=part["dl_plot"], mode="markers", name=f'{spec["icon"]} {spec["label"]}',
            marker=dict(size=10 if key not in ("not_analyzed", "dl_below") else 8, color=spec["color"],
                        symbol={"anomaly": "triangle-up", "needs_review": "diamond", "non_anomaly": "circle"}.get(key, "circle-open"),
                        line=dict(width=1.5, color="white" if key not in ("not_analyzed", "dl_below") else spec["color"])),
            customdata=part[["dl_score"]],
            hovertemplate="<b>%{x}</b><br>DL reconstruction error: %{customdata[0]:.3g}<extra></extra>",
        ))
    if threshold:
        fig.add_hline(y=threshold, line=dict(color=MUTED, width=1, dash="dot"),
                      annotation_text=f"DL threshold {threshold:.3g}", annotation_position="top left",
                      annotation_font=dict(size=10, color=MUTED))
    fig.update_yaxes(type="log", title_text="reconstruction error (log)")
    fig.update_xaxes(showticklabels=False, title_text="log sequences (chronological)")
    fig.update_layout(legend=dict(orientation="h", y=1.08, x=0, font=dict(size=11)))
    return _layout(fig, height=300)
