"""Plotly figures. Thin marks, recessive grid, one colour per job, status colours only for verdicts."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.graph_objects as go

from .theme import BAR_COLOR, GRID, HEADING, INK, MUTED, SERIES, STATUS, SURFACE

FONT = dict(family="Manrope, system-ui, sans-serif", size=12, color=INK)


def _layout(fig: go.Figure, *, height: int, title: str | None = None, **kwargs) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=40 if title else 8, b=8),
        title=dict(text=title, font=dict(size=14, color=INK), x=0, xanchor="left") if title else None,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=FONT,
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=GRID, font=dict(family=FONT["family"], color=INK)),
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
        label = dict(annotation_text=scenario.replace("_", " "), annotation_position="top left",
                     annotation_font=dict(size=10, color=MUTED)) if annotate else {}
        fig.add_vrect(x0=start, x1=end, fillcolor=STATUS["anomaly"]["color"], opacity=0.08, line_width=0, **label)


def event_timeline(events: pd.DataFrame, windows: list[tuple[datetime, datetime, str]]) -> go.Figure:
    """Strip plot: one row per log, one dot per event; injected anomaly windows shaded."""
    data = events.dropna(subset=["timestamp"])
    data = data[data["timestamp"].dt.year >= 2015]  # invalid-clock events (year 2000) would squash the axis
    fig = go.Figure(
        go.Scatter(
            x=data["timestamp"], y=data["log"], mode="markers",
            marker=dict(size=8, color=SERIES, opacity=0.85, line=dict(width=1.5, color=SURFACE)),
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


def dl_scores(units: pd.DataFrame, threshold: float | None) -> go.Figure:
    """DL reconstruction error of every log sequence over time (log scale), with the calibrated threshold.
    Marker shape and colour give the outcome; position above the threshold means "unusual"."""
    data = units.dropna(subset=["dl_score"]).copy()
    data["dl_plot"] = pd.to_numeric(data["dl_score"], errors="coerce").clip(lower=1e-3)
    times = pd.to_datetime(data.get("start_time"), errors="coerce") if "start_time" in data else None
    use_time = times is not None and times.notna().all() and (times.dt.year >= 2015).all()
    data["x"] = times if use_time else data["unit_id"]
    data["period"] = (
        pd.to_datetime(data["start_time"], errors="coerce").dt.strftime("%d %b %H:%M") + " → "
        + pd.to_datetime(data["end_time"], errors="coerce").dt.strftime("%d %b %H:%M")
    ).fillna("") if "start_time" in data else ""
    fig = go.Figure()
    labels = data["display_label"] if "display_label" in data else data["final_label"].fillna("not_analyzed")
    symbols = {"anomaly": "triangle-up", "needs_review": "diamond", "non_anomaly": "circle", "dl_flagged": "diamond-open"}
    for key in ("dl_below", "not_analyzed", "dl_flagged", "non_anomaly", "needs_review", "anomaly"):
        part = data[labels == key]
        if part.empty:
            continue
        spec = STATUS[key]
        filled = key in ("anomaly", "needs_review", "non_anomaly")
        fig.add_trace(go.Scatter(
            x=part["x"], y=part["dl_plot"], mode="markers", name=spec["label"],
            marker=dict(size=11 if filled else 9, color=spec["color"], symbol=symbols.get(key, "circle-open"),
                        line=dict(width=1.5, color=SURFACE if filled else spec["color"])),
            customdata=part[["unit_id", "dl_score", "period"]],
            hovertemplate="<b>%{customdata[0]}</b> %{customdata[2]}<br>DL reconstruction error: "
                          "%{customdata[1]:.3g}<extra></extra>",
        ))
    if threshold:
        fig.add_hline(y=threshold, line=dict(color=MUTED, width=1, dash="dot"),
                      annotation_text=f"threshold {threshold:.3g} (healthy meters, p99)", annotation_position="top left",
                      annotation_font=dict(size=10, color=MUTED))
    fig.update_yaxes(type="log", title_text="reconstruction error (log)")
    fig.update_xaxes(showticklabels=bool(use_time), title_text="sequence start" if use_time else "log sequences (chronological)")
    fig.update_layout(legend=dict(orientation="h", y=1.1, x=0, font=dict(size=11)))
    return _layout(fig, height=300)


def profile_chart(frame: pd.DataFrame, columns: list[str], windows: list[tuple[datetime, datetime, str]]) -> go.Figure:
    """Load-profile columns over time (one line each, same unit expected), with voltage limits when relevant."""
    fig = go.Figure()
    palette = (SERIES, "#45CBC6", "#A98BEA", "#E2A25A")
    for index, column in enumerate(columns[:4]):
        fig.add_trace(go.Scatter(
            x=frame["Clock"], y=frame[column], mode="lines", name=column,
            line=dict(width=2 if index == 0 else 1.6, color=palette[index]),
            hovertemplate="%{x|%d %b %Y %H:%M}<br>" + column + ": %{y}<extra></extra>",
        ))
    if any("voltage" in column.lower() for column in columns):
        for limit, label in ((253, "253 V"), (207, "207 V")):
            fig.add_hline(y=limit, line=dict(color=MUTED, width=1, dash="dot"), annotation_text=label,
                          annotation_position="top right", annotation_font=dict(size=10, color=MUTED))
    _shade_windows(fig, windows, annotate=False)
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11)), showlegend=len(columns) > 1)
    return _layout(fig, height=280)


# ------------------------------------------------------------------ result charts (original application)

PIE_ORDER = (("anomaly", "Anomaly"), ("needs_review", "To review"), ("non_anomaly", "Non-anomaly"))


def verdict_pie(counts: dict[str, int]) -> go.Figure:
    """Share of the final verdicts, labelled on the slices (colour never carries the meaning alone)."""
    keys = [(key, name) for key, name in PIE_ORDER if counts.get(key)]
    fig = go.Figure(go.Pie(
        labels=[name for _, name in keys], values=[counts[key] for key, _ in keys], sort=False, direction="clockwise",
        marker=dict(colors=[STATUS[key]["color"] for key, _ in keys], line=dict(color=SURFACE, width=2)),
        textinfo="label+percent", texttemplate="<b>%{label}</b><br>%{percent:.1%}", textposition="auto",
        insidetextfont=dict(color="#101927", size=12), outsidetextfont=dict(color=INK, size=12),
        hovertemplate="%{label}: %{value} unit(s)<extra></extra>",
    ))
    return _layout(fig, height=280, showlegend=False)


def rules_bar(items: list[tuple[str, int]]) -> go.Figure:
    """Anomalies per violated requirement (or DL-only), one bar each, value on top."""
    names = [name for name, _ in items][:8]
    values = [count for _, count in items][:8]
    fig = go.Figure(go.Bar(
        x=names, y=values, marker=dict(color=BAR_COLOR, cornerradius=4), text=values, textposition="outside",
        textfont=dict(color=HEADING, size=12), hovertemplate="%{x}: %{y} anomaly(ies)<extra></extra>", width=0.45,
    ))
    fig.update_yaxes(title_text="anomalies", dtick=1, rangemode="tozero")
    fig.update_xaxes(title_text="violated requirement")
    return _layout(fig, height=280, showlegend=False)
