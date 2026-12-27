"""Plotly figures for the Results page. One accent marks the pick; everything else is gray."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from recipe_rag.schema import ARM_LABELS

LIGHT = {"surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e7e7e7", "accent": "#257de0", "other": "#8a8a8a"}
DARK = {"surface": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#303030", "accent": "#338ced", "other": "#8a8a8a"}


def _palette() -> dict:
    return DARK if st.context.theme.type == "dark" else LIGHT


def _style(fig: go.Figure, c: dict, height: int, **layout) -> go.Figure:
    fig.update_layout(height=height, showlegend=False, paper_bgcolor=c["surface"], plot_bgcolor=c["surface"],
                      font={"family": "system-ui, -apple-system, 'Segoe UI', sans-serif", "size": 13, "color": c["ink"]},
                      margin={"l": 10, "r": 20, "t": 10, "b": 45}, **layout)
    axis = {"gridcolor": c["grid"], "zeroline": False, "tickfont": {"color": c["muted"]}, "title_font": {"color": c["muted"], "size": 13}}
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis, automargin=True)
    return fig


def _intervals(names, values, los, his, colors, hover, c, height) -> go.Figure:
    fig = go.Figure()
    for name, v, lo, hi, color, text in zip(names, values, los, his, colors, hover, strict=True):
        fig.add_scatter(x=[lo, hi], y=[name, name], mode="lines", line={"color": color, "width": 2}, hoverinfo="skip")
        fig.add_scatter(x=[v], y=[name], mode="markers", hovertemplate=text + "<extra></extra>",
                        marker={"size": 11, "color": color, "line": {"color": c["surface"], "width": 2}})
    _style(fig, c, height)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont={"color": c["ink"]})
    return fig


def pass_rates(setups: list[dict], pick: str) -> go.Figure:
    c = _palette()
    rows = [s for s in setups if s["pass"]["rate"] is not None]
    names = [s["label"] + (" (pick)" if s["key"] == pick else "") for s in rows]
    p = [s["pass"] for s in rows]
    hover = [f"<b>{x['rate']:.0%}</b> ({x['lo']:.0%} to {x['hi']:.0%})<br>{n}, n = {x['n']}" for n, x in zip(names, p, strict=True)]
    fig = _intervals(names, [x["rate"] for x in p], [x["lo"] for x in p], [x["hi"] for x in p],
                     [c["accent"] if s["key"] == pick else c["other"] for s in rows], hover, c, 80 + 44 * len(rows))
    fig.update_xaxes(range=[0, 1], tickformat=".0%", title="Answers that meet every stated limit")
    return fig


def contrasts(rows: list[dict]) -> go.Figure:
    c = _palette()
    names = [f"{ARM_LABELS[r['a']]}<br>vs {ARM_LABELS[r['b']]}" for r in rows]
    scaled = [(r["diff"] * 100, r["lo"] * 100, r["hi"] * 100) for r in rows]
    hover = [f"<b>{d:+.0f} points</b> ({lo:+.0f} to {hi:+.0f})<br>{n}" for n, (d, lo, hi) in zip(names, scaled, strict=True)]
    fig = _intervals(names, *zip(*scaled, strict=True), [c["accent"] if r["primary"] else c["other"] for r in rows], hover, c, 80 + 54 * len(rows))
    fig.add_vline(x=0, line={"color": c["muted"], "width": 1.5, "dash": "6px,4px"}, layer="below",
                  annotation={"text": "No difference: 0", "font": {"color": c["muted"], "size": 12}, "yanchor": "bottom"})
    fig.update_layout(margin_t=30)
    fig.update_xaxes(title="Difference in pass rate, points", tickformat="d",
                     range=[min(0, *(lo for _, lo, _ in scaled)) - 5, max(0, *(hi for *_, hi in scaled)) + 5])
    return fig


def tradeoff(setups: list[dict], pick: str, field: str, title: str, unit: str) -> go.Figure:
    c = _palette()
    rows = sorted((s for s in setups if s["pass"]["rate"] is not None), key=lambda s: s[field])
    fig = go.Figure()
    top = max((s[field] for s in rows), default=1) or 1
    label_y, floor = {}, -1.0  # stack labels from the bottom up so close points do not print over each other
    for s in sorted(rows, key=lambda s: s["pass"]["rate"]):
        floor = label_y[s["key"]] = max(s["pass"]["rate"], floor + 0.065)
    for s in rows:
        p, x, color = s["pass"], s[field], c["accent"] if s["key"] == pick else c["other"]
        name = s["label"] + (" (pick)" if s["key"] == pick else "")
        fig.add_scatter(x=[x, x], y=[p["lo"], p["hi"]], mode="lines", line={"color": color, "width": 1.5}, opacity=0.5, hoverinfo="skip")
        near = [r[field] for r in rows if abs(r["pass"]["rate"] - p["rate"]) < 0.13]
        left = x > top / 2
        fig.add_annotation(x=min(near) if left else max(near), y=label_y[s["key"]], text=name, showarrow=False, xanchor="right" if left else "left",
                           xshift=-10 if left else 10, font={"color": c["ink"], "size": 12})
        fig.add_scatter(x=[x], y=[p["rate"]], mode="markers",
                        marker={"size": 12, "color": color, "line": {"color": c["surface"], "width": 2}},
                        hovertemplate=f"<b>{p['rate']:.0%}</b> at {x:.2f} {unit}<br>{name}<extra></extra>")
    _style(fig, c, 380, hovermode="closest", hoverdistance=24)
    fig.update_xaxes(title=title, range=[0, top * 1.1])
    fig.update_yaxes(range=[0, 1], tickformat=".0%", title="Pass rate")
    return fig
