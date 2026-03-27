"""
Options Strategy Payoff Analyzer — Python / Dash
=================================================
Install dependencies:
    pip install dash dash-bootstrap-components plotly

Run:
    python options_payoff.py

Then open http://127.0.0.1:8050 in your browser.
"""

import json
import os
from dotenv import load_dotenv
load_dotenv()
import numpy as np
import plotly.graph_objects as go
import dash
from dash import dcc, html, Input, Output, State, ctx, ALL, MATCH
import dash_bootstrap_components as dbc
from flask import redirect, url_for, request, render_template_string
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user

# ─── Schwab color palette ─────────────────────────────────────────────────────
NAVY       = "#00274c"
NAVY_DARK  = "#001a36"
BLUE       = "#0058a3"
BLUE_LT    = "#e8f0f8"
GREEN      = "#007a3d"
GREEN_LT   = "#e6f4ed"
RED        = "#c0392b"
RED_LT     = "#fdecea"
ORANGE     = "#d35400"
TEXT       = "#1a1a1a"
TEXT_MID   = "#444c58"
TEXT_LIGHT = "#6b7280"
BORDER     = "#d0d5dd"
BORDER_LT  = "#e8edf2"
BG         = "#f4f6f9"
BG_WHITE   = "#ffffff"
BG_HEADER  = "#f9fafb"

STRATEGY_PALETTE = [
    "#0058a3", "#007a3d", "#c0392b", "#7c3aed",
    "#d35400", "#0891b2", "#be185d", "#15803d",
]

# ─── Option math ──────────────────────────────────────────────────────────────
LEG_META = {
    "Call Long":  {"type": "call", "dir":  1},
    "Call Short": {"type": "call", "dir": -1},
    "Put Long":   {"type": "put",  "dir":  1},
    "Put Short":  {"type": "put",  "dir": -1},
}

PRESETS = {
    "Iron Condor": [
        {"type": "Put Long",   "strike": 90,  "premium": 1.5},
        {"type": "Put Short",  "strike": 95,  "premium": 3.0},
        {"type": "Call Short", "strike": 105, "premium": 3.0},
        {"type": "Call Long",  "strike": 110, "premium": 1.5},
    ],
}


def leg_pnl(leg, prices):
    """Return P&L array for a single leg across a price array."""
    meta  = LEG_META.get(leg["type"], LEG_META["Call Long"])
    K     = float(leg.get("strike",  100))
    prem  = float(leg.get("premium",   0))
    if meta["type"] == "call":
        intrinsic = np.maximum(0, prices - K)
    else:
        intrinsic = np.maximum(0, K - prices)
    return meta["dir"] * (intrinsic - prem)


def strategy_pnl(legs, prices, contracts=1):
    """Combined P&L for a strategy across a price array."""
    return sum(leg_pnl(l, prices) for l in legs) * contracts * 100


def strategy_theoretical_extremes(legs, contracts):
    """
    Return (max_gain, max_loss) analytically.
    np.inf / -np.inf means truly unlimited.

    The combined payoff is piecewise-linear with breakpoints at each strike
    and at S=0.  The only way to get unlimited gain is a net positive call
    delta; the only way to get unlimited loss is a net negative call delta
    (short calls dominate).  Put payoffs are always bounded because S >= 0.
    """
    if not legs:
        return 0.0, 0.0

    # Net call direction: +1 per long call, -1 per short call
    net_call_dir = sum(
        LEG_META.get(l["type"], LEG_META["Call Long"])["dir"]
        for l in legs
        if LEG_META.get(l["type"], LEG_META["Call Long"])["type"] == "call"
    )

    # Evaluate at S=0 and every strike — those are all the piecewise breakpoints
    key_prices = np.array([0.0] + [float(l["strike"]) for l in legs])
    key_pnls = strategy_pnl(legs, key_prices, contracts)

    local_max = float(np.max(key_pnls))
    local_min = float(np.min(key_pnls))

    max_gain = np.inf   if net_call_dir > 0 else local_max
    max_loss = -np.inf  if net_call_dir < 0 else local_min

    return max_gain, max_loss


def find_breakevens(prices, pnl):
    bes = []
    for i in range(1, len(pnl)):
        a, b = pnl[i-1], pnl[i]
        if (a < 0 <= b) or (a >= 0 > b):
            t = -a / (b - a)
            bes.append(round(prices[i-1] + t*(prices[i]-prices[i-1]), 2))
    return bes


def fmt_pnl(v):
    if not np.isfinite(v):
        return "Unlimited"
    sign = "+" if v >= 0 else "−"
    return f"{sign}${abs(v):.2f}"


# ─── Initial state ────────────────────────────────────────────────────────────
INITIAL_STRATEGIES = []

_counter = [10]
def new_id(prefix="x"):
    _counter[0] += 1
    return f"{prefix}{_counter[0]}"


# ─── Styles ───────────────────────────────────────────────────────────────────
LABEL_STYLE = {
    "fontSize": "10px", "fontWeight": "700", "color": TEXT_LIGHT,
    "textTransform": "uppercase", "letterSpacing": "0.5px", "marginBottom": "3px",
}
INPUT_STYLE = {
    "border": f"1px solid {BORDER}", "borderRadius": "3px",
    "padding": "5px 8px", "fontSize": "13px", "width": "100%",
    "color": TEXT, "backgroundColor": BG_WHITE,
}
CARD_STYLE = {
    "background": BG_WHITE, "border": f"1px solid {BORDER_LT}",
    "borderRadius": "4px", "padding": "12px 16px",
}
SECTION_HEADER_STYLE = {
    "fontSize": "11px", "fontWeight": "700", "color": TEXT_MID,
    "textTransform": "uppercase", "letterSpacing": "0.8px",
    "padding": "8px 12px", "background": BG_HEADER,
    "borderBottom": f"1px solid {BORDER_LT}",
}


# ─── Layout helpers ───────────────────────────────────────────────────────────
def make_stat_card(label, value, color=TEXT):
    return html.Div([
        html.Div(label, style={**LABEL_STYLE, "marginBottom": "6px"}),
        html.Div(value, style={
            "fontSize": "16px", "fontWeight": "700", "color": color,
            "fontFamily": "Courier New, monospace",
            "overflow": "hidden", "textOverflow": "ellipsis", "whiteSpace": "nowrap",
        }),
    ], style={**CARD_STYLE, "flex": "1", "minWidth": "0"})


def make_leg_editor(sid, leg, idx):
    lid = leg["id"]
    badge_colors = {
        "Call Long":  (BLUE_LT,  BLUE),
        "Call Short": (RED_LT,   RED),
        "Put Long":   (GREEN_LT, GREEN),
        "Put Short":  ("#fff7ed", ORANGE),
    }
    bg, fg = badge_colors.get(leg["type"], (BLUE_LT, BLUE))
    badge_label = {"Call Long": "C+", "Call Short": "C−", "Put Long": "P+", "Put Short": "P−"}.get(leg["type"], "?")

    return html.Div([
        # Header row
        html.Div([
            html.Div([
                html.Span(badge_label, style={
                    "background": bg, "color": fg, "fontWeight": "700",
                    "fontSize": "10px", "padding": "2px 6px", "borderRadius": "2px",
                }),
                html.Span(f"Leg {idx+1}", style={"fontSize": "11px", "color": TEXT_LIGHT, "marginLeft": "6px"}),
            ], style={"display": "flex", "alignItems": "center"}),
            html.Button("✕", id={"type": "rm-leg", "sid": sid, "lid": lid},
                style={"background": "none", "border": "none", "cursor": "pointer",
                       "color": RED, "fontSize": "14px", "lineHeight": "1", "padding": "0 2px"}),
        ], style={"display": "flex", "justifyContent": "space-between", "marginBottom": "7px"}),

        # Type dropdown
        dcc.Dropdown(
            id={"type": "leg-type", "sid": sid, "lid": lid},
            options=[{"label": t, "value": t} for t in LEG_META.keys()],
            value=leg["type"], clearable=False,
            style={"fontSize": "13px", "marginBottom": "6px"},
        ),

        # Strike + Premium
        html.Div([
            html.Div([
                html.Div("Strike", style=LABEL_STYLE),
                dbc.InputGroup([
                    dbc.InputGroupText("$", style={"fontSize": "13px", "padding": "4px 7px"}),
                    dbc.Input(id={"type": "leg-strike", "sid": sid, "lid": lid},
                              type="number", value=leg["strike"], step=0.5,
                              debounce=True, style={"fontSize": "13px"}),
                ], size="sm"),
            ], style={"flex": "1"}),
            html.Div([
                html.Div("Premium", style=LABEL_STYLE),
                dbc.InputGroup([
                    dbc.InputGroupText("$", style={"fontSize": "13px", "padding": "4px 7px"}),
                    dbc.Input(id={"type": "leg-premium", "sid": sid, "lid": lid},
                              type="number", value=leg["premium"], step=0.01,
                              debounce=True, style={"fontSize": "13px"}),
                ], size="sm"),
            ], style={"flex": "1"}),
        ], style={"display": "flex", "gap": "8px"}),

    ], style={
        "border": f"1px solid {BORDER_LT}", "borderRadius": "4px",
        "padding": "9px 10px", "background": BG_HEADER, "marginBottom": "6px",
    })


def make_sidebar(strategies, active_sid):
    active = next((s for s in strategies if s["id"] == active_sid), strategies[0] if strategies else None)

    # Strategy tabs
    tabs = []
    for i, s in enumerate(strategies):
        col = STRATEGY_PALETTE[i % len(STRATEGY_PALETTE)]
        is_act = s["id"] == active_sid
        np_ = sum(
            LEG_META.get(l["type"], LEG_META["Call Long"])["dir"] *
            float(l.get("premium", 0)) * s["contracts"] * 100
            for l in s["legs"]
        )
        tabs.append(html.Div([
            html.Div([
                html.Div([
                    dcc.Checklist(
                        id={"type": "strat-visible", "sid": s["id"]},
                        options=[{"label": "", "value": "on"}],
                        value=["on"] if s["visible"] else [],
                        style={"display": "inline-block", "marginRight": "6px"},
                        inputStyle={"accentColor": col, "width": "13px", "height": "13px", "cursor": "pointer"},
                    ),
                    html.Span(s["name"], style={"fontWeight": "700", "color": col if is_act else TEXT, "fontSize": "13px"}),
                    *([ html.Span(s.get("underlying", ""), style={
                            "fontSize": "10px", "fontWeight": "700", "color": col,
                            "background": f"{col}18", "borderRadius": "2px",
                            "padding": "1px 5px", "marginLeft": "6px",
                        }) ] if s.get("underlying") else []),
                ], style={"display": "flex", "alignItems": "center"}),
                html.Button("×", id={"type": "rm-strat", "sid": s["id"]},
                    style={"background": "none", "border": "none", "cursor": "pointer",
                           "color": TEXT_LIGHT, "fontSize": "16px", "lineHeight": "1",
                           "padding": "0 2px"}
                ),
            ], style={"display": "flex", "justifyContent": "space-between", "alignItems": "center"}),
            html.Div([
                html.Span(f"{len(s['legs'])} leg{'s' if len(s['legs'])!=1 else ''}",
                          style={"fontSize": "11px", "color": TEXT_LIGHT}),
                html.Span(f"  ×{s['contracts']}",
                          style={"fontSize": "11px", "color": TEXT_LIGHT}),
                html.Span(f"  {'Credit' if np_>=0 else 'Debit'} ${abs(np_):.0f}",
                          style={"fontSize": "11px", "fontWeight": "700",
                                 "color": GREEN if np_>=0 else RED}),
            ], style={"marginTop": "4px"}),
        ], id={"type": "strat-tab", "sid": s["id"]},
        n_clicks=0,
        style={
            "border": f"1px solid {col if is_act else BORDER_LT}",
            "borderLeft": f"3px solid {col}",
            "borderRadius": "4px", "padding": "9px 11px",
            "background": f"{col}0d" if is_act else BG_WHITE,
            "cursor": "pointer", "marginBottom": "5px",
        }))

    # Leg editors
    leg_editors = []
    if active:
        for i, leg in enumerate(active["legs"]):
            leg_editors.append(make_leg_editor(active["id"], leg, i))

    # Cost breakdown
    breakdown_rows = []
    if active:
        badge_label = {"Call Long": "C+", "Call Short": "C−", "Put Long": "P+", "Put Short": "P−"}
        badge_colors = {
            "Call Long":  (BLUE_LT,  BLUE),
            "Call Short": (RED_LT,   RED),
            "Put Long":   (GREEN_LT, GREEN),
            "Put Short":  ("#fff7ed", ORANGE),
        }
        for leg in active["legs"]:
            d = LEG_META.get(leg["type"], LEG_META["Call Long"])
            cost = d["dir"] * float(leg.get("premium", 0)) * active["contracts"] * 100
            bg, fg = badge_colors.get(leg["type"], (BLUE_LT, BLUE))
            breakdown_rows.append(html.Div([
                html.Div([
                    html.Span(badge_label.get(leg["type"], "?"),
                        style={"background": bg, "color": fg, "fontWeight": "700",
                               "fontSize": "9px", "padding": "1px 5px", "borderRadius": "2px"}),
                    html.Span(f"@${leg['strike']} · ${float(leg.get('premium',0)):.2f}/sh",
                        style={"fontSize": "12px", "color": TEXT_MID, "marginLeft": "6px"}),
                ], style={"display": "flex", "alignItems": "center"}),
                html.Span(fmt_pnl(cost),
                    style={"fontFamily": "Courier New, monospace", "fontWeight": "700",
                           "fontSize": "12px", "color": GREEN if cost >= 0 else RED}),
            ], style={"display": "flex", "justifyContent": "space-between", "alignItems": "center",
                      "padding": "5px 0", "borderBottom": f"1px solid {BORDER_LT}"}))

        net = sum(
            LEG_META.get(l["type"], LEG_META["Call Long"])["dir"] *
            float(l.get("premium", 0)) * active["contracts"] * 100
            for l in active["legs"]
        )
        breakdown_rows.append(html.Div([
            html.Span("Net Premium", style={"fontWeight": "700", "fontSize": "13px"}),
            html.Span(fmt_pnl(net),
                style={"fontFamily": "Courier New, monospace", "fontWeight": "700",
                       "fontSize": "13px", "color": GREEN if net >= 0 else RED}),
        ], style={"display": "flex", "justifyContent": "space-between", "padding": "7px 0 2px"}))

    return html.Div([
        # Strategies header
        html.Div([
            html.Div("Strategies", style=SECTION_HEADER_STYLE),
            html.Div(tabs, style={"padding": "10px"}),
        ]),

        # Editor
        html.Div([
            # Section header
            html.Div(f"Edit: {active['name'] if active else ''}", style=SECTION_HEADER_STYLE) if active else html.Div(),

            # Name + underlying + contracts + spot
            html.Div([
                html.Div([
                    html.Div("Name", style=LABEL_STYLE),
                    dbc.Input(id="strat-name-input",
                              value=active["name"] if active else "",
                              debounce=True, style={"fontSize": "13px"}),
                ], style={"flex": "1"}),
                html.Div([
                    html.Div("Underlying", style=LABEL_STYLE),
                    dbc.Input(id="strat-underlying-input",
                              value=active.get("underlying", "") if active else "",
                              placeholder="e.g. AAPL",
                              debounce=True,
                              style={"fontSize": "13px", "textTransform": "uppercase"}),
                ], style={"width": "90px"}),
            ], style={"display": "flex", "gap": "8px", "padding": "10px 12px 6px"}),
            html.Div([
                html.Div([
                    html.Div("Spot Price", style=LABEL_STYLE),
                    dbc.InputGroup([
                        dbc.InputGroupText("$", style={"fontSize": "13px", "padding": "4px 7px"}),
                        dbc.Input(id="strat-spot-input",
                                  type="number", min=0.01, step=0.01,
                                  debounce=True,
                                  value=active.get("spot", 100) if active else 100,
                                  style={"fontSize": "13px"}),
                    ], size="sm"),
                ], style={"flex": "1"}),
                html.Div([
                    html.Div("Contracts", style=LABEL_STYLE),
                    dbc.Input(id="strat-contracts-input",
                              type="number", min=1, step=1,
                              debounce=True,
                              value=active["contracts"] if active else 1,
                              style={"fontSize": "13px"}),
                ], style={"width": "80px"}),
            ], style={"display": "flex", "gap": "8px", "padding": "0 12px 10px",
                      "borderBottom": f"1px solid {BORDER_LT}"}) if active else html.Div([
                dbc.Input(id="strat-name-input", style={"display": "none"}),
                dbc.Input(id="strat-underlying-input", style={"display": "none"}),
                dbc.Input(id="strat-spot-input", style={"display": "none"}),
                dbc.Input(id="strat-contracts-input", style={"display": "none"}),
            ]),

            # Legs
            html.Div([
                *leg_editors,
                html.Button("+ Add Leg", id="add-leg-btn",
                    style={"background": BG_WHITE, "color": BLUE, "border": f"1px solid {BLUE}",
                           "borderRadius": "3px", "padding": "7px", "fontSize": "13px",
                           "fontWeight": "600", "cursor": "pointer", "width": "100%", "marginTop": "2px"}),
            ], style={"padding": "10px", "flex": "1", "overflowY": "auto"}) if active else html.Div(
                html.Button("+ Add Leg", id="add-leg-btn", style={"display": "none"})
            ),

            # Breakdown
            html.Div([
                html.Div("Cost Breakdown", style=SECTION_HEADER_STYLE),
                html.Div(breakdown_rows, style={"padding": "8px 12px"}),
            ], style={"borderTop": f"1px solid {BORDER}"}) if active else html.Div(),

        ], style={"borderTop": f"1px solid {BORDER}"}),
    ], style={"background": BG_WHITE, "borderRight": f"1px solid {BORDER}",
              "display": "flex", "flexDirection": "column", "overflowY": "auto", "height": "100%"})


def build_chart(strategies):
    vis = [s for s in strategies if s["visible"] and s["legs"]]
    if not vis:
        fig = go.Figure()
        fig.update_layout(
            plot_bgcolor=BG_WHITE, paper_bgcolor=BG_WHITE,
            margin=dict(l=60, r=20, t=20, b=40), height=330,
            xaxis=dict(visible=False), yaxis=dict(visible=False),
            annotations=[dict(text="No strategies selected", showarrow=False,
                              font=dict(size=15, color=TEXT_LIGHT),
                              xref="paper", yref="paper", x=0.5, y=0.5)],
        )
        return fig

    all_strikes = [float(l["strike"]) for s in strategies for l in s["legs"]]
    all_spots   = [float(s.get("spot", 100)) for s in strategies if s["visible"] and s["legs"]]
    all_anchors = all_strikes + all_spots
    if all_anchors:
        lo = max(0.01, min(all_anchors) * 0.7)
        hi = max(all_anchors) * 1.3
        prices = np.linspace(lo, hi, 800)
    else:
        prices = np.linspace(50, 150, 800)

    fig = go.Figure()

    # Zero line
    fig.add_hline(y=0, line_color=BORDER, line_width=1.5)

    # Per-strategy spot lines
    seen_spots = {}
    for i, s in enumerate(strategies):
        if not s["visible"] or not s["legs"]:
            continue
        spot_val = float(s.get("spot", 100))
        col = STRATEGY_PALETTE[i % len(STRATEGY_PALETTE)]
        ticker = s.get("underlying", "")
        label = f"{ticker} ${spot_val:.0f}" if ticker else f"Spot ${spot_val:.0f}"
        if spot_val not in seen_spots:
            seen_spots[spot_val] = True
            fig.add_vline(x=spot_val, line_color=col, line_width=1.5,
                          line_dash="dash",
                          annotation_text=label,
                          annotation_font_color=col, annotation_font_size=11,
                          annotation_position="top right")

    combined = np.zeros(len(prices))
    for i, s in enumerate(strategies):
        if not s["legs"]:
            continue
        col = STRATEGY_PALETTE[i % len(STRATEGY_PALETTE)]
        pnl = strategy_pnl(s["legs"], prices, s["contracts"])
        if s["visible"]:
            combined += pnl
            fig.add_trace(go.Scatter(
                x=prices, y=pnl, mode="lines", name=s["name"],
                line=dict(color=col, width=2),
                hovertemplate=f"<b>{s['name']}</b><br>Price: $%{{x:.2f}}<br>PnL: $%{{y:.2f}}<extra></extra>",
            ))

    # Combined line
    vis = [s for s in strategies if s["visible"]]
    if len(vis) > 1:
        fig.add_trace(go.Scatter(
            x=prices, y=combined, mode="lines", name="Combined",
            line=dict(color=NAVY, width=2.5, dash="dash"),
            hovertemplate="<b>Combined</b><br>Price: $%{x:.2f}<br>PnL: $%{y:.2f}<extra></extra>",
        ))

    fig.update_layout(
        plot_bgcolor=BG_WHITE, paper_bgcolor=BG_WHITE,
        font=dict(family="Source Sans Pro, Segoe UI, sans-serif", color=TEXT, size=12),
        margin=dict(l=60, r=20, t=20, b=40),
        xaxis=dict(title="Underlying Price", gridcolor=BORDER_LT, tickprefix="$",
                   tickfont=dict(family="Courier New, monospace", size=11, color=TEXT_LIGHT),
                   linecolor=BORDER, zeroline=False),
        yaxis=dict(title="PnL ($)", gridcolor=BORDER_LT,
                   tickfont=dict(family="Courier New, monospace", size=11, color=TEXT_LIGHT),
                   linecolor=BORDER, zeroline=False,
                   tickprefix="$"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=11), bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
        height=330,
    )
    return fig


def build_summary_table(strategies):
    all_strikes = [float(l["strike"]) for s in strategies for l in s["legs"]]
    all_spots   = [float(s.get("spot", 100)) for s in strategies if s["legs"]]
    all_anchors = all_strikes + all_spots
    if all_anchors:
        lo = max(0.01, min(all_anchors) * 0.7)
        hi = max(all_anchors) * 1.3
        prices = np.linspace(lo, hi, 800)
    else:
        prices = np.linspace(50, 150, 800)

    header = html.Thead(html.Tr([
        html.Th(h, style={"fontSize": "11px", "fontWeight": "700", "color": TEXT_MID,
                          "textTransform": "uppercase", "letterSpacing": "0.3px",
                          "padding": "7px 12px", "background": BG_HEADER,
                          "borderBottom": f"1px solid {BORDER}"})
        for h in ["Strategy", "Underlying", "Spot", "Legs", "Contracts", "Net Premium", "Max Gain", "Max Loss", "PnL at Spot", "Breakevens"]
    ]))

    rows = []
    combined_pnl = np.zeros(len(prices))
    for i, s in enumerate(strategies):
        col = STRATEGY_PALETTE[i % len(STRATEGY_PALETTE)]
        if not s["legs"]:
            continue
        pnl = strategy_pnl(s["legs"], prices, s["contracts"])
        if s["visible"]:
            combined_pnl += pnl
        mg, ml = strategy_theoretical_extremes(s["legs"], s["contracts"])
        bes = find_breakevens(prices, pnl)
        np_ = sum(
            LEG_META.get(l["type"], LEG_META["Call Long"])["dir"] *
            float(l.get("premium", 0)) * s["contracts"] * 100
            for l in s["legs"]
        )
        spot_val = float(s.get("spot", 100))
        at_spot = float(strategy_pnl(s["legs"], np.array([spot_val]), s["contracts"])[0])
        ticker = s.get("underlying", "") or "—"
        rows.append(html.Tr([
            html.Td(html.Div([
                html.Div(style={"width": "10px", "height": "10px", "borderRadius": "2px",
                                "background": col, "display": "inline-block",
                                "marginRight": "7px", "verticalAlign": "middle"}),
                html.Span(s["name"], style={"fontWeight": "700"}),
            ]), style={"padding": "9px 12px"}),
            html.Td(ticker, style={"padding": "9px 12px", "color": TEXT_MID, "fontWeight": "700"}),
            html.Td(f"${spot_val:.2f}", style={"padding": "9px 12px", "color": TEXT_MID,
                                                "fontFamily": "Courier New, monospace"}),
            html.Td(str(len(s["legs"])), style={"padding": "9px 12px", "color": TEXT_MID}),
            html.Td(str(s["contracts"]), style={"padding": "9px 12px", "color": TEXT_MID}),
            html.Td(fmt_pnl(np_), style={"padding": "9px 12px", "fontFamily": "Courier New, monospace",
                                          "fontWeight": "700", "color": GREEN if np_>=0 else RED}),
            html.Td(fmt_pnl(mg), style={"padding": "9px 12px", "fontFamily": "Courier New, monospace",
                                         "color": GREEN if mg > 0 else TEXT_MID}),
            html.Td(fmt_pnl(ml), style={"padding": "9px 12px", "fontFamily": "Courier New, monospace",
                                         "color": RED if ml < 0 else TEXT_MID}),
            html.Td(fmt_pnl(at_spot), style={"padding": "9px 12px", "fontFamily": "Courier New, monospace",
                                              "color": GREEN if at_spot >= 0 else RED}),
            html.Td(", ".join([f"${b}" for b in bes]) if bes else "—",
                    style={"padding": "9px 12px", "color": TEXT_MID, "fontSize": "12px"}),
        ], style={"borderBottom": f"1px solid {BORDER_LT}", "opacity": "1" if s["visible"] else "0.4"}))

    # Combined row
    vis = [s for s in strategies if s["visible"] and s["legs"]]
    if len(vis) > 1:
        # Net call direction across all visible strategies (weighted by contracts)
        net_call_dir = sum(
            LEG_META.get(l["type"], LEG_META["Call Long"])["dir"] * s["contracts"]
            for s in vis for l in s["legs"]
            if LEG_META.get(l["type"], LEG_META["Call Long"])["type"] == "call"
        )
        # Evaluate combined P&L at all breakpoints (S=0 + every strike)
        bp = np.array([0.0] + [float(l["strike"]) for s in vis for l in s["legs"]])
        bp_pnl = sum(strategy_pnl(s["legs"], bp, s["contracts"]) for s in vis)
        mg = np.inf  if net_call_dir > 0 else float(np.max(bp_pnl))
        ml = -np.inf if net_call_dir < 0 else float(np.min(bp_pnl))
        bes = find_breakevens(prices, combined_pnl)
        dash_cell = {"padding": "9px 12px", "color": TEXT_MID}
        rows.append(html.Tr([
            html.Td(html.Div([
                html.Div(style={"width": "14px", "height": "0px", "borderTop": f"2px dashed {NAVY}",
                                "display": "inline-block", "marginRight": "7px", "verticalAlign": "middle"}),
                html.Span("Combined", style={"fontWeight": "700", "color": NAVY}),
            ]), style={"padding": "9px 12px"}),
            html.Td("—", style=dash_cell),
            html.Td("—", style=dash_cell),
            html.Td("—", style=dash_cell),
            html.Td("—", style=dash_cell),
            html.Td("—", style=dash_cell),
            html.Td(fmt_pnl(mg), style={"padding": "9px 12px", "fontFamily": "Courier New, monospace",
                                         "fontWeight": "700", "color": GREEN if mg > 0 else TEXT_MID}),
            html.Td(fmt_pnl(ml), style={"padding": "9px 12px", "fontFamily": "Courier New, monospace",
                                         "fontWeight": "700", "color": RED if ml < 0 else TEXT_MID}),
            html.Td("—", style=dash_cell),
            html.Td(", ".join([f"${b}" for b in bes]) if bes else "—",
                    style={"padding": "9px 12px", "color": TEXT_MID, "fontSize": "12px"}),
        ], style={"background": "#eef3f9", "borderTop": f"2px solid {BORDER}"}))

    return html.Table([header, html.Tbody(rows)],
                      style={"width": "100%", "borderCollapse": "collapse", "fontSize": "13px"})


# ─── App layout ───────────────────────────────────────────────────────────────
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP],
                suppress_callback_exceptions=True)
app.title = "Options Strategy Analyzer"

# ─── Auth ─────────────────────────────────────────────────────────────────────
server = app.server
server.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-me")

login_manager = LoginManager()
login_manager.init_app(server)
login_manager.login_view = "/login"

# Credentials — change these or move to env vars
USERS = {
    os.environ.get("APP_USER", "admin"): os.environ.get("APP_PASS", "password"),
}

class User(UserMixin):
    def __init__(self, username):
        self.id = username

@login_manager.user_loader
def load_user(user_id):
    return User(user_id) if user_id in USERS else None

LOGIN_HTML = """
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Login — Options Analyzer</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: "Source Sans Pro", "Segoe UI", sans-serif;
      background: #f4f6f9;
      display: flex; flex-direction: column; min-height: 100vh;
    }
    nav {
      background: #001a36; padding: 0 24px;
      display: flex; align-items: center; gap: 10px; height: 46px;
    }
    .logo {
      width: 26px; height: 26px; background: #0058a3; border-radius: 3px;
      display: flex; align-items: center; justify-content: center;
      color: #fff; font-weight: 900; font-size: 13px; font-family: Georgia, serif;
    }
    nav span { color: #fff; font-weight: 700; font-size: 14px; }
    .wrap {
      flex: 1; display: flex; align-items: center; justify-content: center;
    }
    .card {
      background: #fff; border: 1px solid #d0d5dd; border-radius: 6px;
      padding: 36px 40px; width: 360px; box-shadow: 0 4px 16px rgba(0,0,0,.07);
    }
    h1 { font-size: 20px; font-weight: 700; color: #00274c; margin-bottom: 4px; }
    .sub { font-size: 13px; color: #6b7280; margin-bottom: 24px; }
    label { display: block; font-size: 11px; font-weight: 700; color: #6b7280;
            text-transform: uppercase; letter-spacing: .5px; margin-bottom: 4px; }
    input[type=text], input[type=password] {
      width: 100%; border: 1px solid #d0d5dd; border-radius: 3px;
      padding: 8px 10px; font-size: 13px; color: #1a1a1a;
      margin-bottom: 16px; outline: none;
    }
    input:focus { border-color: #0058a3; box-shadow: 0 0 0 3px rgba(0,88,163,.12); }
    button {
      width: 100%; background: #0058a3; color: #fff; border: none;
      border-radius: 3px; padding: 10px; font-size: 14px; font-weight: 600;
      cursor: pointer; margin-top: 4px;
    }
    button:hover { background: #00468a; }
    .error {
      background: #fdecea; color: #c0392b; border: 1px solid #f5c6c2;
      border-radius: 3px; padding: 8px 12px; font-size: 13px; margin-bottom: 16px;
    }
    .cri-brand { display: flex; align-items: center; gap: 13px; margin-bottom: 20px; }
    .cri-bars { display: flex; align-items: flex-end; gap: 3px; flex-shrink: 0; }
    .b1 { width: 5px; height: 10px; background: rgba(0,160,223,0.45); border-radius: 1.5px; }
    .b2 { width: 5px; height: 17px; background: #00a0df; border-radius: 1.5px; }
    .b3 { width: 5px; height: 26px; background: #003865; border-radius: 1.5px; }
    .cri-monogram { font-size: 21px; font-weight: 800; color: #003865; letter-spacing: -0.4px; line-height: 1; }
    .cri-sub { font-size: 9px; letter-spacing: 1.6px; text-transform: uppercase; color: #00a0df; font-weight: 600; margin-top: 5px; }
    .divider { border: none; border-top: 1px solid #e8edf2; margin: 16px 0; }
  </style>
</head>
<body>
  <nav>
    <div class="logo">S</div>
    <span>Charles Schwab</span>
  </nav>
  <div class="wrap">
    <div class="card">
      <div class="cri-brand">
        <div class="cri-bars">
          <div class="b1"></div>
          <div class="b2"></div>
          <div class="b3"></div>
        </div>
        <div>
          <div class="cri-monogram">CR&amp;I</div>
          <div class="cri-sub">Client Research &amp; Insights</div>
        </div>
      </div>
      <hr class="divider">
      <h1>Sign In</h1>
      <p class="sub">Options Strategy Analyzer</p>
      {% if error %}<div class="error">{{ error }}</div>{% endif %}
      <form method="POST">
        <label>Username</label>
        <input type="text" name="username" autofocus autocomplete="username">
        <label>Password</label>
        <input type="password" name="password" autocomplete="current-password">
        <button type="submit">Sign In</button>
      </form>
    </div>
  </div>
</body>
</html>
"""

@server.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if USERS.get(username) == password:
            login_user(User(username))
            return redirect(request.args.get("next") or "/")
        error = "Invalid username or password."
    return render_template_string(LOGIN_HTML, error=error)

@server.route("/logout")
def logout():
    logout_user()
    return redirect("/login")

@server.before_request
def require_login():
    if current_user.is_authenticated:
        return
    allowed = {"/login", "/favicon.ico"}
    if request.path in allowed or request.path.startswith("/assets"):
        return
    return redirect(url_for("login", next=request.path))

app.layout = html.Div([
    dcc.Store(id="strategies-store", data=INITIAL_STRATEGIES),
    dcc.Store(id="active-sid-store", data=None),

    # ── Nav bar ──
    html.Div([
        html.Div([
            html.Div([
                html.Div("S", style={
                    "width": "26px", "height": "26px", "background": BLUE,
                    "borderRadius": "3px", "display": "flex", "alignItems": "center",
                    "justifyContent": "center", "color": "#fff",
                    "fontWeight": "900", "fontSize": "13px", "fontFamily": "Georgia, serif",
                }),
                html.Span("Charles Schwab", style={
                    "color": "#fff", "fontWeight": "700", "fontSize": "14px", "letterSpacing": "0.3px",
                }),
            ], style={"display": "flex", "alignItems": "center", "gap": "10px",
                      "paddingRight": "24px", "borderRight": "1px solid rgba(255,255,255,0.15)"}),
            # CR&I logo
            html.Div([
                html.Div([
                    html.Div(style={"width": "3px", "height": "7px",  "background": "#00a0df", "borderRadius": "1px"}),
                    html.Div(style={"width": "3px", "height": "11px", "background": "#00a0df", "borderRadius": "1px"}),
                    html.Div(style={"width": "3px", "height": "16px", "background": "#fff",    "borderRadius": "1px"}),
                ], style={"display": "flex", "alignItems": "flex-end", "gap": "2px"}),
                html.Div([
                    html.Div("CR&I", style={"fontFamily": "Inter, sans-serif", "fontSize": "13px",
                                            "fontWeight": "800", "color": "#fff",
                                            "letterSpacing": "-0.3px", "lineHeight": "1.1"}),
                    html.Div("Client Research & Insights", style={"fontFamily": "Inter, sans-serif",
                                                                   "fontSize": "8px", "letterSpacing": "1.3px",
                                                                   "textTransform": "uppercase", "color": "#00a0df",
                                                                   "fontWeight": "600", "lineHeight": "1.3",
                                                                   "whiteSpace": "nowrap"}),
                ]),
            ], style={"display": "flex", "alignItems": "center", "gap": "9px",
                      "paddingLeft": "20px", "borderRight": "1px solid rgba(255,255,255,0.15)",
                      "paddingRight": "20px"}),
            html.Div("Options Payoff Analyzer",
                style={"marginLeft": "auto", "color": "rgba(255,255,255,0.5)", "fontSize": "12px"}),
            html.A("Sign Out", href="/logout", style={
                "marginLeft": "16px", "color": "rgba(255,255,255,0.7)", "fontSize": "12px",
                "textDecoration": "none", "padding": "5px 10px",
                "border": "1px solid rgba(255,255,255,0.25)", "borderRadius": "3px",
            }),
        ], style={"display": "flex", "alignItems": "center", "gap": "0", "maxWidth": "100%"}),
    ], style={"background": NAVY_DARK, "padding": "0 24px"}),

    # ── Page header ──
    html.Div([
        html.Div([
            html.Div("Options Strategy Analyzer",
                style={"fontSize": "18px", "fontWeight": "700", "color": NAVY}),
            html.Div("Build, compare, and overlay multiple options strategies with combined PnL visualization",
                style={"fontSize": "12px", "color": TEXT_LIGHT, "marginTop": "2px"}),
        ]),
    ], style={
        "background": BG_WHITE, "borderBottom": f"1px solid {BORDER}",
        "padding": "13px 24px", "display": "flex",
        "justifyContent": "space-between", "alignItems": "center",
    }),

    # ── Body ──
    html.Div([
        # Left column: dynamic sidebar + static add button
        html.Div([
            html.Div(id="sidebar-container", style={"flex": "1", "overflowY": "auto"}),
            html.Div(
                html.Button("+ Add Strategy", id="add-strat-btn",
                    style={"background": BLUE, "color": "#fff", "border": "none",
                           "borderRadius": "3px", "padding": "8px 12px", "fontSize": "12px",
                           "fontWeight": "600", "cursor": "pointer", "width": "100%"}),
                style={"padding": "10px", "borderTop": f"1px solid {BORDER_LT}",
                       "background": BG_WHITE},
            ),
        ], style={
            "width": "292px", "minWidth": "292px",
            "borderRight": f"1px solid {BORDER}",
            "background": BG_WHITE,
            "display": "flex", "flexDirection": "column",
        }),

        # Main content
        html.Div([
            # Stats row
            html.Div(id="stats-row", style={
                "background": BG_WHITE, "borderBottom": f"1px solid {BORDER}",
                "padding": "14px 20px",
            }),

            # Chart
            html.Div([
                html.Div([
                    html.Div("Payoff Diagram at Expiration",
                        style={"fontWeight": "700", "color": NAVY, "fontSize": "14px"}),
                ], style={"padding": "11px 16px", "borderBottom": f"1px solid {BORDER_LT}"}),
                dcc.Graph(id="payoff-chart", config={"displayModeBar": False}),
            ], style={
                "background": BG_WHITE, "margin": "16px 20px 0",
                "border": f"1px solid {BORDER}", "borderRadius": "4px",
            }),

            # Summary table
            html.Div([
                html.Div("Strategy Summary", style=SECTION_HEADER_STYLE),
                html.Div(id="summary-table"),
            ], style={
                "margin": "14px 20px 20px",
                "border": f"1px solid {BORDER}", "borderRadius": "4px",
                "background": BG_WHITE, "overflow": "hidden",
            }),
        ], style={"flex": "1", "overflowY": "auto", "display": "flex", "flexDirection": "column"}),

    ], style={
        "display": "flex", "flex": "1",
        "height": "calc(100vh - 109px)", "overflow": "hidden",
    }),

], style={
    "fontFamily": "Source Sans Pro, Segoe UI, sans-serif",
    "fontSize": "14px", "color": TEXT,
    "minHeight": "100vh", "display": "flex", "flexDirection": "column",
    "background": BG,
})


# ─── Callbacks ────────────────────────────────────────────────────────────────

@app.callback(
    Output("strategies-store", "data"),
    Output("active-sid-store", "data"),
    # Add strategy
    Input("add-strat-btn", "n_clicks"),
    # Add leg
    Input("add-leg-btn", "n_clicks"),
    # Remove strategy
    Input({"type": "rm-strat", "sid": ALL}, "n_clicks"),
    # Remove leg
    Input({"type": "rm-leg", "sid": ALL, "lid": ALL}, "n_clicks"),
    # Tab click → change active
    Input({"type": "strat-tab", "sid": ALL}, "n_clicks"),
    # Visibility toggle
    Input({"type": "strat-visible", "sid": ALL}, "value"),
    # Preset selection
    Input({"type": "preset", "name": ALL}, "n_clicks"),
    # Name / underlying / spot / contracts edit
    Input("strat-name-input", "value"),
    Input("strat-underlying-input", "value"),
    Input("strat-spot-input", "value"),
    Input("strat-contracts-input", "value"),
    # Leg field edits
    Input({"type": "leg-type",    "sid": ALL, "lid": ALL}, "value"),
    Input({"type": "leg-strike",  "sid": ALL, "lid": ALL}, "value"),
    Input({"type": "leg-premium", "sid": ALL, "lid": ALL}, "value"),
    State("strategies-store", "data"),
    State("active-sid-store", "data"),
    prevent_initial_call=True,
)
def update_store(*args):
    strategies = args[-2]
    active_sid = args[-1]
    triggered = ctx.triggered_id

    if triggered is None:
        return strategies, active_sid

    strategies = json.loads(json.dumps(strategies))  # deep copy

    # ── Add strategy ──
    if triggered == "add-strat-btn":
        sid = new_id("s")
        strategies.append({
            "id": sid, "name": f"Strategy {len(strategies)+1}",
            "underlying": "", "spot": 100,
            "visible": True, "contracts": 1,
            "legs": [{"id": new_id("l"), "type": "Call Long", "strike": 100, "premium": 3.0}],
        })
        return strategies, sid

    # ── Add leg ──
    if triggered == "add-leg-btn":
        for s in strategies:
            if s["id"] == active_sid:
                s["legs"].append({"id": new_id("l"), "type": "Call Long", "strike": 100, "premium": 3.0})
        return strategies, active_sid

    # ── Remove strategy ──
    if isinstance(triggered, dict) and triggered.get("type") == "rm-strat":
        sid = triggered["sid"]
        strategies = [s for s in strategies if s["id"] != sid]
        if active_sid == sid:
            active_sid = strategies[0]["id"] if strategies else None
        return strategies, active_sid

    # ── Remove leg ──
    if isinstance(triggered, dict) and triggered.get("type") == "rm-leg":
        sid, lid = triggered["sid"], triggered["lid"]
        for s in strategies:
            if s["id"] == sid:
                s["legs"] = [l for l in s["legs"] if l["id"] != lid]
        return strategies, active_sid

    # ── Switch active tab (click again to deselect) ──
    if isinstance(triggered, dict) and triggered.get("type") == "strat-tab":
        sid = triggered["sid"]
        return strategies, None if sid == active_sid else sid

    # ── Visibility toggle ──
    if isinstance(triggered, dict) and triggered.get("type") == "strat-visible":
        sid = triggered["sid"]
        # find which value was passed
        vis_inputs = ctx.inputs
        for s in strategies:
            if s["id"] == sid:
                key = f'{{"sid":"{sid}","type":"strat-visible"}}.value'
                # simpler: use ctx.inputs_list
                pass
        # iterate inputs_list for strat-visible
        for item in ctx.inputs_list:
            if isinstance(item, list):
                for inp in item:
                    if isinstance(inp.get("id"), dict) and inp["id"].get("type") == "strat-visible":
                        sid_i = inp["id"]["sid"]
                        val = inp.get("value", [])
                        for s in strategies:
                            if s["id"] == sid_i:
                                s["visible"] = "on" in (val or [])
        return strategies, active_sid

    # ── Preset ──
    if isinstance(triggered, dict) and triggered.get("type") == "preset":
        name = triggered["name"]
        for s in strategies:
            if s["id"] == active_sid:
                s["name"] = name
                s["legs"] = [{**l, "id": new_id("l")} for l in PRESETS[name]]
        return strategies, active_sid

    # ── Name edit ──
    if triggered == "strat-name-input":
        val = ctx.inputs.get("strat-name-input.value", "")
        for s in strategies:
            if s["id"] == active_sid:
                s["name"] = val or s["name"]
        return strategies, active_sid

    # ── Underlying edit ──
    if triggered == "strat-underlying-input":
        val = ctx.inputs.get("strat-underlying-input.value", "")
        for s in strategies:
            if s["id"] == active_sid:
                s["underlying"] = (val or "").upper()
        return strategies, active_sid

    # ── Spot edit ──
    if triggered == "strat-spot-input":
        val = ctx.inputs.get("strat-spot-input.value", 100)
        for s in strategies:
            if s["id"] == active_sid:
                s["spot"] = float(val or 100)
        return strategies, active_sid

    # ── Contracts edit ──
    if triggered == "strat-contracts-input":
        val = ctx.inputs.get("strat-contracts-input.value", 1)
        for s in strategies:
            if s["id"] == active_sid:
                s["contracts"] = max(1, int(val or 1))
        return strategies, active_sid

    # ── Leg field edits ──
    if isinstance(triggered, dict) and triggered.get("type") in ("leg-type", "leg-strike", "leg-premium"):
        field_map = {"leg-type": "type", "leg-strike": "strike", "leg-premium": "premium"}
        field = field_map[triggered["type"]]
        sid, lid = triggered["sid"], triggered["lid"]
        val = ctx.inputs.get(f'{json.dumps(triggered, separators=(",",":"))}.value')
        for s in strategies:
            if s["id"] == sid:
                for l in s["legs"]:
                    if l["id"] == lid:
                        l[field] = val
        return strategies, active_sid

    return strategies, active_sid


@app.callback(
    Output("sidebar-container", "children"),
    Output("payoff-chart", "figure"),
    Output("stats-row", "children"),
    Output("summary-table", "children"),
    Input("strategies-store", "data"),
    Input("active-sid-store", "data"),
)
def render_all(strategies, active_sid):
    strategies = strategies or []

    # ── Sidebar ──
    sidebar = make_sidebar(strategies, active_sid)

    # ── Chart ──
    fig = build_chart(strategies)

    # ── Stats ──
    all_strikes_stat = [float(l["strike"]) for s in strategies for l in s["legs"]]
    all_spots_stat   = [float(s.get("spot", 100)) for s in strategies if s["legs"]]
    all_anchors_stat = all_strikes_stat + all_spots_stat
    if all_anchors_stat:
        lo_s = max(0.01, min(all_anchors_stat) * 0.7)
        hi_s = max(all_anchors_stat) * 1.3
        prices = np.linspace(lo_s, hi_s, 800)
    else:
        prices = np.linspace(50, 150, 800)

    vis_strats = [s for s in strategies if s["visible"] and s["legs"]]
    if vis_strats:
        combined = sum(
            (strategy_pnl(s["legs"], prices, s["contracts"]) for s in vis_strats),
            np.zeros(len(prices)),
        )
        # Analytical max/min for the combined position
        net_call_dir = sum(
            LEG_META.get(l["type"], LEG_META["Call Long"])["dir"] * s["contracts"]
            for s in vis_strats for l in s["legs"]
            if LEG_META.get(l["type"], LEG_META["Call Long"])["type"] == "call"
        )
        bp = np.array([0.0] + [float(l["strike"]) for s in vis_strats for l in s["legs"]])
        bp_pnl = sum(strategy_pnl(s["legs"], bp, s["contracts"]) for s in vis_strats)
        mg = np.inf  if net_call_dir > 0 else float(np.max(bp_pnl))
        ml = -np.inf if net_call_dir < 0 else float(np.min(bp_pnl))
        bes = find_breakevens(prices, combined)
        stats = html.Div([
            make_stat_card("Max Gain (Combined)", fmt_pnl(mg), GREEN if mg > 0 else TEXT),
            make_stat_card("Max Loss (Combined)", fmt_pnl(ml), RED if ml < 0 else TEXT),
            make_stat_card("Breakeven(s)", ", ".join([f"${b}" for b in bes]) if bes else "None", NAVY),
        ], style={"display": "flex", "gap": "12px"})
    else:
        stats = html.Div([
            make_stat_card("Max Gain (Combined)", "—"),
            make_stat_card("Max Loss (Combined)", "—"),
            make_stat_card("Breakeven(s)", "—"),
        ], style={"display": "flex", "gap": "12px"})

    # ── Table ──
    table = build_summary_table(strategies)

    return sidebar, fig, stats, table


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True)
