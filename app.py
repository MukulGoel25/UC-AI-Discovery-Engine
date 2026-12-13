from __future__ import annotations

import html
import json
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from engine import llm, settings

st.set_page_config(page_title="UC Repeat Discovery Engine", page_icon="🔁", layout="wide",
                   initial_sidebar_state="collapsed")

INK, MUTED, LINE, BG, CARD = "#0F0F12", "#6B6B78", "#ECECF1", "#F7F7FA", "#FFFFFF"
ACCENT, ACCENT_SOFT, ACCENT_INK = "#6E42E5", "#EFEAFD", "#4B2BB3"
RAW = "#B8B8C7"
OI = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442", "#000000"]
PURPLE_SCALE = [[0, "#FFFFFF"], [0.15, "#EFEAFD"], [0.45, "#B9A4F3"], [0.75, "#8662EA"], [1, "#4B2BB3"]]
FONT = "Figtree, Inter, system-ui, sans-serif"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea, select {{ font-family: {FONT} !important; }}
.stApp {{ background: {BG}; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 6rem; max-width: 1320px; }}
h1, h2, h3, h4 {{ color: {INK}; letter-spacing: -0.02em; }}
[data-testid="stHeader"] {{ background: transparent; }}

/* hero */
.hero {{ background: {INK}; color: #fff; border-radius: 22px; padding: 28px 32px 26px; margin-bottom: 18px;
         position: relative; overflow: hidden; }}
.hero:after {{ content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
               border-radius: 50%; background: {ACCENT}; opacity: .35; filter: blur(2px); }}
.hero .eyebrow {{ font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; color: #B9A4F3; font-weight: 700; }}
.hero h1 {{ color: #fff; font-size: 2.05rem; font-weight: 800; margin: 6px 0 6px; line-height: 1.15; max-width: 22ch; }}
.hero p {{ color: #CFCFDA; font-size: 1.02rem; max-width: 72ch; margin: 0; }}
.demo {{ background: #FFF4D6; border: 1px solid #E69F00; color: #5C4300; padding: 8px 14px; border-radius: 12px;
         margin-bottom: 14px; font-size: .92rem; }}

/* KPI funnel */
.kpis {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; margin: 0 0 18px; }}
.kpi {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 16px; padding: 14px 16px; position: relative; }}
.kpi b {{ display: block; font-size: 1.55rem; font-weight: 800; color: {INK}; letter-spacing: -0.02em; }}
.kpi span {{ font-size: .82rem; color: {MUTED}; }}
.kpi.hl {{ border-color: {ACCENT}; box-shadow: 0 0 0 3px {ACCENT_SOFT}; }}
.kpi:not(:last-child):after {{ content: "›"; position: absolute; right: -9px; top: 50%; transform: translateY(-50%);
                               color: {MUTED}; font-size: 1.2rem; z-index: 2; }}
@media (max-width: 900px) {{ .kpis {{ grid-template-columns: repeat(2, 1fr); }} .kpi:after {{ display: none; }} }}

/* tabs as pills */
.stTabs [role="tablist"] {{ gap: 6px; background: {CARD}; border: 1px solid {LINE}; border-radius: 999px;
     padding: 5px; width: fit-content; max-width: 100%; overflow-x: auto; border-bottom: 1px solid {LINE} !important; }}
.stTabs [role="tab"] {{ border-radius: 999px !important; padding: 8px 18px !important; height: auto !important;
     background: transparent; border: 0 !important; }}
.stTabs [role="tab"] p {{ font-weight: 600 !important; font-size: .92rem !important; color: {MUTED} !important; }}
.stTabs [role="tab"]:hover p {{ color: {INK} !important; }}
.stTabs [role="tab"][aria-selected="true"] {{ background: {INK} !important; }}
.stTabs [role="tab"][aria-selected="true"] p {{ color: #fff !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none !important; }}

/* cards */
[data-testid="stVerticalBlockBorderWrapper"] {{ background: {CARD}; border-radius: 18px !important;
                                               border: 1px solid {LINE} !important; }}
.sec {{ margin: 6px 0 2px; }}
.sec .eyebrow {{ font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: {ACCENT}; font-weight: 700; }}
.sec h3 {{ margin: 2px 0 2px; font-size: 1.35rem; font-weight: 800; }}
.sec p {{ color: {MUTED}; margin: 0 0 8px; font-size: .95rem; max-width: 90ch; }}
.ct {{ font-weight: 700; color: {INK}; font-size: 1rem; margin: 2px 0 0; }}
.cs {{ color: {MUTED}; font-size: .82rem; margin: 0 0 4px; }}

/* chips, quotes, bullets */
.chip {{ display: inline-block; padding: 3px 10px; border-radius: 999px; background: {ACCENT_SOFT}; color: {ACCENT_INK};
         font-size: .78rem; font-weight: 600; margin: 2px 4px 2px 0; }}
.chip.grey {{ background: #F0F0F4; color: {MUTED}; }}
.chip.ok {{ background: #E3F4EC; color: #00603F; }} .chip.part {{ background: #FFF1D6; color: #7A4F00; }}
.chip.no {{ background: #F4F4F6; color: #6B6B78; }}
.quote {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 14px; padding: 12px 14px; margin: 8px 0; }}
.quote .q {{ color: {INK}; font-size: .95rem; line-height: 1.45; }}
.quote .meta {{ color: {MUTED}; font-size: .76rem; margin-top: 6px; }}
.quote .meta a {{ color: {ACCENT}; text-decoration: none; font-weight: 600; }}
.bullet {{ display: flex; gap: 10px; margin: 8px 0; line-height: 1.5; color: {INK}; }}
.bullet:before {{ content: ""; flex: 0 0 7px; height: 7px; border-radius: 50%; background: {ACCENT}; margin-top: .55em; }}
.sowhat {{ background: {ACCENT_SOFT}; border-radius: 14px; padding: 12px 14px; color: {ACCENT_INK}; margin-top: 10px; }}

/* metric equation */
.eq {{ display: flex; align-items: stretch; gap: 8px; flex-wrap: wrap; margin: 8px 0 4px; }}
.eqop {{ align-self: center; font-size: 1.4rem; color: {MUTED}; font-weight: 300; }}
.node {{ flex: 1 1 160px; background: {CARD}; border: 1px solid {LINE}; border-radius: 18px; padding: 14px 14px 12px;
         border-top: 5px solid var(--c); min-width: 150px; }}
.node .id {{ font-size: .72rem; font-weight: 800; color: var(--c); letter-spacing: .1em; }}
.node .lab {{ font-weight: 700; color: {INK}; font-size: .95rem; line-height: 1.25; margin: 4px 0 8px; min-height: 2.5em; }}
.node .big {{ font-size: 1.7rem; font-weight: 800; color: {INK}; letter-spacing: -0.02em; }}
.node .sub {{ color: {MUTED}; font-size: .78rem; }}
.node .bar {{ height: 6px; border-radius: 99px; background: #F0F0F4; margin: 8px 0 6px; overflow: hidden; }}
.node .bar i {{ display: block; height: 100%; background: var(--c); border-radius: 99px; }}
.node .flag {{ margin-top: 8px; font-size: .72rem; font-weight: 700; color: {ACCENT_INK}; background: {ACCENT_SOFT};
               border-radius: 8px; padding: 5px 7px; line-height: 1.25; }}
.eqres {{ flex: 0 0 150px; background: {INK}; color: #fff; border-radius: 18px; padding: 14px; display: flex;
          flex-direction: column; justify-content: center; }}
.eqres b {{ font-size: 1.05rem; }} .eqres span {{ color: #CFCFDA; font-size: .8rem; }}

/* opportunity cards */
.opp {{ display: grid; grid-template-columns: 44px 1fr 120px; gap: 14px; align-items: center; background: {CARD};
        border: 1px solid {LINE}; border-radius: 16px; padding: 12px 16px; margin: 8px 0; }}
.opp .rk {{ width: 36px; height: 36px; border-radius: 50%; background: {INK}; color: #fff; display: flex;
            align-items: center; justify-content: center; font-weight: 800; }}
.opp .t {{ font-weight: 700; color: {INK}; }}
.opp .sc {{ text-align: right; }} .opp .sc b {{ font-size: 1.3rem; font-weight: 800; color: {INK}; }}
.opp .sc span {{ display: block; color: {MUTED}; font-size: .72rem; }}
.opp .meter {{ height: 6px; background: #F0F0F4; border-radius: 99px; margin-top: 6px; overflow: hidden; }}
.opp .meter i {{ display: block; height: 100%; background: {ACCENT}; border-radius: 99px; }}

/* metric tiles */
[data-testid="stMetric"] {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 16px; padding: 12px 14px; }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: .82rem; }}
[data-testid="stMetricValue"] {{ font-weight: 800; color: {INK}; }}

/* floating Ask button: oval robot that bobs, with a ground shadow */
.st-key-askfab {{ position: fixed; right: 30px; bottom: 34px; z-index: 9999; width: 118px !important; }}
.st-key-askfab button {{ width: 118px !important; height: 128px !important; min-height: 128px; border-radius: 50% !important;
     padding: 10px 12px !important; background: radial-gradient(circle at 35% 28%, #8B66F0 0%, {ACCENT} 55%, #4B2BB3 100%) !important;
     border: 3px solid #fff !important; color: #fff !important; display: flex !important; align-items: center !important;
     justify-content: center !important; box-shadow: 0 12px 26px rgba(75, 43, 179, .38); animation: bob 2.2s ease-in-out infinite; }}
.st-key-askfab button, .st-key-askfab button * {{ flex-direction: column !important; align-items: center !important;
     justify-content: center !important; text-align: center !important; gap: 2px !important; }}
.st-key-askfab button p {{ color: #fff !important; font-weight: 800 !important; font-size: .74rem !important; line-height: 1.1 !important;
     letter-spacing: .05em; margin: 0 !important; white-space: normal !important; max-width: 84px; }}
.st-key-askfab button span[data-testid="stIconMaterial"] {{ font-size: 2.2rem !important; color: #fff !important;
     display: block !important; height: 2.3rem !important; line-height: 2.3rem !important; width: auto !important;
     margin: 0 0 6px 0 !important; overflow: visible !important; }}
.st-key-askfab button [data-testid="stMarkdownContainer"] {{ display: block !important; margin-top: 2px !important; }}
.st-key-askfab button:hover {{ animation-play-state: paused; filter: brightness(1.08); }}
.st-key-askfab:after {{ content: ""; position: absolute; left: 50%; bottom: -18px; width: 84px; height: 14px;
     margin-left: -42px; border-radius: 50%; background: rgba(15, 15, 18, .28); filter: blur(3px);
     animation: shadow 2.2s ease-in-out infinite; pointer-events: none; }}
@keyframes bob {{ 0%, 100% {{ transform: translateY(0); }} 50% {{ transform: translateY(-12px); }} }}
@keyframes shadow {{ 0%, 100% {{ transform: scale(1); opacity: .9; }} 50% {{ transform: scale(.62); opacity: .45; }} }}
/* the Ask panel: tall and narrow */
div[role="dialog"] {{ border-radius: 26px !important; width: min(520px, 94vw) !important; max-width: 520px !important;
     height: 86vh !important; max-height: 86vh !important; overflow-y: auto !important; animation: rise .25s ease-out; }}
@keyframes rise {{ from {{ transform: translateY(24px); opacity: 0; }} to {{ transform: none; opacity: 1; }} }}
.cite {{ display: inline-flex; align-items: center; justify-content: center; min-width: 18px; height: 18px; padding: 0 5px;
         margin-left: 3px; border-radius: 99px; background: {ACCENT_SOFT}; color: {ACCENT_INK}; font-size: .68rem;
         font-weight: 800; vertical-align: 2px; }}
.answer ul {{ padding-left: 1.1rem; margin: 4px 0 8px; }} .answer li {{ margin: 6px 0; line-height: 1.45; }}
.answer li::marker {{ color: {ACCENT}; }}
.st-key-goodqs button {{ justify-content: flex-start !important; text-align: left !important; border-radius: 12px !important;
     border: 1px solid {LINE} !important; background: #FAFAFC !important; padding: 9px 12px !important; min-height: 0 !important; }}
.st-key-goodqs button:hover {{ border-color: {ACCENT} !important; background: {ACCENT_SOFT} !important; }}
.st-key-goodqs button p {{ text-align: left !important; font-size: .9rem !important; color: {INK} !important; }}
.apps {{ display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); gap: 8px; margin: 6px 0 14px; }}
@media (max-width: 1100px) {{ .apps {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }} }}
.app {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 16px; padding: 12px 12px 10px; text-align: center; }}
.app.uc {{ background: {INK}; border-color: {INK}; }}
.app.uc .nm, .app.uc .st {{ color: #fff; }} .app.uc .ln {{ color: #CFCFDA; }}
.app .nm {{ font-weight: 800; color: {INK}; font-size: .9rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.app .st {{ font-size: 1.6rem; font-weight: 800; color: {INK}; margin: 2px 0 0; letter-spacing: -0.02em; }}
.app .st small {{ font-size: .9rem; color: #F5B800; }}
.app .ln {{ color: {MUTED}; font-size: .74rem; margin-top: 1px; line-height: 1.35; }}
.app .neg {{ display: inline-block; margin-top: 6px; padding: 2px 8px; border-radius: 99px; font-size: .72rem; font-weight: 700;
            background: #FDECE4; color: #9A3B0F; }}
.askhead {{ background: {INK}; color: #fff; border-radius: 18px; padding: 14px 16px; margin-bottom: 10px; }}
.askhead b {{ font-size: 1.05rem; }} .askhead span {{ color: #CFCFDA; font-size: .82rem; display: block; }}
</style>""", unsafe_allow_html=True)


def _pick(primary, fallback):
    return primary if primary.exists() else fallback


@st.cache_data(show_spinner=False)
def load_insights():
    return settings.read_json(_pick(settings.INSIGHTS_FILE, settings.DEPLOY / "insights.json"), None)


@st.cache_data(show_spinner=False)
def load_posts():
    p = _pick(settings.POSTS_CODED, settings.DEPLOY / "posts.parquet")
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df["relevant"] = df["relevant"].astype(bool)
    return df


@st.cache_data(show_spinner=False)
def load_json(name):
    for p in (settings.OUT / name, settings.EVALS / name, settings.RAW / name, settings.DEPLOY / name):
        if p.exists():
            return settings.read_json(p, None)
    return None


@st.cache_resource(show_spinner="Indexing posts for search ...")
def search_index(n_rows: int):
    df = load_posts()
    d = df[df["relevant"]].reset_index(drop=True)
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True)
        return d, vec, vec.fit_transform(d["full"].fillna(""))
    except Exception:
        return d, None, d["full"].fillna("").str.lower()


def retrieve(ask: str, k: int = 30):
    d, vec, X = search_index(len(POSTS))
    if vec is not None:
        sims = (X @ vec.transform([ask]).T).toarray().ravel()
    else:
        stop = {"the", "and", "why", "what", "who", "how", "does", "they", "for", "with", "are", "people", "customers"}
        words = [w for w in re.findall(r"[a-z]{3,}", ask.lower()) if w not in stop]
        sims = np.zeros(len(X))
        for w in words:
            sims += X.str.count(w).to_numpy()
    return d.iloc[sims.argsort()[::-1][:k]]


INS, POSTS = load_insights(), load_posts()
if INS is None or POSTS is None:
    st.title("Urban Company repeat-booking discovery engine")
    st.info("No results yet. Run `python pipeline.py process` (or `demo` then `process` for a synthetic preview).")
    st.stop()

TAX = INS.get("taxonomy", {})
LABEL = {k: v["label"] for k, v in TAX.items()}
DEMO = INS.get("demo") or (settings.DEPLOY / "DEMO").exists()
NICE = {"local_provider": "Local provider", "same_pro_direct": "Same pro, directly", "neighbour_family": "Neighbour / family",
        "whatsapp_society": "Society / WhatsApp", "other_app": "Another app", "diy": "Did it myself",
        "in_house_help": "House help", "brand_service": "Brand service centre", "postponed": "Put it off", "uc": "Urban Company",
        "returned": "Came back", "did_not_return": "Didn't come back", "will_return": "Will come back",
        "will_not_return": "Won't come back", "first_time": "First time", "planned_routine": "Planned / routine",
        "reactive_breakdown": "Something broke", "life_event": "Life event", "seasonal": "Seasonal", "self_care": "Self-care",
        "reminder_next_due": "Reminder when due", "warranty_redo": "Warranty / redo", "same_professional": "Same professional",
        "proof_report": "Summary of work", "support_resolution": "Support / refund"}


SHORT = {"T01_need_not_recurring": "No new need", "T02_next_need_unnoticed": "Didn't notice it was due",
         "T03_category_unaware": "Didn't know UC does it", "T04_out_of_mind": "Not top of mind",
         "T05_same_pro_offplatform": "Same pro, directly", "T06_local_default": "Local is default",
         "T07_small_job_mismatch": "Too small for app", "T08_price_value": "Price / value", "T09_inconsistent_quality": "Inconsistent pros",
         "T10_same_pro_unavailable": "Preferred pro unavailable", "T11_slot_or_urgency": "No slot / urgent",
         "T12_cancel_noshow": "No-show / delays", "T13_bill_shock_upsell": "Bill shock", "T14_after_service_support": "After-service support",
         "T15_app_booking_friction": "App friction", "T16_not_decision_maker": "Someone else decides", "T17_planned_habit": "Planned habit ✓",
         "T18_trust_delight": "Trust & delight ✓", "T19_diy_or_postpone": "DIY / put off", "T20_in_house_help": "House help covers it",
         "T21_safety_privacy": "Safety / privacy", "T22_life_event_one_off": "One-off event", "T23_product_not_service": "Product issue"}


def short(v) -> str:
    return SHORT.get(str(v), pretty(v))


def compact(n) -> str:
    n = float(n or 0)
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}K" if n >= 1e4 else f"{n / 1e3:.1f}K" if n >= 1e3 else f"{n:.0f}"


def pretty(v) -> str:
    v = str(v)
    return LABEL.get(v, NICE.get(v, v.replace("_", " ").capitalize()))


def wrap(s: str, n: int = 28) -> str:
    words, lines, cur = str(s).split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n and cur:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    return "<br>".join(lines)


def pct(x, d=0):
    return "–" if x is None else f"{x:.{d}%}"


def style(fig, height):
    fig.update_layout(height=height, margin=dict(l=8, r=16, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, color=INK, size=13),
                      hoverlabel=dict(bgcolor=INK, font=dict(color="#fff", family=FONT), bordercolor=INK),
                      legend=dict(orientation="h", y=-0.12, x=0, title=None, font=dict(color=MUTED, size=12)))
    try:
        fig.update_layout(barcornerradius=7)
    except Exception:
        pass
    fig.update_xaxes(showgrid=True, gridcolor="#F0F0F4", zeroline=False, showline=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(showgrid=False, zeroline=False, showline=False, tickfont=dict(color=INK))
    return fig


_CHART = [0]


def show(fig):
    _CHART[0] += 1
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=f"chart{_CHART[0]}")


def card_title(title, sub=""):
    st.markdown(f"<p class='ct'>{html.escape(title)}</p>" + (f"<p class='cs'>{html.escape(sub)}</p>" if sub else ""),
                unsafe_allow_html=True)


def section(eyebrow, title, sub=""):
    st.markdown(f"<div class='sec'><div class='eyebrow'>{eyebrow}</div><h3>{title}</h3>"
                + (f"<p>{sub}</p>" if sub else "") + "</div>", unsafe_allow_html=True)


def bar_shares(rows, title="", sub="", top=10, color=ACCENT):
    with st.container(border=True):
        if title:
            card_title(title, sub or "Bar = bias-adjusted share · grey tick = raw share")
        if not rows:
            st.caption("Not enough evidence for this cut yet.")
            return
        d = pd.DataFrame(rows[:top]).copy()
        if "share_adj" not in d:
            d["share_adj"] = d["n"] / d["n"].sum()
        if "share_raw" not in d:
            d["share_raw"] = d["share_adj"]
        d["label"] = d["value"].map(lambda v: wrap(pretty(v), 30))
        d = d.iloc[::-1]
        fig = go.Figure()
        fig.add_bar(y=d["label"], x=d["share_adj"], orientation="h", marker_color=color, name="Bias-adjusted",
                    text=[f"{v:.0%}" if v >= 0.005 else "<1%" for v in d["share_adj"]], textposition="outside",
                    textfont=dict(color=INK, size=12), cliponaxis=False,
                    customdata=np.stack([d["n"], d["share_raw"]], axis=1),
                    hovertemplate="%{y}<br>Adjusted %{x:.1%} · raw %{customdata[1]:.1%} · n=%{customdata[0]:,}<extra></extra>")
        fig.add_scatter(y=d["label"], x=d["share_raw"], mode="markers", name="Raw",
                        marker=dict(symbol="line-ns", size=16, line=dict(width=3, color=RAW)), hoverinfo="skip")
        fig.update_layout(showlegend=False, bargap=0.38)
        fig.update_xaxes(tickformat=".0%", range=[0, max(d["share_adj"].max(), d["share_raw"].max()) * 1.22])
        show(style(fig, max(220, 44 * len(d) + 40)))


def heat(ct, title="", sub="", label_cols=True):
    with st.container(border=True):
        if title:
            card_title(title, sub or "Row shares, bias-adjusted. Darker = larger share.")
        if not ct or not ct.get("rows"):
            st.caption("Not enough evidence for this cut yet.")
            return
        cols = [wrap(short(c) if label_cols else c, 14) for c in ct["cols"]]
        rows = [f"{pretty(r)}  <span style='color:{MUTED}'>n={n:,}</span>" for r, n in zip(ct["rows"], ct["n"])]
        z = np.array(ct["values"])
        fig = go.Figure(go.Heatmap(z=z, x=cols, y=rows, colorscale=PURPLE_SCALE, zmin=0, xgap=3, ygap=3, showscale=False,
                                   text=[[f"{v:.0%}" if v >= 0.005 else "" for v in row] for row in z],
                                   texttemplate="%{text}", textfont=dict(size=12),
                                   hovertemplate="%{y}<br>%{x}: %{z:.1%}<extra></extra>"))
        fig.update_xaxes(side="top", showgrid=False, tickangle=0, tickfont=dict(size=11, color=MUTED))
        fig.update_yaxes(autorange="reversed")
        show(style(fig, max(300, 46 * len(rows) + 110)))


def show_quotes(qs, k=6):
    for q in (qs or [])[:k]:
        bits = [q.get("source"), q.get("app") or None, f"★ {q['rating']}" if q.get("rating") else None,
                pretty(q.get("category")) if q.get("category") not in (None, "", "unknown") else None, q.get("city") or None]
        meta = " · ".join(str(b) for b in bits if b)
        link = f" · <a href='{q['url']}' target='_blank'>open ↗</a>" if str(q.get("url", "")).startswith("http") else ""
        chip = f"<span class='chip'>{html.escape(pretty(q.get('theme', '')))}</span>" if q.get("theme") else ""
        st.markdown(f"<div class='quote'><div class='q'>“{html.escape(str(q['quote']))}”</div>"
                    f"<div class='meta'>{chip} {html.escape(meta)} · <code>{q['id']}</code>{link}</div></div>",
                    unsafe_allow_html=True)


def show_narrative(nar):
    if not nar:
        return
    for b in nar.get("bullets", []):
        st.markdown(f"<div class='bullet'><div>{html.escape(b)}</div></div>", unsafe_allow_html=True)
    if nar.get("so_what"):
        st.markdown(f"<div class='sowhat'><b>So what for the 90-day metric</b><br>{html.escape(nar['so_what'])}</div>",
                    unsafe_allow_html=True)
    st.caption(f"Written by {nar.get('by')} · {nar.get('grounded', 0):.0%} of drafted bullets passed the citation check")


CITE = re.compile(r"\[([a-z]{3}_[0-9a-f]{6,}(?:\s*,\s*[a-z]{3}_[0-9a-f]{6,})*)\]")


def fmt_answer(text: str, ctx: list[dict]) -> tuple[str, list[int]]:
    num = {c["id"]: i + 1 for i, c in enumerate(ctx)}
    used = []

    def rep(m):
        out = []
        for pid in [x.strip() for x in m.group(1).split(",")]:
            if pid in num:
                out.append(f"<span class='cite'>{num[pid]}</span>")
                if num[pid] not in used:
                    used.append(num[pid])
        return "".join(out)
    return CITE.sub(rep, text), used


def ask_ui(where: str):
    hist = st.session_state.setdefault("ask_hist", [])
    kq, kp, kr = f"ask_q_{where}", f"ask_pick_{where}", f"ask_run_{where}"
    st.session_state.setdefault(kq, "")

    def _picked():
        v = st.session_state.get(kp)
        if v:
            st.session_state[kq] = v
            st.session_state[kr] = True
    sugg = ["Why do happy customers not book again?", "Who do people call for small repairs?",
            "What do people expect after a deep clean?", "Why do people go back to the local guy?"]
    st.pills("Try", sugg, label_visibility="collapsed", key=kp, on_change=_picked)
    st.text_input("Your question", placeholder="Ask about repeat bookings ...", key=kq)
    go = st.button("Ask", type="primary", width="stretch", key=f"ask_go_{where}")
    q = st.session_state.get(kq, "")
    if (go or st.session_state.pop(kr, False)) and q.strip():
        top = retrieve(q)
        ctx = [{"id": r["id"], "source": r["source"], "rating": None if pd.isna(r["rating"]) else int(r["rating"]),
                "theme": r["primary_theme"], "repeat": r["repeat_status"], "text": str(r["full"])[:400]} for _, r in top.iterrows()]
        stats = {k: INS["questions"][k]["narrative"].get("bullets", [])[:3] for k in INS["questions"]}
        ans = None
        if llm.available():
            with st.spinner("Reading the evidence ..."):
                try:
                    ans = llm.complete(
                        f"Question: {q}\n\nComputed findings:\n{json.dumps(stats, ensure_ascii=False)[:4000]}\n\n"
                        f"Retrieved posts:\n{json.dumps(ctx, ensure_ascii=False)}\n\n"
                        "Answer as 4-5 markdown bullet points starting with '- '. Each bullet: one insight, max 20 words, "
                        "ending with the supporting post ids in [brackets]. Then a final line starting with '**Gap:**' "
                        "saying in max 15 words what this evidence cannot tell us. No intro, no conclusion, no invented numbers.",
                        "You are a careful UX researcher. Be brief. Use only the evidence given.", max_tokens=700)
                except Exception as e:
                    ans = f"_The model is unavailable right now ({str(e)[:80]}). Showing retrieved posts instead._"
        hist.insert(0, {"q": q, "a": ans, "ctx": ctx})
    for h in hist[:5]:
        st.markdown(f"<div class='quote' style='background:{ACCENT_SOFT};border-color:{ACCENT_SOFT}'><b>{html.escape(h['q'])}</b></div>",
                    unsafe_allow_html=True)
        used = []
        if h["a"]:
            body, used = fmt_answer(h["a"], h["ctx"])
            st.markdown(f"<div class='answer'>\n\n{body}\n\n</div>", unsafe_allow_html=True)
        shown = [h["ctx"][i - 1] | {"n": i} for i in used] or [c | {"n": i + 1} for i, c in enumerate(h["ctx"][:8])]
        with st.expander(f"{len(shown)} posts behind this answer", expanded=not h["a"]):
            for c in shown:
                st.markdown(f"<div class='quote'><div class='q'><span class='cite'>{c['n']}</span> {html.escape(c['text'][:300])}</div>"
                            f"<div class='meta'>{c['source']} · {html.escape(pretty(c['theme']))} · {pretty(c['repeat'])} · "
                            f"<code>{c['id']}</code></div></div>", unsafe_allow_html=True)


@st.dialog("Ask the engine", width="small")
def ask_panel():
    st.markdown("<div class='askhead'><b>✦ Ask the engine</b><span>Answers use only retrieved posts and computed "
                "stats, with post ids you can verify.</span></div>", unsafe_allow_html=True)
    ask_ui("dlg")


with st.container(key="askfab"):
    if st.button("ASK THE ENGINE", key="askbtn", icon=":material/smart_toy:"):
        ask_panel()

F = INS["corpus"]["funnel"]
st.markdown(f"""<div class='hero'><div class='eyebrow'>Urban Company · Consumer Growth · Discovery engine</div>
<h1>What brings customers back within 90 days?</h1>
<p>{F.get('collected', 0):,} public posts from app stores, YouTube and complaint forums, coded for why people do or don't
book again — including when nothing went wrong.</p></div>""", unsafe_allow_html=True)
if DEMO:
    st.markdown("<div class='demo'><b>Synthetic demo data</b> — numbers are placeholders until the real collection runs.</div>",
                unsafe_allow_html=True)
kp = [("collected", "posts collected", ""), ("in_scope", "in scope", ""), ("llm_coded", "coded by the LLM", ""),
      ("relevant_customer_voice", "real customer experiences", "hl"), ("repeat_status_known", "say whether they came back", "")]
st.markdown("<div class='kpis'>" + "".join(f"<div class='kpi {c}'><b>{F.get(k, 0):,}</b><span>{l}</span></div>"
                                          for k, l, c in kp) + "</div>", unsafe_allow_html=True)

tabs = st.tabs(["Metric tree", "Ask the engine", "Opportunities", "Competition", "Discovery questions", "Bias & silent churn",
                "Segments", "Evidence", "Method & quality"])
T_TREE, T_ASK, T_OPP, T_COMP, T_Q, T_BIAS, T_SEG, T_EVID, T_METH = tabs
STEP_C = {"N1": OI[0], "N2": OI[1], "N3": OI[2], "N4": OI[3], "N5": OI[4]}

with T_TREE:
    section("Business metric", "Repeat in 90 days, broken into five steps a customer has to pass",
            "Every reason a customer gives for not coming back is mapped to the step it breaks. "
            "Big number = share of non-returners' reasons that sit at that step (bias-adjusted).")
    T = INS["metric_tree"]
    cards = []
    for i, nid in enumerate(["N1", "N2", "N3", "N4", "N5"]):
        n = T.get(nid, {})
        sn = (n.get("share_of_nonreturn") or {}).get("p_adj", 0) or 0
        sr = (n.get("share_of_return") or {}).get("p_adj", 0) or 0
        big = f"{sn:.0%}" if sn >= 0.095 else f"{sn:.1%}"
        flag = ("<div class='flag'>Rarely written in reviews → tested in interviews</div>" if sn < 0.03 else "")
        cards.append(f"<div class='node' style='--c:{STEP_C[nid]}'><div class='id'>STEP {i + 1}</div>"
                     f"<div class='lab'>{html.escape(n.get('label', nid))}</div><div class='big'>{big}</div>"
                     f"<div class='sub'>of non-return reasons</div><div class='bar'><i style='width:{max(min(sn * 100 * 1.6, 100), 2):.0f}%'></i></div>"
                     f"<div class='sub'>{sr:.0%} of return reasons</div>{flag}</div>")
        cards.append("<div class='eqop'>×</div>" if i < 4 else "<div class='eqop'>=</div>")
    cards.append("<div class='eqres'><b>Repeat within 90 days</b><span>anchor = first completed core booking in a month</span></div>")
    st.markdown("<div class='eq'>" + "".join(cards) + "</div>", unsafe_allow_html=True)
    st.caption("Why steps 1–2 are near zero: people don't write reviews saying \"nothing else came up\" or \"I forgot UC "
               "does that\". Those reasons are silent by nature — the public data can't size them, so the survey and "
               "interviews measure them directly.")

    with st.container(border=True):
        card_title("Where non-returners drop off — and why", "Width = share of non-returners' stated reasons (bias-adjusted). "
                   "Left: everyone who didn't come back · middle: the step that broke · right: the top reasons at that step.")
        labels, colors, src, tgt, val, lcol = ["Didn't come back"], [INK], [], [], [], []
        small = []
        for i, nid in enumerate(["N1", "N2", "N3", "N4", "N5"]):
            n = T.get(nid, {})
            sn = (n.get("share_of_nonreturn") or {}).get("p_adj", 0) or 0
            if sn < 0.03:
                small.append(f"Step {i + 1} ({sn:.1%})")
                continue
            labels.append(f"Step {i + 1} · {n.get('label', nid)} · {sn:.0%}"); colors.append(STEP_C[nid]); k = len(labels) - 1
            src.append(0); tgt.append(k); val.append(sn); lcol.append(STEP_C[nid] + "55")
            for th in (n.get("top_themes_in_nonreturn") or [])[:3]:
                v = sn * th["share_adj"]
                if v < 0.01:
                    continue
                labels.append(f"{pretty(th['value'])} · {v:.0%}"); colors.append(STEP_C[nid] + "AA"); j = len(labels) - 1
                src.append(k); tgt.append(j); val.append(v); lcol.append(STEP_C[nid] + "33")
        if val:
            fig = go.Figure(go.Sankey(arrangement="snap",
                                      node=dict(label=[wrap(l, 34) for l in labels], color=colors, pad=22, thickness=18,
                                                line=dict(width=0), hovertemplate="%{label}<extra></extra>"),
                                      link=dict(source=src, target=tgt, value=val, color=lcol,
                                                hovertemplate="%{source.label} → %{target.label}: %{value:.0%}<extra></extra>"),
                                      textfont=dict(family=FONT, size=12, color=INK)))
            show(style(fig, 520))
            if small:
                st.caption("Not drawn (under 3% of stated reasons): " + ", ".join(small) + ".")
        else:
            st.caption("Not enough non-returner evidence yet.")

    c1, c2 = st.columns(2)
    for col, nids in ((c1, ["N1", "N2", "N3"]), (c2, ["N4", "N5"])):
        with col:
            for nid in nids:
                n = T.get(nid, {})
                with st.expander(f"Step {nid[1]} · {n.get('label', nid)}"):
                    st.markdown(f"**How to measure it from the customer side:** {n.get('question', '')}")
                    for th in (n.get("top_themes_in_nonreturn") or [])[:5]:
                        st.markdown(f"<span class='chip'>{html.escape(pretty(th['value']))} · {th['share_adj']:.0%}</span>",
                                    unsafe_allow_html=True)

with T_ASK:
    section("Ask the engine", "Ask anything about why customers do or don't come back",
            "Answers are grounded in retrieved posts and the computed findings, with post ids you can check in Evidence. "
            "The floating button gives you the same assistant from any tab.")
    l, r = st.columns([1.4, 1])
    with l:
        with st.container(border=True):
            ask_ui("tab")
    with r:
        with st.container(border=True):
            card_title("Dig deeper", "Click one to ask it. These go beyond the eight discovery questions.")

            def _ask(v):
                st.session_state["ask_q_tab"] = v
                st.session_state["ask_run_tab"] = True
            with st.container(key="goodqs"):
                for i, qq in enumerate([
                        "Which services do people book once and never again?",
                        "What makes someone call the local guy instead of opening the app?",
                        "What do people say about getting the same professional again?",
                        "How do people react to UC reminders and notifications?",
                        "What happens when the maid doesn't turn up?",
                        "What do people say about warranty claims and redo visits?",
                        "Which jobs feel too small or too pricey for the app?",
                        "What do happy customers say they'll book next?",
                        "How do festivals, guests or moving trigger a booking?",
                        "What would make people plan home upkeep ahead?"]):
                    st.button(qq, key=f"gq{i}", width="stretch", on_click=_ask, args=(qq,))

with T_OPP:
    section("Opportunities", "Where a customer-side product can move the 90-day repeat rate",
            "Barriers are scored by how much non-return they explain (stated + silent), how specific they are to "
            "non-returners, whether a customer-side product can address them within the brief, and evidence strength.")
    O = pd.DataFrame(INS["opportunities"])
    kind = st.segmented_control("Show", ["barrier", "returner driver"], default="barrier", label_visibility="collapsed",
                                format_func=lambda k: "Barriers — why they don't come back" if k == "barrier"
                                else "Drivers — why they do") or "barrier"
    O = O[O["kind"] == kind].sort_values("score", ascending=False).reset_index(drop=True)
    left, right = st.columns([1.25, 1])
    with left:
        mx = max(O["score"].max(), 1e-9) if len(O) else 1
        for i, o in O.head(8).iterrows():
            ctl = {"yes": ("ok", "Customer-side fixable"), "partial": ("part", "Partly fixable"),
                   "no": ("no", "Outside the brief")}.get(o["controllable"], ("no", o["controllable"]))
            st.markdown(f"""<div class='opp'><div class='rk'>{i + 1}</div><div><div class='t'>{html.escape(o['label'])}</div>
<span class='chip {ctl[0]}'>{ctl[1]}</span><span class='chip grey'>reach {o['reach_adj']:.0%}</span>
<span class='chip grey'>lift {o['lift']:.1f}×</span><span class='chip grey'>silent {o['silent_share']:.0%}</span>
<span class='chip grey'>n={o['n']:,}</span></div>
<div class='sc'><b>{o['score']:.1f}</b><span>score</span><div class='meter'><i style='width:{o['score'] / mx * 100:.0f}%'></i></div></div></div>""",
                        unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            card_title("Reach vs. how specific it is to non-returners", "Bubble size = evidence. Top-right = big and specific.")
            P = O[O["n"] > 0].copy()
            if len(P):
                keep = set(P.nlargest(6, "score").index) | set(P[P["reach_adj"] >= 0.03].index)
                P["lab"] = [wrap(l, 18) if i in keep else "" for i, l in zip(P.index, P["label"])]
                P["fix"] = P["controllable"].map({"yes": "Customer-side fixable", "partial": "Partly fixable",
                                                  "no": "Outside the brief"}).fillna("Outside the brief")
                fig = px.scatter(P, x="reach_adj", y="lift", size=np.clip(P["n"], 20, None), text="lab", color="fix",
                                 size_max=44, opacity=0.85, hover_name="label",
                                 color_discrete_map={"Customer-side fixable": OI[2], "Partly fixable": OI[1],
                                                     "Outside the brief": "#B8B8C7"},
                                 hover_data={"lab": False, "fix": False, "n": ":,", "score": ":.1f",
                                             "reach_adj": ":.1%", "lift": ":.1f"})
                fig.update_traces(textposition="middle right", textfont=dict(size=11, color=INK),
                                  marker=dict(line=dict(width=1.5, color="#fff")))
                fig.update_layout(legend=dict(orientation="h", y=-0.22, x=0, title=None))
                fig.update_xaxes(range=[-0.002, P["reach_adj"].max() * 1.35])
                fig.update_yaxes(range=[0, min(P["lift"].max() * 1.15, 17)])
                fig.update_xaxes(tickformat=".0%", title=dict(text="reach among UC posts", font=dict(color=MUTED, size=12)))
                fig.update_yaxes(title=dict(text="lift (non-returners ÷ returners)", font=dict(color=MUTED, size=12)),
                                 showgrid=True, gridcolor="#F0F0F4")
                show(style(fig, 500))
                st.caption("Small bubbles in the bottom-left are unlabelled to keep it readable — hover for names.")
    with st.container(border=True):
        sel = st.selectbox("Read the evidence for", O["label"].tolist())
        o = O[O["label"] == sel].iloc[0]
        c = st.columns(4)
        c[0].metric("Reach (adjusted)", pct(o["reach_adj"]), help=f"95% CI {o['reach_ci']}")
        c[1].metric("Lift non-return ÷ return", f"{o['lift']:.1f}×")
        c[2].metric("Share in silent-churn lens", pct(o["silent_share"]))
        c[3].metric("Non-returners: nothing went wrong", pct(o["nww_share"]))
        show_quotes(o["quotes"], 4)

APP_ORDER = ["Urban Company", "Snabbit", "Pronto", "Yes Madam", "NoBroker", "Housejoy", "Justdial", "Sulekha"]
APP_RX = {"Urban Company": r"urban ?company|urban ?clap|urbanclap|\buc\b", "Snabbit": r"snabbit", "Pronto": r"\bpronto\b",
          "Yes Madam": r"yes ?madam", "NoBroker": r"no ?broker", "Housejoy": r"house ?joy", "Justdial": r"just ?dial",
          "Sulekha": r"sulekha"}
DRIVERS = {"T17_planned_habit", "T18_trust_delight"}
with T_COMP:
    section("Competition", "How Urban Company compares with the apps people switch to",
            "Play Store and App Store reviews of each app, coded with the same prompt. Star ratings come from each app's "
            "public store listing; shares are bias-adjusted to each app's own star mix.")
    META = load_json("_playstore_meta.json") or {}
    RV = POSTS[(POSTS["family"] == "app_review") & POSTS["app"].fillna("").ne("")]
    apps = [a for a in APP_ORDER if a in set(RV["app"])] + sorted(set(RV["app"]) - set(APP_ORDER))
    if not apps:
        st.caption("No app-store reviews in this dataset yet.")
    else:
        cards = []
        for a in apps:
            m, sub = META.get(a, {}), RV[RV["app"] == a]
            rel = sub[sub["relevant"]]
            neg = (sub["rating"] <= 2).mean() if sub["rating"].notna().any() else None
            top_cat = rel["category_final"][~rel["category_final"].isin(["unknown", "other", ""])].value_counts().index[:1]
            star = f"{m['score']:.1f}<small>★</small>" if m.get("score") else "–"
            cards.append(f"<div class='app {'uc' if a == 'Urban Company' else ''}' title='{html.escape(a)}'>"
                         f"<div class='nm'>{html.escape(a)}</div><div class='st'>{star}</div>"
                         f"<div class='ln'>{compact(m.get('ratings'))} store ratings</div>"
                         f"<div class='ln'>{compact(len(sub))} reviews · {compact(len(rel))} analysed</div>"
                         + ("" if neg is None else f"<span class='neg'>{neg:.0%} written 1–2★</span>")
                         + (f"<div class='ln' style='margin-top:5px'>{html.escape(pretty(top_cat[0]))}</div>" if len(top_cat) else "")
                         + "</div>")
        st.markdown("<div class='apps'>" + "".join(cards) + "</div>", unsafe_allow_html=True)

        with st.container(border=True):
            card_title("Star mix of everyone who rated each app",
                       "From each app's public store listing — everyone who rated, not just people who wrote reviews")
            rows = []
            for a in apps:
                h = (META.get(a) or {}).get("histogram")
                if h and sum(h):
                    for k, v in enumerate(h):
                        rows.append({"app": a, "stars": f"{k + 1}★", "share": v / sum(h)})
            if rows:
                d = pd.DataFrame(rows)
                d["txt"] = d["share"].map(lambda v: f"{v:.0%}" if v >= 0.07 else "")
                fig = px.bar(d, y="app", x="share", color="stars", orientation="h", text="txt",
                             category_orders={"app": apps[::-1], "stars": ["1★", "2★", "3★", "4★", "5★"]},
                             color_discrete_map={"1★": OI[4], "2★": "#F2A07B", "3★": "#D9D9E3", "4★": "#9CC8E6", "5★": OI[0]})
                fig.update_traces(textposition="inside", insidetextanchor="middle", textfont=dict(size=12, color="#fff"),
                                  hovertemplate="%{y} · %{fullData.name}: %{x:.1%}<extra></extra>")
                fig.update_layout(barmode="stack", bargap=0.32, legend=dict(orientation="h", y=1.08, x=0, title=None,
                                                                            traceorder="normal"))
                fig.update_xaxes(tickformat=".0%", range=[0, 1], title=None, showgrid=False)
                fig.update_yaxes(title=None, tickfont=dict(size=13))
                show(style(fig, max(320, 46 * len(apps) + 90)))
            else:
                st.caption("Store histograms not available.")

        with st.container(border=True):
            card_title("What reviews of each app are about",
                       "Each column sums to 100% — the share of that app's analysed reviews by main reason (bias-adjusted). "
                       "✓ = reasons people come back. Apps with under 30 analysed reviews hidden.")
            R2 = RV[RV["relevant"] & ~RV["primary_theme"].isin(["", "uncertain", "T99_other"])]
            themes_top = R2.groupby("primary_theme")["w_rating"].sum().sort_values(ascending=False).head(10).index.tolist()
            app_cols = [a for a in apps if (R2["app"] == a).sum() >= 30]
            if themes_top and app_cols:
                Z = []
                for t in themes_top:
                    row = []
                    for a in app_cols:
                        g = R2[R2["app"] == a]
                        tot = g["w_rating"].sum()
                        row.append(float(g.loc[g["primary_theme"] == t, "w_rating"].sum() / tot) if tot else 0)
                    Z.append(row)
                Z = np.array(Z)
                xl = [f"<b>{a}</b><br><span style='color:{MUTED}'>n={(R2['app'] == a).sum():,}</span>" for a in app_cols]
                fig = go.Figure(go.Heatmap(z=Z, x=xl, y=[short(t) for t in themes_top], colorscale=PURPLE_SCALE, zmin=0,
                                           xgap=4, ygap=4, showscale=False,
                                           text=[[f"{v:.0%}" if v >= 0.01 else "" for v in r] for r in Z], texttemplate="%{text}",
                                           textfont=dict(size=12), hovertemplate="%{y}<br>%{x}: %{z:.1%}<extra></extra>"))
                fig.update_xaxes(side="top", tickfont=dict(size=12, color=INK), showgrid=False)
                fig.update_yaxes(autorange="reversed", tickfont=dict(size=13))
                show(style(fig, 46 * len(themes_top) + 110))
            else:
                st.caption("Not enough analysed reviews yet.")

        with st.container(border=True):
            card_title("Who mentions whom", "Reviews of the app in each row that name the app in each column — a direct switching / "
                       "comparison signal. Darker = more mentions per 1,000 reviews.")
            low = RV["full"].fillna("").str.lower()
            mat, ns, rws = [], [], []
            for a in apps:
                m = RV["app"] == a
                if m.sum() < 30:
                    continue
                rws.append(a); ns.append(int(m.sum()))
                mat.append([0.0 if b == a else float(low[m].str.contains(APP_RX.get(b, re.escape(b.lower())), regex=True).mean() * 1000)
                            for b in apps])
            if rws:
                z = np.array(mat)
                fig = go.Figure(go.Heatmap(z=z, x=apps, y=[f"{r}  <span style='color:{MUTED}'>n={n:,}</span>" for r, n in zip(rws, ns)],
                                           colorscale=PURPLE_SCALE, xgap=4, ygap=4, showscale=False, textfont=dict(size=12),
                                           text=[[("" if v == 0 else f"{v:.1f}") for v in row] for row in z], texttemplate="%{text}",
                                           hovertemplate="Reviews of %{y} naming %{x}: %{z:.1f} per 1,000<extra></extra>"))
                fig.update_xaxes(side="top", tickfont=dict(size=12, color=INK), showgrid=False,
                                 title=dict(text="…mentions this app", font=dict(color=MUTED, size=12)))
                fig.update_yaxes(autorange="reversed", tickfont=dict(size=13),
                                 title=dict(text="Reviews of this app…", font=dict(color=MUTED, size=12)))
                show(style(fig, max(300, 48 * len(rws) + 110)))
            sw = RV[low.str.contains(r"switch|instead of|better than|moved to|shifted to|compared to|cheaper than|than urban", regex=True)
                    & low.str.contains("|".join(APP_RX.values()), regex=True)]
            if len(sw):
                with st.expander(f"{len(sw):,} reviews that explicitly compare or switch between apps"):
                    for _, r in sw.sort_values("words", ascending=False).head(8).iterrows():
                        show_quotes([{"id": r["id"], "quote": str(r["full"])[:260], "source": r["source"], "app": r["app"],
                                      "rating": None if pd.isna(r["rating"]) else int(r["rating"]), "category": r["category_final"],
                                      "city": r.get("city", ""), "theme": r["primary_theme"], "url": r["url"]}], 1)

        K = RV[RV["relevant"] & RV["repeat_status"].isin(["returned", "will_return", "did_not_return", "will_not_return"])]
        rows = []
        for a in apps:
            g = K[K["app"] == a]
            if len(g) < 30:
                continue
            w = g["w_rating"]
            back = float((w * g["repeat_status"].isin(["returned", "will_return"])).sum() / w.sum())
            rows.append({"app": a, "back": back, "gone": 1 - back, "n": len(g)})
        c1, c2 = st.columns([1, 1.15])
        with c1:
            with st.container(border=True):
                card_title("Loyalty signal: of reviewers who say whether they'll use it again…",
                           "Bias-adjusted. Right = came back / will come back · left = stopped / won't come back")
                if rows:
                    d = pd.DataFrame(rows).sort_values("back")
                    d["lab"] = [f"<b>{a}</b>" if a == "Urban Company" else a for a in d["app"]]
                    fig = go.Figure()
                    fig.add_bar(y=d["lab"], x=-d["gone"], orientation="h", name="Stopped / won't return", marker_color=OI[4],
                                text=[f"{v:.0%}" for v in d["gone"]], textposition="inside", textfont=dict(color="#fff"),
                                customdata=d["n"], hovertemplate="%{y}: %{text} stopped · n=%{customdata:,}<extra></extra>")
                    fig.add_bar(y=d["lab"], x=d["back"], orientation="h", name="Came back / will return", marker_color=OI[2],
                                text=[f"{v:.0%}" for v in d["back"]], textposition="inside", textfont=dict(color="#fff"),
                                customdata=d["n"], hovertemplate="%{y}: %{text} returning · n=%{customdata:,}<extra></extra>")
                    fig.add_vline(x=0, line_color=INK, line_width=1)
                    fig.update_layout(barmode="relative", bargap=0.32, legend=dict(orientation="h", y=1.1, x=0))
                    fig.update_xaxes(tickvals=[-1, -0.5, 0, 0.5, 1], ticktext=["100%", "50%", "0", "50%", "100%"], range=[-1, 1])
                    show(style(fig, max(300, 44 * len(d) + 90)))
                    st.caption("Public reviews over-represent people who left, so read this as a comparison between apps, not "
                               "as each app's real repeat rate.")
                else:
                    st.caption("Not enough reviews with a stated return/leave signal yet.")
        with c2:
            with st.container(border=True):
                card_title("Who wins when reviewers compare an app with Urban Company",
                           "Reviews of a competitor that mention UC and rate the competitor 4–5★, plus UC reviews that "
                           "mention the competitor and rate UC 1–2★, count as the competitor winning.")
                low = RV["full"].fillna("").str.lower()
                uc_rx = APP_RX["Urban Company"]
                rows = []
                for a in apps:
                    if a == "Urban Company":
                        continue
                    rx = APP_RX.get(a, re.escape(a.lower()))
                    comp_mentions_uc = RV[(RV["app"] == a) & low.str.contains(uc_rx, regex=True)]
                    uc_mentions_comp = RV[(RV["app"] == "Urban Company") & low.str.contains(rx, regex=True)]
                    n = len(comp_mentions_uc) + len(uc_mentions_comp)
                    if n < 10:
                        continue
                    win = int((comp_mentions_uc["rating"] >= 4).sum() + (uc_mentions_comp["rating"] <= 2).sum())
                    lose = int((comp_mentions_uc["rating"] <= 2).sum() + (uc_mentions_comp["rating"] >= 4).sum())
                    if win + lose:
                        rows.append({"app": a, "comp": win / (win + lose), "uc": lose / (win + lose), "n": win + lose})
                if rows:
                    d = pd.DataFrame(rows).sort_values("comp")
                    fig = go.Figure()
                    fig.add_bar(y=d["app"], x=d["uc"], orientation="h", name="Urban Company preferred", marker_color=INK,
                                text=[f"{v:.0%}" for v in d["uc"]], textposition="inside", textfont=dict(color="#fff"))
                    fig.add_bar(y=d["app"], x=d["comp"], orientation="h", name="Competitor preferred", marker_color=ACCENT,
                                text=[f"{v:.0%}" for v in d["comp"]], textposition="inside", textfont=dict(color="#fff"),
                                customdata=d["n"], hovertemplate="%{y}: preferred in %{x:.0%} of %{customdata} comparisons<extra></extra>")
                    fig.update_layout(barmode="stack", bargap=0.32, legend=dict(orientation="h", y=1.1, x=0))
                    fig.update_xaxes(tickformat=".0%", range=[0, 1])
                    fig.update_yaxes(ticktext=[f"{a}  <span style='color:{MUTED}'>n={n}</span>" for a, n in zip(d["app"], d["n"])],
                                     tickvals=d["app"])
                    show(style(fig, max(300, 44 * len(d) + 90)))
                else:
                    st.caption("Too few head-to-head mentions yet.")

        with st.container(border=True):
            card_title("What each app is used for", "Share of each app's analysed reviews by service category — where competitors "
                       "overlap with Urban Company, and where they attack one slice of it")
            CC = RV[RV["relevant"] & ~RV["category_final"].isin(["unknown", "other", "", "nan"])]
            cats = CC["category_final"].value_counts().head(9).index.tolist()
            app_cols = [a for a in apps if (CC["app"] == a).sum() >= 30]
            if cats and app_cols:
                Z = np.array([[float((CC[CC["app"] == a]["category_final"] == c).mean()) for a in app_cols] for c in cats])
                fig = go.Figure(go.Heatmap(z=Z, x=[f"<b>{a}</b>" for a in app_cols], y=[pretty(c) for c in cats],
                                           colorscale=PURPLE_SCALE, zmin=0, xgap=4, ygap=4, showscale=False,
                                           text=[[f"{v:.0%}" if v >= 0.01 else "" for v in r] for r in Z], texttemplate="%{text}",
                                           textfont=dict(size=12), hovertemplate="%{x}<br>%{y}: %{z:.1%}<extra></extra>"))
                fig.update_xaxes(side="top", showgrid=False, tickfont=dict(size=12, color=INK))
                fig.update_yaxes(autorange="reversed", tickfont=dict(size=13))
                show(style(fig, 44 * len(cats) + 100))

        TT = RV[RV["date"].notna()].copy()
        TT["month"] = pd.to_datetime(TT["date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
        TT = TT[TT["month"].notna()]
        if len(TT):
            agg = TT.groupby(["app", "month"]).agg(n=("id", "size"), r=("rating", "mean")).reset_index()
            agg = agg[agg["n"] >= 20]
            agg["r3"] = agg.sort_values("month").groupby("app")["r"].transform(lambda x: x.rolling(3, min_periods=1).mean())
            colmap = {a: (INK if a == "Urban Company" else OI[i % len(OI)]) for i, a in enumerate(apps)}
            m1, m2 = st.columns(2)
            with m1:
                with st.container(border=True):
                    card_title("Review volume per month", "A rough proxy for each app's momentum (months with 20+ reviews)")
                    fig = px.line(agg, x="month", y="n", color="app", color_discrete_map=colmap, markers=False)
                    fig.update_traces(line=dict(width=2.2))
                    fig.for_each_trace(lambda t: t.update(line=dict(width=4)) if t.name == "Urban Company" else None)
                    fig.update_yaxes(title=None, showgrid=True, gridcolor="#F0F0F4"); fig.update_xaxes(title=None, showgrid=False)
                    show(style(fig, 340))
            with m2:
                with st.container(border=True):
                    card_title("Average star rating of written reviews", "3-month rolling average")
                    fig = px.line(agg, x="month", y="r3", color="app", color_discrete_map=colmap)
                    fig.update_traces(line=dict(width=2.2))
                    fig.for_each_trace(lambda t: t.update(line=dict(width=4)) if t.name == "Urban Company" else None)
                    fig.update_yaxes(title=None, range=[1, 5], showgrid=True, gridcolor="#F0F0F4"); fig.update_xaxes(title=None, showgrid=False)
                    show(style(fig, 340))

        section("Head to head", "Pick a competitor to compare with Urban Company")
        others = [a for a in apps if a != "Urban Company"]
        pick = st.segmented_control("Compare with", others, default=others[0] if others else None,
                                    label_visibility="collapsed") or (others[0] if others else apps[0])
        g = RV[(RV["app"] == pick) & RV["relevant"]]
        u = RV[(RV["app"] == "Urban Company") & RV["relevant"]]

        def theme_share(df):
            t = df[~df["primary_theme"].isin(["", "uncertain", "T99_other"])]
            return (t.groupby("primary_theme")["w_rating"].sum() / t["w_rating"].sum()) if len(t) else pd.Series(dtype=float)
        h1, h2 = st.columns([1.2, 1])
        with h1:
            with st.container(border=True):
                card_title(f"Where {pick} and Urban Company reviews differ",
                           f"Percentage-point gap in share of reviews by reason. Right = more common for {pick}; left = more common for UC.")
                sg, su = theme_share(g), theme_share(u)
                diff = (sg.reindex(sg.index.union(su.index), fill_value=0) - su.reindex(sg.index.union(su.index), fill_value=0))
                diff = diff[diff.abs() >= 0.01].sort_values()
                if len(diff):
                    diff = pd.concat([diff.head(6), diff.tail(6)]).drop_duplicates()
                    d = pd.DataFrame({"t": [short(i) for i in diff.index], "v": diff.values})
                    fig = go.Figure(go.Bar(y=d["t"], x=d["v"] * 100, orientation="h",
                                           marker_color=[ACCENT if v > 0 else INK for v in d["v"]],
                                           text=[f"{v * 100:+.0f} pts" for v in d["v"]], textposition="outside", cliponaxis=False))
                    fig.add_vline(x=0, line_color="#C9C9D6")
                    m = max(abs(d["v"]).max() * 100 * 1.3, 5)
                    fig.update_xaxes(range=[-m, m], title=dict(text=f"← more for Urban Company · more for {pick} →",
                                                                font=dict(color=MUTED, size=12)))
                    show(style(fig, max(300, 40 * len(d) + 70)))
                else:
                    st.caption("Not enough analysed reviews to compare.")
        with h2:
            C = (INS.get("competition") or {}).get(pick, {})
            with st.container(border=True):
                card_title(f"What {pick} teaches Urban Company", "Written by the LLM from this app's reviews; every line cites posts")
                if any(C.get(k) for k in ("strength", "weakness", "lesson_for_uc")):
                    for k, lab, chip in (("strength", "Strength", "ok"), ("weakness", "Weakness", "part"),
                                         ("lesson_for_uc", "Lesson for UC", "")):
                        if C.get(k):
                            txt = CITE.sub(lambda m: f" <code style='font-size:.7rem'>{m.group(1)}</code>", html.escape(C[k]))
                            st.markdown(f"<div style='margin:10px 0'><span class='chip {chip}'>{lab}</span><br>{txt}</div>",
                                        unsafe_allow_html=True)
                else:
                    st.caption("Run `python pipeline.py insights` (needs Gemini quota) to generate this summary.")
                tops = C.get("barriers") or []
                if tops:
                    st.markdown("".join(f"<span class='chip grey'>{html.escape(short(t['value']))} · {t['share_adj']:.0%}</span>"
                                        for t in tops), unsafe_allow_html=True)
        qs = [{"id": r["id"], "quote": str(r.get("llm_reason_quote") or "")[:240] or str(r["full"])[:240], "source": r["source"],
               "app": r["app"], "rating": None if pd.isna(r["rating"]) else int(r["rating"]), "category": r["category_final"],
               "city": r.get("city", ""), "theme": r["primary_theme"], "url": r["url"]}
              for _, r in g.sort_values("words", ascending=False).head(40).sample(min(6, len(g)), random_state=3).iterrows()] if len(g) else []
        card_title(f"In {pick} users' own words")
        q1, q2 = st.columns(2)
        with q1: show_quotes(qs[:3], 3)
        with q2: show_quotes(qs[3:6], 3)

with T_BIAS:
    B = INS["bias"]
    section("Bias correction", "Correcting for who speaks up — and who never does")
    c = st.columns(4)
    c[0].metric("1–2★ share, raw", pct(B.get("negative_share_raw")))
    c[1].metric("1–2★ share, bias-adjusted", pct(B.get("negative_share_adj")))
    nw = B.get("nothing_went_wrong_among_nonreturners") or {}
    c[2].metric("Non-returners: nothing went wrong", pct(nw.get("p_adj"), 1), help=f"n={nw.get('n', 0):,} · CI {nw.get('ci')}")
    c[3].metric("Posts in silent-churn lens", f"{B.get('silent_lens_n', 0):,}")
    a, b = st.columns([1, 1.2])
    with a:
        with st.container(border=True):
            card_title("1 · Negativity bias", "People who write reviews skew angry. Each review is re-weighted to the "
                       "star mix of everyone who rated the app.")
            if B.get("uc_playstore_rating_hist_population"):
                stars = ["1★", "2★", "3★", "4★", "5★"]
                fig = go.Figure()
                fig.add_bar(x=stars, y=B["uc_playstore_rating_hist_sample"], name="Reviews we collected", marker_color=OI[4],
                            text=[f"{v:.0%}" for v in B["uc_playstore_rating_hist_sample"]], textposition="outside", cliponaxis=False)
                fig.add_bar(x=stars, y=B["uc_playstore_rating_hist_population"], name="Everyone who rated", marker_color=OI[0],
                            text=[f"{v:.0%}" for v in B["uc_playstore_rating_hist_population"]], textposition="outside", cliponaxis=False)
                fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
                fig.update_yaxes(tickformat=".0%", showgrid=True, gridcolor="#F0F0F4")
                fig.update_xaxes(showgrid=False)
                show(style(fig, 340))
    with b:
        with st.container(border=True):
            card_title("2 · Silent churners leave no trace", "So we read the closest proxies: people who didn't come back "
                       "despite no complaint, whose next need went to someone else, and reviews of the apps they switch to.")
            st.markdown(f"<span class='chip'>{B.get('silent_lens_n', 0):,} posts in the lens</span>"
                        f"<span class='chip grey'>{pct(B.get('silent_lens_share_of_voc'), 1)} of customer voice</span>"
                        f"<span class='chip grey'>{B.get('substitute_app_voice_n', 0):,} substitute-app posts</span>",
                        unsafe_allow_html=True)
            show_quotes(B.get("silent_lens_quotes"), 3)
    a, b = st.columns(2)
    with a:
        bar_shares(B.get("silent_lens_themes"), "Silent-churn lens · reasons", top=8)
    with b:
        bar_shares(B.get("silent_lens_handlers"), "Silent-churn lens · who they used instead", top=8, color=OI[0])
    if INS.get("company_lens"):
        with st.expander("What Urban Company itself says about repeat behaviour (shareholder letters, earnings call)"):
            for cl in INS["company_lens"]:
                st.markdown(f"<div class='quote'><div class='q'>{html.escape(cl['text'])}</div><div class='meta'>{cl['doc']}</div></div>",
                            unsafe_allow_html=True)

QNAME = {"Q1": "After the job", "Q2": "When a need arises", "Q3": "Who they turn to", "Q4": "In their own words",
         "Q5": "Outside the app", "Q6": "Returners vs not", "Q7": "By segment", "Q8": "Unmet needs"}
with T_Q:
    Q = INS["questions"]
    qid = st.radio("Question", list(Q), horizontal=True, format_func=lambda k: f"{k} · {QNAME.get(k, '')}",
                   label_visibility="collapsed")
    q = Q[qid]
    section(qid, html.escape(q["question"]))
    left, right = st.columns([1.15, 1])
    with left:
        with st.container(border=True):
            card_title("What the evidence says")
            show_narrative(q["narrative"])
    with right:
        card_title("In their own words")
        show_quotes(q["quotes"], 5)
    s = q["stats"]
    if qid == "Q1":
        a, b = st.columns(2)
        with a: bar_shares(s["expectation_types"], "What people expect after the job · all UC posts")
        with b: bar_shares(s["expectation_types_nonreturners"], "… among people who didn't come back", color=OI[4])
        if s.get("expectation_phrases"):
            with st.container(border=True):
                card_title("Most common expectation phrases", "Extracted by the LLM from individual posts")
                st.dataframe(pd.DataFrame(s["expectation_phrases"]).rename(columns={"value": "phrase"}), hide_index=True, width="stretch")
    elif qid == "Q2":
        a, b = st.columns(2)
        with a: bar_shares(s["triggers_returners"], "What triggered the need · returners", color=OI[2])
        with b: bar_shares(s["triggers_nonreturners"], "What triggered the need · non-returners", color=OI[4])
        heat(s["trigger_by_category"], "Planned vs reactive vs event, by category")
    elif qid == "Q3":
        a, b = st.columns(2)
        with a: bar_shares(s["handler"], "Who handled the next need · all posts", color=OI[0])
        with b: bar_shares(s["handler_nonreturners"], "Who handled it · UC non-returners", color=OI[4])
        heat(s["handler_by_category"], "Next-need handler by category")
    elif qid == "Q4":
        a, b = st.columns(2)
        with a: bar_shares(s["themes_returners"], "Why returners came back", color=OI[2])
        with b: bar_shares(s["themes_nonreturners"], "Why non-returners didn't", color=OI[4])
        card_title("More voices")
        show_quotes(q["quotes"][5:], 8)
    elif qid == "Q5":
        c = st.columns(2)
        c[0].metric("Went to the same professional directly", pct(s["same_pro_direct_share"]["p_adj"], 1),
                    help=f"n={s['same_pro_direct_share']['n']:,} · 95% CI {s['same_pro_direct_share']['ci']}")
        c[1].metric("Society / WhatsApp / RWA network", pct(s["society_whatsapp_share"]["p_adj"], 1),
                    help=f"n={s['society_whatsapp_share']['n']:,} · 95% CI {s['society_whatsapp_share']['ci']}")
        a, b = st.columns([1, 1.2])
        with a: bar_shares(s["alternatives_mentioned"], "Alternatives mentioned outside the app", color=OI[0])
        with b: heat(s["alternatives_by_city"], "First alternative mentioned, by city")
    elif qid == "Q6":
        d = pd.DataFrame(s["theme_lift_nonreturn_vs_return"] + s["theme_lift_return_vs_nonreturn"]).drop_duplicates("value")
        a, b = st.columns([1.3, 1])
        with a:
            with st.container(border=True):
                card_title("What separates returners from non-returners", "Above the line = more common among people who didn't come back.")
                if not d.empty:
                    d["lab"] = d["value"].map(lambda v: wrap(pretty(v), 20))
                    d["side"] = np.where(d["share_nonreturn"] >= d["share_return"], "Non-returners", "Returners")
                    fig = px.scatter(d, x="share_return", y="share_nonreturn", text="lab", color="side",
                                     size=np.clip(d["lift"].abs(), 0.4, 8), size_max=34,
                                     color_discrete_map={"Non-returners": OI[4], "Returners": OI[2]})
                    m = max(d["share_return"].max(), d["share_nonreturn"].max()) * 1.12 or 0.1
                    fig.add_shape(type="line", x0=0, y0=0, x1=m, y1=m, line=dict(color="#C9C9D6", dash="dot", width=2))
                    fig.update_traces(textposition="top center", textfont=dict(size=10), marker=dict(line=dict(width=0)))
                    fig.update_xaxes(tickformat=".0%", range=[0, m], title=dict(text="share among returners", font=dict(color=MUTED)))
                    fig.update_yaxes(tickformat=".0%", range=[0, m], showgrid=True, gridcolor="#F0F0F4",
                                     title=dict(text="share among non-returners", font=dict(color=MUTED)))
                    show(style(fig, 470))
        with b:
            nw = s.get("nothing_went_wrong_nonreturners") or {}
            st.metric("Non-returners where nothing went wrong", pct(nw.get("p_adj"), 1), help=f"n={nw.get('n', 0):,} · CI {nw.get('ci')}")
            st.metric("Planned / routine need · returners", pct((s.get("planned_share_returners") or {}).get("p_adj")))
            st.metric("Planned / routine need · non-returners", pct((s.get("planned_share_nonreturners") or {}).get("p_adj")))
            bar_shares(s.get("handler_nonreturners"), "Who non-returners used instead", top=6, color=OI[0])
    elif qid == "Q7":
        cut = st.segmented_control("Cut by", ["category", "city", "household", "acquisition"], default="category") or "category"
        a, b = st.columns([1.35, 1])
        with a:
            heat(s[f"theme_by_{cut}"], f"Reason mix by {cut}")
        with b:
            with st.container(border=True):
                card_title(f"Share saying they didn't / won't come back, by {cut}", "Whiskers = 95% interval · segments with n<15 hidden")
                r = s.get(f"nonreturn_rate_by_{cut}") or []
                if r:
                    d = pd.DataFrame(r).sort_values("nonreturn_rate_adj")
                    d["lo"] = d["ci"].map(lambda c: c[0]); d["hi"] = d["ci"].map(lambda c: c[1])
                    d["lab"] = d["value"].map(pretty)
                    fig = go.Figure(go.Bar(y=d["lab"], x=d["nonreturn_rate_adj"], orientation="h", marker_color=OI[4],
                                           error_x=dict(type="data", symmetric=False, array=d["hi"] - d["nonreturn_rate_adj"],
                                                        arrayminus=d["nonreturn_rate_adj"] - d["lo"], color="#9A9AAA", thickness=1.5),
                                           text=[f"{v:.0%}" for v in d["nonreturn_rate_adj"]], textposition="inside",
                                           insidetextanchor="start", textfont=dict(color="#fff"),
                                           customdata=d["n"], hovertemplate="%{y}: %{x:.1%} · n=%{customdata:,}<extra></extra>"))
                    fig.update_xaxes(tickformat=".0%", range=[0, 1])
                    show(style(fig, max(260, 40 * len(d) + 60)))
                else:
                    st.caption("Not enough evidence for this cut yet.")
    elif qid == "Q8":
        g = s.get("unmet_need_groups") or []
        if g:
            with st.container(border=True):
                card_title("Recurring unmet needs", "Each post's unmet need (one line, written by the LLM) grouped by meaning")
                d = pd.DataFrame(g).head(15).iloc[::-1]
                d["lab"] = d["value"].map(lambda v: wrap(str(v), 40))
                fig = go.Figure(go.Bar(y=d["lab"], x=d["n"], orientation="h", marker_color=OI[2],
                                       text=[f"{v:,}" for v in d["n"]], textposition="outside", cliponaxis=False))
                fig.update_xaxes(title=dict(text="posts", font=dict(color=MUTED)))
                show(style(fig, max(320, 40 * len(d) + 40)))
            with st.expander("Examples per unmet need"):
                for x in g:
                    cats = " ".join(f"<span class='chip grey'>{html.escape(pretty(k))} {v}</span>" for k, v in x["top_categories"].items())
                    st.markdown(f"**{html.escape(str(x['value']))}** · n={x['n']:,}<br>{cats}", unsafe_allow_html=True)
                    st.caption(" | ".join(x["examples"]))
        new = s.get("emergent_clusters_new") or []
        if new:
            with st.container(border=True):
                card_title("Patterns the taxonomy didn't anticipate", "Emergent clusters flagged NEW by the engine")
                for c in new:
                    st.markdown(f"<span class='chip'>NEW</span> <b>{html.escape(str(c['value']))}</b> · n={c['n']:,}<br>"
                                f"<span style='color:{MUTED}'>{html.escape(str(c.get('summary', '')))}</span>", unsafe_allow_html=True)

with T_SEG:
    section("Live slice", "Filter the coded evidence yourself")
    D = POSTS[POSTS["relevant"]]
    with st.container(border=True):
        c = st.columns(4)
        src = c[0].multiselect("Source", sorted(D["source"].unique()))
        cat = c[1].multiselect("Category", sorted(D["category_final"].dropna().unique()), format_func=pretty)
        city = c[2].multiselect("City", sorted([x for x in D["city"].dropna().unique() if x]))
        tgt = c[3].multiselect("About", sorted(D["target"].fillna("general").unique()),
                               help="uc = Urban Company; substitute = apps people switch to")
    if src: D = D[D["source"].isin(src)]
    if cat: D = D[D["category_final"].isin(cat)]
    if city: D = D[D["city"].isin(city)]
    if tgt: D = D[D["target"].isin(tgt)]
    st.markdown(f"<span class='chip'>{len(D):,} relevant posts in this slice</span>", unsafe_allow_html=True)
    if len(D):
        def live(col):
            t = pd.DataFrame({"v": D[col].fillna("").astype(str), "w": D["w_rating"]})
            t = t[~t["v"].isin(["", "uncertain", "none_mentioned", "unclear", "unknown", "T99_other"])]
            if t.empty:
                return []
            g = t.groupby("v").agg(n=("w", "size"), w=("w", "sum"))
            return [{"value": v, "n": int(r["n"]), "share_adj": r["w"] / g["w"].sum(), "share_raw": r["n"] / g["n"].sum()}
                    for v, r in g.sort_values("w", ascending=False).iterrows()]
        a, b = st.columns(2)
        with a: bar_shares(live("primary_theme"), "Primary reason", top=8)
        with b: bar_shares(live("next_need_handler"), "Who handled the next need", top=8, color=OI[0])
        a, b = st.columns(2)
        with a: bar_shares(live("repeat_status"), "Came back?", top=6, color=OI[2])
        with b: bar_shares(live("need_trigger"), "What triggered the need", top=6, color=OI[1])

with T_EVID:
    section("Evidence", "Every coded post, searchable",
            "<code>primary_theme_src</code> shows who labelled it: <b>llm</b> = coded by Gemini, <b>model</b> = propagated.")
    D = POSTS[POSTS["in_scope"]] if "in_scope" in POSTS else POSTS
    with st.container(border=True):
        c = st.columns([2, 1, 1])
        qtxt = c[0].text_input("Contains", placeholder="e.g. same beautician, society plumber, before summer")
        th = c[1].selectbox("Reason", ["all"] + list(LABEL), format_func=lambda k: "All reasons" if k == "all" else LABEL[k])
        rs = c[2].selectbox("Came back?", ["all", "returned", "did_not_return", "will_return", "will_not_return", "unclear"],
                            format_func=lambda k: "All" if k == "all" else pretty(k))
    if qtxt: D = D[D["full"].str.contains(re.escape(qtxt), case=False, na=False)]
    if th != "all": D = D[D["primary_theme"] == th]
    if rs != "all": D = D[D["repeat_status"] == rs]
    cols = [c for c in ["id", "source", "rating", "date", "category_final", "city", "repeat_status", "primary_theme",
                        "primary_theme_src", "next_need_handler", "full", "url"] if c in D]
    st.markdown(f"<span class='chip'>{len(D):,} posts</span>", unsafe_allow_html=True)
    st.dataframe(D[cols].head(2000), hide_index=True, width="stretch", height=520,
                 column_config={"url": st.column_config.LinkColumn("url", display_text="open ↗"),
                                "full": st.column_config.TextColumn("text", width="large")})
    st.download_button("Download this slice (CSV)", D[cols].to_csv(index=False).encode("utf-8"), "uc_evidence.csv", "text/csv")

with T_METH:
    section("Method & quality", "How the engine works and how much to trust it")
    steps = [("Collect", "Play Store & App Store reviews of UC and substitute apps, YouTube comments, complaint forums "
              "(robots.txt respected), UC shareholder letters (company lens only)."),
             ("Clean & tag", "De-duplicate, drop non-India posts, scrub phone numbers / emails, tag language and rule-tag "
              "category, city, household, acquisition, alternatives, triggers."),
             ("Embed", "Multilingual embeddings so English, Hindi and Hinglish land in the same space."),
             ("LLM coding", "Gemini codes posts into a 20-field schema covering all eight questions."),
             ("Propagate", "A classifier labels anything not yet LLM-coded; agreement measured on held-out posts."),
             ("Correct bias", "Reviews re-weighted to the public star histogram; silent churn read through proxies."),
             ("Discover", "Emergent clusters and recurring unmet needs, named by the LLM, checked against the taxonomy."),
             ("Answer", "Each question answered with citations; uncited claims dropped. Opportunities ranked within the brief.")]
    cols = st.columns(4)
    for i, (t, d) in enumerate(steps):
        with cols[i % 4]:
            with st.container(border=True):
                st.markdown(f"<span class='chip'>{i + 1}</span> <b>{t}</b><p class='cs' style='margin-top:6px'>{d}</p>",
                            unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        prop_ = INS.get("propagation") or load_json("propagation.json") or {}
        rows = [{"field": k, **v} for k, v in prop_.items() if isinstance(v, dict) and "acc" in v]
        with st.container(border=True):
            card_title("Propagation · held-out agreement with the LLM")
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        rep = load_json("report.json")
        with st.container(border=True):
            card_title("Golden set · engine vs my hand labels")
            if rep:
                st.caption(f"{rep.get('n')} posts · {rep.get('model')} · {rep.get('when')}")
                st.dataframe(pd.DataFrame([{"field": k, **v} for k, v in rep["fields"].items()]), hide_index=True, width="stretch")
                if rep.get("failures"):
                    with st.expander(f"Where it disagreed with me ({len(rep['failures'])})"):
                        st.dataframe(pd.DataFrame(rep["failures"]), hide_index=True, width="stretch")
            else:
                st.caption("Run `python pipeline.py golden-sample`, label by hand, then `python pipeline.py eval`.")
    with b:
        cp = INS["corpus"]
        with st.container(border=True):
            card_title("Volume by source")
            vs = pd.DataFrame({"posts": cp["by_source"], "relevant": cp.get("relevant_by_source", {})}).fillna(0).astype(int)
            vs = vs.sort_values("posts")
            fig = go.Figure()
            fig.add_bar(y=vs.index, x=vs["posts"], orientation="h", name="Collected", marker_color="#D9D9E3",
                        text=[f"{v:,}" for v in vs["posts"]], textposition="outside", cliponaxis=False)
            fig.add_bar(y=vs.index, x=vs["relevant"], orientation="h", name="Relevant", marker_color=ACCENT)
            fig.update_layout(barmode="overlay", bargap=0.35)
            show(style(fig, max(240, 50 * len(vs) + 60)))
        with st.container(border=True):
            card_title("Language mix")
            lm = pd.Series(cp["by_lang"]).rename(index={"en": "English", "hinglish": "Hinglish", "hi": "Hindi", "na": "Other"})
            fig = go.Figure(go.Pie(labels=lm.index, values=lm.values, hole=0.62, marker=dict(colors=[ACCENT, OI[1], OI[2], RAW]),
                                   textinfo="label+percent", textfont=dict(family=FONT)))
            fig.update_layout(showlegend=False)
            show(style(fig, 260))
        st.caption(f"Date range {cp['date_range'][0]} → {cp['date_range'][1]} · {len(INS.get('clusters_summary', []))} clusters")