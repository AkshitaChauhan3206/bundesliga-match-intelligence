"""Look and feel of the dashboard: colours, CSS, small HTML helpers and the chart style."""
import html

import plotly.graph_objects as go
import streamlit as st

RED, GOLD, TEAL, BLUE, GREY, GREEN = "#E4002B", "#F5C518", "#1FD1C0", "#4C8DFF", "#8A97B2", "#2ECC71"
COLORWAY = [RED, GOLD, TEAL, BLUE, "#B388FF", "#FF8A65", GREEN, GREY]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1250px; }
h1, h2, h3 { font-family: 'Barlow Condensed', sans-serif; letter-spacing: .5px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0D1530 0%, #0A1020 100%); border-right: 1px solid #1C2745; }
.brand { font-family: 'Barlow Condensed'; font-size: 1.7rem; font-weight: 700; line-height: 1.05; color: #fff; }
.brand span { color: #E4002B; }
.brand-sub { color: #8A97B2; font-size: .78rem; margin-bottom: .8rem; }
.hero { background: radial-gradient(1200px 200px at 0% 0%, rgba(228,0,43,.28), transparent 60%), linear-gradient(135deg, #131D3A, #0E162C);
        border: 1px solid #22305A; border-radius: 18px; padding: 1.3rem 1.6rem; margin-bottom: 1.1rem; }
.hero h1 { margin: 0; font-size: 2.3rem; color: #fff; }
.hero p { margin: .2rem 0 0 0; color: #AAB6D3; }
.kpi { background: #111A2E; border: 1px solid #1F2C4D; border-left: 4px solid var(--accent, #E4002B); border-radius: 12px; padding: .8rem 1rem; height: 100%; }
.kpi-label { color: #8A97B2; font-size: .74rem; text-transform: uppercase; letter-spacing: 1px; }
.kpi-value { font-family: 'Barlow Condensed'; font-size: 2rem; font-weight: 700; color: #fff; line-height: 1.15; }
.kpi-sub { color: #8A97B2; font-size: .78rem; }
.callout { background: rgba(31,209,192,.08); border: 1px solid rgba(31,209,192,.35); border-radius: 12px; padding: .7rem 1rem; margin: .5rem 0 1rem 0; color: #D5F7F3; }
.callout b { color: #1FD1C0; }
.section-title { font-family: 'Barlow Condensed'; font-size: 1.5rem; color: #fff; margin: 1.2rem 0 .1rem 0; }
.section-sub { color: #8A97B2; font-size: .85rem; margin-bottom: .5rem; }
table.league { width: 100%; border-collapse: collapse; font-size: .9rem; }
table.league th { color: #8A97B2; text-align: center; font-weight: 500; padding: .4rem .3rem; border-bottom: 1px solid #22305A; }
table.league td { text-align: center; padding: .38rem .3rem; border-bottom: 1px solid #16213D; }
table.league td.team { text-align: left; font-weight: 600; color: #fff; }
table.league td.pts { font-weight: 700; color: #F5C518; }
table.league tr:hover td { background: #16213D; }
table.league td.zone { width: 6px; padding: 0; }
.pill { display: inline-block; width: 20px; height: 20px; line-height: 20px; border-radius: 50%; font-size: .68rem; font-weight: 700; margin-right: 3px; color: #0A1020; }
.pill.W { background: #2ECC71; } .pill.D { background: #F5C518; } .pill.L { background: #E4002B; color: #fff; }
.result-chip { display: flex; justify-content: space-between; align-items: center; background: #111A2E; border: 1px solid #1F2C4D; border-radius: 10px; padding: .45rem .8rem; margin-bottom: .35rem; }
.legend-dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, subtitle):
    """Big title block at the top of every page."""
    st.markdown(f'<div class="hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>', unsafe_allow_html=True)


def section(title, subtitle=""):
    st.markdown(f'<div class="section-title">{html.escape(title)}</div><div class="section-sub">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def callout(text):
    """Highlighted takeaway box. Use <b> for the key words."""
    st.markdown(f'<div class="callout">{text}</div>', unsafe_allow_html=True)


def kpi_row(items):
    """items: list of (label, value, sub, accent colour)."""
    for column, (label, value, sub, accent) in zip(st.columns(len(items)), items):
        column.markdown(f'<div class="kpi" style="--accent:{accent}"><div class="kpi-label">{html.escape(label)}</div>'
                        f'<div class="kpi-value">{html.escape(str(value))}</div><div class="kpi-sub">{html.escape(sub)}</div></div>', unsafe_allow_html=True)


def form_pills(form):
    """W D L letters as small coloured circles."""
    return "".join(f'<span class="pill {c}">{c}</span>' for c in (form or ""))


def style_chart(fig, height=380, legend=True):
    """Apply the dark chart style."""
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=COLORWAY,
                      font=dict(color="#D5DCEE", family="Inter"), margin=dict(l=10, r=10, t=40, b=10), showlegend=legend,
                      legend=dict(orientation="h", y=1.12, x=0), hoverlabel=dict(bgcolor="#16213D"))
    fig.update_xaxes(gridcolor="#1A2543", zeroline=False)
    fig.update_yaxes(gridcolor="#1A2543", zeroline=False)
    return fig


def season_label(season):
    return f"{season}/{str(season + 1)[-2:]}"
