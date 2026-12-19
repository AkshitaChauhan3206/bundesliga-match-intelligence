"""Run with: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app import data_loader  # noqa: E402
from app.theme import inject_css  # noqa: E402
from app.views import data_health, home_advantage, match_predictor, match_stories, model_card, overview, team_profile, time_machine, title_race  # noqa: E402

PAGES = {
    "Overview": overview, "Time Machine Table": time_machine, "Team Profile": team_profile, "Home Advantage Lab": home_advantage,
    "Match Predictor": match_predictor, "Title Race": title_race, "Model Report Card": model_card, "Match Stories": match_stories,
    "Data Health": data_health}

st.set_page_config(page_title="Bundesliga Match Intelligence", page_icon="⚽", layout="wide")
inject_css()

with st.sidebar:
    st.markdown('<div class="brand">BUNDESLIGA<br><span>MATCH INTELLIGENCE</span></div><div class="brand-sub">Elo ratings, simulations and the truth about home advantage</div>', unsafe_allow_html=True)
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    league = st.radio("League", ["bl1", "bl2"], format_func=lambda x: {"bl1": "1. Bundesliga", "bl2": "2. Bundesliga"}[x], horizontal=True)
    st.caption("Data: OpenLigaDB, 2010/11 to 2025/26. Model fitted on 2010-2018.")

if not data_loader.data_ready():
    st.error("No processed data found. Run `python -m src.pipeline` first.")
    st.stop()

data = data_loader.load_all()
if page in ("Team Profile", "Match Predictor", "Title Race", "Model Report Card") and league == "bl2":
    st.sidebar.info("This page uses the 1. Bundesliga.")
PAGES[page].render(data, league)
