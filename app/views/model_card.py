"""Page 7: honest test of the model on seasons it never saw."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.theme import BLUE, GOLD, GREEN, GREY, RED, TEAL, callout, hero, kpi_row, section, season_label, style_chart
from src.analysis import luck_table
from src.elo_model import multiclass_brier


def render(data, league):
    hero("Model Report Card", "Fitted on 2010-2018. Tested on 2019-2025. Never tuned on the test seasons.")
    backtest, params, pred = data["backtest"], data["params"], data["match_predictions"]
    test = backtest[backtest["split"] == "test"].set_index("model")
    base, elo = test.loc["Baseline (historical rates)"], test.loc["Elo model"]
    done = pred[pred["has_result"] & (pred["split"] == "test")]
    favourite_hit = float((done["result"] == done["favourite"]).mean() * 100)
    kpi_row([("Elo Brier score (test)", f"{elo['brier']:.4f}", f"baseline {base['brier']:.4f}", RED),
             ("Improvement vs baseline", f"{(1 - elo['brier'] / base['brier']) * 100:.1f}%", "lower Brier is better", GREEN),
             ("Favourite won", f"{favourite_hit:.1f}%", "matches that did not end in a draw count as misses too", GOLD),
             ("Fitted values", f"K {params['k']:.0f} | home +{params['home_bonus']:.0f}", f"draw width {params['draw_width']:.2f}", TEAL)])

    left, right = st.columns(2)
    with left:
        section("Brier score by model (test seasons)")
        fig = px.bar(backtest[backtest["split"] == "test"], x="model", y="brier", color="model", text=backtest[backtest["split"] == "test"]["brier"].round(4),
                     color_discrete_sequence=[GREY, RED, BLUE])
        fig.update_yaxes(range=[backtest["brier"].min() * 0.95, backtest["brier"].max() * 1.02], title="Brier score")
        st.plotly_chart(style_chart(fig, 340, False).update_xaxes(title=""), config={"displayModeBar": False})
    with right:
        section("Calibration", "Dots near the diagonal mean honest probabilities.")
        cal = data["calibration"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color=GREY), name="Perfect"))
        fig.add_trace(go.Scatter(x=cal["avg_predicted"], y=cal["actual_rate"], mode="markers+lines", marker=dict(size=cal["n"].clip(upper=900) / 40 + 6, color=RED), name="Model"))
        st.plotly_chart(style_chart(fig, 340).update_xaxes(title="Predicted probability").update_yaxes(title="Actual frequency"), config={"displayModeBar": False})

    section("Brier score season by season", "Lower is better. Elo should stay under the baseline line.")
    rows = []
    for season, part in done.groupby("season"):
        rows.append({"season": season_label(int(season)), "Elo model": multiclass_brier(part[["p_home", "p_draw", "p_away"]].values, part["result"]),
                     "Baseline": multiclass_brier(part[["pb_home", "pb_draw", "pb_away"]].values, part["result"])})
    fig = px.line(pd.DataFrame(rows).melt("season", var_name="Model", value_name="Brier"), x="season", y="Brier", color="Model", markers=True, color_discrete_sequence=[RED, GREY])
    st.plotly_chart(style_chart(fig, 300).update_xaxes(title=""), config={"displayModeBar": False})

    section("Lucky and unlucky teams", "Points won minus points the model expected before each match.")
    seasons = sorted(pred.loc[pred["has_result"], "season"].unique(), reverse=True)
    season = st.selectbox("Season", seasons, format_func=season_label)
    luck = luck_table(pred[pred["has_result"]], season)
    fig = go.Figure(go.Bar(x=luck["luck"], y=luck["team"], orientation="h", marker_color=[TEAL if v >= 0 else RED for v in luck["luck"]]))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style_chart(fig, 520, False).update_xaxes(title="Actual points minus expected points"), config={"displayModeBar": False})

    with st.expander("Where the model works and where it does not"):
        st.markdown("""
- **Works:** it beats the naive baseline on seasons it never saw, and its probabilities are close to real frequencies.
- **Weak spot 1:** draws. The model never sees a draw as the most likely result, so accuracy stays near 50%.
- **Weak spot 2:** it only knows results. Injuries, transfers, new coaches and red cards are invisible.
- **Weak spot 3:** a club that is promoted starts at the league average, even if it was very strong in the 2. Bundesliga.
- **Bias to remember:** big clubs get big ratings from big wins, and the goal multiplier makes ratings move faster after heavy results.
- **Simulation:** goals are Poisson. Real football has more 0-0 and more extreme scores than a Poisson model gives.""")
