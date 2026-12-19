"""Page 8: halftime, goal timing, comebacks, late drama and scorers."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.theme import BLUE, GOLD, GREEN, GREY, RED, TEAL, callout, hero, kpi_row, season_label, style_chart
from src.analysis import comebacks, goals_by_bucket, halftime_summary, late_goals, top_scorers


def render(data, league):
    hero("Match Stories", "Half time leads, comebacks, late drama and the best scorers.")
    matches, goals = data["matches"], data["goals"]
    g = goals[goals["league"] == league]
    tab1, tab2, tab3, tab4 = st.tabs(["Half time", "When goals happen", "Comebacks and late drama", "Top scorers"])

    with tab1:
        summary, behind_won = halftime_summary(matches, league)
        kpi_row([("Leader at half time wins", f"{summary['p_leader_wins'] * 100:.1f}%", f"{summary['matches_with_leader']:,} matches", GREEN),
                 ("Leader only draws", f"{summary['p_leader_draws'] * 100:.1f}%", "", GOLD), ("Leader loses", f"{summary['p_leader_loses'] * 100:.1f}%", "", RED)])
        callout(f"A team that leads at half time wins about <b>{summary['p_leader_wins'] * 100:.0f} out of 100</b> matches.")
        st.caption(f"{len(behind_won):,} matches were won by the team that was behind at half time.")

    with tab2:
        buckets = goals_by_bucket(g)
        fig = px.bar(buckets, x="bucket", y="goals", color_discrete_sequence=[RED])
        st.plotly_chart(style_chart(fig, 360, False).update_xaxes(title="Minute of the match").update_yaxes(title="Goals"), config={"displayModeBar": False})
        late_share = buckets.loc[buckets["bucket"].isin(["76-90", "90+"]), "goals"].sum() / buckets["goals"].sum() * 100
        callout(f"<b>{late_share:.0f}%</b> of all goals come after minute 75.")

    with tab3:
        back = comebacks(g, matches[matches["league"] == league], 2)
        late = late_goals(g, matches[matches["league"] == league], 85)
        kpi_row([("Comebacks from 2+ goals down", f"{len(back):,}", "team won after being behind by 2 or more", TEAL),
                 ("Late equalisers", int((late["impact"] == "Late equaliser").sum()), "goals after minute 85", GOLD),
                 ("Late winners", int((late["impact"] == "Late winner").sum()), "goals after minute 85", RED)])
        st.markdown("**Biggest comebacks**")
        view = back.head(10).assign(season=back.head(10)["season"].map(season_label))
        st.dataframe(view[["season", "home_team", "home_goals_ft", "away_goals_ft", "away_team", "winner", "deficit"]].rename(
            columns={"home_goals_ft": "H", "away_goals_ft": "A", "deficit": "Was behind by"}), hide_index=True)

    with tab4:
        options = ["All seasons"] + sorted(g["season"].unique().tolist(), reverse=True)
        choice = st.selectbox("Season", options, format_func=lambda s: s if isinstance(s, str) else season_label(s))
        top = top_scorers(goals, league, None if choice == "All seasons" else choice)
        fig = go.Figure(go.Bar(x=top["goals"], y=top["player"], orientation="h", marker_color=GOLD, customdata=top["penalty_share_pct"],
                               hovertemplate="%{y}: %{x} goals<br>penalties: %{customdata:.0f}%<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style_chart(fig, 400, False), config={"displayModeBar": False})
        st.caption(f"Share of penalties among the top 10 goals: {top['penalties'].sum() / top['goals'].sum() * 100:.0f}%. Own goals are not counted.")
