"""Builds the insights PDF from the processed data. Every number in the text comes from the data.
Run: python -m src.make_report"""
import json
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.analysis import (all_final_tables, comebacks, goals_by_bucket, halftime_summary, late_goals, longest_unbeaten, luck_table,
                          season_summary, team_match_table, top_scorers)
from src.config import DOCS_DIR, PROCESSED_DIR

RED, NAVY, GOLD, BLUE, GREY = "#E4002B", "#0E162C", "#F5C518", "#4C8DFF", "#8A97B2"
styles = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10.5, leading=15, spaceAfter=6)
H1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=20, textColor=colors.HexColor(NAVY), spaceBefore=6, spaceAfter=8)
H2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=13.5, textColor=colors.HexColor(RED), spaceBefore=10, spaceAfter=4)
NOTE = ParagraphStyle("note", parent=BODY, fontSize=9, textColor=colors.HexColor("#555555"), leftIndent=8)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=14, bulletIndent=2, spaceAfter=3)


def label(season):
    return f"{season}/{str(season + 1)[-2:]}"


def read(name, dates=()):
    return pd.read_csv(PROCESSED_DIR / f"{name}.csv", parse_dates=list(dates))


def load():
    d = {"matches": read("matches", ["kickoff_utc"]), "goals": read("goals"), "history": read("elo_history", ["kickoff_utc"]),
         "pred": read("match_predictions", ["kickoff_utc"]), "sims": read("sim_results"), "backtest": read("backtest"),
         "calibration": read("calibration"), "checks": read("season_checks"), "valid": read("table_validation")}
    d["params"] = json.loads((PROCESSED_DIR / "model_params.json").read_text())
    d["quality"] = json.loads((PROCESSED_DIR / "quality_report.json").read_text())
    for column in ["has_result", "behind_closed_doors"]:
        d["matches"][column] = d["matches"][column].astype(bool)
    for column in ["is_penalty", "is_own_goal", "is_overtime"]:
        d["goals"][column] = d["goals"][column].astype(bool)
    d["tm"] = team_match_table(d["matches"])
    d["tables"] = all_final_tables(d["matches"])
    d["summary"] = season_summary(d["matches"])
    return d


# ---------- small helpers ----------
def fig_image(fig, width_cm=16):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    image = Image(buffer)
    image.drawWidth, image.drawHeight = width_cm * cm, width_cm * cm * image.imageHeight / image.imageWidth
    return image


def table(rows, widths=None, header=True):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CCCCCC")),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F6FB")]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    t.setStyle(TableStyle(style))
    return t


def bullets(items):
    return [Paragraph(text, BULLET, bulletText="•") for text in items]


def pct(x, digits=1):
    return f"{x:.{digits}f}%"


# ---------- charts ----------
def chart_home_rate(s):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(s["season_label"], s["home_win_pct"], marker="o", color=RED, label="Home win %")
    ax.plot(s["season_label"], s["away_win_pct"], marker="o", color=BLUE, label="Away win %")
    ax.plot(s["season_label"], s["draw_pct"], marker="o", color=GREY, label="Draw %")
    for season in [2019, 2020]:
        if season in s["season"].values:
            ax.axvspan(list(s["season"]).index(season) - 0.4, list(s["season"]).index(season) + 0.4, color=GOLD, alpha=0.3)
    ax.set_ylabel("% of matches")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.tick_params(axis="x", rotation=60)
    ax.spines[["top", "right"]].set_visible(False)
    return fig_image(fig)


def chart_buckets(buckets):
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(buckets["bucket"], buckets["goals"], color=RED)
    ax.set_xlabel("Minute of the match")
    ax.set_ylabel("Goals")
    ax.spines[["top", "right"]].set_visible(False)
    return fig_image(fig, 13)


def chart_elo(history, names, top_ids):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for team_id, colour in zip(top_ids, [RED, GOLD, BLUE, "#1FD1C0"]):
        part = history[history["team_id"] == team_id]
        ax.plot(part["kickoff_utc"], part["rating_after"], color=colour, lw=1.2, label=names[team_id])
    ax.axhline(1500, color=GREY, ls=":")
    ax.set_ylabel("Elo rating")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.spines[["top", "right"]].set_visible(False)
    return fig_image(fig)


def chart_calibration(cal):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], ls=":", color=GREY, label="Perfect")
    ax.scatter(cal["avg_predicted"], cal["actual_rate"], s=cal["n"].clip(upper=900) / 12 + 12, color=RED, label="Model")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("How often it really happened")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return fig_image(fig, 9)


def chart_brier(backtest):
    test = backtest[backtest["split"] == "test"]
    fig, ax = plt.subplots(figsize=(5.6, 3))
    ax.bar(test["model"].str.replace(" (historical rates)", "", regex=False), test["brier"], color=[GREY, RED, BLUE][:len(test)])
    ax.set_ylim(test["brier"].min() * 0.95, test["brier"].max() * 1.02)
    ax.set_ylabel("Brier score (lower is better)")
    ax.tick_params(axis="x", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return fig_image(fig, 11)


def chart_title_race(sims, names, season):
    part = sims[sims["season_start_year"] == season].assign(team=lambda f: f["team_id"].map(names))
    top = part[part["as_of_matchday"] == part["as_of_matchday"].max()].nlargest(5, "p_title")["team"]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for team in top:
        p = part[part["team"] == team]
        ax.plot(p["as_of_matchday"], p["p_title"] * 100, marker="o", ms=3, label=team)
    ax.set_xlabel("After matchday")
    ax.set_ylabel("Title chance %")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return fig_image(fig, 14)


# ---------- report ----------
def build_report(path=DOCS_DIR / "Bundesliga_Insights_Report.pdf"):
    d = load()
    m, g, s, params, q = d["matches"], d["goals"], d["summary"], d["params"], d["quality"]
    names = d["tm"].drop_duplicates("team_id").set_index("team_id")["team"]
    bl1 = m[(m["league"] == "bl1") & m["has_result"]]
    s1 = s[s["league"] == "bl1"].reset_index(drop=True)
    story = []

    # --- cover and summary
    story += [Paragraph("Bundesliga Match Intelligence", ParagraphStyle("t", parent=H1, fontSize=28, spaceBefore=60)),
              Paragraph("Elo ratings, season simulations and the truth about home advantage", H2),
              Paragraph("A data analyst report written in simple words", NOTE), Spacer(1, 18)]
    champions = d["tables"][(d["tables"]["league"] == "bl1") & (d["tables"]["rank"] == 1)]["team"].value_counts()
    first5, last5 = s1.head(5)["home_win_pct"].mean(), s1.tail(5)["home_win_pct"].mean()
    test = d["backtest"][d["backtest"]["split"] == "test"].set_index("model")
    base_b, elo_b = test.loc["Baseline (historical rates)", "brier"], test.loc["Elo model", "brier"]
    story += [Paragraph("Key findings in one page", H1)]
    story += bullets([
        f"We studied <b>{len(bl1):,}</b> finished Bundesliga matches and <b>{int(bl1['total_goals'].sum()):,}</b> goals from {s1['season'].min()} to {s1['season'].max() + 1}.",
        f"The home team wins <b>{pct((bl1['result'] == 'H').mean() * 100)}</b> of matches. The first five seasons had {pct(first5)} home wins, the last five had {pct(last5)}.",
        f"<b>{champions.index[0]}</b> won the most titles in this data ({champions.iloc[0]}).",
        f"Our Elo model has a Brier score of <b>{elo_b:.4f}</b> on test seasons (2019 onward). The naive guess has {base_b:.4f}. The model is {(1 - elo_b / base_b) * 100:.1f}% better.",
        f"A model that is better than guessing is still not magic: it picks the right winner in about <b>{test.loc['Elo model', 'accuracy'] * 100:.0f}%</b> of matches.",
        "The dashboard lets anyone explore tables, team strength, home advantage, predictions and title races."])
    story.append(PageBreak())

    # --- 1 project goal
    story += [Paragraph("1. What is this project about?", H1),
              Paragraph("Clubs, TV channels and fans ask the same questions every season: How strong is each team? How big is home advantage? "
                        "With ten matchdays left, who will be champion and who will go down? This project answers these questions with data.", BODY),
              Paragraph("We followed these steps:", BODY)]
    story += bullets(["Download match and goal data for the 1. and 2. Bundesliga from the free OpenLigaDB service.",
                      "Clean the data and check it against the official league tables.",
                      "Study patterns: home advantage, goals, comebacks, late drama and top scorers.",
                      "Build an Elo rating model that gives every team a strength number.",
                      "Test the model honestly on seasons it never saw.",
                      "Simulate the rest of a season 10,000 times to get title and relegation chances.",
                      "Show everything in an interactive Streamlit dashboard."])

    # --- 2 data
    story += [Paragraph("2. The data and how we collected it", H1),
              Paragraph(f"The API gives one file for each league and season. We saved <b>every answer as a raw file first</b>, so we never need to call the API again. "
                        f"We waited one second between calls to be polite to the volunteers who run the service. In total we have <b>{len(m):,}</b> matches "
                        f"and <b>{len(g):,}</b> clean goal rows from <b>{d['tm']['team_id'].nunique()}</b> clubs.", BODY)]
    checks = d["checks"]
    story.append(Paragraph(f"A season is complete only if it has 306 finished matches and every team has 34 games. <b>{int(checks['complete'].sum())} of {len(checks)}</b> league seasons pass this test.", BODY))
    bad = checks[~checks["complete"]]
    if len(bad):
        rows = [["League", "Season", "Matches", "Finished", "Min games", "Max games"]] + [[r.league.upper(), label(r.season), r.matches, r.finished, r.min_games, r.max_games] for r in bad.itertuples()]
        story += [Paragraph("These seasons did not pass, and we report them instead of hiding them:", BODY), table(rows), Spacer(1, 6)]

    # --- 3 cleaning
    story += [Paragraph("3. Cleaning the data", H1),
              Paragraph("Volunteers type the results, so the data has small problems. This is what we found and what we did.", BODY)]
    story += bullets([
        f"<b>Result types.</b> Each match has several results. We used the result type ID: 1 for half time and 2 for the final score. We never guessed.",
        f"<b>Missing half time scores:</b> {q['pct_missing_halftime']}% of finished matches. We kept these matches and left the half time cells empty.",
        f"<b>Missing attendance:</b> {q['pct_missing_attendance']}% of matches have no usable attendance, so we did not build conclusions on attendance.",
        f"<b>Placeholder goals:</b> {q['placeholder_rows_removed']} goal rows had a 0-0 score and no minute. They are not real goals, so we removed them.",
        f"<b>Goals against final score:</b> before cleaning {q['pct_matches_goal_mismatch_raw']}% of matches had a different number of goal rows than goals in the final score. After cleaning it is {q['pct_matches_goal_mismatch_clean']}%. "
        f"The main cause is goals that volunteers forgot to enter ({q['pct_matches_missing_goal_rows']}% of matches) and placeholder rows.",
        "<b>Kickoff time.</b> We use the UTC time. If it was missing we converted the local German time."])

    # --- 4 validation
    valid = d["valid"]
    wrong = valid[valid["points_diff"] != 0] if not valid.empty else valid
    story += [Paragraph("4. Checking against the official table", H1)]
    if wrong.empty:
        story.append(Paragraph("We rebuilt every table from matches only (3 points for a win, 1 for a draw) and compared it with the official table. Every team season matched.", BODY))
    else:
        story.append(Paragraph(f"We rebuilt every table from matches only and compared it with the official table. <b>{len(wrong)}</b> team seasons have a different number of points.", BODY))
        rows = [["League", "Season", "Team", "Official", "Ours", "Diff", "Likely reason"]]
        rows += [[r.league.upper(), label(r.season), r.team, int(r.official_points), int(r.computed_points), int(r.points_diff), Paragraph(r.likely_reason, NOTE)] for r in wrong.head(15).itertuples()]
        story += [table(rows, [1.4 * cm, 1.8 * cm, 3 * cm, 1.6 * cm, 1.4 * cm, 1.1 * cm, 6.5 * cm]),
                  Paragraph("Note for the student: the reasons are a first guess made by the code. Open the league history and confirm each one by hand (for example a points deduction).", NOTE)]
    story.append(PageBreak())

    # --- 5 findings
    story += [Paragraph("5. What we found", H1), Paragraph("Home advantage", H2)]
    low, high = s1.loc[s1["home_win_pct"].idxmin()], s1.loc[s1["home_win_pct"].idxmax()]
    story += [chart_home_rate(s1),
              Paragraph("Gold bands mark the seasons played partly or fully without fans (2019/20 and 2020/21).", NOTE),
              Paragraph(f"The home win rate was highest in <b>{label(int(high['season']))}</b> ({pct(high['home_win_pct'])}) and lowest in <b>{label(int(low['season']))}</b> ({pct(low['home_win_pct'])}). "
                        f"Compared with the first five seasons, the last five seasons are {'lower' if last5 < first5 else 'higher'} by {abs(first5 - last5):.1f} points.", BODY)]
    ghost, fans = bl1[bl1["behind_closed_doors"]], bl1[~bl1["behind_closed_doors"]]
    if len(ghost) > 50:
        gh, fh = (ghost["result"] == "H").mean() * 100, (fans["result"] == "H").mean() * 100
        story.append(Paragraph(f"In the <b>{len(ghost)}</b> matches played mostly without fans (May 2020 to June 2021), the home team won {pct(gh)} of the time. With fans it was {pct(fh)}. "
                               f"So the home win rate {'fell' if gh < fh else 'did not fall'} by {abs(fh - gh):.1f} points when stadiums were empty. "
                               "The window is approximate because some stadiums had a few fans in autumn 2020.", BODY))

    story += [Paragraph("Goals", H2)]
    buckets = goals_by_bucket(g[g["league"] == "bl1"])
    late_share = buckets.loc[buckets["bucket"].isin(["76-90", "90+"]), "goals"].sum() / buckets["goals"].sum() * 100
    gp = s1.loc[s1["goals_per_match"].idxmax()]
    story += [Paragraph(f"A Bundesliga match has on average <b>{bl1['total_goals'].mean():.2f}</b> goals. The most goals per match were scored in {label(int(gp['season']))} ({gp['goals_per_match']:.2f}). "
                        f"Goals are not spread evenly: <b>{late_share:.0f}%</b> of goals arrive after minute 75, when teams get tired and take risks.", BODY), chart_buckets(buckets)]

    ht, behind = halftime_summary(m)
    back = comebacks(g[g["league"] == "bl1"], m[m["league"] == "bl1"], 2)
    late = late_goals(g[g["league"] == "bl1"], m[m["league"] == "bl1"], 85)
    story += [Paragraph("Half time, comebacks and late drama", H2)]
    story += bullets([f"A team that leads at half time wins <b>{pct(ht['p_leader_wins'] * 100)}</b> of the time, draws {pct(ht['p_leader_draws'] * 100)} and loses {pct(ht['p_leader_loses'] * 100)}.",
                      f"<b>{len(back)}</b> times a team won after trailing by 2 or more goals." + (f" The biggest was {back.iloc[0]['winner']} after being {int(back.iloc[0]['deficit'])} goals behind." if len(back) else ""),
                      f"After minute 85 there were <b>{int((late['impact'] == 'Late equaliser').sum())}</b> late equalisers and <b>{int((late['impact'] == 'Late winner').sum())}</b> late winners."])

    story += [Paragraph("Scorers and streaks", H2)]
    top = top_scorers(g, "bl1", None, 5)
    streak = longest_unbeaten(d["tm"], "bl1").head(3)
    story.append(Paragraph("Top 5 scorers in the data (own goals not counted): " + "; ".join(f"{r.player} {int(r.goals)} ({r.penalty_share_pct:.0f}% penalties)" for r in top.itertuples()) + ".", BODY))
    story.append(Paragraph("Longest unbeaten runs: " + "; ".join(f"{r.team} {int(r.length)} matches" for r in streak.itertuples()) + ".", BODY))
    story.append(PageBreak())

    # --- 6 Elo
    story += [Paragraph("6. The Elo rating model", H1),
              Paragraph("Every team starts at 1500 points. After each match, the winner takes points from the loser. A surprise win moves more points than an expected win. "
                        "Big wins move more points than narrow wins. A home bonus is added to the home team before we compare the two teams.", BODY),
              Paragraph(f"We tested many settings on the training seasons (2010 to 2018) and kept the best: <b>K = {params['k']:.0f}</b> (how fast ratings move), "
                        f"<b>home bonus = {params['home_bonus']:.0f} rating points</b>, and a draw width of {params['draw_width']:.2f} that turns the rating gap into win, draw and loss chances.", BODY)]
    history = d["history"]
    top_rows = history[history["league"] == "bl1"].nlargest(5, "rating_after")
    story.append(Paragraph("Highest ratings ever reached: " + "; ".join(f"{names[r.team_id]} {r.rating_after:.0f} ({r.kickoff_utc.strftime('%b %Y')})" for r in top_rows.itertuples()) + ".", BODY))
    top_ids = list(history[history["league"] == "bl1"].groupby("team_id")["rating_after"].max().nlargest(4).index)
    story += [chart_elo(history, names, top_ids), Paragraph("No data leakage: a rating used for a match only uses matches played before kickoff. A pytest checks this.", NOTE)]

    # --- 7 backtest
    story += [Paragraph("7. Is the model any good?", H1),
              Paragraph("We never tuned the model on 2019 to 2025. We only measured it there. The Brier score is the average squared error of the three probabilities. Lower is better.", BODY)]
    rows = [["Model", "Brier", "Log loss", "Accuracy"]] + [[i, f"{r['brier']:.4f}", f"{r['log_loss']:.4f}", pct(r["accuracy"] * 100)] for i, r in test.iterrows()]
    story += [table(rows, [6 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm]), Spacer(1, 8)]
    story += [Table([[chart_brier(d["backtest"]), chart_calibration(d["calibration"])]], hAlign="LEFT"),
              Paragraph("Right chart: when the model says 60%, it should happen about 60% of the time. Dots near the dotted line mean honest probabilities.", NOTE)]
    pred = d["pred"]
    latest_season = int(pred.loc[pred["has_result"], "season"].max())
    luck = luck_table(pred[pred["has_result"]], latest_season)
    story += [Paragraph(f"<b>Lucky and unlucky teams in {label(latest_season)}.</b> Luckiest: {luck.iloc[0]['team']} ({luck.iloc[0]['luck']:+.1f} points). "
                        f"Unluckiest: {luck.iloc[-1]['team']} ({luck.iloc[-1]['luck']:+.1f} points). This compares real points with the points the model expected.", BODY),
              PageBreak()]

    # --- 8 simulation
    sims = d["sims"]
    story += [Paragraph("8. Season simulations", H1),
              Paragraph(f"After each matchday we played the rest of the season <b>{int(params['n_sims']):,} times</b>. In every run each match gets random goals from a Poisson model whose averages come from the Elo ratings. "
                        "Counting the final tables gives each team a chance to win the title, finish in the top 4 or go down (bottom 3).", BODY)]
    rows = [["After matchday", "Seasons tested", "Favourite became champion"]]
    for day in [10, 20, 28]:
        hits, total = 0, 0
        for season, part in sims[sims["as_of_matchday"] == day].groupby("season_start_year"):
            champion = d["tables"][(d["tables"]["league"] == "bl1") & (d["tables"]["season"] == season) & (d["tables"]["rank"] == 1)]
            if champion.empty:
                continue
            favourite = names[part.loc[part["p_title"].idxmax(), "team_id"]]
            hits += int(favourite == champion["team"].iloc[0])
            total += 1
        if total:
            rows.append([day, total, f"{hits} of {total} ({hits / total * 100:.0f}%)"])
    if len(rows) > 1:
        story += [Paragraph("How often was the team with the highest title chance the real champion?", BODY), table(rows, [4 * cm, 4 * cm, 6 * cm]), Spacer(1, 6)]
    story.append(chart_title_race(sims, names, int(sims["season_start_year"].max())))
    story.append(Paragraph(f"Example: title chances during {label(int(sims['season_start_year'].max()))}.", NOTE))

    # --- 9 recommendations
    story += [Paragraph("9. What a decision maker can do with this", H1)]
    story += bullets([
        f"<b>Broadcasters:</b> the model shows that the last 10 matchdays decide titles and relegation. Put matches between teams with a high title or relegation chance in the best time slots.",
        f"<b>Clubs:</b> do not judge a team only by points. The luck table shows teams that earned more or fewer points than expected. Unlucky teams often recover, so avoid panic decisions.",
        f"<b>Home advantage planning:</b> the home win rate is {pct((bl1['result'] == 'H').mean() * 100)} on average. Clubs should still treat home matches as the main source of points.",
        f"<b>Media and fans:</b> publish probabilities, not simple picks. Saying that even a good model calls about {test.loc['Elo model', 'accuracy'] * 100:.0f}% of winners right keeps expectations honest.",
        "<b>Monitoring:</b> track the Brier score after every season. If it moves up, refit K and the home bonus."])

    # --- 10 limits
    story += [Paragraph("10. Assumptions, limits and possible bias", H1)]
    story += bullets([
        "The model only sees results. It cannot see injuries, transfers, new coaches or red cards.",
        "A team entering the league starts at the league average, even when it was very strong in the 2. Bundesliga.",
        "The model never favours a draw, so it is weak at predicting draws.",
        "Goals follow a Poisson model. Real matches have more extreme scores and more 0-0 draws than Poisson gives.",
        "Big clubs gain a lot from heavy wins because of the goal margin multiplier. This can make top ratings look higher than top clubs really are.",
        "Volunteer data can have errors. We reported incomplete seasons and point differences instead of hiding them.",
        "The no-fans window is approximate, so the home advantage drop is an estimate, not a proof of cause."])
    story += [Paragraph("Deployment notes", H2)]
    story += bullets(["Keep the processed files small (under 25 MB) so GitHub and Streamlit Cloud can host the app. The app reads CSV files only and never calls the API.",
                      "Refresh once a week in season: run python -m src.fetch_data --refresh-latest then python -m src.pipeline --skip-fetch.",
                      "Next level: store data in PostgreSQL, schedule the run with Prefect and add data quality checks that stop the load if a rule fails."])

    # --- 11 glossary
    story += [Paragraph("11. Simple glossary", H1),
              table([["Word", "Meaning"], ["Elo rating", "A strength number. Higher means stronger."], ["Brier score", "Average squared error of probabilities. Lower is better."],
                     ["Calibration", "Do 60% predictions come true about 60% of the time?"], ["Monte Carlo", "Playing the future many times with random numbers."],
                     ["Poisson", "A way to model how many goals a team scores."], ["Data leakage", "Using future information by mistake. We avoid it."]], [4 * cm, 12 * cm])]

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title="Bundesliga Match Intelligence - Insights Report").build(story)
    return path


if __name__ == "__main__":
    print("Report saved:", build_report())
