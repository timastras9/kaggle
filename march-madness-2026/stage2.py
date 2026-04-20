"""
March Machine Learning Mania 2026 — Stage 2 Prediction Model
=============================================================
Enhanced model for 2026 tournament predictions only.
Metric: MSE (Brier score). Submission deadline: March 19, 2026.

Improvements over Stage 1:
  - Recency-weighted training (recent seasons count more)
  - More Massey ordinal systems for richer rankings
  - Conference strength features
  - Coach tournament experience features
  - Historical seed-vs-seed priors (Bayesian blend)
  - Optimized ensemble weights via meta-learner

Usage:
    python stage2.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, log_loss
import xgboost as xgb

DATA = Path("/Users/tim/kaggle/march-madness-2026")

# Use more Massey systems for richer signal
SEED_SYSTEMS = ["POM", "SAG", "MOR", "DOL", "KPK", "COL", "MAS", "WOL", "RTH", "WLK", "AP", "USA"]
TRAIN_SEASONS = range(2003, 2026)
WOMEN_DETAIL_START = 2010
PREDICT_SEASON = 2026
CV_SEASONS = [2021, 2022, 2023, 2024, 2025]
CLIP_LOW, CLIP_HIGH = 0.02, 0.98

# ============================================================================
# STEP 1: Data Loading & Seed Parsing
# ============================================================================
print("=" * 70)
print("STAGE 2 — STEP 1: Loading data & parsing seeds")
print("=" * 70)


def parse_seed(seed_str):
    return int(seed_str[1:3])


def parse_seed_region(seed_str):
    return seed_str[0]


def load_data():
    d = {}
    d["m_teams"] = pd.read_csv(DATA / "MTeams.csv")
    d["w_teams"] = pd.read_csv(DATA / "WTeams.csv")

    d["m_seeds"] = pd.read_csv(DATA / "MNCAATourneySeeds.csv")
    d["w_seeds"] = pd.read_csv(DATA / "WNCAATourneySeeds.csv")
    d["m_seeds"]["SeedNum"] = d["m_seeds"]["Seed"].apply(parse_seed)
    d["w_seeds"]["SeedNum"] = d["w_seeds"]["Seed"].apply(parse_seed)
    d["m_seeds"]["Region"] = d["m_seeds"]["Seed"].apply(parse_seed_region)
    d["w_seeds"]["Region"] = d["w_seeds"]["Seed"].apply(parse_seed_region)

    d["m_reg"] = pd.read_csv(DATA / "MRegularSeasonDetailedResults.csv")
    d["w_reg"] = pd.read_csv(DATA / "WRegularSeasonDetailedResults.csv")
    d["m_reg_compact"] = pd.read_csv(DATA / "MRegularSeasonCompactResults.csv")
    d["w_reg_compact"] = pd.read_csv(DATA / "WRegularSeasonCompactResults.csv")

    d["m_tourney"] = pd.read_csv(DATA / "MNCAATourneyCompactResults.csv")
    d["w_tourney"] = pd.read_csv(DATA / "WNCAATourneyCompactResults.csv")
    d["m_tourney_detail"] = pd.read_csv(DATA / "MNCAATourneyDetailedResults.csv")
    d["w_tourney_detail"] = pd.read_csv(DATA / "WNCAATourneyDetailedResults.csv")

    # Conferences
    d["m_conf"] = pd.read_csv(DATA / "MTeamConferences.csv")
    d["w_conf"] = pd.read_csv(DATA / "WTeamConferences.csv")

    # Coaches
    d["m_coaches"] = pd.read_csv(DATA / "MTeamCoaches.csv")

    print("  Loading Massey ordinals (121MB)...")
    d["massey"] = pd.read_csv(
        DATA / "MMasseyOrdinals.csv",
        dtype={
            "Season": np.int16,
            "RankingDayNum": np.int16,
            "SystemName": "category",
            "TeamID": np.int16,
            "OrdinalRank": np.int16,
        },
    )
    return d


data = load_data()
print(f"  Men's seeds: {len(data['m_seeds'])} entries")
print(f"  Women's seeds: {len(data['w_seeds'])} entries")


# ============================================================================
# STEP 2: Regular Season Feature Engineering
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2: Regular season feature engineering")
print("=" * 70)


def compute_team_season_features(df_detailed, df_compact):
    """
    Compute per-team, per-season features from regular season data.
    Only uses games with DayNum < 134 (pre-tournament).
    """
    df = df_detailed[df_detailed["DayNum"] < 134].copy()
    df_c = df_compact[df_compact["DayNum"] < 134].copy()

    all_features = []

    for season in df["Season"].unique():
        s_df = df[df["Season"] == season]
        s_compact = df_c[df_c["Season"] == season]

        team_wins = s_compact.groupby("WTeamID").size()
        team_losses = s_compact.groupby("LTeamID").size()
        all_team_ids = set(s_compact["WTeamID"]) | set(s_compact["LTeamID"])
        win_pct_map = {}
        for tid in all_team_ids:
            w = team_wins.get(tid, 0)
            l = team_losses.get(tid, 0)
            win_pct_map[tid] = w / (w + l) if (w + l) > 0 else 0.5

        teams_in_season = set(s_df["WTeamID"]) | set(s_df["LTeamID"])

        for tid in teams_in_season:
            w_games = s_df[s_df["WTeamID"] == tid]
            l_games = s_df[s_df["LTeamID"] == tid]

            n_wins = len(w_games)
            n_losses = len(l_games)
            n_games = n_wins + n_losses
            if n_games == 0:
                continue

            pts_for = np.concatenate([w_games["WScore"].values, l_games["LScore"].values])
            pts_against = np.concatenate([w_games["LScore"].values, l_games["WScore"].values])
            margins = pts_for - pts_against

            # Winner stats when team won
            w_fga = w_games["WFGA"].values
            w_or = w_games["WOR"].values
            w_to = w_games["WTO"].values
            w_fta = w_games["WFTA"].values
            w_fgm = w_games["WFGM"].values
            w_fgm3 = w_games["WFGM3"].values
            w_fga3 = w_games["WFGA3"].values
            w_ftm = w_games["WFTM"].values
            w_ast = w_games["WAst"].values
            w_dr = w_games["WDR"].values
            w_stl = w_games["WStl"].values
            w_blk = w_games["WBlk"].values
            w_pf = w_games["WPF"].values

            # Opponent stats when team won
            w_ofga = w_games["LFGA"].values
            w_oor = w_games["LOR"].values
            w_oto = w_games["LTO"].values
            w_ofta = w_games["LFTA"].values
            w_ofgm = w_games["LFGM"].values
            w_ofgm3 = w_games["LFGM3"].values
            w_ofga3 = w_games["LFGA3"].values
            w_oftm = w_games["LFTM"].values
            w_odr = w_games["LDR"].values

            # Loser stats when team lost
            l_fga_ = l_games["LFGA"].values
            l_or_ = l_games["LOR"].values
            l_to_ = l_games["LTO"].values
            l_fta_ = l_games["LFTA"].values
            l_fgm_ = l_games["LFGM"].values
            l_fgm3_ = l_games["LFGM3"].values
            l_fga3_ = l_games["LFGA3"].values
            l_ftm_ = l_games["LFTM"].values
            l_ast_ = l_games["LAst"].values
            l_dr_ = l_games["LDR"].values
            l_stl_ = l_games["LStl"].values
            l_blk_ = l_games["LBlk"].values
            l_pf_ = l_games["LPF"].values

            # Opponent stats when team lost
            l_ofga = l_games["WFGA"].values
            l_oor = l_games["WOR"].values
            l_oto = l_games["WTO"].values
            l_ofta = l_games["WFTA"].values
            l_ofgm = l_games["WFGM"].values
            l_ofgm3 = l_games["WFGM3"].values
            l_ofga3 = l_games["WFGA3"].values
            l_oftm = l_games["WFTM"].values
            l_odr = l_games["WDR"].values

            # Concatenate
            t_fga = np.concatenate([w_fga, l_fga_])
            t_or = np.concatenate([w_or, l_or_])
            t_to = np.concatenate([w_to, l_to_])
            t_fta = np.concatenate([w_fta, l_fta_])
            t_fgm = np.concatenate([w_fgm, l_fgm_])
            t_fgm3 = np.concatenate([w_fgm3, l_fgm3_])
            t_fga3 = np.concatenate([w_fga3, l_fga3_])
            t_ftm = np.concatenate([w_ftm, l_ftm_])
            t_ast = np.concatenate([w_ast, l_ast_])
            t_dr = np.concatenate([w_dr, l_dr_])
            t_stl = np.concatenate([w_stl, l_stl_])
            t_blk = np.concatenate([w_blk, l_blk_])
            t_pf = np.concatenate([w_pf, l_pf_])

            o_fga = np.concatenate([w_ofga, l_ofga])
            o_or = np.concatenate([w_oor, l_oor])
            o_to = np.concatenate([w_oto, l_oto])
            o_fta = np.concatenate([w_ofta, l_ofta])
            o_fgm = np.concatenate([w_ofgm, l_ofgm])
            o_fgm3 = np.concatenate([w_ofgm3, l_ofgm3])
            o_ofga3 = np.concatenate([w_ofga3, l_ofga3])
            o_ftm = np.concatenate([w_oftm, l_oftm])
            o_dr = np.concatenate([w_odr, l_odr])

            t_poss = t_fga - t_or + t_to + 0.475 * t_fta
            o_poss = o_fga - o_or + o_to + 0.475 * o_fta

            avg_t_poss = t_poss.mean()
            avg_o_poss = o_poss.mean()

            off_eff = (pts_for.sum() / t_poss.sum()) * 100 if t_poss.sum() > 0 else 100
            def_eff = (pts_against.sum() / o_poss.sum()) * 100 if o_poss.sum() > 0 else 100
            net_eff = off_eff - def_eff

            fg_pct = t_fgm.sum() / t_fga.sum() if t_fga.sum() > 0 else 0
            fg3_pct = t_fgm3.sum() / t_fga3.sum() if t_fga3.sum() > 0 else 0
            ft_pct = t_ftm.sum() / t_fta.sum() if t_fta.sum() > 0 else 0
            efg_pct = (t_fgm.sum() + 0.5 * t_fgm3.sum()) / t_fga.sum() if t_fga.sum() > 0 else 0
            ts_pct = pts_for.sum() / (2 * (t_fga.sum() + 0.44 * t_fta.sum())) if t_fga.sum() > 0 else 0

            opp_fg_pct = o_fgm.sum() / o_fga.sum() if o_fga.sum() > 0 else 0
            opp_fg3_pct = o_fgm3.sum() / o_ofga3.sum() if o_ofga3.sum() > 0 else 0
            opp_efg_pct = (o_fgm.sum() + 0.5 * o_fgm3.sum()) / o_fga.sum() if o_fga.sum() > 0 else 0

            ast_to_ratio = t_ast.sum() / t_to.sum() if t_to.sum() > 0 else 1.0
            total_reb_chances = t_or.sum() + o_dr.sum()
            or_pct = t_or.sum() / total_reb_chances if total_reb_chances > 0 else 0
            total_dreb_chances = t_dr.sum() + o_or.sum()
            dr_pct = t_dr.sum() / total_dreb_chances if total_dreb_chances > 0 else 0
            stl_rate = t_stl.sum() / o_poss.sum() if o_poss.sum() > 0 else 0
            blk_rate = t_blk.sum() / o_fga.sum() if o_fga.sum() > 0 else 0
            fta_rate = t_fta.sum() / t_fga.sum() if t_fga.sum() > 0 else 0

            # Turnover rate (turnovers per 100 possessions)
            to_rate = (t_to.sum() / t_poss.sum()) * 100 if t_poss.sum() > 0 else 15
            opp_to_rate = (o_to.sum() / o_poss.sum()) * 100 if o_poss.sum() > 0 else 15

            # Personal fouls per game
            pf_per_game = t_pf.sum() / n_games

            # 3-point attempt rate
            fg3a_rate = t_fga3.sum() / t_fga.sum() if t_fga.sum() > 0 else 0.3

            win_pct = n_wins / n_games
            avg_margin = margins.mean()
            score_std = pts_for.std() if len(pts_for) > 1 else 0
            close_games = np.abs(margins) <= 5
            close_wins = (margins[close_games] > 0).sum() if close_games.sum() > 0 else 0
            close_game_win_pct = close_wins / close_games.sum() if close_games.sum() > 0 else 0.5

            # Pythagorean win expectation (better predictor than raw win pct)
            pts_for_sq = (pts_for ** 2).sum()
            pts_against_sq = (pts_against ** 2).sum()
            pyth_win_pct = pts_for_sq / (pts_for_sq + pts_against_sq) if (pts_for_sq + pts_against_sq) > 0 else 0.5

            # SOS
            opp_ids_w = w_games["LTeamID"].values
            opp_ids_l = l_games["WTeamID"].values
            opp_ids = np.concatenate([opp_ids_w, opp_ids_l])
            sos = np.mean([win_pct_map.get(oid, 0.5) for oid in opp_ids]) if len(opp_ids) > 0 else 0.5

            # Adjusted win pct (win pct * SOS)
            adj_win_pct = win_pct * sos / 0.5 if sos > 0 else win_pct

            tempo = (avg_t_poss + avg_o_poss) / 2

            # === Momentum features (last 10 and last 5) ===
            game_records = []
            for _, g in w_games.iterrows():
                g_poss = g["WFGA"] - g["WOR"] + g["WTO"] + 0.475 * g["WFTA"]
                g_oposs = g["LFGA"] - g["LOR"] + g["LTO"] + 0.475 * g["LFTA"]
                g_oeff = (g["WScore"] / g_poss * 100) if g_poss > 0 else 100
                g_deff = (g["LScore"] / g_oposs * 100) if g_oposs > 0 else 100
                game_records.append((g["DayNum"], 1, g["WScore"] - g["LScore"], g_oeff - g_deff))
            for _, g in l_games.iterrows():
                g_poss = g["LFGA"] - g["LOR"] + g["LTO"] + 0.475 * g["LFTA"]
                g_oposs = g["WFGA"] - g["WOR"] + g["WTO"] + 0.475 * g["WFTA"]
                g_oeff = (g["LScore"] / g_poss * 100) if g_poss > 0 else 100
                g_deff = (g["WScore"] / g_oposs * 100) if g_oposs > 0 else 100
                game_records.append((g["DayNum"], 0, g["LScore"] - g["WScore"], g_oeff - g_deff))

            game_records.sort(key=lambda x: x[0])
            last10 = game_records[-10:] if len(game_records) >= 10 else game_records
            last5 = game_records[-5:] if len(game_records) >= 5 else game_records

            last10_win_pct = np.mean([r[1] for r in last10]) if last10 else win_pct
            last10_avg_margin = np.mean([r[2] for r in last10]) if last10 else avg_margin
            last10_net_eff = np.mean([r[3] for r in last10]) if last10 else net_eff
            last5_win_pct = np.mean([r[1] for r in last5]) if last5 else win_pct
            last5_avg_margin = np.mean([r[2] for r in last5]) if last5 else avg_margin

            # Win streak (count consecutive wins at end of season)
            win_streak = 0
            for r in reversed(game_records):
                if r[1] == 1:
                    win_streak += 1
                else:
                    break

            # Away/neutral win pct (tournament proxy)
            w_locs = w_games["WLoc"].values if "WLoc" in w_games.columns else np.array([])
            away_neutral_wins = sum(1 for loc in w_locs if loc in ("A", "N"))
            l_locs = l_games["WLoc"].values if "WLoc" in l_games.columns else np.array([])
            away_neutral_losses = sum(1 for loc in l_locs if loc in ("H", "N"))
            an_total = away_neutral_wins + away_neutral_losses
            away_neutral_win_pct = away_neutral_wins / an_total if an_total > 0 else win_pct

            feat = {
                "Season": season,
                "TeamID": tid,
                "WinPct": win_pct,
                "PythWinPct": pyth_win_pct,
                "AdjWinPct": adj_win_pct,
                "AvgMargin": avg_margin,
                "ScoreStd": score_std,
                "CloseGameWinPct": close_game_win_pct,
                "OffEff": off_eff,
                "DefEff": def_eff,
                "NetEff": net_eff,
                "Tempo": tempo,
                "FGPct": fg_pct,
                "FG3Pct": fg3_pct,
                "FTPct": ft_pct,
                "eFGPct": efg_pct,
                "TSPct": ts_pct,
                "OppFGPct": opp_fg_pct,
                "OppFG3Pct": opp_fg3_pct,
                "OppeFGPct": opp_efg_pct,
                "AstTORatio": ast_to_ratio,
                "TORateDiff": opp_to_rate - to_rate,  # positive = force more TO than commit
                "ORPct": or_pct,
                "DRPct": dr_pct,
                "StlRate": stl_rate,
                "BlkRate": blk_rate,
                "FTARate": fta_rate,
                "FG3ARate": fg3a_rate,
                "PFPerGame": pf_per_game,
                "SOS": sos,
                "NGames": n_games,
                "Last10WinPct": last10_win_pct,
                "Last10AvgMargin": last10_avg_margin,
                "Last10NetEff": last10_net_eff,
                "Last5WinPct": last5_win_pct,
                "Last5AvgMargin": last5_avg_margin,
                "WinStreak": win_streak,
                "AwayNeutralWinPct": away_neutral_win_pct,
            }
            all_features.append(feat)

    return pd.DataFrame(all_features)


print("  Computing men's team features...")
m_features = compute_team_season_features(data["m_reg"], data["m_reg_compact"])
print(f"    {len(m_features)} team-season records")

print("  Computing women's team features...")
w_features = compute_team_season_features(data["w_reg"], data["w_reg_compact"])
print(f"    {len(w_features)} team-season records")


# ============================================================================
# STEP 2.5: Elo Rating System
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2.5: Computing Elo ratings")
print("=" * 70)


def compute_elo_ratings(compact_df):
    elo = {}
    season_elos = []

    seasons = sorted(compact_df["Season"].unique())
    for season in seasons:
        for tid in list(elo.keys()):
            elo[tid] = 0.65 * elo[tid] + 0.35 * 1500

        s_df = compact_df[compact_df["Season"] == season].sort_values("DayNum")

        for _, game in s_df.iterrows():
            w_id = game["WTeamID"]
            l_id = game["LTeamID"]
            day = game["DayNum"]

            if w_id not in elo:
                elo[w_id] = 1500.0
            if l_id not in elo:
                elo[l_id] = 1500.0

            if day >= 134:
                continue

            w_loc = game.get("WLoc", "N")
            if w_loc == "H":
                hca = 80.0
            elif w_loc == "A":
                hca = -80.0
            else:
                hca = 0.0

            elo_diff = elo[w_id] + hca - elo[l_id]
            expected_w = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))

            margin = abs(game["WScore"] - game["LScore"])
            mult = ((margin + 2.5) ** 0.8) / (6.0 + 0.006 * abs(elo_diff))

            K = 40.0
            update = K * mult * (1.0 - expected_w)
            elo[w_id] += update
            elo[l_id] -= update

        teams_in_season = set(s_df["WTeamID"]) | set(s_df["LTeamID"])
        for tid in teams_in_season:
            if tid in elo:
                season_elos.append({"Season": season, "TeamID": tid, "Elo": elo[tid]})

    return pd.DataFrame(season_elos)


m_elo = compute_elo_ratings(data["m_reg_compact"])
w_elo = compute_elo_ratings(data["w_reg_compact"])
print(f"  Men's Elo: {len(m_elo)} team-seasons")
print(f"  Women's Elo: {len(w_elo)} team-seasons")

m_features = m_features.merge(m_elo, on=["Season", "TeamID"], how="left")
m_features["Elo"] = m_features["Elo"].fillna(1500.0)
w_features = w_features.merge(w_elo, on=["Season", "TeamID"], how="left")
w_features["Elo"] = w_features["Elo"].fillna(1500.0)


# ============================================================================
# STEP 2.6: Conference Strength Features
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2.6: Conference strength features")
print("=" * 70)


def add_conference_strength(features_df, conf_df, elo_df):
    """Add conference average Elo and conference tournament experience."""
    # Merge conference info
    features_df = features_df.merge(
        conf_df[["Season", "TeamID", "ConfAbbrev"]],
        on=["Season", "TeamID"],
        how="left",
    )

    # Conference average Elo
    merged = features_df.merge(elo_df, on=["Season", "TeamID"], how="left", suffixes=("", "_elo2"))
    if "Elo_elo2" in merged.columns:
        merged.drop(columns=["Elo_elo2"], inplace=True)

    conf_avg_elo = features_df.groupby(["Season", "ConfAbbrev"])["Elo"].mean().reset_index()
    conf_avg_elo.columns = ["Season", "ConfAbbrev", "ConfAvgElo"]

    conf_avg_winpct = features_df.groupby(["Season", "ConfAbbrev"])["WinPct"].mean().reset_index()
    conf_avg_winpct.columns = ["Season", "ConfAbbrev", "ConfAvgWinPct"]

    features_df = features_df.merge(conf_avg_elo, on=["Season", "ConfAbbrev"], how="left")
    features_df = features_df.merge(conf_avg_winpct, on=["Season", "ConfAbbrev"], how="left")

    features_df["ConfAvgElo"] = features_df["ConfAvgElo"].fillna(1500.0)
    features_df["ConfAvgWinPct"] = features_df["ConfAvgWinPct"].fillna(0.5)
    features_df["EloAboveConf"] = features_df["Elo"] - features_df["ConfAvgElo"]

    return features_df


m_features = add_conference_strength(m_features, data["m_conf"], m_elo)
w_features = add_conference_strength(w_features, data["w_conf"], w_elo)
print(f"  Men's features: {len(m_features.columns)} columns")
print(f"  Women's features: {len(w_features.columns)} columns")


# ============================================================================
# STEP 2.7: Coach Tournament Experience (Men only)
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2.7: Coach tournament experience")
print("=" * 70)


def add_coach_features(features_df, coaches_df, tourney_df):
    """Add coach tournament experience: # of prior tournament appearances."""
    # Get coach for each team-season (last coach entry for that season)
    coaches = coaches_df.copy()
    coaches["LastDayNum"] = coaches["LastDayNum"].replace("154", 154).astype(int)
    coach_season = coaches.sort_values("LastDayNum").groupby(["Season", "TeamID"]).last().reset_index()
    coach_season = coach_season[["Season", "TeamID", "CoachName"]]

    # Count prior tournament appearances per coach
    tourney_teams = set()
    for _, g in tourney_df.iterrows():
        tourney_teams.add((g["Season"], g["WTeamID"]))
        tourney_teams.add((g["Season"], g["LTeamID"]))

    coach_tourney_count = {}
    for season in sorted(coaches["Season"].unique()):
        season_coaches = coach_season[coach_season["Season"] == season]
        for _, row in season_coaches.iterrows():
            coach = row["CoachName"]
            tid = row["TeamID"]
            # Count past tournament appearances for this coach
            if coach not in coach_tourney_count:
                coach_tourney_count[coach] = 0
            # Record current count before updating
            features_df.loc[
                (features_df["Season"] == season) & (features_df["TeamID"] == tid),
                "CoachTourneyExp"
            ] = coach_tourney_count[coach]

            # Update count if this team made tournament this season
            if (season, tid) in tourney_teams:
                coach_tourney_count[coach] = coach_tourney_count.get(coach, 0) + 1

    features_df["CoachTourneyExp"] = features_df["CoachTourneyExp"].fillna(0)
    return features_df


m_features = add_coach_features(m_features, data["m_coaches"], data["m_tourney"])
print(f"  Coach features added. Men's columns: {len(m_features.columns)}")


# ============================================================================
# STEP 3: Massey Ordinals Features (Men Only)
# ============================================================================
print("\n" + "=" * 70)
print("STEP 3: Massey ordinals features (men only)")
print("=" * 70)


def compute_massey_features(massey_df, systems=SEED_SYSTEMS):
    # Filter to pre-tournament and target systems (use available ones)
    available_systems = set(massey_df["SystemName"].cat.categories)
    valid_systems = [s for s in systems if s in available_systems]
    print(f"    Using {len(valid_systems)} ranking systems: {valid_systems}")

    mask = (massey_df["RankingDayNum"] <= 133) & (massey_df["SystemName"].isin(valid_systems))
    mf = massey_df[mask].copy()

    idx = mf.groupby(["Season", "TeamID", "SystemName"], observed=True)["RankingDayNum"].idxmax()
    latest = mf.loc[idx, ["Season", "TeamID", "SystemName", "OrdinalRank"]]

    pivot = latest.pivot_table(
        index=["Season", "TeamID"],
        columns="SystemName",
        values="OrdinalRank",
        aggfunc="first",
    )
    pivot.columns = [f"Rank_{c}" for c in pivot.columns]
    pivot = pivot.reset_index()

    rank_cols = [c for c in pivot.columns if c.startswith("Rank_")]
    pivot["RankAvg"] = pivot[rank_cols].mean(axis=1)
    pivot["RankMedian"] = pivot[rank_cols].median(axis=1)
    pivot["RankMin"] = pivot[rank_cols].min(axis=1)
    pivot["RankMax"] = pivot[rank_cols].max(axis=1)
    pivot["RankStd"] = pivot[rank_cols].std(axis=1).fillna(0)
    # Consensus rank: how many systems rank this team top-25
    for col in rank_cols:
        pivot[f"{col}_top25"] = (pivot[col] <= 25).astype(int)
    top25_cols = [c for c in pivot.columns if c.endswith("_top25")]
    pivot["Top25Count"] = pivot[top25_cols].sum(axis=1)
    pivot.drop(columns=top25_cols, inplace=True)

    return pivot


massey_features = compute_massey_features(data["massey"])
print(f"  {len(massey_features)} team-season records with ranking features")

m_features = m_features.merge(massey_features, on=["Season", "TeamID"], how="left")
rank_cols = [c for c in m_features.columns if "Rank" in c or "Top25" in c]
m_features[rank_cols] = m_features[rank_cols].fillna(350)


# ============================================================================
# STEP 3.5: Historical Seed vs Seed Win Rates
# ============================================================================
print("\n" + "=" * 70)
print("STEP 3.5: Historical seed-vs-seed matchup priors")
print("=" * 70)


def compute_seed_matchup_priors(tourney_df, seeds_df):
    """Compute historical P(better seed wins) for each seed matchup."""
    merged = tourney_df.merge(
        seeds_df[["Season", "TeamID", "SeedNum"]],
        left_on=["Season", "WTeamID"],
        right_on=["Season", "TeamID"],
        how="left",
    ).rename(columns={"SeedNum": "WSeed"})
    merged = merged.merge(
        seeds_df[["Season", "TeamID", "SeedNum"]],
        left_on=["Season", "LTeamID"],
        right_on=["Season", "TeamID"],
        how="left",
        suffixes=("", "_L"),
    ).rename(columns={"SeedNum": "LSeed"})

    # Orient: lower seed number = better seed = team1
    records = []
    for _, g in merged.iterrows():
        if pd.isna(g["WSeed"]) or pd.isna(g["LSeed"]):
            continue
        ws, ls = int(g["WSeed"]), int(g["LSeed"])
        if ws <= ls:
            s1, s2, won = ws, ls, 1
        else:
            s1, s2, won = ls, ws, 0
        records.append((s1, s2, won))

    prior_map = {}
    from collections import defaultdict
    counts = defaultdict(lambda: [0, 0])  # [wins, total]
    for s1, s2, won in records:
        counts[(s1, s2)][0] += won
        counts[(s1, s2)][1] += 1

    for (s1, s2), (wins, total) in counts.items():
        prior_map[(s1, s2)] = wins / total if total >= 5 else 0.5 + 0.03 * (s2 - s1)

    return prior_map


m_seed_priors = compute_seed_matchup_priors(data["m_tourney"], data["m_seeds"])
w_seed_priors = compute_seed_matchup_priors(data["w_tourney"], data["w_seeds"])
print(f"  Men's seed matchup priors: {len(m_seed_priors)} pairings")
print(f"  Women's seed matchup priors: {len(w_seed_priors)} pairings")


# ============================================================================
# STEP 4: Matchup Feature Construction
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4: Matchup feature construction")
print("=" * 70)


def get_seed_map(seeds_df):
    return seeds_df.set_index(["Season", "TeamID"])["SeedNum"].to_dict()


m_seed_map = get_seed_map(data["m_seeds"])
w_seed_map = get_seed_map(data["w_seeds"])

SHARED_FEAT_COLS = [
    "WinPct", "PythWinPct", "AdjWinPct", "AvgMargin", "ScoreStd", "CloseGameWinPct",
    "OffEff", "DefEff", "NetEff", "Tempo",
    "FGPct", "FG3Pct", "FTPct", "eFGPct", "TSPct",
    "OppFGPct", "OppFG3Pct", "OppeFGPct",
    "AstTORatio", "TORateDiff", "ORPct", "DRPct", "StlRate", "BlkRate",
    "FTARate", "FG3ARate", "PFPerGame",
    "SOS", "Elo", "ConfAvgElo", "EloAboveConf",
    "Last10WinPct", "Last10AvgMargin", "Last10NetEff",
    "Last5WinPct", "Last5AvgMargin",
    "WinStreak", "AwayNeutralWinPct",
]

MEN_EXTRA_COLS = ["CoachTourneyExp"]
MEN_RANK_COLS = [c for c in m_features.columns if "Rank" in c or "Top25" in c]

# Raw features to include for both teams (not just diff)
KEY_RAW_COLS = ["NetEff", "SOS", "WinPct", "Elo", "DefEff", "OffEff"]


def build_matchup_features(team1_id, team2_id, season, features_df, seed_map,
                           is_mens, seed_priors=None):
    key1 = (season, team1_id)
    key2 = (season, team2_id)

    seed1 = seed_map.get(key1, 8)
    seed2 = seed_map.get(key2, 8)

    feat = {
        "SeedDiff": seed1 - seed2,
        "SeedProduct": seed1 * seed2,
        "SeedSum": seed1 + seed2,
    }

    # Historical seed matchup prior
    if seed_priors is not None:
        s_low, s_high = min(seed1, seed2), max(seed1, seed2)
        prior = seed_priors.get((s_low, s_high), 0.5 + 0.03 * (s_high - s_low))
        # Orient: if team1 has the lower (better) seed, prior is P(team1 wins)
        if seed1 <= seed2:
            feat["SeedMatchupPrior"] = prior
        else:
            feat["SeedMatchupPrior"] = 1 - prior
    else:
        feat["SeedMatchupPrior"] = 0.5

    f1 = features_df[(features_df["Season"] == season) & (features_df["TeamID"] == team1_id)]
    f2 = features_df[(features_df["Season"] == season) & (features_df["TeamID"] == team2_id)]

    if len(f1) > 0 and len(f2) > 0:
        r1 = f1.iloc[0]
        r2 = f2.iloc[0]
        for col in SHARED_FEAT_COLS:
            if col in r1.index and col in r2.index:
                feat[f"{col}_Diff"] = r1[col] - r2[col]
                if col in KEY_RAW_COLS:
                    feat[f"{col}_T1"] = r1[col]
                    feat[f"{col}_T2"] = r2[col]

        if is_mens:
            for col in MEN_RANK_COLS:
                if col in r1.index and col in r2.index:
                    feat[f"{col}_Diff"] = r1[col] - r2[col]
            for col in MEN_EXTRA_COLS:
                if col in r1.index and col in r2.index:
                    feat[f"{col}_Diff"] = r1[col] - r2[col]
    else:
        for col in SHARED_FEAT_COLS:
            feat[f"{col}_Diff"] = 0.0
            if col in KEY_RAW_COLS:
                feat[f"{col}_T1"] = 0.5 if col in ["WinPct", "SOS"] else (1500.0 if col == "Elo" else 0.0)
                feat[f"{col}_T2"] = 0.5 if col in ["WinPct", "SOS"] else (1500.0 if col == "Elo" else 0.0)
        if is_mens:
            for col in MEN_RANK_COLS:
                feat[f"{col}_Diff"] = 0.0
            for col in MEN_EXTRA_COLS:
                feat[f"{col}_Diff"] = 0.0

    return feat


# ============================================================================
# STEP 5: Training Data from Historical Tournaments
# ============================================================================
print("\n" + "=" * 70)
print("STEP 5: Building training data from historical tournaments")
print("=" * 70)


def build_training_data(tourney_df, features_df, seed_map, is_mens, seed_priors,
                        min_season=2003):
    rows = []
    labels = []
    seasons_list = []

    for _, game in tourney_df.iterrows():
        season = game["Season"]
        if season < min_season or season == 2020:
            continue

        w_id = game["WTeamID"]
        l_id = game["LTeamID"]

        if w_id < l_id:
            team1, team2 = w_id, l_id
            label = 1
        else:
            team1, team2 = l_id, w_id
            label = 0

        feat = build_matchup_features(team1, team2, season, features_df, seed_map,
                                      is_mens, seed_priors)
        feat["Season"] = season
        rows.append(feat)
        labels.append(label)
        seasons_list.append(season)

    df = pd.DataFrame(rows)
    df["Label"] = labels
    return df


print("  Building men's training data...")
m_train = build_training_data(data["m_tourney"], m_features, m_seed_map, True, m_seed_priors)
print(f"    {len(m_train)} games")

print("  Building women's training data...")
w_train = build_training_data(
    data["w_tourney"], w_features, w_seed_map, False, w_seed_priors,
    min_season=WOMEN_DETAIL_START,
)
print(f"    {len(w_train)} games")


# ============================================================================
# STEP 6: Model Training & Validation
# ============================================================================
print("\n" + "=" * 70)
print("STEP 6: Model training & cross-validation")
print("=" * 70)


def get_feature_cols(df, is_mens):
    exclude = {"Season", "Label"}
    cols = [c for c in df.columns if c not in exclude]
    if not is_mens:
        cols = [c for c in cols if "Rank" not in c and "Top25" not in c and "Coach" not in c]
    return cols


def compute_sample_weights(seasons, decay=0.92):
    """Exponential decay: more recent seasons get higher weight."""
    max_season = seasons.max()
    weights = decay ** (max_season - seasons)
    return weights / weights.mean()  # normalize to mean=1


# Curated LR features
LR_FEATURES_MEN = [
    "SeedDiff", "RankAvg_Diff", "NetEff_Diff", "eFGPct_Diff",
    "SOS_Diff", "Elo_Diff", "AvgMargin_Diff", "OppeFGPct_Diff",
    "SeedMatchupPrior", "PythWinPct_Diff",
]
LR_FEATURES_WOMEN = [
    "SeedDiff", "WinPct_Diff", "NetEff_Diff", "eFGPct_Diff",
    "SOS_Diff", "Elo_Diff", "AvgMargin_Diff", "OppeFGPct_Diff",
    "SeedMatchupPrior", "PythWinPct_Diff",
]

# XGBoost params - tuned for small tournament samples
XGB_FULL_PARAMS = dict(
    n_estimators=1200,
    max_depth=3,
    learning_rate=0.015,
    subsample=0.8,
    colsample_bytree=0.5,
    min_child_weight=12,
    reg_lambda=4.0,
    reg_alpha=0.2,
    gamma=0.1,
    eval_metric="logloss",
    early_stopping_rounds=150,
    verbosity=0,
    random_state=42,
)

XGB_SR_PARAMS = dict(
    n_estimators=1000,
    max_depth=3,
    learning_rate=0.015,
    min_child_weight=12,
    reg_lambda=4.0,
    reg_alpha=0.2,
    gamma=0.1,
    eval_metric="logloss",
    early_stopping_rounds=150,
    verbosity=0,
    random_state=42,
)


def leave_season_out_cv(train_df, feature_cols, cv_seasons, is_mens):
    results = {s: {} for s in cv_seasons}
    lr_feat_cols = LR_FEATURES_MEN if is_mens else LR_FEATURES_WOMEN
    lr_indices = [feature_cols.index(c) for c in lr_feat_cols if c in feature_cols]
    oof_preds = []

    for val_season in cv_seasons:
        tr = train_df[train_df["Season"] < val_season]
        va = train_df[train_df["Season"] == val_season]

        if len(va) == 0:
            continue

        X_tr = tr[feature_cols].values
        y_tr = tr["Label"].values
        X_va = va[feature_cols].values
        y_va = va["Label"].values

        # Sample weights for recency
        sw = compute_sample_weights(tr["Season"])

        # Model 1: XGBoost full
        xgb_model = xgb.XGBClassifier(**XGB_FULL_PARAMS)
        xgb_model.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_va, y_va)], verbose=False)
        p_xgb = xgb_model.predict_proba(X_va)[:, 1]

        # Model 2: LR curated
        scaler = StandardScaler()
        X_tr_lr = scaler.fit_transform(X_tr[:, lr_indices])
        X_va_lr = scaler.transform(X_va[:, lr_indices])
        lr_model = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
        lr_model.fit(X_tr_lr, y_tr, sample_weight=sw)
        p_lr = lr_model.predict_proba(X_va_lr)[:, 1]

        # Model 3: Seed/Rank XGBoost
        seed_rank_cols = [c for c in feature_cols if "Seed" in c or "Rank" in c or "Top25" in c]
        sr_indices = [feature_cols.index(c) for c in seed_rank_cols]
        if len(seed_rank_cols) >= 2:
            xgb_sr = xgb.XGBClassifier(**XGB_SR_PARAMS)
            xgb_sr.fit(X_tr[:, sr_indices], y_tr, sample_weight=sw,
                        eval_set=[(X_va[:, sr_indices], y_va)], verbose=False)
            p_sr = xgb_sr.predict_proba(X_va[:, sr_indices])[:, 1]
        else:
            p_sr = p_xgb

        # Model 4: Elo
        elo_diff_idx = feature_cols.index("Elo_Diff") if "Elo_Diff" in feature_cols else None
        if elo_diff_idx is not None:
            p_elo = 1.0 / (1.0 + 10.0 ** (-X_va[:, elo_diff_idx] / 400.0))
        else:
            p_elo = np.full(len(y_va), 0.5)

        # Model 5: Seed matchup prior
        smp_idx = feature_cols.index("SeedMatchupPrior") if "SeedMatchupPrior" in feature_cols else None
        if smp_idx is not None:
            p_prior = X_va[:, smp_idx]
        else:
            p_prior = np.full(len(y_va), 0.5)

        results[val_season] = {
            "y_true": y_va,
            "p_xgb": p_xgb,
            "p_lr": p_lr,
            "p_sr": p_sr,
            "p_elo": p_elo,
            "p_prior": p_prior,
        }

        oof_preds.append((y_va, p_xgb, p_lr, p_sr, p_elo, p_prior))

    return results, oof_preds


def train_and_evaluate(train_df, is_mens, label):
    feature_cols = get_feature_cols(train_df, is_mens)
    lr_feat_cols = LR_FEATURES_MEN if is_mens else LR_FEATURES_WOMEN
    lr_indices = [feature_cols.index(c) for c in lr_feat_cols if c in feature_cols]
    print(f"\n  [{label}] {len(feature_cols)} features, {len(train_df)} training games")

    # Cross-validation
    cv_results, oof_preds = leave_season_out_cv(train_df, feature_cols, CV_SEASONS, is_mens)

    for season in CV_SEASONS:
        r = cv_results[season]
        if "y_true" not in r:
            print(f"    Season {season}: no validation data")
            continue
        mse_xgb = mean_squared_error(r["y_true"], np.clip(r["p_xgb"], CLIP_LOW, CLIP_HIGH))
        mse_lr = mean_squared_error(r["y_true"], np.clip(r["p_lr"], CLIP_LOW, CLIP_HIGH))
        mse_sr = mean_squared_error(r["y_true"], np.clip(r["p_sr"], CLIP_LOW, CLIP_HIGH))
        mse_elo = mean_squared_error(r["y_true"], np.clip(r["p_elo"], CLIP_LOW, CLIP_HIGH))
        print(f"    Season {season} ({len(r['y_true'])} games): "
              f"XGB={mse_xgb:.4f}  LR={mse_lr:.4f}  S/R={mse_sr:.4f}  Elo={mse_elo:.4f}")

    # Stacking meta-learner (5 base models now)
    all_y = np.concatenate([o[0] for o in oof_preds])
    all_meta_X = np.column_stack([
        np.concatenate([o[1] for o in oof_preds]),  # p_xgb
        np.concatenate([o[2] for o in oof_preds]),  # p_lr
        np.concatenate([o[3] for o in oof_preds]),  # p_sr
        np.concatenate([o[4] for o in oof_preds]),  # p_elo
        np.concatenate([o[5] for o in oof_preds]),  # p_prior
    ])

    meta_model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    meta_model.fit(all_meta_X, all_y)
    meta_preds = meta_model.predict_proba(all_meta_X)[:, 1]
    meta_preds_clipped = np.clip(meta_preds, CLIP_LOW, CLIP_HIGH)
    stacking_mse = mean_squared_error(all_y, meta_preds_clipped)
    print(f"    Meta coefficients: {meta_model.coef_[0].round(3)}")
    print(f"    (XGB, LR, Seed/Rank, Elo, SeedPrior)")
    print(f"    Overall CV MSE (stacking): {stacking_mse:.4f}")

    for name, idx in [("XGB", 0), ("LR", 1), ("Seed/Rank", 2), ("Elo", 3), ("SeedPrior", 4)]:
        model_mse = mean_squared_error(all_y, np.clip(all_meta_X[:, idx], CLIP_LOW, CLIP_HIGH))
        print(f"    {name} standalone CV MSE: {model_mse:.4f}")

    # Train final models on ALL data with recency weights
    print(f"    Training final models on all {len(train_df)} games...")
    X_all = train_df[feature_cols].values
    y_all = train_df["Label"].values
    sw_all = compute_sample_weights(train_df["Season"])

    # Model 1: XGBoost full
    xgb_final_params = {k: v for k, v in XGB_FULL_PARAMS.items() if k != "early_stopping_rounds"}
    xgb_final = xgb.XGBClassifier(**xgb_final_params)
    xgb_final.fit(X_all, y_all, sample_weight=sw_all, verbose=False)

    importances = xgb_final.feature_importances_
    top_idx = np.argsort(importances)[::-1][:10]
    print(f"    XGB top-10 features:")
    for rank, i in enumerate(top_idx):
        print(f"      {rank+1}. {feature_cols[i]}: {importances[i]:.4f}")

    # Model 2: LR
    lr_scaler = StandardScaler()
    X_all_lr = lr_scaler.fit_transform(X_all[:, lr_indices])
    lr_final = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
    lr_final.fit(X_all_lr, y_all, sample_weight=sw_all)

    # Model 3: Seed/Rank XGBoost
    seed_rank_cols = [c for c in feature_cols if "Seed" in c or "Rank" in c or "Top25" in c]
    sr_indices = [feature_cols.index(c) for c in seed_rank_cols]
    xgb_sr_final_params = {k: v for k, v in XGB_SR_PARAMS.items() if k != "early_stopping_rounds"}
    xgb_sr_final = xgb.XGBClassifier(**xgb_sr_final_params)
    xgb_sr_final.fit(X_all[:, sr_indices], y_all, sample_weight=sw_all, verbose=False)

    # Retrain stacking meta-learner
    p_all_xgb = xgb_final.predict_proba(X_all)[:, 1]
    p_all_lr = lr_final.predict_proba(X_all_lr)[:, 1]
    p_all_sr = xgb_sr_final.predict_proba(X_all[:, sr_indices])[:, 1]
    elo_diff_idx = feature_cols.index("Elo_Diff") if "Elo_Diff" in feature_cols else None
    if elo_diff_idx is not None:
        p_all_elo = 1.0 / (1.0 + 10.0 ** (-X_all[:, elo_diff_idx] / 400.0))
    else:
        p_all_elo = np.full(len(y_all), 0.5)
    smp_idx = feature_cols.index("SeedMatchupPrior") if "SeedMatchupPrior" in feature_cols else None
    if smp_idx is not None:
        p_all_prior = X_all[:, smp_idx]
    else:
        p_all_prior = np.full(len(y_all), 0.5)

    meta_X_all = np.column_stack([p_all_xgb, p_all_lr, p_all_sr, p_all_elo, p_all_prior])
    meta_final = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    meta_final.fit(meta_X_all, y_all)

    return {
        "feature_cols": feature_cols,
        "xgb": xgb_final,
        "lr": lr_final,
        "lr_scaler": lr_scaler,
        "lr_indices": lr_indices,
        "xgb_sr": xgb_sr_final,
        "sr_indices": sr_indices,
        "elo_diff_idx": elo_diff_idx,
        "smp_idx": smp_idx,
        "meta": meta_final,
    }


m_models = train_and_evaluate(m_train, is_mens=True, label="MEN")
w_models = train_and_evaluate(w_train, is_mens=False, label="WOMEN")


# ============================================================================
# STEP 7: Generate Stage 2 Submission (2026 only)
# ============================================================================
print("\n" + "=" * 70)
print("STEP 7: Generating Stage 2 submission (2026 tournament)")
print("=" * 70)

sample_sub = pd.read_csv(DATA / "SampleSubmissionStage2.csv")
print(f"  Sample submission: {len(sample_sub)} rows")

sample_sub[["Season", "Team1", "Team2"]] = sample_sub["ID"].str.split("_", expand=True)
sample_sub["Season"] = sample_sub["Season"].astype(int)
sample_sub["Team1"] = sample_sub["Team1"].astype(int)
sample_sub["Team2"] = sample_sub["Team2"].astype(int)

sample_sub["IsMens"] = sample_sub["Team1"] < 3000


def predict_all_matchups(sub_df, m_features_df, w_features_df, m_seed_map, w_seed_map,
                         m_models, w_models, m_seed_priors, w_seed_priors):
    print("  Building feature matrices...")

    mens_mask = sub_df["IsMens"].values
    womens_mask = ~mens_mask
    mens_df = sub_df[mens_mask]
    womens_df = sub_df[womens_mask]
    predictions = np.full(len(sub_df), 0.5)

    for label, mask, subset, feat_df, seed_map, models, is_mens, seed_priors in [
        ("Men", mens_mask, mens_df, m_features_df, m_seed_map, m_models, True, m_seed_priors),
        ("Women", womens_mask, womens_df, w_features_df, w_seed_map, w_models, False, w_seed_priors),
    ]:
        if len(subset) == 0:
            continue
        print(f"    {label}: {len(subset)} matchups")

        feature_cols = models["feature_cols"]
        n_features = len(feature_cols)
        X = np.zeros((len(subset), n_features))

        feat_lookup = {}
        for _, row in feat_df.iterrows():
            key = (int(row["Season"]), int(row["TeamID"]))
            feat_lookup[key] = row

        for i, (_, row) in enumerate(subset.iterrows()):
            season = row["Season"]
            t1 = row["Team1"]
            t2 = row["Team2"]

            seed1 = seed_map.get((season, t1), 8)
            seed2 = seed_map.get((season, t2), 8)

            feat = {"SeedDiff": seed1 - seed2, "SeedProduct": seed1 * seed2, "SeedSum": seed1 + seed2}

            # Seed matchup prior
            s_low, s_high = min(seed1, seed2), max(seed1, seed2)
            prior = seed_priors.get((s_low, s_high), 0.5 + 0.03 * (s_high - s_low))
            feat["SeedMatchupPrior"] = prior if seed1 <= seed2 else (1 - prior)

            r1 = feat_lookup.get((season, t1))
            r2 = feat_lookup.get((season, t2))

            if r1 is not None and r2 is not None:
                for col in SHARED_FEAT_COLS:
                    if col in r1.index and col in r2.index:
                        feat[f"{col}_Diff"] = r1[col] - r2[col]
                        if col in KEY_RAW_COLS:
                            feat[f"{col}_T1"] = r1[col]
                            feat[f"{col}_T2"] = r2[col]
                if is_mens:
                    for col in MEN_RANK_COLS:
                        if col in r1.index and col in r2.index:
                            feat[f"{col}_Diff"] = r1[col] - r2[col]
                    for col in MEN_EXTRA_COLS:
                        if col in r1.index and col in r2.index:
                            feat[f"{col}_Diff"] = r1[col] - r2[col]
            else:
                for col in SHARED_FEAT_COLS:
                    feat[f"{col}_Diff"] = 0.0
                    if col in KEY_RAW_COLS:
                        feat[f"{col}_T1"] = 0.5 if col in ["WinPct", "SOS"] else (1500.0 if col == "Elo" else 0.0)
                        feat[f"{col}_T2"] = 0.5 if col in ["WinPct", "SOS"] else (1500.0 if col == "Elo" else 0.0)
                if is_mens:
                    for col in MEN_RANK_COLS:
                        feat[f"{col}_Diff"] = 0.0
                    for col in MEN_EXTRA_COLS:
                        feat[f"{col}_Diff"] = 0.0

            for j, c in enumerate(feature_cols):
                X[i, j] = feat.get(c, 0.0)

            if (i + 1) % 20000 == 0:
                print(f"      {i + 1}/{len(subset)} features built...")

        # Predict with all models
        p_xgb = models["xgb"].predict_proba(X)[:, 1]
        X_lr = models["lr_scaler"].transform(X[:, models["lr_indices"]])
        p_lr = models["lr"].predict_proba(X_lr)[:, 1]
        X_sr = X[:, models["sr_indices"]]
        p_sr = models["xgb_sr"].predict_proba(X_sr)[:, 1]

        elo_diff_idx = models["elo_diff_idx"]
        if elo_diff_idx is not None:
            p_elo = 1.0 / (1.0 + 10.0 ** (-X[:, elo_diff_idx] / 400.0))
        else:
            p_elo = np.full(len(X), 0.5)

        smp_idx = models["smp_idx"]
        if smp_idx is not None:
            p_prior = X[:, smp_idx]
        else:
            p_prior = np.full(len(X), 0.5)

        # Stacking meta-learner
        meta_X = np.column_stack([p_xgb, p_lr, p_sr, p_elo, p_prior])
        p_ens = models["meta"].predict_proba(meta_X)[:, 1]
        p_ens = np.clip(p_ens, CLIP_LOW, CLIP_HIGH)

        predictions[np.where(mask)[0]] = p_ens
        print(f"      {label} pred stats: mean={p_ens.mean():.4f}, std={p_ens.std():.4f}, "
              f"min={p_ens.min():.4f}, max={p_ens.max():.4f}")

    return predictions


predictions = predict_all_matchups(
    sample_sub, m_features, w_features, m_seed_map, w_seed_map,
    m_models, w_models, m_seed_priors, w_seed_priors,
)

# Write submission
output = pd.DataFrame({"ID": sample_sub["ID"], "Pred": predictions})
output_path = DATA / "submission_stage2.csv"
output.to_csv(output_path, index=False)

print(f"\n  Submission written to: {output_path}")
print(f"  Shape: {output.shape}")
print(f"  NaN predictions: {output['Pred'].isna().sum()}")
print(f"  Prediction stats:")
print(f"    Mean:   {output['Pred'].mean():.4f}")
print(f"    Std:    {output['Pred'].std():.4f}")
print(f"    Min:    {output['Pred'].min():.4f}")
print(f"    Max:    {output['Pred'].max():.4f}")
print(f"    Median: {output['Pred'].median():.4f}")

# Sanity checks
expected_rows = len(sample_sub)
assert len(output) == expected_rows, f"Expected {expected_rows} rows, got {len(output)}"
assert output["Pred"].isna().sum() == 0, "Found NaN predictions!"
assert output["Pred"].min() >= CLIP_LOW, f"Predictions below {CLIP_LOW}"
assert output["Pred"].max() <= CLIP_HIGH, f"Predictions above {CLIP_HIGH}"

print("\n" + "=" * 70)
print("DONE! Stage 2 submission ready for Kaggle upload.")
print("=" * 70)
