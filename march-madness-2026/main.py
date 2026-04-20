"""
March Machine Learning Mania 2026 — Prediction Model
=====================================================
Predicts P(lower-ID team wins) for every possible NCAA tournament matchup.
Metric: MSE (Brier score). Submission deadline: March 19, 2026.

Usage:
    python main.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import xgboost as xgb

DATA = Path("/Users/tim/kaggle/march-madness-2026")
SEED_SYSTEMS = ["POM", "SAG", "MOR", "DOL", "KPK", "COL", "MAS"]
TRAIN_SEASONS = range(2003, 2026)  # detailed data available from 2003
WOMEN_DETAIL_START = 2010
SUBMIT_SEASONS = [2022, 2023, 2024, 2025]
CV_SEASONS = [2022, 2023, 2024, 2025]
CLIP_LOW, CLIP_HIGH = 0.025, 0.975

# ============================================================================
# STEP 1: Data Loading & Seed Parsing
# ============================================================================
print("=" * 70)
print("STEP 1: Loading data & parsing seeds")
print("=" * 70)


def parse_seed(seed_str):
    """Convert seed string like 'W01a' to numeric 1."""
    return int(seed_str[1:3])


def load_data():
    """Load all required CSVs into a dict of DataFrames."""
    d = {}
    # Teams
    d["m_teams"] = pd.read_csv(DATA / "MTeams.csv")
    d["w_teams"] = pd.read_csv(DATA / "WTeams.csv")

    # Seeds
    d["m_seeds"] = pd.read_csv(DATA / "MNCAATourneySeeds.csv")
    d["w_seeds"] = pd.read_csv(DATA / "WNCAATourneySeeds.csv")
    d["m_seeds"]["SeedNum"] = d["m_seeds"]["Seed"].apply(parse_seed)
    d["w_seeds"]["SeedNum"] = d["w_seeds"]["Seed"].apply(parse_seed)

    # Regular season detailed results
    d["m_reg"] = pd.read_csv(DATA / "MRegularSeasonDetailedResults.csv")
    d["w_reg"] = pd.read_csv(DATA / "WRegularSeasonDetailedResults.csv")

    # Regular season compact (for SOS calculations going back further)
    d["m_reg_compact"] = pd.read_csv(DATA / "MRegularSeasonCompactResults.csv")
    d["w_reg_compact"] = pd.read_csv(DATA / "WRegularSeasonCompactResults.csv")

    # Tournament results
    d["m_tourney"] = pd.read_csv(DATA / "MNCAATourneyCompactResults.csv")
    d["w_tourney"] = pd.read_csv(DATA / "WNCAATourneyCompactResults.csv")
    d["m_tourney_detail"] = pd.read_csv(DATA / "MNCAATourneyDetailedResults.csv")
    d["w_tourney_detail"] = pd.read_csv(DATA / "WNCAATourneyDetailedResults.csv")

    # Massey ordinals (men only, large file — use optimized dtypes)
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
print(f"  Men's regular season games: {len(data['m_reg'])}")
print(f"  Women's regular season games: {len(data['w_reg'])}")
print(f"  Massey ordinals: {len(data['massey'])} entries")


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

        # Compute win pct for SOS from compact results (more complete)
        team_wins = s_compact.groupby("WTeamID").size()
        team_losses = s_compact.groupby("LTeamID").size()
        all_team_ids = set(s_compact["WTeamID"]) | set(s_compact["LTeamID"])
        win_pct_map = {}
        for tid in all_team_ids:
            w = team_wins.get(tid, 0)
            l = team_losses.get(tid, 0)
            win_pct_map[tid] = w / (w + l) if (w + l) > 0 else 0.5

        # Build per-team stats from detailed results
        teams_in_season = set(s_df["WTeamID"]) | set(s_df["LTeamID"])

        for tid in teams_in_season:
            # Games where this team won
            w_games = s_df[s_df["WTeamID"] == tid]
            # Games where this team lost
            l_games = s_df[s_df["LTeamID"] == tid]

            n_wins = len(w_games)
            n_losses = len(l_games)
            n_games = n_wins + n_losses
            if n_games == 0:
                continue

            # === Scoring ===
            pts_for = np.concatenate([w_games["WScore"].values, l_games["LScore"].values])
            pts_against = np.concatenate([w_games["LScore"].values, l_games["WScore"].values])
            margins = pts_for - pts_against

            # === Possessions & Efficiency ===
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

            # Concatenate all team stats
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

            # Concatenate opponent stats
            o_fga = np.concatenate([w_ofga, l_ofga])
            o_or = np.concatenate([w_oor, l_oor])
            o_to = np.concatenate([w_oto, l_oto])
            o_fta = np.concatenate([w_ofta, l_ofta])
            o_fgm = np.concatenate([w_ofgm, l_ofgm])
            o_fgm3 = np.concatenate([w_ofgm3, l_ofgm3])
            o_ofga3 = np.concatenate([w_ofga3, l_ofga3])
            o_ftm = np.concatenate([w_oftm, l_oftm])
            o_dr = np.concatenate([w_odr, l_odr])

            # Possessions (per game)
            t_poss = t_fga - t_or + t_to + 0.475 * t_fta
            o_poss = o_fga - o_or + o_to + 0.475 * o_fta

            avg_t_poss = t_poss.mean()
            avg_o_poss = o_poss.mean()

            # Efficiency (points per 100 possessions)
            off_eff = (pts_for.sum() / t_poss.sum()) * 100 if t_poss.sum() > 0 else 100
            def_eff = (pts_against.sum() / o_poss.sum()) * 100 if o_poss.sum() > 0 else 100
            net_eff = off_eff - def_eff

            # Shooting percentages
            fg_pct = t_fgm.sum() / t_fga.sum() if t_fga.sum() > 0 else 0
            fg3_pct = t_fgm3.sum() / t_fga3.sum() if t_fga3.sum() > 0 else 0
            ft_pct = t_ftm.sum() / t_fta.sum() if t_fta.sum() > 0 else 0
            efg_pct = (t_fgm.sum() + 0.5 * t_fgm3.sum()) / t_fga.sum() if t_fga.sum() > 0 else 0
            ts_pct = pts_for.sum() / (2 * (t_fga.sum() + 0.44 * t_fta.sum())) if t_fga.sum() > 0 else 0

            # Opponent shooting
            opp_fg_pct = o_fgm.sum() / o_fga.sum() if o_fga.sum() > 0 else 0
            opp_fg3_pct = o_fgm3.sum() / o_ofga3.sum() if o_ofga3.sum() > 0 else 0
            opp_efg_pct = (o_fgm.sum() + 0.5 * o_fgm3.sum()) / o_fga.sum() if o_fga.sum() > 0 else 0

            # Advanced stats
            ast_to_ratio = t_ast.sum() / t_to.sum() if t_to.sum() > 0 else 1.0
            total_reb_chances = t_or.sum() + o_dr.sum()
            or_pct = t_or.sum() / total_reb_chances if total_reb_chances > 0 else 0
            total_dreb_chances = t_dr.sum() + o_or.sum()
            dr_pct = t_dr.sum() / total_dreb_chances if total_dreb_chances > 0 else 0
            stl_rate = t_stl.sum() / o_poss.sum() if o_poss.sum() > 0 else 0
            blk_rate = t_blk.sum() / o_fga.sum() if o_fga.sum() > 0 else 0
            fta_rate = t_fta.sum() / t_fga.sum() if t_fga.sum() > 0 else 0

            # Record stats
            win_pct = n_wins / n_games
            avg_margin = margins.mean()
            score_std = pts_for.std() if len(pts_for) > 1 else 0
            close_games = np.abs(margins) <= 5
            close_wins = (margins[close_games] > 0).sum() if close_games.sum() > 0 else 0
            close_game_win_pct = close_wins / close_games.sum() if close_games.sum() > 0 else 0.5

            # SOS proxy: average opponent win percentage
            opp_ids_w = w_games["LTeamID"].values
            opp_ids_l = l_games["WTeamID"].values
            opp_ids = np.concatenate([opp_ids_w, opp_ids_l])
            sos = np.mean([win_pct_map.get(oid, 0.5) for oid in opp_ids]) if len(opp_ids) > 0 else 0.5

            # Tempo
            tempo = (avg_t_poss + avg_o_poss) / 2

            # === Last 10 games momentum features ===
            # Collect all games for this team sorted by DayNum
            w_games_sorted = w_games.sort_values("DayNum")
            l_games_sorted = l_games.sort_values("DayNum")

            # Build list of (DayNum, won, margin, pts_for, pts_against, poss)
            game_records = []
            for _, g in w_games_sorted.iterrows():
                g_poss = g["WFGA"] - g["WOR"] + g["WTO"] + 0.475 * g["WFTA"]
                g_oposs = g["LFGA"] - g["LOR"] + g["LTO"] + 0.475 * g["LFTA"]
                g_oeff = (g["WScore"] / g_poss * 100) if g_poss > 0 else 100
                g_deff = (g["LScore"] / g_oposs * 100) if g_oposs > 0 else 100
                game_records.append((g["DayNum"], 1, g["WScore"] - g["LScore"], g_oeff - g_deff))
            for _, g in l_games_sorted.iterrows():
                g_poss = g["LFGA"] - g["LOR"] + g["LTO"] + 0.475 * g["LFTA"]
                g_oposs = g["WFGA"] - g["WOR"] + g["WTO"] + 0.475 * g["WFTA"]
                g_oeff = (g["LScore"] / g_poss * 100) if g_poss > 0 else 100
                g_deff = (g["WScore"] / g_oposs * 100) if g_oposs > 0 else 100
                game_records.append((g["DayNum"], 0, g["LScore"] - g["WScore"], g_oeff - g_deff))

            game_records.sort(key=lambda x: x[0])
            last10 = game_records[-10:] if len(game_records) >= 10 else game_records

            last10_win_pct = np.mean([r[1] for r in last10]) if last10 else win_pct
            last10_avg_margin = np.mean([r[2] for r in last10]) if last10 else avg_margin
            last10_net_eff = np.mean([r[3] for r in last10]) if last10 else net_eff

            feat = {
                "Season": season,
                "TeamID": tid,
                "WinPct": win_pct,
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
                "ORPct": or_pct,
                "DRPct": dr_pct,
                "StlRate": stl_rate,
                "BlkRate": blk_rate,
                "FTARate": fta_rate,
                "SOS": sos,
                "NGames": n_games,
                "Last10WinPct": last10_win_pct,
                "Last10AvgMargin": last10_avg_margin,
                "Last10NetEff": last10_net_eff,
            }
            all_features.append(feat)

    return pd.DataFrame(all_features)


print("  Computing men's team features...")
m_features = compute_team_season_features(data["m_reg"], data["m_reg_compact"])
print(f"    {len(m_features)} team-season records, {len(m_features.columns)} features")

print("  Computing women's team features...")
w_features = compute_team_season_features(data["w_reg"], data["w_reg_compact"])
print(f"    {len(w_features)} team-season records, {len(w_features.columns)} features")


# ============================================================================
# STEP 2.5: Elo Rating System
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2.5: Computing Elo ratings")
print("=" * 70)


def compute_elo_ratings(compact_df):
    """
    Compute game-by-game Elo from regular season compact results.
    K=40, MOV-adjusted, home court +80, season carryover 0.65/0.35 to 1500.
    Returns DataFrame with (Season, TeamID, Elo) for end-of-regular-season.
    """
    elo = {}  # TeamID -> current Elo
    season_elos = []  # collect (Season, TeamID, Elo) snapshots

    seasons = sorted(compact_df["Season"].unique())
    for season in seasons:
        # Season carryover: regress toward 1500
        for tid in list(elo.keys()):
            elo[tid] = 0.65 * elo[tid] + 0.35 * 1500

        s_df = compact_df[compact_df["Season"] == season].sort_values("DayNum")

        for _, game in s_df.iterrows():
            w_id = game["WTeamID"]
            l_id = game["LTeamID"]
            day = game["DayNum"]

            # Initialize if new team
            if w_id not in elo:
                elo[w_id] = 1500.0
            if l_id not in elo:
                elo[l_id] = 1500.0

            # Only process regular season games (DayNum < 134)
            if day >= 134:
                continue

            # Home court advantage
            w_loc = game.get("WLoc", "N")
            if w_loc == "H":
                hca = 80.0
            elif w_loc == "A":
                hca = -80.0
            else:
                hca = 0.0

            # Expected score
            elo_diff = elo[w_id] + hca - elo[l_id]
            expected_w = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))

            # MOV adjustment
            margin = abs(game["WScore"] - game["LScore"])
            mult = ((margin + 2.5) ** 0.8) / (6.0 + 0.006 * abs(elo_diff))

            # Update Elo
            K = 40.0
            update = K * mult * (1.0 - expected_w)
            elo[w_id] += update
            elo[l_id] -= update

        # Snapshot end-of-regular-season Elo for each team that played
        teams_in_season = set(s_df["WTeamID"]) | set(s_df["LTeamID"])
        for tid in teams_in_season:
            if tid in elo:
                season_elos.append({"Season": season, "TeamID": tid, "Elo": elo[tid]})

    return pd.DataFrame(season_elos)


m_elo = compute_elo_ratings(data["m_reg_compact"])
w_elo = compute_elo_ratings(data["w_reg_compact"])
print(f"  Men's Elo ratings: {len(m_elo)} team-seasons")
print(f"  Women's Elo ratings: {len(w_elo)} team-seasons")

# Merge Elo into team features
m_features = m_features.merge(m_elo, on=["Season", "TeamID"], how="left")
m_features["Elo"] = m_features["Elo"].fillna(1500.0)
w_features = w_features.merge(w_elo, on=["Season", "TeamID"], how="left")
w_features["Elo"] = w_features["Elo"].fillna(1500.0)


# ============================================================================
# STEP 3: Massey Ordinals Features (Men Only)
# ============================================================================
print("\n" + "=" * 70)
print("STEP 3: Massey ordinals features (men only)")
print("=" * 70)


def compute_massey_features(massey_df, systems=SEED_SYSTEMS):
    """
    Extract ranking features from Massey ordinals.
    Use latest ranking day <= 133 (pre-tournament) for each system.
    """
    # Filter to pre-tournament and target systems
    mask = (massey_df["RankingDayNum"] <= 133) & (massey_df["SystemName"].isin(systems))
    mf = massey_df[mask].copy()

    # For each (Season, TeamID, SystemName), take the latest ranking
    idx = mf.groupby(["Season", "TeamID", "SystemName"], observed=True)["RankingDayNum"].idxmax()
    latest = mf.loc[idx, ["Season", "TeamID", "SystemName", "OrdinalRank"]]

    # Pivot to get one column per system
    pivot = latest.pivot_table(
        index=["Season", "TeamID"],
        columns="SystemName",
        values="OrdinalRank",
        aggfunc="first",
    )
    pivot.columns = [f"Rank_{c}" for c in pivot.columns]
    pivot = pivot.reset_index()

    # Aggregate ranking stats across systems
    rank_cols = [c for c in pivot.columns if c.startswith("Rank_")]
    pivot["RankAvg"] = pivot[rank_cols].mean(axis=1)
    pivot["RankMedian"] = pivot[rank_cols].median(axis=1)
    pivot["RankMin"] = pivot[rank_cols].min(axis=1)
    pivot["RankStd"] = pivot[rank_cols].std(axis=1).fillna(0)

    return pivot


massey_features = compute_massey_features(data["massey"])
print(f"  {len(massey_features)} team-season records with ranking features")

# Merge Massey features into men's features
m_features = m_features.merge(massey_features, on=["Season", "TeamID"], how="left")
# Fill NaN rankings with bad rank (350)
rank_cols = [c for c in m_features.columns if "Rank" in c]
m_features[rank_cols] = m_features[rank_cols].fillna(350)
print(f"  Men's features after merge: {len(m_features.columns)} columns")


# ============================================================================
# STEP 4: Matchup Feature Construction
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4: Matchup feature construction")
print("=" * 70)


def get_seed_map(seeds_df):
    """Create (Season, TeamID) -> SeedNum mapping."""
    return seeds_df.set_index(["Season", "TeamID"])["SeedNum"].to_dict()


m_seed_map = get_seed_map(data["m_seeds"])
w_seed_map = get_seed_map(data["w_seeds"])

# Feature columns to use for matchup diffs (shared between men/women)
SHARED_FEAT_COLS = [
    "WinPct", "AvgMargin", "ScoreStd", "CloseGameWinPct",
    "OffEff", "DefEff", "NetEff", "Tempo",
    "FGPct", "FG3Pct", "FTPct", "eFGPct", "TSPct",
    "OppFGPct", "OppFG3Pct", "OppeFGPct",
    "AstTORatio", "ORPct", "DRPct", "StlRate", "BlkRate", "FTARate",
    "SOS", "Elo",
    "Last10WinPct", "Last10AvgMargin", "Last10NetEff",
]

# Men also get ranking features
MEN_RANK_COLS = [c for c in m_features.columns if "Rank" in c]


def build_matchup_features(team1_id, team2_id, season, features_df, seed_map, is_mens):
    """
    Build feature vector for a matchup (team1 = lower ID).
    Returns dict of features or None if data missing.
    """
    key1 = (season, team1_id)
    key2 = (season, team2_id)

    seed1 = seed_map.get(key1, 8)  # default to 8-seed if missing
    seed2 = seed_map.get(key2, 8)

    f1 = features_df[(features_df["Season"] == season) & (features_df["TeamID"] == team1_id)]
    f2 = features_df[(features_df["Season"] == season) & (features_df["TeamID"] == team2_id)]

    feat = {
        "SeedDiff": seed1 - seed2,  # negative = team1 is higher seed (better)
        "SeedProduct": seed1 * seed2,
        "SeedSum": seed1 + seed2,
    }

    if len(f1) > 0 and len(f2) > 0:
        r1 = f1.iloc[0]
        r2 = f2.iloc[0]
        for col in SHARED_FEAT_COLS:
            feat[f"{col}_Diff"] = r1[col] - r2[col]
            # Also include team 1 and team 2 raw for some key stats
            if col in ["NetEff", "SOS", "WinPct"]:
                feat[f"{col}_T1"] = r1[col]
                feat[f"{col}_T2"] = r2[col]

        if is_mens:
            for col in MEN_RANK_COLS:
                feat[f"{col}_Diff"] = r1[col] - r2[col]
    else:
        # Fill with zeros if team features missing
        for col in SHARED_FEAT_COLS:
            feat[f"{col}_Diff"] = 0.0
            if col in ["NetEff", "SOS", "WinPct"]:
                feat[f"{col}_T1"] = 0.5 if col == "WinPct" else (0.5 if col == "SOS" else 0.0)
                feat[f"{col}_T2"] = 0.5 if col == "WinPct" else (0.5 if col == "SOS" else 0.0)
        if is_mens:
            for col in MEN_RANK_COLS:
                feat[f"{col}_Diff"] = 0.0

    return feat


# ============================================================================
# STEP 5: Training Data from Historical Tournaments
# ============================================================================
print("\n" + "=" * 70)
print("STEP 5: Building training data from historical tournaments")
print("=" * 70)


def build_training_data(tourney_df, features_df, seed_map, is_mens, min_season=2003):
    """
    Build training set from tournament results.
    Orient as lower-ID team vs higher-ID team.
    Label = 1 if lower-ID team won, 0 otherwise.
    Skip 2020 (COVID cancelled).
    """
    rows = []
    labels = []

    for _, game in tourney_df.iterrows():
        season = game["Season"]
        if season < min_season or season == 2020:
            continue

        w_id = game["WTeamID"]
        l_id = game["LTeamID"]

        # Orient: lower ID is team1
        if w_id < l_id:
            team1, team2 = w_id, l_id
            label = 1  # lower-ID team (winner) won
        else:
            team1, team2 = l_id, w_id
            label = 0  # lower-ID team (loser) lost

        feat = build_matchup_features(team1, team2, season, features_df, seed_map, is_mens)
        feat["Season"] = season
        rows.append(feat)
        labels.append(label)

    df = pd.DataFrame(rows)
    df["Label"] = labels
    return df


print("  Building men's training data...")
m_train = build_training_data(data["m_tourney"], m_features, m_seed_map, is_mens=True)
print(f"    {len(m_train)} games")

print("  Building women's training data...")
w_train = build_training_data(
    data["w_tourney"], w_features, w_seed_map, is_mens=False,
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
    """Get feature column names (exclude Season, Label)."""
    exclude = {"Season", "Label"}
    cols = [c for c in df.columns if c not in exclude]
    if not is_mens:
        # Remove ranking columns for women
        cols = [c for c in cols if "Rank" not in c]
    return cols


# Curated features for LR (prevents overfitting on 40+ features)
LR_FEATURES_MEN = [
    "SeedDiff", "RankAvg_Diff", "NetEff_Diff", "eFGPct_Diff",
    "SOS_Diff", "Elo_Diff", "AvgMargin_Diff", "OppeFGPct_Diff",
]
LR_FEATURES_WOMEN = [
    "SeedDiff", "WinPct_Diff", "NetEff_Diff", "eFGPct_Diff",
    "SOS_Diff", "Elo_Diff", "AvgMargin_Diff", "OppeFGPct_Diff",
]

# Tuned XGBoost parameters (regularized for small sample sizes)
XGB_FULL_PARAMS = dict(
    n_estimators=800,
    max_depth=3,
    learning_rate=0.02,
    subsample=0.8,
    colsample_bytree=0.6,
    min_child_weight=10,
    reg_lambda=3.0,
    reg_alpha=0.1,
    eval_metric="logloss",
    early_stopping_rounds=100,
    verbosity=0,
    random_state=42,
)

XGB_SR_PARAMS = dict(
    n_estimators=800,
    max_depth=3,
    learning_rate=0.02,
    min_child_weight=10,
    reg_lambda=3.0,
    reg_alpha=0.1,
    eval_metric="logloss",
    early_stopping_rounds=100,
    verbosity=0,
    random_state=42,
)


def leave_season_out_cv(train_df, feature_cols, cv_seasons, is_mens):
    """
    Leave-season-out cross-validation with 4 models + stacking meta-learner.
    Returns per-season results and OOF predictions for stacking.
    """
    results = {s: {} for s in cv_seasons}
    lr_feat_cols = LR_FEATURES_MEN if is_mens else LR_FEATURES_WOMEN
    lr_indices = [feature_cols.index(c) for c in lr_feat_cols if c in feature_cols]

    # Collect OOF predictions for stacking
    oof_preds = []  # list of (y_true, p_xgb, p_lr, p_sr, p_elo)

    for val_season in cv_seasons:
        tr = train_df[train_df["Season"] < val_season]
        va = train_df[train_df["Season"] == val_season]

        if len(va) == 0:
            continue

        X_tr = tr[feature_cols].values
        y_tr = tr["Label"].values
        X_va = va[feature_cols].values
        y_va = va["Label"].values

        # --- Model 1: XGBoost full features (tuned) ---
        xgb_model = xgb.XGBClassifier(**XGB_FULL_PARAMS)
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        p_xgb = xgb_model.predict_proba(X_va)[:, 1]

        # --- Model 2: Logistic Regression (curated features, C=0.1) ---
        scaler = StandardScaler()
        X_tr_lr = scaler.fit_transform(X_tr[:, lr_indices])
        X_va_lr = scaler.transform(X_va[:, lr_indices])
        lr_model = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
        lr_model.fit(X_tr_lr, y_tr)
        p_lr = lr_model.predict_proba(X_va_lr)[:, 1]

        # --- Model 3: XGBoost seed+rank only (tuned) ---
        seed_rank_cols = [c for c in feature_cols if "Seed" in c or "Rank" in c]
        sr_indices = [feature_cols.index(c) for c in seed_rank_cols]
        if len(seed_rank_cols) >= 2:
            xgb_sr = xgb.XGBClassifier(**XGB_SR_PARAMS)
            xgb_sr.fit(
                X_tr[:, sr_indices], y_tr,
                eval_set=[(X_va[:, sr_indices], y_va)],
                verbose=False,
            )
            p_sr = xgb_sr.predict_proba(X_va[:, sr_indices])[:, 1]
        else:
            p_sr = p_xgb

        # --- Model 4: Elo win probability ---
        elo_diff_idx = feature_cols.index("Elo_Diff") if "Elo_Diff" in feature_cols else None
        if elo_diff_idx is not None:
            p_elo = 1.0 / (1.0 + 10.0 ** (-X_va[:, elo_diff_idx] / 400.0))
        else:
            p_elo = np.full(len(y_va), 0.5)

        results[val_season] = {
            "y_true": y_va,
            "p_xgb": p_xgb,
            "p_lr": p_lr,
            "p_sr": p_sr,
            "p_elo": p_elo,
        }

        oof_preds.append((y_va, p_xgb, p_lr, p_sr, p_elo))

    return results, oof_preds


def train_and_evaluate(train_df, is_mens, label):
    """Full training pipeline with CV, stacking meta-learner, and final models."""
    feature_cols = get_feature_cols(train_df, is_mens)
    lr_feat_cols = LR_FEATURES_MEN if is_mens else LR_FEATURES_WOMEN
    lr_indices = [feature_cols.index(c) for c in lr_feat_cols if c in feature_cols]
    print(f"\n  [{label}] {len(feature_cols)} features, {len(train_df)} training games")
    print(f"    LR curated features ({len(lr_indices)}): {[lr_feat_cols[i] for i in range(len(lr_feat_cols)) if lr_feat_cols[i] in feature_cols]}")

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
              f"XGB={mse_xgb:.4f}  LR={mse_lr:.4f}  Seed/Rank={mse_sr:.4f}  Elo={mse_elo:.4f}")

    # --- Stacking meta-learner on OOF predictions ---
    all_y = np.concatenate([o[0] for o in oof_preds])
    all_meta_X = np.column_stack([
        np.concatenate([o[1] for o in oof_preds]),  # p_xgb
        np.concatenate([o[2] for o in oof_preds]),  # p_lr
        np.concatenate([o[3] for o in oof_preds]),  # p_sr
        np.concatenate([o[4] for o in oof_preds]),  # p_elo
    ])

    meta_model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    meta_model.fit(all_meta_X, all_y)
    meta_preds = meta_model.predict_proba(all_meta_X)[:, 1]
    meta_preds_clipped = np.clip(meta_preds, CLIP_LOW, CLIP_HIGH)
    stacking_mse = mean_squared_error(all_y, meta_preds_clipped)
    print(f"    Stacking meta-learner coefficients: {meta_model.coef_[0].round(3)}")
    print(f"    (XGB, LR, Seed/Rank, Elo)")

    # Overall CV MSE (stacking)
    print(f"    Overall CV MSE (stacking): {stacking_mse:.4f}")

    # Per-model baselines
    for name, idx in [("XGB", 0), ("LR", 1), ("Seed/Rank", 2), ("Elo", 3)]:
        model_mse = mean_squared_error(all_y, np.clip(all_meta_X[:, idx], CLIP_LOW, CLIP_HIGH))
        print(f"    {name} standalone CV MSE: {model_mse:.4f}")

    # Train final models on ALL data
    print(f"    Training final models on all {len(train_df)} games...")
    X_all = train_df[feature_cols].values
    y_all = train_df["Label"].values

    # Model 1: XGBoost full (tuned, no early stopping for final)
    xgb_final_params = {k: v for k, v in XGB_FULL_PARAMS.items() if k != "early_stopping_rounds"}
    xgb_final = xgb.XGBClassifier(**xgb_final_params)
    xgb_final.fit(X_all, y_all, verbose=False)

    # Print XGBoost feature importance top-10
    importances = xgb_final.feature_importances_
    top_idx = np.argsort(importances)[::-1][:10]
    print(f"    XGB top-10 features:")
    for rank, i in enumerate(top_idx):
        print(f"      {rank+1}. {feature_cols[i]}: {importances[i]:.4f}")

    # Model 2: Logistic Regression (curated features)
    lr_scaler = StandardScaler()
    X_all_lr = lr_scaler.fit_transform(X_all[:, lr_indices])
    lr_final = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
    lr_final.fit(X_all_lr, y_all)

    # Model 3: Seed/Rank XGBoost (tuned)
    seed_rank_cols = [c for c in feature_cols if "Seed" in c or "Rank" in c]
    sr_indices = [feature_cols.index(c) for c in seed_rank_cols]
    xgb_sr_final_params = {k: v for k, v in XGB_SR_PARAMS.items() if k != "early_stopping_rounds"}
    xgb_sr_final = xgb.XGBClassifier(**xgb_sr_final_params)
    xgb_sr_final.fit(X_all[:, sr_indices], y_all, verbose=False)

    # Model 4: Elo probability is computed analytically (no training needed)

    # Retrain stacking meta-learner on full training data predictions
    p_all_xgb = xgb_final.predict_proba(X_all)[:, 1]
    p_all_lr = lr_final.predict_proba(X_all_lr)[:, 1]
    p_all_sr = xgb_sr_final.predict_proba(X_all[:, sr_indices])[:, 1]
    elo_diff_idx = feature_cols.index("Elo_Diff") if "Elo_Diff" in feature_cols else None
    if elo_diff_idx is not None:
        p_all_elo = 1.0 / (1.0 + 10.0 ** (-X_all[:, elo_diff_idx] / 400.0))
    else:
        p_all_elo = np.full(len(y_all), 0.5)

    meta_X_all = np.column_stack([p_all_xgb, p_all_lr, p_all_sr, p_all_elo])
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
        "meta": meta_final,
    }


m_models = train_and_evaluate(m_train, is_mens=True, label="MEN")
w_models = train_and_evaluate(w_train, is_mens=False, label="WOMEN")


# ============================================================================
# STEP 7: Generate Stage 1 Submission
# ============================================================================
print("\n" + "=" * 70)
print("STEP 7: Generating Stage 1 submission")
print("=" * 70)

# Load sample submission to get exact IDs
sample_sub = pd.read_csv(DATA / "SampleSubmissionStage1.csv")
print(f"  Sample submission: {len(sample_sub)} rows")

# Parse submission IDs
sample_sub[["Season", "Team1", "Team2"]] = sample_sub["ID"].str.split("_", expand=True)
sample_sub["Season"] = sample_sub["Season"].astype(int)
sample_sub["Team1"] = sample_sub["Team1"].astype(int)
sample_sub["Team2"] = sample_sub["Team2"].astype(int)

# Determine men vs women
sample_sub["IsMens"] = sample_sub["Team1"] < 3000


def predict_all_matchups(sub_df, m_features_df, w_features_df, m_seed_map, w_seed_map,
                         m_models, w_models):
    """Predict all matchups using stacking meta-learner."""
    print("  Building feature matrices...")

    mens_mask = sub_df["IsMens"].values
    womens_mask = ~mens_mask

    mens_df = sub_df[mens_mask]
    womens_df = sub_df[womens_mask]

    predictions = np.full(len(sub_df), 0.5)

    for label, mask, subset, feat_df, seed_map, models, is_mens in [
        ("Men", mens_mask, mens_df, m_features_df, m_seed_map, m_models, True),
        ("Women", womens_mask, womens_df, w_features_df, w_seed_map, w_models, False),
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

            feat = {
                "SeedDiff": seed1 - seed2,
                "SeedProduct": seed1 * seed2,
                "SeedSum": seed1 + seed2,
            }

            r1 = feat_lookup.get((season, t1))
            r2 = feat_lookup.get((season, t2))

            if r1 is not None and r2 is not None:
                for col in SHARED_FEAT_COLS:
                    feat[f"{col}_Diff"] = r1[col] - r2[col]
                    if col in ["NetEff", "SOS", "WinPct"]:
                        feat[f"{col}_T1"] = r1[col]
                        feat[f"{col}_T2"] = r2[col]
                if is_mens:
                    for col in MEN_RANK_COLS:
                        feat[f"{col}_Diff"] = r1[col] - r2[col]
            else:
                for col in SHARED_FEAT_COLS:
                    feat[f"{col}_Diff"] = 0.0
                    if col in ["NetEff", "SOS", "WinPct"]:
                        feat[f"{col}_T1"] = 0.5 if col in ["WinPct", "SOS"] else 0.0
                        feat[f"{col}_T2"] = 0.5 if col in ["WinPct", "SOS"] else 0.0
                if is_mens:
                    for col in MEN_RANK_COLS:
                        feat[f"{col}_Diff"] = 0.0

            for j, c in enumerate(feature_cols):
                X[i, j] = feat.get(c, 0.0)

            if (i + 1) % 50000 == 0:
                print(f"      {i + 1}/{len(subset)} features built...")

        # Predict with all 4 models
        p_xgb = models["xgb"].predict_proba(X)[:, 1]
        X_lr = models["lr_scaler"].transform(X[:, models["lr_indices"]])
        p_lr = models["lr"].predict_proba(X_lr)[:, 1]
        X_sr = X[:, models["sr_indices"]]
        p_sr = models["xgb_sr"].predict_proba(X_sr)[:, 1]

        # Elo probability
        elo_diff_idx = models["elo_diff_idx"]
        if elo_diff_idx is not None:
            p_elo = 1.0 / (1.0 + 10.0 ** (-X[:, elo_diff_idx] / 400.0))
        else:
            p_elo = np.full(len(X), 0.5)

        # Stacking meta-learner
        meta_X = np.column_stack([p_xgb, p_lr, p_sr, p_elo])
        p_ens = models["meta"].predict_proba(meta_X)[:, 1]
        p_ens = np.clip(p_ens, CLIP_LOW, CLIP_HIGH)

        predictions[np.where(mask)[0]] = p_ens
        print(f"      {label} pred stats: mean={p_ens.mean():.4f}, std={p_ens.std():.4f}, "
              f"min={p_ens.min():.4f}, max={p_ens.max():.4f}")

    return predictions


predictions = predict_all_matchups(
    sample_sub, m_features, w_features, m_seed_map, w_seed_map, m_models, w_models
)

# Write submission
output = pd.DataFrame({"ID": sample_sub["ID"], "Pred": predictions})
output_path = DATA / "submission_stage1.csv"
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

# Sanity check
assert len(output) == 519144, f"Expected 519144 rows, got {len(output)}"
assert output["Pred"].isna().sum() == 0, "Found NaN predictions!"
assert output["Pred"].min() >= CLIP_LOW, f"Predictions below {CLIP_LOW}"
assert output["Pred"].max() <= CLIP_HIGH, f"Predictions above {CLIP_HIGH}"

print("\n" + "=" * 70)
print("DONE! Submission ready for Kaggle upload.")
print("=" * 70)
