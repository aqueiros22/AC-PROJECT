# ============================================================================
# DATA PREPARATION
# ============================================================================
# This file contains data loading, aggregation, feature engineering,
# and preprocessing for award prediction
# ============================================================================

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# ============================================================================
# CONFIGURATION
# ============================================================================

OUTPUT_DIR = "treated_csv"
EPSILON = 1e-6

# ============================================================================
# LOAD PROCESSED DATASETS
# ============================================================================


def load_processed_datasets():
    """Load preprocessed datasets from processed_data folder"""
    datasets = {}
    datasets["awards_players"] = pd.read_csv(
        "../processed_data/awards_players_only.csv"
    )
    datasets["awards_coaches"] = pd.read_csv(
        "../processed_data/awards_coaches_only.csv"
    )
    datasets["coaches"] = pd.read_csv("../processed_data/coaches.csv")
    datasets["players"] = pd.read_csv("../processed_data/players.csv")
    datasets["players_teams"] = pd.read_csv("../processed_data/players_teams.csv")
    print("Datasets loaded successfully!")
    return datasets


# ============================================================================
# AGGREGATE PLAYERS_TEAMS DATA
# ============================================================================


def aggregate_players_teams(players_teams_df):
    """Aggregate players_teams data by player and year with post-season stats"""

    multi_team = players_teams_df.groupby(["playerID", "year"]).size()
    multi_team_count = (multi_team > 1).sum()

    agg_dict = {}

    # Regular season columns to sum
    sum_cols = [
        "GP",
        "GS",
        "minutes",
        "points",
        "oRebounds",
        "dRebounds",
        "rebounds",
        "assists",
        "steals",
        "blocks",
        "turnovers",
        "PF",
        "fgAttempted",
        "fgMade",
        "ftAttempted",
        "ftMade",
        "threeAttempted",
        "threeMade",
    ]

    # Post-season columns to sum
    post_cols = [
        "PostGP",
        "PostGS",
        "PostMinutes",
        "PostPoints",
        "PostoRebounds",
        "PostdRebounds",
        "PostRebounds",
        "PostAssists",
        "PostSteals",
        "PostBlocks",
        "PostTurnovers",
        "PostPF",
        "PostfgAttempted",
        "PostfgMade",
        "PostftAttempted",
        "PostftMade",
        "PostthreeAttempted",
        "PostthreeMade",
    ]

    # Columns to keep first value
    first_cols = ["tmID", "lgID"]

    for col in sum_cols:
        if col in players_teams_df.columns:
            agg_dict[col] = "sum"

    for col in post_cols:
        if col in players_teams_df.columns:
            agg_dict[col] = "sum"

    for col in first_cols:
        if col in players_teams_df.columns:
            agg_dict[col] = "last"

    # Aggregate
    players_aggregated = (
        players_teams_df.groupby(["playerID", "year"]).agg(agg_dict).reset_index()
    )

    # Calculate shooting percentages for regular season
    if (
        "fgMade" in players_aggregated.columns
        and "fgAttempted" in players_aggregated.columns
    ):
        players_aggregated["fgPct"] = (
            players_aggregated["fgMade"] / players_aggregated["fgAttempted"]
        )
        players_aggregated["fgPct"] = players_aggregated["fgPct"].fillna(0)

    if (
        "ftMade" in players_aggregated.columns
        and "ftAttempted" in players_aggregated.columns
    ):
        players_aggregated["ftPct"] = (
            players_aggregated["ftMade"] / players_aggregated["ftAttempted"]
        )
        players_aggregated["ftPct"] = players_aggregated["ftPct"].fillna(0)

    if (
        "threeMade" in players_aggregated.columns
        and "threeAttempted" in players_aggregated.columns
    ):
        players_aggregated["threePct"] = (
            players_aggregated["threeMade"] / players_aggregated["threeAttempted"]
        )
        players_aggregated["threePct"] = players_aggregated["threePct"].fillna(0)

    # Calculate shooting percentages for post-season
    if (
        "PostfgMade" in players_aggregated.columns
        and "PostfgAttempted" in players_aggregated.columns
    ):
        players_aggregated["PostfgPct"] = (
            players_aggregated["PostfgMade"] / players_aggregated["PostfgAttempted"]
        )
        players_aggregated["PostfgPct"] = players_aggregated["PostfgPct"].fillna(0)

    if (
        "PostftMade" in players_aggregated.columns
        and "PostftAttempted" in players_aggregated.columns
    ):
        players_aggregated["PostftPct"] = (
            players_aggregated["PostftMade"] / players_aggregated["PostftAttempted"]
        )
        players_aggregated["PostftPct"] = players_aggregated["PostftPct"].fillna(0)

    if (
        "PostthreeMade" in players_aggregated.columns
        and "PostthreeAttempted" in players_aggregated.columns
    ):
        players_aggregated["PostthreePct"] = (
            players_aggregated["PostthreeMade"]
            / players_aggregated["PostthreeAttempted"]
        )
        players_aggregated["PostthreePct"] = players_aggregated["PostthreePct"].fillna(
            0
        )

    # Calculate per-game stats for regular season
    per_game_cols = [
        "points",
        "rebounds",
        "assists",
        "steals",
        "blocks",
        "turnovers",
        "minutes",
    ]

    for col in per_game_cols:
        if col in players_aggregated.columns and "GP" in players_aggregated.columns:
            players_aggregated[f"{col}_per_game"] = (
                players_aggregated[col] / players_aggregated["GP"]
            )
            players_aggregated[f"{col}_per_game"] = players_aggregated[
                f"{col}_per_game"
            ].fillna(0)

    # Calculate per-game stats for post-season
    post_per_game_cols = [
        "PostPoints",
        "PostRebounds",
        "PostAssists",
        "PostSteals",
        "PostBlocks",
        "PostTurnovers",
        "PostMinutes",
    ]

    for col in post_per_game_cols:
        if col in players_aggregated.columns and "PostGP" in players_aggregated.columns:
            players_aggregated[f"{col}_per_game"] = (
                players_aggregated[col] / players_aggregated["PostGP"]
            )
            players_aggregated[f"{col}_per_game"] = players_aggregated[
                f"{col}_per_game"
            ].fillna(0)

    print(f"✅ Aggregation complete:")
    print(f"   Original records: {len(players_teams_df)}")
    print(f"   Aggregated records: {len(players_aggregated)}")
    print(f"   Multi-team players: {multi_team_count}")
    print(f"   Columns created: {len(players_aggregated.columns)}")

    return players_aggregated


# ============================================================================
# MERGE DATASETS
# ============================================================================


def merge_players_with_bio(players_aggregated, players_df):
    """Merge aggregated player data with player biographical info"""

    if "bioID" in players_df.columns:
        players_df = players_df.rename(columns={"bioID": "playerID"})

    players_complete = players_aggregated.merge(players_df, on="playerID", how="left")

    return players_complete


# ============================================================================
# MERGE AWARDS WITH PLAYER/COACH DATA
# ============================================================================


def merge_awards_with_players(players_complete, player_awards_df):
    """Add award columns to player data"""
    players_with_awards = players_complete.copy()

    unique_player_awards = player_awards_df["award"].unique()

    for award in unique_player_awards:
        col_name = f"won_{award.replace(' ', '_').replace('-', '_').lower()}"

        award_winners = player_awards_df[player_awards_df["award"] == award][
            ["playerID", "year"]
        ].copy()
        award_winners[col_name] = 1

        players_with_awards = players_with_awards.merge(
            award_winners, on=["playerID", "year"], how="left"
        )

        players_with_awards[col_name] = (
            players_with_awards[col_name].fillna(0).astype(int)
        )

    return players_with_awards


def merge_awards_with_coaches(coaches_df, coach_awards_df):
    """Add award columns to coach data"""
    coaches_with_awards = coaches_df.copy()

    col_name = "won_coach_of_the_year"

    award_winners = coach_awards_df[["coachID", "year"]].copy()
    award_winners[col_name] = 1

    coaches_with_awards = coaches_with_awards.merge(
        award_winners, on=["coachID", "year"], how="left"
    )

    coaches_with_awards[col_name] = coaches_with_awards[col_name].fillna(0).astype(int)

    return coaches_with_awards


# ============================================================================
# DATA VERIFICATION
# ============================================================================


def verify_data_quality(datasets):
    """Verify data completeness and quality"""

    print("## 1. Completeness Verification 📊")
    print("---")

    player_bio_cols = ["pos", "height", "weight"]
    print("Player Missing Biographical Data (before imputation):")
    available_cols = [
        col for col in player_bio_cols if col in datasets["players_with_awards"].columns
    ]
    if available_cols:
        print(
            datasets["players_with_awards"][available_cols]
            .isnull()
            .sum()
            .rename("Missing Count")
        )

    award_cols_p = [
        col for col in datasets["players_with_awards"].columns if "won_" in col
    ]
    award_cols_c = [
        col for col in datasets["coaches_with_awards"].columns if "won_" in col
    ]

    print(
        f"\nMissing Player Award Indicators (Expected 0): {datasets['players_with_awards'][award_cols_p].isnull().sum().sum()}"
    )
    print(
        f"Missing Coach Award Indicators (Expected 0): {datasets['coaches_with_awards'][award_cols_c].isnull().sum().sum()}"
    )


# ============================================================================
# AWARD-SPECIFIC FEATURE ENGINEERING
# ============================================================================


def safe_division_processing(df):
    """Handle division by zero cases"""
    df = df.copy()
    df["GP"] = df["GP"].replace(0, 1)
    df["turnovers_per_game"] = df["turnovers_per_game"].replace(0, 1)
    df["PostPF"] = df["PostPF"].replace(0, EPSILON)
    return df


def create_impact_score(df):
    """Create impact score feature"""
    df["impact_score"] = (
        df["points"]
        + df["rebounds"]
        + df["assists"]
        + df["steals"]
        + df["blocks"]
        + df["threeMade"]
        + df["fgMade"]
        + df["ftMade"]
        - df["turnovers"] * 4
        - df["PF"] * 3
    ) + (
        df["PostPoints"]
        + df["PostRebounds"]
        + df["PostAssists"]
        + df["PostSteals"]
        + df["PostBlocks"]
        + df["PostthreeMade"]
        + df["PostfgMade"]
        + df["PostftMade"]
        - df["PostTurnovers"] * 4
        - df["PostPF"] * 3
    )
    df.replace([np.inf, -np.inf], 0, inplace=True)
    return df


# ============================================================================
# ENHANCED FEATURE ENGINEERING
# ============================================================================


def add_efficiency_features(df):
    """
    Add advanced efficiency metrics used in basketball analytics
    """
    df = df.copy()

    # True Shooting Percentage (TS%)
    # TS% = Points / (2 × (FGA + 0.44 × FTA))
    df["ts_attempts"] = 2 * (df["fgAttempted"] + 0.44 * df["ftAttempted"])
    df["true_shooting_pct"] = np.where(
        df["ts_attempts"] > 0, df["points"] / df["ts_attempts"], 0
    )

    # Assist-to-Turnover Ratio
    df["assist_turnover_ratio"] = np.where(
        df["turnovers"] > 0,
        df["assists"] / df["turnovers"],
        df["assists"],  # If no turnovers, just use assists
    )

    # Rebound Rate (Offensive + Defensive combined per game)
    df["rebound_rate"] = df["rebounds_per_game"]

    # Steal + Block Rate (Defensive impact per game)
    df["defensive_plays_per_game"] = df["steals_per_game"] + df["blocks_per_game"]

    # Points per Shot Attempt (Efficiency)
    df["points_per_shot"] = np.where(
        df["fgAttempted"] > 0, df["points"] / df["fgAttempted"], 0
    )

    # Usage Rate Proxy (shot attempts + free throw attempts + turnovers per minute)
    df["usage_proxy"] = np.where(
        df["minutes"] > 0,
        (df["fgAttempted"] + df["ftAttempted"] + df["turnovers"]) / df["minutes"],
        0,
    )

    # Double-Double Potential (high in both scoring and rebounding/assists)
    df["double_double_score"] = (
        np.minimum(df["points_per_game"], 10)
        / 10
        * np.maximum(
            np.minimum(df["rebounds_per_game"], 10) / 10,
            np.minimum(df["assists_per_game"], 10) / 10,
        )
    )

    # Starter Ratio (Games Started / Games Played)
    df["starter_ratio"] = np.where(df["GP"] > 0, df["GS"] / df["GP"], 0)

    # Minutes per Game already exists, but let's ensure it's there
    if (
        "minutes_per_game" not in df.columns
        and "minutes" in df.columns
        and "GP" in df.columns
    ):
        df["minutes_per_game"] = df["minutes"] / df["GP"]

    df.replace([np.inf, -np.inf], 0, inplace=True)
    df = df.fillna(0)

    print(f"✅ Added {8} efficiency features")
    return df


def add_league_rankings(df):
    """
    Add league rankings and percentiles within each year
    These are crucial as award voters compare players within the same season
    """
    df = df.copy()

    # Key stats to rank
    stats_to_rank = [
        "points_per_game",
        "rebounds_per_game",
        "assists_per_game",
        "steals_per_game",
        "blocks_per_game",
        "minutes_per_game",
        "fgPct",
        "ftPct",
        "threePct",
        "true_shooting_pct",
        "assist_turnover_ratio",
        "impact_score",
    ]

    # Filter to only stats that exist
    available_stats = [s for s in stats_to_rank if s in df.columns]

    for stat in available_stats:
        # Rank within year (1 = best)
        rank_col = f"{stat}_rank"
        df[rank_col] = df.groupby("year")[stat].rank(ascending=False, method="min")

        # Percentile within year (100 = top, 0 = bottom)
        pct_col = f"{stat}_percentile"
        df[pct_col] = df.groupby("year")[stat].rank(pct=True) * 100

        # Z-score within year (how many std above average)
        zscore_col = f"{stat}_zscore"
        df[zscore_col] = df.groupby("year")[stat].transform(
            lambda x: (x - x.mean()) / (x.std() + EPSILON)
        )

    # Create "elite" flags (top 10% in key stats)
    if "points_per_game_percentile" in df.columns:
        df["elite_scorer"] = (df["points_per_game_percentile"] >= 90).astype(int)
    if "rebounds_per_game_percentile" in df.columns:
        df["elite_rebounder"] = (df["rebounds_per_game_percentile"] >= 90).astype(int)
    if "assists_per_game_percentile" in df.columns:
        df["elite_passer"] = (df["assists_per_game_percentile"] >= 90).astype(int)

    # Multi-category excellence (elite in 2+ categories)
    elite_cols = [c for c in df.columns if c.startswith("elite_")]
    if elite_cols:
        df["multi_elite"] = df[elite_cols].sum(axis=1)

    df.replace([np.inf, -np.inf], 0, inplace=True)
    df = df.fillna(0)

    print(
        f"✅ Added league rankings for {len(available_stats)} stats ({len(available_stats) * 3} features)"
    )
    return df


def add_career_features(df):
    """
    Add career trajectory and historical performance features
    """
    df = df.copy()
    df = df.sort_values(["playerID", "year"])

    # Career year count
    df["career_year"] = df.groupby("playerID").cumcount() + 1

    # Previous year stats (for comparison)
    key_stats = [
        "points_per_game",
        "rebounds_per_game",
        "assists_per_game",
        "impact_score",
    ]
    available_key_stats = [s for s in key_stats if s in df.columns]

    for stat in available_key_stats:
        # Previous year value
        df[f"{stat}_prev_year"] = df.groupby("playerID")[stat].shift(1)

        # Year-over-year change
        df[f"{stat}_yoy_change"] = df[stat] - df[f"{stat}_prev_year"]

        # Year-over-year percentage change
        df[f"{stat}_yoy_pct_change"] = np.where(
            df[f"{stat}_prev_year"] > 0,
            (df[stat] - df[f"{stat}_prev_year"]) / df[f"{stat}_prev_year"],
            0,
        )

        # Career average so far
        df[f"{stat}_career_avg"] = df.groupby("playerID")[stat].transform(
            lambda x: x.expanding().mean()
        )

        # Above/below career average
        df[f"{stat}_vs_career_avg"] = df[stat] - df[f"{stat}_career_avg"]

    # Career Games Played (cumulative)
    if "GP" in df.columns:
        df["career_games"] = df.groupby("playerID")["GP"].cumsum()

    # Is this player's best season? (using impact_score)
    if "impact_score" in df.columns:
        df["career_best_season"] = (
            df.groupby("playerID")["impact_score"].transform(lambda x: x == x.cummax())
        ).astype(int)

    # Is player improving? (positive YoY change in impact score)
    if "impact_score_yoy_change" in df.columns:
        df["improving_player"] = (df["impact_score_yoy_change"] > 0).astype(int)

    df.replace([np.inf, -np.inf], 0, inplace=True)
    df = df.fillna(0)

    print(
        f"✅ Added career trajectory features for {len(available_key_stats)} key stats"
    )
    return df


def add_award_signal_features(df, award_type=None):
    """
    Add features specifically designed to capture award-winning patterns
    """
    df = df.copy()

    # All-around contribution score (weighted combination)
    if all(
        col in df.columns
        for col in ["points_per_game", "rebounds_per_game", "assists_per_game"]
    ):
        df["all_around_score"] = (
            df["points_per_game"] * 0.4
            + df["rebounds_per_game"] * 0.3
            + df["assists_per_game"] * 0.3
        )

    # Dominance Score (how far above average in multiple categories)
    zscore_cols = [c for c in df.columns if c.endswith("_zscore")]
    if zscore_cols:
        df["dominance_score"] = df[zscore_cols].clip(lower=0).sum(axis=1)

    # Consistency indicator (low std deviation in per-game stats - estimated via GP)
    if "GP" in df.columns:
        df["consistency_score"] = np.minimum(
            df["GP"] / 82, 1.0
        )  # Assume 82 game season max

    # Playoff performer bonus
    post_cols = ["PostPoints", "PostRebounds", "PostAssists"]
    available_post = [c for c in post_cols if c in df.columns]
    if available_post:
        df["playoff_contribution"] = df[available_post].sum(axis=1)
        df["made_playoffs"] = (df["playoff_contribution"] > 0).astype(int)

    # Scoring efficiency premium (high TS% + high volume)
    if all(col in df.columns for col in ["true_shooting_pct", "points_per_game"]):
        df["efficient_volume_scorer"] = df["true_shooting_pct"] * df["points_per_game"]

    df.replace([np.inf, -np.inf], 0, inplace=True)
    df = df.fillna(0)

    print(f"✅ Added award signal features")
    return df


def apply_enhanced_features(award_datasets):
    """
    Apply all enhanced features to award datasets
    """
    print("\n" + "=" * 80)
    print("🚀 APPLYING ENHANCED FEATURE ENGINEERING")
    print("=" * 80)

    for dataset_name, df in award_datasets.items():
        print(f"\n📌 Processing: {dataset_name}")
        original_cols = len(df.columns)

        # Skip coach dataset for player-specific features
        if dataset_name.startswith("coach"):
            print(f"   Skipping player features for coach dataset")
            continue

        # Add efficiency features
        df = add_efficiency_features(df)

        # Add league rankings
        df = add_league_rankings(df)

        # Add career features
        df = add_career_features(df)

        # Add award signal features
        df = add_award_signal_features(df, award_type=dataset_name)

        new_cols = len(df.columns)
        award_datasets[dataset_name] = df
        print(
            f"   Total features: {original_cols} → {new_cols} (+{new_cols - original_cols})"
        )

    print("\n" + "=" * 80)
    print("✅ ENHANCED FEATURE ENGINEERING COMPLETE")
    print("=" * 80)

    return award_datasets


def engineer_award_features(award_datasets):
    """Create award-specific features for each dataset"""

    # MVP & Finals MVP
    for key in [
        "most_valuable_player",
        "wnba_finals_most_valuable_player",
        "all_star_game_most_valuable_player",
    ]:
        if key in award_datasets:
            df = award_datasets[key].copy()
            df = safe_division_processing(df)
            df = df.sort_values(["playerID", "year"])
            df = create_impact_score(df)
            print(f"Processed {key} dataset with new features.")
            award_datasets[key] = df.copy()

    # Defensive Player of the Year
    if "defensive_player_of_the_year" in award_datasets:
        df = award_datasets["defensive_player_of_the_year"].copy()
        df = safe_division_processing(df)
        df["defense_score"] = (
            df["steals"] + df["blocks"] + df["rebounds"] - df["PF"] * 3
        ) / (df["minutes"] / df["GP"])
        df.replace([np.inf, -np.inf], 0, inplace=True)
        award_datasets["defensive_player_of_the_year"] = df.copy()

    # Rookie of the Year
    if "rookie_of_the_year" in award_datasets:
        df = award_datasets["rookie_of_the_year"].copy()
        df["is_rookie"] = (
            df["year"] == df.groupby("playerID")["year"].transform("min")
        ).astype(int)
        df["rookie_impact"] = (
            df["points"]
            + df["rebounds"]
            + df["assists"]
            + df["steals"]
            + df["blocks"]
            + df["threeMade"]
            + df["fgMade"]
            - df["turnovers"]
        ) * df["is_rookie"]
        award_datasets["rookie_of_the_year"] = df.copy()

    # Sixth Woman of the Year
    if "sixth_woman_of_the_year" in award_datasets:
        df = award_datasets["sixth_woman_of_the_year"].copy()
        df = safe_division_processing(df)
        df["bench_impact"] = (
            df["points"]
            + df["rebounds"]
            + df["assists"]
            + df["steals"]
            + df["blocks"]
            + df["threeMade"]
            - df["turnovers"]
        ) / (df["minutes"] / df["GP"])
        df.replace([np.inf, -np.inf], 0, inplace=True)
        award_datasets["sixth_woman_of_the_year"] = df.copy()

    # Kim Perrot Sportsmanship Award
    if "kim_perrot_sportsmanship_award" in award_datasets:
        df = award_datasets["kim_perrot_sportsmanship_award"].copy()
        df = safe_division_processing(df)
        df["discipline_score"] = 1 / ((df["PF"] / df["minutes"]) + EPSILON) + 1 / (
            (df["PostPF"] / df["PostMinutes"]) + EPSILON
        )
        df.replace([np.inf, -np.inf], 0, inplace=True)
        award_datasets["kim_perrot_sportsmanship_award"] = df.copy()

    # Most Improved Player
    if "most_improved_player" in award_datasets:
        df = award_datasets["most_improved_player"].copy()
        df = safe_division_processing(df)
        df = df.sort_values(["playerID", "year"])
        df = create_impact_score(df)
        df["impact_improvement"] = (
            df.groupby("playerID")["impact_score"].diff().fillna(0)
        )
        df.replace([np.inf, -np.inf], 0, inplace=True)
        award_datasets["most_improved_player"] = df.copy()
        print("Processed most_improved_player with impact improvement.")

    # Coach of the Year
    if "coach_of_the_year" in award_datasets:
        df = award_datasets["coach_of_the_year"].copy()
        df["win_ratio"] = (df["won"] - df["lost"]) + (
            df["post_wins"] - df["post_losses"]
        )
        df.replace([np.inf, -np.inf], 0, inplace=True)
        award_datasets["coach_of_the_year"] = df.copy()

    print("\n✅ Datasets with new features created:")
    print(list(award_datasets.keys()))

    return award_datasets


# ============================================================================
# SCALING
# ============================================================================


def apply_scaling(award_datasets):
    """Apply StandardScaler to numerical features"""

    print("=" * 80)
    print("⚖️  APPLYING STANDARDIZATION TO ALL DATASETS")
    print("=" * 80 + "\n")

    numerical_cols_to_scale = [
        "GP",
        "GS",
        "PostMinutes",
        "PostPoints_per_game",
        "PostRebounds_per_game",
        "PostAssists_per_game",
        "PostSteals_per_game",
        "PostBlocks_per_game",
        "PostfgPct",
        "Post3pPct",
        "PostftPct",
        "turnovers_per_game",
        "PostPF",
        "impact_score",
        "efficiency_score",
        "defense_score",
        "impact_improvement",
        "efficiency_improvement",
        "starter_ratio",
        "bench_impact",
        "discipline_score",
    ]

    scalers = {}

    for dataset_name, df in award_datasets.items():
        print(f"\n📌 Dataset: {dataset_name}")

        df_features = df.copy()
        scaling_features = [
            col for col in numerical_cols_to_scale if col in df_features.columns
        ]

        if not scaling_features:
            print("❌ No numeric features to scale in this dataset.")
            continue

        print(f"✅ {len(scaling_features)} features found to scale:")
        print(scaling_features)

        df_features[scaling_features] = df_features[scaling_features].replace(
            [np.inf, -np.inf], np.nan
        )
        df_features[scaling_features] = df_features[scaling_features].fillna(0)

        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df_features[scaling_features])

        df_scaled = pd.DataFrame(
            scaled_data,
            columns=[f"{col}_scaled" for col in scaling_features],
            index=df_features.index,
        )

        df_final = pd.concat([df_features, df_scaled], axis=1)

        award_datasets[dataset_name] = df_final.copy()
        scalers[dataset_name] = scaler

        print("📊 Quick verification (mean ~ 0, std ~ 1):")
        print(
            df_final[[f"{col}_scaled" for col in scaling_features]]
            .describe()
            .loc[["mean", "std"]]
        )

    print("\n✅ SCALING COMPLETED FOR ALL DATASETS.")

    return award_datasets, scalers


# ============================================================================
# FILTERING
# ============================================================================


def apply_universal_filtering(award_datasets):
    """Apply universal filtering to all datasets"""

    for dataset_name, df in award_datasets.items():
        df_filtered = df.copy()
        win_col = [col for col in df.columns if col.startswith("won_")][0]
        total_wins = df[win_col].sum()
        print(f"{dataset_name}: Total wins = {total_wins}")

        if dataset_name.startswith("coach"):
            df_filtered = df[df["won"] >= 10].copy()
        else:
            df_filtered = df[(df["GP"] >= 10) & (df["minutes_per_game"] > 0)].copy()

        total_wins = df_filtered[win_col].sum()
        print(f"{dataset_name}: Total wins after filtering = {total_wins}")
        award_datasets[dataset_name] = df_filtered

    return award_datasets


def apply_award_conditions(award_datasets):
    """Apply award-specific conditions for candidate filtering"""

    award_conditions = {
        "all_star_game_most_valuable_player": lambda df: df[
            df["impact_score"] >= df["impact_score"].quantile(0.50)
        ],
        "defensive_player_of_the_year": lambda df: df[
            df["defense_score"] >= df["defense_score"].quantile(0.50)
        ],
        "kim_perrot_sportsmanship_award": lambda df: df[
            df["discipline_score"] >= df["discipline_score"].quantile(0.30)
        ],
        "most_improved_player": lambda df: df[
            df["impact_improvement"] >= df["impact_improvement"].quantile(0.50)
        ],
        "most_valuable_player": lambda df: df[
            df["impact_score"] >= df["impact_score"].quantile(0.50)
        ],
        "rookie_of_the_year": lambda df: df[
            (df["is_rookie"] == 1)
            & (df["rookie_impact"] >= df["rookie_impact"].quantile(0.50))
        ],
        "sixth_woman_of_the_year": lambda df: df[
            df["bench_impact"] >= df["bench_impact"].quantile(0.50)
        ],
        "wnba_finals_most_valuable_player": lambda df: df[
            df["impact_score"] >= df["impact_score"].quantile(0.50)
        ],
        "coach_of_the_year": lambda df: df[
            df["win_ratio"] >= df["win_ratio"].quantile(0.5)
        ],
    }

    for dataset_name, df in award_datasets.items():
        win_col = [c for c in df.columns if c.startswith("won_")][0]
        print(f"{dataset_name}: Total wins in candidate pool = {df[win_col].sum()}")
        print(f"{dataset_name}: Total records in candidate pool = {len(df)}")
        collector = pd.DataFrame()

        for year in sorted(df["year"].unique()):
            df_year = df[df["year"] == year].copy()

            if df_year.empty:
                continue

            if dataset_name in award_conditions:
                df_candidates = award_conditions[dataset_name](df_year)
            else:
                df_candidates = df_year

            collector = pd.concat([collector, df_candidates])

        print(
            f"{dataset_name}: Total wins in filtered pool = {collector[win_col].sum()}"
        )
        print(f"{dataset_name}: Total records in filtered pool = {len(collector)}")

    return award_datasets


# ============================================================================
# TEMPORAL WINDOWING
# ============================================================================


def sliding_window_samples(df, window_size=4, min_years=5):
    """Create sliding window samples for temporal validation"""
    samples = []

    years = sorted(df["year"].unique())

    if len(years) < min_years:
        print("⚠️ Not enough years for windowing")
        return samples

    for i in range(window_size, len(years)):
        train_years = years[i - window_size : i]
        test_year = years[i]

        train_df = df[df["year"].isin(train_years)].copy()
        test_df = df[df["year"] == test_year].copy()

        samples.append(
            {
                "train_years": train_years,
                "test_year": test_year,
                "train_df": train_df,
                "test_df": test_df,
            }
        )

    return samples


def create_award_samples(award_datasets, window_size=4):
    """Create temporal samples for all award datasets"""
    award_samples = {}

    for dataset_name, df in award_datasets.items():
        sampled_sets = sliding_window_samples(df, window_size=window_size)
        award_samples[dataset_name] = sampled_sets
        print(f"{dataset_name}: {len(sampled_sets)} temporal samples created")

    return award_samples


# ============================================================================
# CREATE AWARD-SPECIFIC DATASETS
# ============================================================================


def create_award_datasets(players_with_awards, coaches_with_awards, output_dir):
    """Create separate dataset for each award type"""
    os.makedirs(output_dir, exist_ok=True)

    award_datasets = {}

    # Players
    player_award_cols = [
        col for col in players_with_awards.columns if col.startswith("won_")
    ]

    for col in player_award_cols:
        award_name = col.replace("won_", "")
        if award_name not in [
            "wnba_all_decade_team_honorable_mention",
            "wnba_all_decade_team",
        ]:
            award_df = players_with_awards.copy()
            other_award_cols = [c for c in player_award_cols if c != col]
            award_df = award_df.drop(columns=other_award_cols)

            award_datasets[award_name] = award_df

            output_path = os.path.join(output_dir, f"{award_name}_dataset.csv")
            award_df.to_csv(output_path, index=False)

            print(f"✅ Created dataset for: {award_name} | {award_df.shape}")

    # Coaches
    if "won_coach_of_the_year" in coaches_with_awards.columns:
        award_name = "coach_of_the_year"
        award_df = coaches_with_awards.copy()

        award_datasets[award_name] = award_df

        output_path = os.path.join(output_dir, f"{award_name}_dataset.csv")
        award_df.to_csv(output_path, index=False)

        print(f"✅ Created dataset for: {award_name} | {award_df.shape}")

    return award_datasets


# ============================================================================
# MAIN PREPARATION PIPELINE
# ============================================================================


def prepare_all_data():
    """Main function to run the entire data preparation pipeline"""

    # Setup
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_by_award = os.path.join(OUTPUT_DIR, "dataset_by_award")
    os.makedirs(output_by_award, exist_ok=True)

    # Load processed data
    datasets = load_processed_datasets()

    # Aggregate players_teams
    players_teams_df = datasets["players_teams"].copy()
    players_aggregated = aggregate_players_teams(players_teams_df)

    # Merge with player bio
    players_df = datasets["players"].copy()
    players_complete = merge_players_with_bio(players_aggregated, players_df)

    # Merge awards with players
    player_awards_df = datasets["awards_players"].copy()
    player_awards_df["award"] = player_awards_df["award"].replace(
        {"Kim Perrot Sportsmanship": "Kim Perrot Sportsmanship Award"}
    )
    players_with_awards = merge_awards_with_players(players_complete, player_awards_df)

    # Merge awards with coaches
    coaches_df = datasets["coaches"].copy()
    coach_awards_df = datasets["awards_coaches"].copy()
    coaches_with_awards = merge_awards_with_coaches(coaches_df, coach_awards_df)

    # Save merged datasets
    players_with_awards.to_csv(
        os.path.join(OUTPUT_DIR, "players_with_awards.csv"), index=False
    )
    coaches_with_awards.to_csv(
        os.path.join(OUTPUT_DIR, "coaches_with_awards.csv"), index=False
    )

    datasets["players_with_awards"] = players_with_awards
    datasets["coaches_with_awards"] = coaches_with_awards

    # Verify data quality
    verify_data_quality(datasets)

    # Create award-specific datasets
    award_datasets = create_award_datasets(
        players_with_awards, coaches_with_awards, output_by_award
    )

    # Feature engineering
    award_datasets = engineer_award_features(award_datasets)

    # Enhanced feature engineering (rankings, efficiency metrics, career trends)
    award_datasets = apply_enhanced_features(award_datasets)

    # Scaling
    award_datasets, scalers = apply_scaling(award_datasets)

    # Filtering
    award_datasets = apply_universal_filtering(award_datasets)
    award_datasets = apply_award_conditions(award_datasets)

    # Create temporal samples
    award_samples = create_award_samples(award_datasets, window_size=4)

    print("\n" + "=" * 80)
    print("DATA PREPARATION COMPLETE")
    print("=" * 80)

    return {
        "datasets": datasets,
        "award_datasets": award_datasets,
        "award_samples": award_samples,
        "scalers": scalers,
    }


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    results = prepare_all_data()

    # Access results
    datasets = results["datasets"]
    award_datasets = results["award_datasets"]
    award_samples = results["award_samples"]
    scalers = results["scalers"]

    print("\nPrepared datasets available:")
    print(f"  - award_datasets: {list(award_datasets.keys())}")
    print(f"  - award_samples: {list(award_samples.keys())}")
