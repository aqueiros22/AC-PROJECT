# ============================================================================
# DATA UNDERSTANDING
# ============================================================================
# This file contains data loading and exploratory analysis for award prediction
# ============================================================================

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100

# ============================================================================
# LOAD RAW DATASETS
# ============================================================================


def load_datasets():
    """Load all raw datasets from the data folder"""
    datasets = {}
    datasets["awards_players"] = pd.read_csv("../data/awards_players.csv")
    datasets["coaches"] = pd.read_csv("../data/coaches.csv")
    datasets["players"] = pd.read_csv("../data/players.csv")
    datasets["players_teams"] = pd.read_csv("../data/players_teams.csv")
    print("Datasets loaded successfully!")
    return datasets


# ============================================================================
# EXPLORE AWARDS DATASET
# ============================================================================


def explore_awards(datasets):
    """Explore the awards players dataset"""
    print("=== Awards Players Dataset ===")
    df = datasets["awards_players"]

    # Basic info
    print(f"Shape: {df.shape}")
    print(f"\nColumns: {df.columns.tolist()}")

    # Preview
    print("\nFirst few rows:")
    print(df.head())

    # Unique awards
    print("\nUnique awards:")
    print(df["award"].unique())

    # Check for null values
    print("\n=== Null Value Summary ===")
    print(df.isnull().sum())

    # Check for duplicates
    duplicate_count = df.duplicated().sum()
    print(f"\n=== Duplicate Check ===")
    print(f"Number of duplicate rows: {duplicate_count}")

    if duplicate_count > 0:
        print("\nExample duplicate rows:")
        print(df[df.duplicated()].head())

    return df


def visualize_awards(datasets):
    """Comprehensive Awards Dataset Visualizations"""
    awards_df = datasets["awards_players"].copy()

    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # 1. Award Frequency Distribution
    ax1 = fig.add_subplot(gs[0, :2])
    award_counts = awards_df["award"].value_counts()
    award_counts.plot(kind="barh", ax=ax1, color="steelblue")
    ax1.set_xlabel("Number of Times Awarded")
    ax1.set_ylabel("Award Type")
    ax1.set_title(
        "Award Frequency Distribution (All Time)", fontsize=12, fontweight="bold"
    )
    for i, v in enumerate(award_counts.values):
        ax1.text(v + 0.5, i, str(v), va="center")

    # 2. Awards Over Time
    ax2 = fig.add_subplot(gs[0, 2])
    awards_by_year = awards_df["year"].value_counts().sort_index()
    ax2.plot(
        awards_by_year.index,
        awards_by_year.values,
        marker="o",
        linewidth=2,
        color="darkgreen",
    )
    ax2.fill_between(
        awards_by_year.index, awards_by_year.values, alpha=0.3, color="lightgreen"
    )
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Total Awards")
    ax2.set_title("Total Awards per Year", fontsize=12, fontweight="bold")
    ax2.grid(True, alpha=0.3)

    # 3. Top Award Winners (All Awards)
    ax3 = fig.add_subplot(gs[1, :2])
    top_winners = awards_df["playerID"].value_counts().head(15)
    colors = plt.cm.viridis(np.linspace(0, 1, len(top_winners)))
    top_winners.plot(kind="bar", ax=ax3, color=colors)
    ax3.set_xlabel("Player ID")
    ax3.set_ylabel("Number of Awards")
    ax3.set_title("Top 15 Most Awarded Players/Coaches", fontsize=12, fontweight="bold")
    ax3.tick_params(axis="x", rotation=45)
    for i, v in enumerate(top_winners.values):
        ax3.text(i, v + 0.1, str(v), ha="center", va="bottom", fontweight="bold")

    # 4. Award Type Distribution (Pie Chart)
    ax4 = fig.add_subplot(gs[1, 2])
    top_5_awards = award_counts.head(5)
    others = award_counts[5:].sum()
    if others > 0:
        pie_data = pd.concat([top_5_awards, pd.Series({"Others": others})])
    else:
        pie_data = top_5_awards
    ax4.pie(pie_data, labels=pie_data.index, autopct="%1.1f%%", startangle=90)
    ax4.set_title(
        "Award Type Distribution\n(Top 5 + Others)", fontsize=12, fontweight="bold"
    )

    # 5. Player/Coach Award Concentration
    ax5 = fig.add_subplot(gs[2, 0])
    winner_award_counts = awards_df["playerID"].value_counts()
    concentration_data = winner_award_counts.value_counts().sort_index()
    ax5.bar(
        concentration_data.index,
        concentration_data.values,
        color="coral",
        edgecolor="black",
    )
    ax5.set_xlabel("Number of Awards Won")
    ax5.set_ylabel("Number of Players/Coaches")
    ax5.set_title(
        "Award Concentration\n(How many win X awards?)", fontsize=12, fontweight="bold"
    )
    ax5.grid(True, alpha=0.3, axis="y")

    # 6. Years with Most Awards
    ax6 = fig.add_subplot(gs[2, 1])
    top_years = awards_by_year.nlargest(10)
    top_years.plot(kind="bar", ax=ax6, color="purple")
    ax6.set_xlabel("Year")
    ax6.set_ylabel("Number of Awards")
    ax6.set_title("Top 10 Years by Award Count", fontsize=12, fontweight="bold")
    ax6.tick_params(axis="x", rotation=45)

    # 7. Award Timeline Heatmap
    ax7 = fig.add_subplot(gs[2, 2])
    pivot_data = awards_df.groupby(["year", "award"]).size().unstack(fill_value=0)
    top_awards = award_counts.head(8).index
    pivot_subset = pivot_data[top_awards]
    im = ax7.imshow(pivot_subset.T, cmap="YlOrRd", aspect="auto")
    ax7.set_xticks(range(len(pivot_subset.index)))
    ax7.set_xticklabels(pivot_subset.index, rotation=90, fontsize=8)
    ax7.set_yticks(range(len(pivot_subset.columns)))
    ax7.set_yticklabels(pivot_subset.columns, fontsize=8)
    ax7.set_xlabel("Year")
    ax7.set_title("Award Heatmap\n(Top 8 Awards)", fontsize=12, fontweight="bold")
    plt.colorbar(im, ax=ax7, label="Count")

    plt.suptitle(
        "Comprehensive Awards Dataset Analysis", fontsize=16, fontweight="bold", y=0.995
    )
    plt.show()

    # Print key insights
    print("=" * 80)
    print("KEY INSIGHTS FROM AWARDS DATA")
    print("=" * 80)

    print(
        f"\n1. Most Common Award: {award_counts.index[0]} ({award_counts.values[0]} times)"
    )
    print(f"2. Total Unique Winners: {awards_df['playerID'].nunique()}")
    print(
        f"3. Year Range: {awards_df['year'].min()} - {awards_df['year'].max()} ({awards_df['year'].nunique()} seasons)"
    )
    print(
        f"4. Average Awards per Year: {len(awards_df) / awards_df['year'].nunique():.1f}"
    )

    multi_winners = winner_award_counts[winner_award_counts > 1]
    print(
        f"\n5. Repeat Winners: {len(multi_winners)} players/coaches ({len(multi_winners)/len(winner_award_counts)*100:.1f}%)"
    )
    print(
        f"6. One-time Winners: {len(winner_award_counts[winner_award_counts == 1])} ({len(winner_award_counts[winner_award_counts == 1])/len(winner_award_counts)*100:.1f}%)"
    )

    most_awards = winner_award_counts.iloc[0]
    most_awarded_player = winner_award_counts.index[0]
    print(f"\n7. Most Awarded: {most_awarded_player} with {most_awards} awards")
    print(f"\n8. Award Diversity: {len(award_counts)} unique award types")


# ============================================================================
# EXPLORE PLAYERS DATASET
# ============================================================================


def explore_players(datasets):
    """Explore the players dataset with detailed analysis"""
    print("=" * 80)
    print("PLAYERS DATASET EXPLORATION - ENHANCED")
    print("=" * 80)

    players_df = datasets["players"].copy()

    print(f"\nShape: {players_df.shape}")
    print(f"\nColumns: {players_df.columns.tolist()}")

    print("\n=== First few rows ===")
    print(players_df.head())

    print("\n=== Data Types ===")
    print(players_df.dtypes)

    print("\n=== Basic Statistics (Numeric Columns) ===")
    print(players_df.describe())

    # Missing Values Analysis
    print("\n=== Missing Values ===")
    missing = players_df.isnull().sum()
    missing_pct = (missing / len(players_df) * 100).round(2)
    missing_df = pd.DataFrame(
        {
            "Column": missing.index,
            "Missing": missing.values,
            "Percentage": missing_pct.values,
        }
    )
    missing_df = missing_df.sort_values("Missing", ascending=False)

    if len(missing_df[missing_df["Missing"] > 0]) > 0:
        print(missing_df[missing_df["Missing"] > 0].to_string(index=False))
    else:
        print("✅ No missing values found")

    # Highly null columns
    highly_null = missing_df[missing_df["Percentage"] > 80]
    if len(highly_null) > 0:
        print("\n⚠️  Columns with >80% missing values (potentially removable):")
        print(highly_null.to_string(index=False))
    else:
        print("\n✅ No columns with excessive missing values")

    # Duplicate Rows
    print("\n=== Duplicates ===")
    duplicates = players_df.duplicated().sum()
    if duplicates > 0:
        print(f"⚠️  Found {duplicates} duplicate rows")
        print(players_df[players_df.duplicated()].head())
    else:
        print("✅ No duplicates found")

    # Cardinality Overview
    print("\n=== Column Uniqueness Overview ===")
    cardinality = players_df.nunique().sort_values(ascending=False)
    cardinality_df = pd.DataFrame(
        {
            "Column": cardinality.index,
            "Unique Values": cardinality.values,
            "Unique %": (cardinality.values / len(players_df) * 100).round(2),
        }
    )
    print(cardinality_df.to_string(index=False))

    # Potential ID columns
    print("\n=== Potential ID Columns ===")
    id_columns = [col for col in players_df.columns if "ID" in col or "id" in col]
    if id_columns:
        for id_col in id_columns:
            print(f"Unique values in '{id_col}': {players_df[id_col].nunique()}")
    else:
        print("No clear ID column found")

    # Low-Information Columns
    print("\n=== Low-Information Columns ===")
    single_value_cols = [
        col for col in players_df.columns if players_df[col].nunique() == 1
    ]
    if single_value_cols:
        print(f"⚠️  Columns with only one unique value: {single_value_cols}")
    else:
        print("✅ No columns with a single unique value")

    # Categorical Columns
    print("\n=== Categorical Columns Summary ===")
    cat_cols = players_df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        print(f"\n▶ {col}")
        print(players_df[col].value_counts(dropna=False).head(5))

    print("\n=== Exploration Summary ===")
    print(f"Total Columns: {len(players_df.columns)}")
    print(f"Columns with Missing Values: {len(missing_df[missing_df['Missing'] > 0])}")
    print(f"Columns with Single Value: {len(single_value_cols)}")
    print(f"Potential ID Columns: {id_columns}")

    return players_df


# ============================================================================
# EXPLORE PLAYERS_TEAMS DATASET
# ============================================================================


def explore_players_teams(datasets):
    """Explore players_teams dataset"""
    print("=" * 80)
    print("PLAYERS_TEAMS DATASET EXPLORATION")
    print("=" * 80)

    players_teams_df = datasets["players_teams"].copy()

    print(f"\nShape: {players_teams_df.shape}")
    print(f"\nColumns: {players_teams_df.columns.tolist()}")

    print("\n=== First few rows ===")
    print(players_teams_df.head(10))

    print("\n=== Data Types ===")
    print(players_teams_df.dtypes)

    print("\n=== Basic Statistics (Numeric Columns) ===")
    print(players_teams_df.describe())

    print("\n=== Missing Values ===")
    missing = players_teams_df.isnull().sum()
    missing_pct = (missing / len(players_teams_df) * 100).round(2)
    missing_df = pd.DataFrame(
        {
            "Column": missing.index,
            "Missing": missing.values,
            "Percentage": missing_pct.values,
        }
    )
    missing_df = missing_df[missing_df["Missing"] > 0].sort_values(
        "Missing", ascending=False
    )

    if len(missing_df) > 0:
        print(missing_df.to_string(index=False))
    else:
        print("No missing values found")

    print("\n=== Duplicates ===")
    duplicates = players_teams_df.duplicated().sum()
    print(f"Number of duplicate rows: {duplicates}")

    print(f"\n=== Key Statistics ===")
    print(f"Total unique players: {players_teams_df['playerID'].nunique()}")
    print(f"Total unique teams: {players_teams_df['tmID'].nunique()}")
    print(f"Total unique years: {players_teams_df['year'].nunique()}")
    print(
        f"Year range: {players_teams_df['year'].min()} - {players_teams_df['year'].max()}"
    )

    # Multi-team players
    print("\n=== Players with Multiple Teams in Same Year ===")
    player_year_teams = players_teams_df.groupby(["playerID", "year"])["tmID"].count()
    multi_team_players = player_year_teams[player_year_teams > 1]
    print(
        f"Number of player-year combinations with multiple teams: {len(multi_team_players)}"
    )

    if len(multi_team_players) > 0:
        print("\nExamples:")
        print(multi_team_players.head(10))

    return players_teams_df


def visualize_players_teams(datasets):
    """Comprehensive Players_Teams Visualizations"""
    players_teams_df = datasets["players_teams"].copy()

    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)

    # 1. Distribution of Games Played
    ax1 = fig.add_subplot(gs[0, 0])
    if "GP" in players_teams_df.columns:
        players_teams_df["GP"].hist(
            bins=30, ax=ax1, color="steelblue", edgecolor="black"
        )
        ax1.set_xlabel("Games Played")
        ax1.set_ylabel("Frequency")
        ax1.set_title("Distribution of Games Played", fontweight="bold")
        ax1.axvline(
            players_teams_df["GP"].median(),
            color="red",
            linestyle="--",
            label=f'Median: {players_teams_df["GP"].median():.0f}',
        )
        ax1.legend()

    # 2. Points Distribution
    ax2 = fig.add_subplot(gs[0, 1])
    if "points" in players_teams_df.columns:
        players_teams_df["points"].hist(
            bins=40, ax=ax2, color="green", edgecolor="black"
        )
        ax2.set_xlabel("Total Points")
        ax2.set_ylabel("Frequency")
        ax2.set_title("Distribution of Total Points Scored", fontweight="bold")
        ax2.axvline(
            players_teams_df["points"].median(),
            color="red",
            linestyle="--",
            label=f'Median: {players_teams_df["points"].median():.0f}',
        )
        ax2.legend()

    # 3. Field Goal Percentage
    ax3 = fig.add_subplot(gs[0, 2])
    if "fgPct" in players_teams_df.columns:
        fg_pct_clean = players_teams_df["fgPct"][
            (players_teams_df["fgPct"] > 0) & (players_teams_df["fgPct"] <= 1)
        ]
        fg_pct_clean.hist(bins=30, ax=ax3, color="purple", edgecolor="black")
        ax3.set_xlabel("Field Goal %")
        ax3.set_ylabel("Frequency")
        ax3.set_title("FG% Distribution (Valid Values)", fontweight="bold")
        ax3.axvline(
            fg_pct_clean.median(),
            color="red",
            linestyle="--",
            label=f"Median: {fg_pct_clean.median():.3f}",
        )
        ax3.legend()

    # 4. Player Activity Over Years
    ax4 = fig.add_subplot(gs[1, :2])
    if "year" in players_teams_df.columns:
        year_counts = players_teams_df["year"].value_counts().sort_index()
        ax4.plot(
            year_counts.index,
            year_counts.values,
            marker="o",
            linewidth=2,
            color="darkblue",
        )
        ax4.fill_between(year_counts.index, year_counts.values, alpha=0.3)
        ax4.set_xlabel("Year")
        ax4.set_ylabel("Number of Player-Team Records")
        ax4.set_title("Player Activity by Season", fontweight="bold")
        ax4.grid(True, alpha=0.3)

    # 5. Top 15 Teams by Player Count
    ax5 = fig.add_subplot(gs[1, 2])
    if "tmID" in players_teams_df.columns:
        top_teams = players_teams_df["tmID"].value_counts().head(15)
        top_teams.plot(kind="barh", ax=ax5, color="coral")
        ax5.set_xlabel("Number of Player Records")
        ax5.set_ylabel("Team")
        ax5.set_title("Top 15 Teams by Player Records", fontweight="bold")
        ax5.invert_yaxis()

    # 6. Minutes Played Distribution
    ax6 = fig.add_subplot(gs[2, 0])
    if "minutes" in players_teams_df.columns:
        players_teams_df["minutes"].hist(
            bins=40, ax=ax6, color="orange", edgecolor="black"
        )
        ax6.set_xlabel("Total Minutes")
        ax6.set_ylabel("Frequency")
        ax6.set_title("Distribution of Minutes Played", fontweight="bold")
        ax6.axvline(
            players_teams_df["minutes"].median(),
            color="red",
            linestyle="--",
            label=f'Median: {players_teams_df["minutes"].median():.0f}',
        )
        ax6.legend()

    # 7. Assists vs Rebounds Scatter
    ax7 = fig.add_subplot(gs[2, 1])
    if "assists" in players_teams_df.columns and "rebounds" in players_teams_df.columns:
        sample_data = players_teams_df.sample(min(1000, len(players_teams_df)))
        ax7.scatter(
            sample_data["assists"],
            sample_data["rebounds"],
            alpha=0.5,
            s=20,
            color="teal",
        )
        ax7.set_xlabel("Assists")
        ax7.set_ylabel("Rebounds")
        ax7.set_title("Assists vs Rebounds (Sample)", fontweight="bold")
        ax7.grid(True, alpha=0.3)

    # 8. Defensive Stats Distribution
    ax8 = fig.add_subplot(gs[2, 2])
    if "steals" in players_teams_df.columns and "blocks" in players_teams_df.columns:
        data_to_plot = [
            players_teams_df["steals"].dropna(),
            players_teams_df["blocks"].dropna(),
        ]
        ax8.boxplot(data_to_plot, labels=["Steals", "Blocks"])
        ax8.set_ylabel("Count")
        ax8.set_title("Defensive Stats Distribution", fontweight="bold")
        ax8.grid(True, alpha=0.3, axis="y")

    # 9. Top 20 Players by Total Points
    ax9 = fig.add_subplot(gs[3, :2])
    if "points" in players_teams_df.columns:
        top_scorers = players_teams_df.groupby("playerID")["points"].sum().nlargest(20)
        top_scorers.plot(kind="barh", ax=ax9, color="darkred")
        ax9.set_xlabel("Total Points (All Seasons)")
        ax9.set_ylabel("Player ID")
        ax9.set_title("Top 20 All-Time Scorers", fontweight="bold")
        ax9.invert_yaxis()

    # 10. Correlation Heatmap
    ax10 = fig.add_subplot(gs[3, 2])
    numeric_cols = players_teams_df.select_dtypes(include=[np.number]).columns
    key_stats = [
        col
        for col in ["GP", "points", "assists", "rebounds", "steals", "blocks"]
        if col in numeric_cols
    ]
    if len(key_stats) > 1:
        corr_matrix = players_teams_df[key_stats].corr()
        im = ax10.imshow(corr_matrix, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)
        ax10.set_xticks(range(len(key_stats)))
        ax10.set_yticks(range(len(key_stats)))
        ax10.set_xticklabels(key_stats, rotation=45, ha="right", fontsize=8)
        ax10.set_yticklabels(key_stats, fontsize=8)
        ax10.set_title("Correlation: Key Stats", fontweight="bold", fontsize=10)
        for i in range(len(key_stats)):
            for j in range(len(key_stats)):
                ax10.text(
                    j,
                    i,
                    f"{corr_matrix.iloc[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=7,
                )
        plt.colorbar(im, ax=ax10, fraction=0.046, pad=0.04)

    plt.suptitle(
        "Comprehensive Players-Teams Dataset Analysis",
        fontsize=18,
        fontweight="bold",
        y=0.998,
    )
    plt.show()


def visualize_players_teams_outliers(datasets):
    """Outlier-Focused Visualization for Players-Teams"""
    print("=" * 80)
    print("PLAYERS_TEAMS DATASET VISUALIZATIONS (WITH OUTLIER ANALYSIS)")
    print("=" * 80)

    players_teams_df = datasets["players_teams"].copy()

    key_numeric = ["GP", "minutes", "points", "assists", "rebounds", "steals", "blocks"]
    key_numeric = [col for col in key_numeric if col in players_teams_df.columns]

    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(5, 3, hspace=0.4, wspace=0.3)

    # 1. Boxplots for key numeric stats
    ax1 = fig.add_subplot(gs[0, :])
    players_teams_df[key_numeric].boxplot(ax=ax1)
    ax1.set_title("Boxplot: Detecting Outliers in Player Stats", fontweight="bold")
    ax1.set_ylabel("Value (raw)")
    ax1.grid(True, alpha=0.3)

    # 2. Log-scale distributions
    skewed_cols = ["points", "minutes", "assists"]
    for i, col in enumerate([c for c in skewed_cols if c in players_teams_df.columns]):
        ax = fig.add_subplot(gs[1, i])
        data = players_teams_df[col]
        ax.hist(
            data[data > 0],
            bins=40,
            color="steelblue",
            edgecolor="black",
            alpha=0.7,
            log=True,
        )
        ax.set_title(f"{col} (Log-Scale Histogram)", fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Log Frequency")
        ax.axvline(
            data.median(),
            color="red",
            linestyle="--",
            label=f"Median: {data.median():.0f}",
        )
        ax.legend()

    # 3. Points vs Minutes
    ax4 = fig.add_subplot(gs[2, :2])
    if {"points", "minutes"}.issubset(players_teams_df.columns):
        ax4.scatter(
            players_teams_df["minutes"],
            players_teams_df["points"],
            alpha=0.5,
            s=25,
            color="teal",
        )
        ax4.set_xlabel("Minutes Played")
        ax4.set_ylabel("Points Scored")
        ax4.set_title(
            "Points vs Minutes — Identifying Over/Underperformers", fontweight="bold"
        )

        top_points = players_teams_df.nlargest(
            int(0.01 * len(players_teams_df)), "points"
        )
        ax4.scatter(
            top_points["minutes"],
            top_points["points"],
            color="red",
            edgecolor="black",
            s=50,
            label="Top 1% scorers",
        )
        ax4.legend()

    # 4. Defensive Stats Boxplots
    ax5 = fig.add_subplot(gs[2, 2])
    if {"steals", "blocks"}.issubset(players_teams_df.columns):
        ax5.boxplot(
            [players_teams_df["steals"], players_teams_df["blocks"]],
            labels=["Steals", "Blocks"],
        )
        ax5.set_title("Defensive Outliers (Steals & Blocks)", fontweight="bold")
        ax5.set_ylabel("Count")
        ax5.grid(True, alpha=0.3, axis="y")

    # Outlier detection summary
    print("\n=== OUTLIER DETECTION SUMMARY ===")
    for col in key_numeric:
        Q1 = players_teams_df[col].quantile(0.25)
        Q3 = players_teams_df[col].quantile(0.75)
        IQR = Q3 - Q1
        outlier_mask = (players_teams_df[col] < Q1 - 1.5 * IQR) | (
            players_teams_df[col] > Q3 + 1.5 * IQR
        )
        outliers_count = outlier_mask.sum()
        pct = outliers_count / len(players_teams_df) * 100
        print(f"{col:<10}: {outliers_count:>5} outliers ({pct:.2f}%)")

    plt.suptitle(
        "Players-Teams Dataset — Outlier-Focused Visualization",
        fontsize=18,
        fontweight="bold",
        y=0.998,
    )
    plt.show()


# ============================================================================
# EXPLORE COACHES DATASET
# ============================================================================


def explore_coaches(datasets):
    """Explore coaches dataset"""
    print("=" * 80)
    print("COACHES DATASET EXPLORATION")
    print("=" * 80)

    coaches_df = datasets["coaches"].copy()

    print(f"\nShape: {coaches_df.shape}")
    print(f"\nColumns: {coaches_df.columns.tolist()}")

    print("\n=== First few rows ===")
    print(coaches_df.head(10))

    print("\n=== Data Types ===")
    print(coaches_df.dtypes)

    print("\n=== Basic Statistics (Numeric Columns) ===")
    print(coaches_df.describe())

    print("\n=== Missing Values ===")
    missing = coaches_df.isnull().sum()
    missing_pct = (missing / len(coaches_df) * 100).round(2)
    missing_df = pd.DataFrame(
        {
            "Column": missing.index,
            "Missing": missing.values,
            "Percentage": missing_pct.values,
        }
    )
    missing_df = missing_df[missing_df["Missing"] > 0].sort_values(
        "Missing", ascending=False
    )
    if len(missing_df) > 0:
        print(missing_df.to_string(index=False))
    else:
        print("No missing values found")

    print("\n=== Duplicates ===")
    duplicates = coaches_df.duplicated().sum()
    print(f"Number of duplicate rows: {duplicates}")

    return coaches_df


def visualize_coaches(datasets):
    """Comprehensive Coaches Visualizations"""
    coaches_df = datasets["coaches"].copy()

    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)

    # 1. Distribution of Wins
    ax1 = fig.add_subplot(gs[0, 0])
    coaches_df["won"].hist(bins=25, ax=ax1, color="steelblue", edgecolor="black")
    ax1.set_xlabel("Wins")
    ax1.set_ylabel("Frequency")
    ax1.set_title("Distribution of Season Wins", fontweight="bold")
    ax1.axvline(
        coaches_df["won"].median(),
        color="red",
        linestyle="--",
        label=f'Median: {coaches_df["won"].median():.0f}',
    )
    ax1.legend()

    # 2. Distribution of Losses
    ax2 = fig.add_subplot(gs[0, 1])
    coaches_df["lost"].hist(bins=25, ax=ax2, color="coral", edgecolor="black")
    ax2.set_xlabel("Losses")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Distribution of Season Losses", fontweight="bold")
    ax2.axvline(
        coaches_df["lost"].median(),
        color="red",
        linestyle="--",
        label=f'Median: {coaches_df["lost"].median():.0f}',
    )
    ax2.legend()

    # 3. Win Percentage Distribution
    ax3 = fig.add_subplot(gs[0, 2])
    coaches_df["total_games"] = coaches_df["won"] + coaches_df["lost"]
    coaches_df["win_pct"] = coaches_df["won"] / coaches_df["total_games"]
    coaches_df["win_pct"].hist(bins=30, ax=ax3, color="green", edgecolor="black")
    ax3.set_xlabel("Win Percentage")
    ax3.set_ylabel("Frequency")
    ax3.set_title("Distribution of Win Percentage", fontweight="bold")
    ax3.axvline(
        coaches_df["win_pct"].median(),
        color="red",
        linestyle="--",
        label=f'Median: {coaches_df["win_pct"].median():.3f}',
    )
    ax3.legend()

    # 4. Coaching Records Over Years
    ax4 = fig.add_subplot(gs[1, :2])
    year_stats = (
        coaches_df.groupby("year").agg({"won": "mean", "lost": "mean"}).reset_index()
    )
    ax4.plot(
        year_stats["year"],
        year_stats["won"],
        marker="o",
        linewidth=2,
        color="green",
        label="Avg Wins",
    )
    ax4.plot(
        year_stats["year"],
        year_stats["lost"],
        marker="s",
        linewidth=2,
        color="red",
        label="Avg Losses",
    )
    ax4.fill_between(
        year_stats["year"], year_stats["won"], alpha=0.3, color="lightgreen"
    )
    ax4.fill_between(
        year_stats["year"], year_stats["lost"], alpha=0.3, color="lightcoral"
    )
    ax4.set_xlabel("Year")
    ax4.set_ylabel("Games")
    ax4.set_title("Average Wins and Losses by Season", fontweight="bold")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5. Top 15 Coaches by Total Wins
    ax5 = fig.add_subplot(gs[1, 2])
    top_coaches = coaches_df.groupby("coachID")["won"].sum().nlargest(15)
    top_coaches.plot(kind="barh", ax=ax5, color="darkgreen")
    ax5.set_xlabel("Total Wins")
    ax5.set_ylabel("Coach ID")
    ax5.set_title("Top 15 Coaches by Total Wins", fontweight="bold")
    ax5.invert_yaxis()

    # 6. Wins vs Losses Scatter
    ax6 = fig.add_subplot(gs[2, 0])
    ax6.scatter(coaches_df["won"], coaches_df["lost"], alpha=0.6, s=40, color="purple")
    ax6.plot(
        [0, coaches_df["won"].max()],
        [0, coaches_df["won"].max()],
        "r--",
        linewidth=2,
        label="Equal W-L",
    )
    ax6.set_xlabel("Wins")
    ax6.set_ylabel("Losses")
    ax6.set_title("Wins vs Losses (Each Season)", fontweight="bold")
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    # 7. Playoff Participation
    ax7 = fig.add_subplot(gs[2, 1])
    coaches_df["made_playoffs"] = (
        coaches_df["post_wins"].fillna(0) + coaches_df["post_losses"].fillna(0)
    ) > 0
    playoff_counts = coaches_df["made_playoffs"].value_counts()
    ax7.pie(
        playoff_counts,
        labels=["No Playoffs", "Made Playoffs"],
        autopct="%1.1f%%",
        colors=["lightcoral", "lightgreen"],
        startangle=90,
    )
    ax7.set_title("Playoff Participation Rate", fontweight="bold")

    # 8. Playoff Performance
    ax8 = fig.add_subplot(gs[2, 2])
    playoff_coaches = coaches_df[coaches_df["made_playoffs"] == True].copy()
    if len(playoff_coaches) > 0:
        playoff_coaches["playoff_wins"] = playoff_coaches["post_wins"].fillna(0)
        playoff_coaches["playoff_losses"] = playoff_coaches["post_losses"].fillna(0)
        ax8.boxplot(
            [playoff_coaches["playoff_wins"], playoff_coaches["playoff_losses"]],
            labels=["Playoff Wins", "Playoff Losses"],
        )
        ax8.set_ylabel("Games")
        ax8.set_title("Playoff Performance Distribution", fontweight="bold")
        ax8.grid(True, alpha=0.3, axis="y")

    # 9. Win Percentage by Era
    ax9 = fig.add_subplot(gs[3, :2])
    coaches_df["era"] = pd.cut(
        coaches_df["year"], bins=5, labels=["Era 1", "Era 2", "Era 3", "Era 4", "Era 5"]
    )
    era_win_pct = coaches_df.groupby("era")["win_pct"].mean()
    era_win_pct.plot(kind="bar", ax=ax9, color="teal", edgecolor="black")
    ax9.set_xlabel("Era")
    ax9.set_ylabel("Average Win Percentage")
    ax9.set_title("Average Win Percentage by Era", fontweight="bold")
    ax9.set_xticklabels(ax9.get_xticklabels(), rotation=0)
    ax9.grid(True, alpha=0.3, axis="y")

    # 10. Top Teams by Coaching Records
    ax10 = fig.add_subplot(gs[3, 2])
    top_teams = coaches_df.groupby("tmID")["won"].sum().nlargest(10)
    top_teams.plot(kind="barh", ax=ax10, color="orange")
    ax10.set_xlabel("Total Wins")
    ax10.set_ylabel("Team")
    ax10.set_title("Top 10 Teams by Coaching Wins", fontweight="bold")
    ax10.invert_yaxis()

    plt.suptitle(
        "Comprehensive Coaches Dataset Visualization",
        fontsize=18,
        fontweight="bold",
        y=0.998,
    )
    plt.show()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Load datasets
    datasets = load_datasets()

    # Explore and visualize awards
    explore_awards(datasets)
    visualize_awards(datasets)

    # Explore and visualize players
    explore_players(datasets)

    # Explore and visualize players_teams
    explore_players_teams(datasets)
    visualize_players_teams(datasets)
    visualize_players_teams_outliers(datasets)

    # Explore and visualize coaches
    explore_coaches(datasets)
    visualize_coaches(datasets)

    print("\n" + "=" * 80)
    print("DATA UNDERSTANDING COMPLETE")
    print("=" * 80)
