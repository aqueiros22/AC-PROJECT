# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from lightgbm import LGBMClassifier
from imblearn.combine import SMOTETomek

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100

# Load datasets
datasets = {}
datasets["awards_players"] = pd.read_csv("../data/awards_players.csv")
datasets["coaches"] = pd.read_csv("../data/coaches.csv")
datasets["players"] = pd.read_csv("../data/players.csv")
datasets["players_teams"] = pd.read_csv("../data/players_teams.csv")

print("Datasets loaded successfully!")

# Explore the awards datasets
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

# Comprehensive Awards Dataset Visualizations
awards_df = datasets["awards_players"].copy()

fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# 1. Award Frequency Distribution
ax1 = fig.add_subplot(gs[0, :2])
award_counts = awards_df["award"].value_counts()
award_counts.plot(kind="barh", ax=ax1, color="steelblue")
ax1.set_xlabel("Number of Times Awarded")
ax1.set_ylabel("Award Type")
ax1.set_title("Award Frequency Distribution (All Time)", fontsize=12, fontweight="bold")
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
# Group small categories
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

# 5. Player/Coach Award Concentration (Winners vs Total Awards)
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

# 7. Award Timeline Heatmap (Award Type vs Year)
ax7 = fig.add_subplot(gs[2, 2])
# Create pivot table for heatmap
pivot_data = awards_df.groupby(["year", "award"]).size().unstack(fill_value=0)
# Show only top 8 awards for readability
top_awards = award_counts.head(8).index
pivot_subset = pivot_data[top_awards]
# Plot heatmap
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
print(f"4. Average Awards per Year: {len(awards_df) / awards_df['year'].nunique():.1f}")

# Repeat winners analysis
multi_winners = winner_award_counts[winner_award_counts > 1]
print(
    f"\n5. Repeat Winners: {len(multi_winners)} players/coaches ({len(multi_winners)/len(winner_award_counts)*100:.1f}%)"
)
print(
    f"6. One-time Winners: {len(winner_award_counts[winner_award_counts == 1])} ({len(winner_award_counts[winner_award_counts == 1])/len(winner_award_counts)*100:.1f}%)"
)

# Most dominant winner
most_awards = winner_award_counts.iloc[0]
most_awarded_player = winner_award_counts.index[0]
print(f"\n7. Most Awarded: {most_awarded_player} with {most_awards} awards")

# Award diversity
print(f"\n8. Award Diversity: {len(award_counts)} unique award types")

# EXPLORE PLAYERS DATASET - ENHANCED ANALYSIS
# ===============================

print("=" * 80)
print("PLAYERS DATASET EXPLORATION - ENHANCED")
print("=" * 80)

players_df = datasets["players"].copy()

# Basic info
print(f"\nShape: {players_df.shape}")
print(f"\nColumns: {players_df.columns.tolist()}")

print("\n=== First few rows ===")
print(players_df.head())

print("\n=== Data Types ===")
print(players_df.dtypes)

print("\n=== Basic Statistics (Numeric Columns) ===")
print(players_df.describe())

# --- Missing Values Analysis ---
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

# Flag highly null columns
highly_null = missing_df[missing_df["Percentage"] > 80]
if len(highly_null) > 0:
    print("\n⚠️  Columns with >80% missing values (potentially removable):")
    print(highly_null.to_string(index=False))
else:
    print("\n✅ No columns with excessive missing values")

# --- Duplicate Rows ---
print("\n=== Duplicates ===")
duplicates = players_df.duplicated().sum()
if duplicates > 0:
    print(f"⚠️  Found {duplicates} duplicate rows")
    print(players_df[players_df.duplicated()].head())
else:
    print("✅ No duplicates found")

# --- Cardinality & Unique Value Checks ---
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

# Detect potential ID columns
print("\n=== Potential ID Columns ===")
id_columns = [col for col in players_df.columns if "ID" in col or "id" in col]
if id_columns:
    for id_col in id_columns:
        print(f"Unique values in '{id_col}': {players_df[id_col].nunique()}")
else:
    print("No clear ID column found")

# --- Columns with Single Unique Value (Useless) ---
print("\n=== Low-Information Columns ===")
single_value_cols = [
    col for col in players_df.columns if players_df[col].nunique() == 1
]
if single_value_cols:
    print(f"⚠️  Columns with only one unique value: {single_value_cols}")
else:
    print("✅ No columns with a single unique value")

# --- Categorical Columns Overview ---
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

# Check if there are null rows
null_rows = players_df[players_df.isnull().any(axis=1)]
if not null_rows.empty:
    print("\nRows with null values:")
    print(null_rows)
else:
    print("\nNo rows with null values found.")
    # Display the DataFrame info
    print("\nDataFrame Info:")
    players_df.info()


# Explore Players_Teams Dataset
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

if duplicates > 0:
    print(f"⚠️  Found {duplicates} duplicate rows")
else:
    print("No duplicates found")

print(f"\n=== Key Statistics ===")
print(f"Total unique players: {players_teams_df['playerID'].nunique()}")
print(f"Total unique teams: {players_teams_df['tmID'].nunique()}")
print(f"Total unique years: {players_teams_df['year'].nunique()}")
print(
    f"Year range: {players_teams_df['year'].min()} - {players_teams_df['year'].max()}"
)

# Check for players playing on multiple teams in the same year
print("\n=== Players with Multiple Teams in Same Year ===")
player_year_teams = players_teams_df.groupby(["playerID", "year"])["tmID"].count()
multi_team_players = player_year_teams[player_year_teams > 1]
print(
    f"Number of player-year combinations with multiple teams: {len(multi_team_players)}"
)

if len(multi_team_players) > 0:
    print("\nExamples:")
    print(multi_team_players.head(10))

# VISUALIZE PLAYERS_TEAMS DATASET
# ===============================

print("=" * 80)
print("PLAYERS_TEAMS DATASET VISUALIZATIONS")
print("=" * 80)

players_teams_df = datasets["players_teams"].copy()

# Create comprehensive visualization
fig = plt.figure(figsize=(18, 14))
gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)

# 1. Distribution of Games Played (GP)
ax1 = fig.add_subplot(gs[0, 0])
if "GP" in players_teams_df.columns:
    players_teams_df["GP"].hist(bins=30, ax=ax1, color="steelblue", edgecolor="black")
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
    players_teams_df["points"].hist(bins=40, ax=ax2, color="green", edgecolor="black")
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

# 3. Field Goal Percentage Distribution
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
        year_counts.index, year_counts.values, marker="o", linewidth=2, color="darkblue"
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
    players_teams_df["minutes"].hist(bins=40, ax=ax6, color="orange", edgecolor="black")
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
        sample_data["assists"], sample_data["rebounds"], alpha=0.5, s=20, color="teal"
    )
    ax7.set_xlabel("Assists")
    ax7.set_ylabel("Rebounds")
    ax7.set_title("Assists vs Rebounds (Sample)", fontweight="bold")
    ax7.grid(True, alpha=0.3)

# 8. Steals and Blocks Distribution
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
if "points" in players_teams_df.columns and "playerID" in players_teams_df.columns:
    top_scorers = players_teams_df.groupby("playerID")["points"].sum().nlargest(20)
    top_scorers.plot(kind="barh", ax=ax9, color="darkred")
    ax9.set_xlabel("Total Points (All Seasons)")
    ax9.set_ylabel("Player ID")
    ax9.set_title("Top 20 All-Time Scorers", fontweight="bold")
    ax9.invert_yaxis()
    for i, v in enumerate(top_scorers.values):
        ax9.text(v + 10, i, f"{int(v)}", va="center", fontsize=8)

# 10. Correlation Heatmap (Numeric Features)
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

    # Add correlation values
    for i in range(len(key_stats)):
        for j in range(len(key_stats)):
            text = ax10.text(
                j,
                i,
                f"{corr_matrix.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=7,
            )

    plt.colorbar(im, ax=ax10, fraction=0.046, pad=0.04)

# VISUALIZE PLAYERS_TEAMS DATASET (with Outlier Detection)
# =========================================================

print("=" * 80)
print("PLAYERS_TEAMS DATASET VISUALIZATIONS (WITH OUTLIER ANALYSIS)")
print("=" * 80)

players_teams_df = datasets["players_teams"].copy()

# Select key numeric columns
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

# 2. Log-scale distributions for skewed data (Points, Minutes, Assists)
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
        data.median(), color="red", linestyle="--", label=f"Median: {data.median():.0f}"
    )
    ax.legend()

# 3. Scatterplot: Points vs Minutes (to find outliers in efficiency)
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

    # Highlight top outliers (top 1%)
    top_points = players_teams_df.nlargest(int(0.01 * len(players_teams_df)), "points")
    ax4.scatter(
        top_points["minutes"],
        top_points["points"],
        color="red",
        edgecolor="black",
        s=50,
        label="Top 1% scorers",
    )
    ax4.legend()

# 4. Boxplots for Defensive Stats
ax5 = fig.add_subplot(gs[2, 2])
if {"steals", "blocks"}.issubset(players_teams_df.columns):
    ax5.boxplot(
        [players_teams_df["steals"], players_teams_df["blocks"]],
        labels=["Steals", "Blocks"],
    )
    ax5.set_title("Defensive Outliers (Steals & Blocks)", fontweight="bold")
    ax5.set_ylabel("Count")
    ax5.grid(True, alpha=0.3, axis="y")

# 6. Top Outlier Table (Statistical detection via IQR)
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

plt.suptitle(
    "Comprehensive Players-Teams Dataset Analysis",
    fontsize=18,
    fontweight="bold",
    y=0.998,
)
plt.show()

# Print Statistical Summary
print("\n" + "=" * 80)
print("KEY STATISTICS SUMMARY")
print("=" * 80)

if "points" in players_teams_df.columns:
    print(f"\n Points:")
    print(f"   Mean: {players_teams_df['points'].mean():.2f}")
    print(f"   Median: {players_teams_df['points'].median():.2f}")
    print(f"   Max: {players_teams_df['points'].max():.0f}")
    print(
        f"   Top scorer: {players_teams_df.loc[players_teams_df['points'].idxmax(), 'playerID']} with {players_teams_df['points'].max():.0f} points"
    )

if "GP" in players_teams_df.columns:
    print(f"\n Games Played:")
    print(f"   Mean: {players_teams_df['GP'].mean():.2f}")
    print(f"   Median: {players_teams_df['GP'].median():.0f}")
    print(f"   Max: {players_teams_df['GP'].max():.0f}")

if "fgPct" in players_teams_df.columns:
    fg_valid = players_teams_df["fgPct"][
        (players_teams_df["fgPct"] > 0) & (players_teams_df["fgPct"] <= 1)
    ]
    print(f"\nField Goal %:")
    print(f"   Mean: {fg_valid.mean():.3f}")
    print(f"   Median: {fg_valid.median():.3f}")
    print(f"   Best: {fg_valid.max():.3f}")

# Players with multiple team stints
if "playerID" in players_teams_df.columns and "year" in players_teams_df.columns:
    player_year_count = players_teams_df.groupby(["playerID", "year"]).size()
    multi_team_count = (player_year_count > 1).sum()
    print(f"\n Multi-Team Players:")
    print(f"   Player-years with multiple teams: {multi_team_count}")
    print(f"   Percentage: {(multi_team_count / len(player_year_count) * 100):.2f}%")

# Explore Coaches Dataset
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
if duplicates > 0:
    print(f"⚠️  Found {duplicates} duplicate rows")
else:
    print("No duplicates found")

# VISUALIZE COACHES DATASET
# ===============================

print("=" * 80)
print("COACHES DATASET VISUALIZATIONS")
print("=" * 80)

coaches_df = datasets["coaches"].copy()

# Create comprehensive visualization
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
ax4.fill_between(year_stats["year"], year_stats["won"], alpha=0.3, color="lightgreen")
ax4.fill_between(year_stats["year"], year_stats["lost"], alpha=0.3, color="lightcoral")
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
for i, v in enumerate(top_coaches.values):
    ax5.text(v + 1, i, f"{int(v)}", va="center", fontsize=8)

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

# 9. Win Percentage Distribution by Era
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
for i, v in enumerate(era_win_pct.values):
    ax9.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontweight="bold")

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

# Create Folder for treated csv
import os

output_dir = "treated_csv"
os.makedirs(output_dir, exist_ok=True)
# Empty folder before saving new files

# Import already processed datasets from processed_data folder
processed_data_dir = "../processed_data"

# Load datasets
datasets = {}
datasets["awards_players"] = pd.read_csv("../processed_data/awards_players_only.csv")
datasets["awards_coaches"] = pd.read_csv("../processed_data/awards_coaches_only.csv")
datasets["coaches"] = pd.read_csv("../processed_data/coaches.csv")
datasets["players"] = pd.read_csv("../processed_data/players.csv")
datasets["players_teams"] = pd.read_csv("../processed_data/players_teams.csv")

print("Datasets loaded successfully!")

# AGGREGATE PLAYERS_TEAMS DATA BY PLAYER AND YEAR (WITH POST-SEASON STATS)
# =========================================================================

players_teams_df = datasets["players_teams"].copy()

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

# Columns to keep first value (team info - we'll take the last team they played for)
first_cols = ["tmID", "lgID"]

# Add regular season columns
for col in sum_cols:
    if col in players_teams_df.columns:
        agg_dict[col] = "sum"

# Add post-season columns
for col in post_cols:
    if col in players_teams_df.columns:
        agg_dict[col] = "sum"

# Add first columns (last team)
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
        players_aggregated["PostthreeMade"] / players_aggregated["PostthreeAttempted"]
    )
    players_aggregated["PostthreePct"] = players_aggregated["PostthreePct"].fillna(0)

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

# MERGE PLAYERS_AGGREGATED WITH PLAYERS DATASET
# =============================================

players_df = datasets["players"].copy()


# Rename bioID to playerID for merging
if "bioID" in players_df.columns:
    players_df = players_df.rename(columns={"bioID": "playerID"})

# Merge the datasets, keeping all player-year records
players_complete = players_aggregated.merge(
    players_df,
    on="playerID",
    how="left",  # Keep all player-year records even if bio data is missing
)

# MERGE AWARDS WITH PLAYERS AND COACHES DATA (WITH BOOLEAN COLUMNS PER AWARD)
# ===========================================================================

# Load datasets
awards_df = datasets["awards_players"].copy()
coaches_df = datasets["coaches"].copy()

# --- Standardize award naming ---
awards_df["award"] = awards_df["award"].replace(
    {"Kim Perrot Sportsmanship": "Kim Perrot Sportsmanship Award"}
)

# --- Separate player and coach awards ---
player_awards_df = datasets["awards_players"].copy()
coach_awards_df = datasets["awards_coaches"].copy()

# ===================================
# PROCESS PLAYER AWARDS
# ===================================

players_with_awards = players_complete.copy()

unique_player_awards = player_awards_df["award"].unique()

for award in unique_player_awards:
    col_name = f"won_{award.replace(' ', '_').replace('-', '_').lower()}"

    # Get winners for this award
    award_winners = player_awards_df[player_awards_df["award"] == award][
        ["playerID", "year"]
    ].copy()
    award_winners[col_name] = 1

    # Merge with main dataset
    players_with_awards = players_with_awards.merge(
        award_winners, on=["playerID", "year"], how="left"
    )

    # Fill non-winners as 0
    players_with_awards[col_name] = players_with_awards[col_name].fillna(0).astype(int)

# Save to CSV
output_path = os.path.join(output_dir, "players_with_awards.csv")
players_with_awards.to_csv(output_path, index=False)

# Update datasets dictionary
datasets["players_with_awards"] = players_with_awards

# ===================================
# PROCESS COACH AWARDS
# ===================================

coaches_with_awards = coaches_df.copy()

# Create binary column for Coach of the Year award
col_name = "won_coach_of_the_year"

# Get winners for Coach of the Year (note: coach awards use 'coachID' column)
award_winners = coach_awards_df[["coachID", "year"]].copy()
award_winners = award_winners.rename(columns={"playerID": "coachID"})
award_winners[col_name] = 1

# Merge with main dataset
coaches_with_awards = coaches_with_awards.merge(
    award_winners, on=["coachID", "year"], how="left"
)

# Fill non-winners as 0
coaches_with_awards[col_name] = coaches_with_awards[col_name].fillna(0).astype(int)

# Update datasets dictionary
datasets["coaches_with_awards"] = coaches_with_awards

# Save to CSV
output_path = os.path.join(output_dir, "coaches_with_awards.csv")
coaches_with_awards.to_csv(output_path, index=False)

# Update datasets dictionary
datasets["coaches_with_awards"] = coaches_with_awards

print("## 1. Completeness Verification 📊")
print("---")

# 1A. Check for missing player biographical info (as noted in the report)
player_bio_cols = ["pos", "height", "weight"]
print("Player Missing Biographical Data (before imputation):")
print(
    datasets["players_with_awards"][player_bio_cols]
    .isnull()
    .sum()
    .rename("Missing Count")
)

# 1B. Check for missing award indicators (should be 0)
award_cols_p = [
    col for col in datasets["players_with_awards"].columns if "award_" in col
]
award_cols_c = [
    col for col in datasets["coaches_with_awards"].columns if "award_" in col
]

print(
    f"\nMissing Player Award Indicators (Expected 0): {datasets['players_with_awards'][award_cols_p].isnull().sum().sum()}"
)
print(
    f"Missing Coach Award Indicators (Expected 0): {datasets['coaches_with_awards'][award_cols_c].isnull().sum().sum()}"
)

# ============================================================================
# SECTION 2: ACCURACY/PLAUSIBILITY VERIFICATION
# ============================================================================
print("\n\n## 2. Accuracy/Plausibility Verification ✅")
print("---")


def verify_player_plausibility(df):
    """Check for implausible values in player data"""
    issues = {}

    # 2A. Negative statistics
    stat_cols = [
        "G",
        "PTS",
        "FG",
        "FGA",
        "FG3",
        "FG3A",
        "FT",
        "FTA",
        "ORB",
        "DRB",
        "TRB",
        "AST",
        "STL",
        "BLK",
        "TOV",
        "PF",
    ]
    available_stats = [col for col in stat_cols if col in df.columns]

    negative_stats = (df[available_stats] < 0).any(axis=1).sum()
    issues["negative_stats"] = negative_stats

    # 2B. Non-zero stats with zero games
    if "G" in df.columns and "PTS" in df.columns:
        zero_games_nonzero_stats = ((df["G"] == 0) & (df["PTS"] > 0)).sum()
        issues["zero_games_with_stats"] = zero_games_nonzero_stats

    # 2C. Shooting percentages out of range [0, 1]
    pct_cols = [
        col
        for col in df.columns
        if col.endswith("%") or col in ["FG_pct", "FG3_pct", "FT_pct"]
    ]
    if pct_cols:
        invalid_pct = ((df[pct_cols] < 0) | (df[pct_cols] > 1)).any(axis=1).sum()
        issues["invalid_percentages"] = invalid_pct

    # 2D. Made > Attempted (e.g., FG > FGA)
    made_attempted_pairs = [("FG", "FGA"), ("FG3", "FG3A"), ("FT", "FTA")]
    made_exceeds_attempted = 0
    for made, attempted in made_attempted_pairs:
        if made in df.columns and attempted in df.columns:
            made_exceeds_attempted += (df[made] > df[attempted]).sum()
    issues["made_exceeds_attempted"] = made_exceeds_attempted

    # 2E. Invalid age values
    if "Age" in df.columns:
        invalid_age = ((df["Age"] < 18) | (df["Age"] > 50)).sum()
        issues["invalid_age"] = invalid_age

    return issues


def verify_coach_plausibility(df):
    """Check for implausible values in coach data"""
    issues = {}

    # 2A. Negative W/L
    if "W" in df.columns and "L" in df.columns:
        negative_wl = (df[["W", "L"]] < 0).any(axis=1).sum()
        issues["negative_win_loss"] = negative_wl

    # 2B. Win percentage out of range
    if "W_pct" in df.columns:
        invalid_wpct = ((df["W_pct"] < 0) | (df["W_pct"] > 1)).sum()
        issues["invalid_win_pct"] = invalid_wpct

    # 2C. Wins + Losses mismatch with games
    if all(col in df.columns for col in ["W", "L", "G"]):
        wl_mismatch = (df["W"] + df["L"] != df["G"]).sum()
        issues["win_loss_game_mismatch"] = wl_mismatch

    return issues


print("\n### PLAYER DATA PLAUSIBILITY")
player_issues = verify_player_plausibility(datasets["players_with_awards"])
for issue, count in player_issues.items():
    status = "✓" if count == 0 else "⚠"
    print(f"{status} {issue.replace('_', ' ').title()}: {count}")

print("\n### COACH DATA PLAUSIBILITY")
coach_issues = verify_coach_plausibility(datasets["coaches_with_awards"])
for issue, count in coach_issues.items():
    status = "✓" if count == 0 else "⚠"
    print(f"{status} {issue.replace('_', ' ').title()}: {count}")

# ============================================================================
# SECTION 3: CONSISTENCY CHECKS
# ============================================================================
print("\n\n## 3. Consistency Checks 🔄")
print("---")


def check_consistency(df, dataset_name):
    """Verify data consistency and standardization"""
    print(f"\n### {dataset_name}")

    # 3A. Data type consistency
    print("\n#### Data Types:")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    object_cols = df.select_dtypes(include=["object"]).columns.tolist()
    print(f"  Numeric columns: {len(numeric_cols)}")
    print(f"  Text/Object columns: {len(object_cols)}")

    # 3B. Award column consistency (should be binary 0/1)
    award_cols = [
        col
        for col in df.columns
        if "award" in col.lower()
        or any(x in col for x in ["MVP", "DPOY", "ROY", "MIP", "All-Star"])
    ]

    if award_cols:
        print(f"\n#### Award Columns ({len(award_cols)} found):")
        inconsistent_awards = []
        for col in award_cols:
            unique_vals = df[col].dropna().unique()
            if not all(val in [0, 1, 0.0, 1.0] for val in unique_vals):
                inconsistent_awards.append(col)

        if inconsistent_awards:
            print(f"  ⚠ Inconsistent binary format: {inconsistent_awards}")
        else:
            print(f"  ✓ All award columns use binary format (0/1)")

    # 3C. ID uniqueness per season
    if "player_id" in df.columns or "Player" in df.columns:
        id_col = "player_id" if "player_id" in df.columns else "Player"
        if "Season" in df.columns:
            duplicates = df.duplicated(subset=[id_col, "Season"]).sum()
            print(f"\n#### ID-Season Uniqueness:")
            print(f"  Duplicate {id_col}-Season pairs: {duplicates}")

    # 3D. Multi-team aggregation check
    if "Tm" in df.columns:
        multi_team_marker = df["Tm"].str.contains("TOT", na=False).sum()
        print(f"\n#### Multi-Team Records:")
        print(f"  Records with 'TOT' marker: {multi_team_marker}")


check_consistency(datasets["players_with_awards"], "PLAYERS WITH AWARDS")
check_consistency(datasets["coaches_with_awards"], "COACHES WITH AWARDS")

# ============================================================================
# SECTION 4: UNIQUENESS / DUPLICATE DETECTION
# ============================================================================
print("\n\n## 4. Uniqueness / Duplicate Detection 🔍")
print("---")


def check_duplicates(df, dataset_name, key_cols):
    """Identify duplicate records based on key columns"""
    print(f"\n### {dataset_name}")

    # Overall duplicates
    total_duplicates = df.duplicated().sum()
    print(f"Complete duplicate rows: {total_duplicates}")

    # Key-based duplicates
    if all(col in df.columns for col in key_cols):
        key_duplicates = df.duplicated(subset=key_cols).sum()
        print(f"Duplicate {'+'.join(key_cols)}: {key_duplicates}")

        if key_duplicates > 0:
            print(f"\n⚠ Found {key_duplicates} duplicate entries:")
            dup_df = df[df.duplicated(subset=key_cols, keep=False)].sort_values(
                key_cols
            )
            print(dup_df[key_cols].head(10))
    else:
        print(f"⚠ Key columns {key_cols} not all present")


# Check player duplicates
player_keys = (
    ["player_id", "Season"]
    if "player_id" in datasets["players_with_awards"].columns
    else ["Player", "Season"]
)
check_duplicates(datasets["players_with_awards"], "PLAYERS WITH AWARDS", player_keys)

# Check coach duplicates
coach_keys = (
    ["coach_id", "Season"]
    if "coach_id" in datasets["coaches_with_awards"].columns
    else ["Coach", "Season"]
)
check_duplicates(datasets["coaches_with_awards"], "COACHES WITH AWARDS", coach_keys)


# ============================================================================
# SECTION 5: SPECIAL CONSIDERATIONS FOR AWARD MODELING
# ============================================================================
print("\n\n## 5. Special Considerations for Award Modeling 🏆")
print("---")


def analyze_award_patterns(df, dataset_name):
    """Analyze award distribution and multi-winner scenarios"""
    print(f"\n### {dataset_name}")

    award_cols = [
        col
        for col in df.columns
        if "award" in col.lower()
        or any(x in col for x in ["MVP", "DPOY", "ROY", "MIP", "All-Star", "All-WNBA"])
    ]

    if not award_cols:
        print("No award columns found")
        return

    print(f"\nAward Columns Analyzed: {len(award_cols)}")

    multi_winner_awards = []
    for col in award_cols:
        if col in df.columns:
            # Count winners per season
            if "Season" in df.columns:
                winners_per_season = df[df[col] == 1].groupby("Season").size()
                max_winners = (
                    winners_per_season.max() if len(winners_per_season) > 0 else 0
                )

                if max_winners > 1:
                    multi_winner_awards.append((col, max_winners))

    if multi_winner_awards:
        print(f"\n⚠ Multi-Winner Awards Detected ({len(multi_winner_awards)}):")
        for award, max_count in multi_winner_awards:
            print(f"  • {award}: Up to {max_count} winners per season")
        print("\n  → Recommendation: Use multi-label classification or ranking")
    else:
        print("\n✓ All awards have single winners per season")

    # Check for award winners with missing features
    print("\n#### Missing Features for Award Winners:")
    important_features = ["Age", "Pos", "Ht", "Wt", "PTS", "TRB", "AST"]
    available_features = [f for f in important_features if f in df.columns]

    for col in award_cols[:5]:  # Check top 5 awards
        if col in df.columns:
            winners = df[df[col] == 1]
            if len(winners) > 0:
                missing_counts = winners[available_features].isna().sum()
                if missing_counts.sum() > 0:
                    print(f"\n  {col} winners with missing data:")
                    print(missing_counts[missing_counts > 0].to_string())


analyze_award_patterns(datasets["players_with_awards"], "PLAYER AWARDS")
analyze_award_patterns(datasets["coaches_with_awards"], "COACH AWARDS")


# Identify all numerical features to be scaled
# Assuming all columns in X_train_resampled are numerical features for the model
numerical_cols = (
    datasets["players_with_awards"].select_dtypes(include=["number"]).columns.tolist()
)

# ===============================================
# 1. Standardization (Z-score Scaling)
# ===============================================

print("## 1. Applying Standardization (Mean=0, Std Dev=1)")
scaler_standard = StandardScaler()

# 1A. Fit on Training Data and Transform
X_standard_train = scaler_standard.fit_transform(
    datasets["players_with_awards"][numerical_cols]
)
X_standard_train = pd.DataFrame(X_standard_train, columns=numerical_cols)

# 1B. Transform Test Data (DO NOT FIT on test data)
X_standard_test = scaler_standard.transform(
    datasets["players_with_awards"][numerical_cols]
)
X_standard_test = pd.DataFrame(X_standard_test, columns=numerical_cols)

print(f"Standardized Training Data Shape: {X_standard_train.shape}")
print(f"Standardized Test Data Shape: {X_standard_test.shape}")
print(
    f"Mean of first feature in X_standard_train: {X_standard_train.iloc[:, 0].mean():.2f}"
)
print(
    f"Standard Deviation of first feature in X_standard_train: {X_standard_train.iloc[:, 0].std():.2f}"
)


# ===============================================
# 2. Normalization (Min-Max Scaling)
# ===============================================

print("\n## 2. Applying Normalization (Range [0, 1])")
scaler_minmax = MinMaxScaler()

# 2A. Fit on Training Data and Transform
X_normalized_train = scaler_minmax.fit_transform(X_standard_train[numerical_cols])
X_normalized_train = pd.DataFrame(X_normalized_train, columns=numerical_cols)

# 2B. Transform Test Data (DO NOT FIT on test data)
X_normalized_test = scaler_minmax.transform(X_standard_test[numerical_cols])
X_normalized_test = pd.DataFrame(X_normalized_test, columns=numerical_cols)

print(f"Normalized Training Data Shape: {X_normalized_train.shape}")
print(f"Normalized Test Data Shape: {X_normalized_test.shape}")
print(
    f"Min of first feature in X_normalized_train: {X_normalized_train.iloc[:, 0].min():.2f}"
)
print(
    f"Max of first feature in X_normalized_train: {X_normalized_train.iloc[:, 0].max():.2f}"
)

# ===============================================
# 3. Output Variables
# ===============================================

# These variables are now ready to be used with scale-sensitive models:
# X_standard_train, X_standard_test
# X_normalized_train, X_normalized_test
print(
    "\n✅ Rescaling complete. Two sets of rescaled dataframes are now available for model training."
)

# ================================
# CREATE DATASET FOR EACH AWARD
# ================================
output_dir = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "treated_csv", "dataset_by_award"
)
award_datasets = {}

# ----------- PLAYERS -----------
player_award_cols = [
    col for col in players_with_awards.columns if col.startswith("won_")
]

for col in player_award_cols:
    award_name = col.replace("won_", "")
    if award_name not in [
        "wnba_all_decade_team_honorable_mention",
        "wnba_all_decade_team",
    ]:

        # Dataset focado nesse award
        award_df = players_with_awards.copy()

        # Remover outras colunas de award para não poluir
        other_award_cols = [c for c in player_award_cols if c != col]
        award_df = award_df.drop(columns=other_award_cols)

        # Guardar em memória
        award_datasets[award_name] = award_df
        datasets[f"{award_name}_dataset"] = award_df

        # Guardar em CSV
        output_path = os.path.join(output_dir, f"{award_name}_dataset.csv")
        award_df.to_csv(output_path, index=False)

        print(f"✅ Criado dataset para: {award_name} | {award_df.shape}")


# ----------- COACHES -----------
if "won_coach_of_the_year" in coaches_with_awards.columns:

    award_name = "coach_of_the_year"
    award_df = coaches_with_awards.copy()

    # Guardar em memória
    award_datasets[award_name] = award_df
    datasets[f"{award_name}_dataset"] = award_df

    # Guardar em CSV
    output_path = os.path.join(output_dir, f"{award_name}_dataset.csv")
    award_df.to_csv(output_path, index=False)

    print(f"✅ Criado dataset para: {award_name} | {award_df.shape}")

# ===================================
# AWARD-SPECIFIC FEATURE ENGINEERING
# (Only for relevant datasets)
# ===================================

EPSILON = 1e-6


def safe_division_processing(df):
    df = df.copy()

    df["GP"] = df["GP"].replace(0, 1)
    df["turnovers_per_game"] = df["turnovers_per_game"].replace(0, 1)
    df["PostPF"] = df["PostPF"].replace(0, EPSILON)

    return df


# ======================================================
# MVP & Finals MVP
# ======================================================
for key in [
    "most_valuable_player",
    "wnba_finals_most_valuable_player",
    "all_star_game_most_valuable_player",
]:

    if key in award_datasets:
        df = award_datasets[key].copy()
        df = safe_division_processing(df)
        df = df.sort_values(["playerID", "year"])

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
        )  #

        df.replace([np.inf, -np.inf], 0, inplace=True)
        print(f"Processed {key} dataset with new features.")
        print(df.columns.tolist())

        award_datasets[key] = df.copy()


# ======================================================
# Defensive Player of the Year
# ======================================================
if "defensive_player_of_the_year" in award_datasets:

    df = award_datasets["defensive_player_of_the_year"].copy()
    df = safe_division_processing(df)

    df["defense_score"] = (
        df["steals"] + df["blocks"] + df["rebounds"] - df["PF"] * 3
    ) / (df["minutes"] / df["GP"])

    df.replace([np.inf, -np.inf], 0, inplace=True)

    award_datasets["defensive_player_of_the_year"] = df.copy()


# ======================================================
# Rookie of the Year
# ======================================================
if "rookie_of_the_year" in award_datasets:

    df = award_datasets["rookie_of_the_year"].copy()

    df["is_rookie"] = (
        df["year"] == df.groupby("playerID")["year"].transform("min")
    ).astype(int)

    df["rookie_impact"] = (
        (
            df["points"]
            + df["rebounds"]
            + df["assists"]
            + df["steals"]
            + df["blocks"]
            + df["threeMade"]
            + df["fgMade"]
            - df["turnovers"]
        )
    ) * df["is_rookie"]

    award_datasets["rookie_of_the_year"] = df.copy()


# ======================================================
# Sixth Woman of the Year
# ======================================================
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


# ======================================================
# Kim Perrot Sportsmanship Award
# ======================================================
if "kim_perrot_sportsmanship_award" in award_datasets:

    df = award_datasets["kim_perrot_sportsmanship_award"].copy()
    df = safe_division_processing(df)

    df["discipline_score"] = 1 / ((df["PF"] / (df["minutes"]) + EPSILON)) + 1 / (
        (df["PostPF"] / df["PostMinutes"]) + EPSILON
    )

    df.replace([np.inf, -np.inf], 0, inplace=True)

    award_datasets["kim_perrot_sportsmanship_award"] = df.copy()

# ======================================================
# Most Improved Players
# ======================================================
if "most_improved_player" in award_datasets:

    df = award_datasets["most_improved_player"].copy()
    df = safe_division_processing(df)
    df = df.sort_values(["playerID", "year"])

    # Base impact score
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
    )  #

    df["impact_improvement"] = df.groupby("playerID")["impact_score"].diff().fillna(0)

    df.replace([np.inf, -np.inf], 0, inplace=True)

    award_datasets["most_improved_player"] = df.copy()

    print("Processed most_improved_player with 2nd-order impact improvement.")

# ======================================================
# Coach of the year
# ======================================================
if "coach_of_the_year" in award_datasets:
    df = award_datasets["coach_of_the_year"].copy()

    # Base impact score
    df["win_ratio"] = (df["won"] - df["lost"]) + (df["post_wins"] - df["post_losses"])
    df.replace([np.inf, -np.inf], 0, inplace=True)
    award_datasets["coach_of_the_year"] = df.copy()


print("\n✅ Datasets com novas features criados:")
print(list(award_datasets.keys()))

from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import os

print("=" * 80)
print("⚖️  APLICAÇÃO DO ESCALONAMENTO (STANDARDIZATION) EM TODOS OS DATASETS")
print("=" * 80 + "\n")

# ----------------------------------------------------
# 1. FEATURES NUMÉRICAS POSSÍVEIS PARA ESCALA
# ----------------------------------------------------
numerical_cols_to_scale = [
    # Base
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
    # Calculadas (dependem do dataset)
    "impact_score",
    "efficiency_score",
    "defense_score",
    "impact_improvement",
    "efficiency_improvement",
    "starter_ratio",
    "bench_impact",
    "discipline_score",
]

scalers = {}  # guardar o scaler por dataset, se precisares

# ----------------------------------------------------
# 2. ESCALONAMENTO POR DATASET
# ----------------------------------------------------
for dataset_name, df in award_datasets.items():

    print(f"\n📌 Dataset: {dataset_name}")

    df_features = df.copy()

    # Detecta quais destas colunas existem de facto neste dataset
    scaling_features = [
        col for col in numerical_cols_to_scale if col in df_features.columns
    ]

    if not scaling_features:
        print("❌ Nenhuma feature numérica para escalonamento neste dataset.")
        continue

    print(f"✅ {len(scaling_features)} features encontradas para escalar:")
    print(scaling_features)

    # Substituição de inf / nan por segurança (boa prática)
    df_features[scaling_features] = df_features[scaling_features].replace(
        [np.inf, -np.inf], np.nan
    )
    df_features[scaling_features] = df_features[scaling_features].fillna(0)

    # ----------------------------------------------------
    # 3. APLICAÇÃO DO STANDARD SCALER
    # ----------------------------------------------------
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df_features[scaling_features])

    df_scaled = pd.DataFrame(
        scaled_data,
        columns=[f"{col}_scaled" for col in scaling_features],
        index=df_features.index,
    )

    # Junta ao dataset original
    df_final = pd.concat([df_features, df_scaled], axis=1)

    # Atualiza datasets
    award_datasets[dataset_name] = df_final.copy()
    scalers[dataset_name] = scaler

    # ----------------------------------------------------
    # 4. VERIFICAÇÃO RÁPIDA
    # ----------------------------------------------------
    print("📊 Verificação rápida (mean ~ 0, std ~ 1):")
    print(
        df_final[[f"{col}_scaled" for col in scaling_features]]
        .describe()
        .loc[["mean", "std"]]
    )

print("\n✅ ESCALONAMENTO CONCLUÍDO PARA TODOS OS DATASETS.")

# Universal Filtering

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
    print(f"{dataset_name}: Total wins = {total_wins}")
    award_datasets[dataset_name] = df_filtered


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
        (df["impact_score"] >= df["impact_score"].quantile(0.50))
    ],
    "rookie_of_the_year": lambda df: df[
        (df["is_rookie"] == 1)
        & (df["rookie_impact"] >= df["rookie_impact"].quantile(0.50))
    ],
    "sixth_woman_of_the_year": lambda df: df[
        (df["bench_impact"] >= df["bench_impact"].quantile(0.50))
    ],
    "wnba_finals_most_valuable_player": lambda df: df[
        (df["impact_score"] >= df["impact_score"].quantile(0.50))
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

    print(f"{dataset_name}: Total wins in candidate pool = {collector[win_col].sum()}")
    print(f"{dataset_name}: Total records in candidate pool = {len(collector)}")


def sliding_window_samples(df, window_size=4, min_years=5):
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


award_samples = {}

for dataset_name, df in award_datasets.items():
    sampled_sets = sliding_window_samples(df, window_size=4)

    award_samples[dataset_name] = sampled_sets

    print(f"{dataset_name}: {len(sampled_sets)} temporal samples created")

import numpy as np
import pandas as pd

from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer


def feature_selection_pipeline(X, Y, n_top_features=40, n_features_to_select=25):
    """
    X : DataFrame of features
    Y : DataFrame of multiple target columns (awards)
    """

    # -------------------------------
    # 1. Keep only numeric columns
    # -------------------------------
    X = X.select_dtypes(include=[np.number])

    # If zero numeric cols, bail early
    if X.shape[1] == 0:
        print("⚠️ No numeric features found after filtering")
        return {"final_features": []}

    # -------------------------------
    # 2. Replace inf/-inf with NaN
    # -------------------------------
    X = X.replace([np.inf, -np.inf], np.nan)

    # -------------------------------
    # 3. Impute NaNs
    # -------------------------------
    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)

    # -------------------------------
    # 4. ANOVA feature selection
    # -------------------------------
    all_ranked_features = []

    for award_col in Y.columns:

        # skip empty targets
        if award_col not in Y or Y[award_col].nunique() <= 1:
            continue

        k = min(n_top_features, X_imputed.shape[1])

        selector = SelectKBest(score_func=f_classif, k=k)
        selector.fit(X_imputed, Y[award_col])

        selected = X_imputed.columns[selector.get_support()].tolist()
        all_ranked_features.extend(selected)

    if not all_ranked_features:
        print("⚠️ No features selected by ANOVA")
        return {"final_features": []}

    # Keep unique + limit size
    anova_features = list(dict.fromkeys(all_ranked_features))[:n_top_features]

    # -------------------------------
    # 5. RFE (wrapper method)
    # -------------------------------
    X_wrapper = X_imputed[anova_features]

    if X_wrapper.shape[1] == 0:
        print("⚠️ No features passed into RFE")
        return {"final_features": []}

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_wrapper)

    rfe_selected = []

    for award_col in Y.columns:

        if award_col not in Y or Y[award_col].nunique() <= 1:
            continue

        model = LogisticRegression(max_iter=3000, n_jobs=None)

        rfe = RFE(
            estimator=model,
            n_features_to_select=min(n_features_to_select, X_scaled.shape[1]),
        )

        rfe.fit(X_scaled, Y[award_col])

        selected = X_wrapper.columns[rfe.support_].tolist()
        rfe_selected.extend(selected)

    if not rfe_selected:
        print("⚠️ No features selected via RFE")
        return {"final_features": []}

    final_features = list(dict.fromkeys(rfe_selected))

    return {"anova_features": anova_features, "final_features": final_features}


# ================================
# NEXT CELL — Windowed FS Wrapper (FIXED for non-numerics)
# ================================

from collections import defaultdict, Counter
import numpy as np
import pandas as pd

windowed_feature_sets = defaultdict(list)
windowed_rankings = defaultdict(list)

for dataset_name, windows in award_samples.items():

    print("\n" + "=" * 100)
    print(f"DATASET → {dataset_name}  |  Windows: {len(windows)}")
    print("=" * 100)

    for i, sample in enumerate(windows):

        print("\n" + "-" * 90)
        print(f"Window {i+1}")
        print(
            f"Train years: {sample['train_years']} | Test year: {sample['test_year']}"
        )
        print("-" * 90)

        train_df = sample["train_df"].copy()
        test_df = sample["test_df"].copy()

        # --------------------------------
        # Separate X and Y
        # --------------------------------
        target_cols = [c for c in train_df.columns if c.startswith("won_")]
        base_ignore = ["playerID", "year", "team"]

        # Keep only NUMERIC feature columns
        feature_cols = [
            c
            for c in train_df.columns
            if c not in target_cols + base_ignore
            and pd.api.types.is_numeric_dtype(train_df[c])
        ]

        X_train = train_df[feature_cols].copy()
        Y_train = train_df[target_cols].copy()

        X_test = test_df[feature_cols].copy()
        Y_test = test_df[target_cols].copy()

        print(f"Numeric features used: {X_train.shape[1]}")

        # --------------------------------
        # Run your pipeline
        # --------------------------------
        if X_train.shape[1] == 0:
            print("⚠️ Skipping window — No numeric features available")
            continue

        results = feature_selection_pipeline(
            X=X_train, Y=Y_train, n_top_features=40, n_features_to_select=25
        )

        final_features = results["final_features"]

        windowed_feature_sets[dataset_name].append(
            {
                "train_years": sample["train_years"],
                "test_year": sample["test_year"],
                "selected_features": final_features,
            }
        )

        windowed_rankings[dataset_name].append(
            {
                "train_years": sample["train_years"],
                "test_year": sample["test_year"],
                "filter_ranking": results.get(
                    "filter_ranking", results.get("anova_features", [])
                ),
                "wrapper_ranking": results.get(
                    "wrapper_ranking", results.get("final_features", [])
                ),
            }
        )

        print(f"\n✅ Selected {len(final_features)} features")


print("\n" + "=" * 100)
print("✅ WINDOWED FEATURE SELECTION COMPLETED FOR ALL AWARDS")
print("=" * 100)


# ================================
# MOST STABLE FEATURES (GLOBAL)
# ================================

global_counter = Counter()

for dataset, windows in windowed_feature_sets.items():
    for w in windows:
        global_counter.update(w["selected_features"])

stable_features = [f for f, c in global_counter.most_common(30)]

print("\n🏆 GLOBAL MOST STABLE FEATURES ACROSS ALL WINDOWS")
for i, f in enumerate(stable_features, 1):
    print(f"{i:02d}. {f}")

# ================================
# MODEL TESTING AFTER WINDOWED FS
# ================================

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")

# ================================
# Configuration
# ================================

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100, max_depth=5, random_state=42
    ),
}

# ================================
# Results Storage
# ================================

windowed_results = defaultdict(lambda: defaultdict(list))
model_predictions = defaultdict(list)

# ================================
# Testing Loop
# ================================

for dataset_name, windows in award_samples.items():

    print("\n" + "=" * 100)
    print(f"TESTING MODELS → {dataset_name}")
    print("=" * 100)

    for i, sample in enumerate(windows):

        window_idx = i
        train_years = sample["train_years"]
        test_year = sample["test_year"]

        print(f"\n📊 Window {i+1}: Train {train_years} → Test {test_year}")
        print("-" * 90)

        # Get selected features for this window
        selected_features = windowed_feature_sets[dataset_name][i]["selected_features"]

        if len(selected_features) == 0:
            print("⚠️ No features selected - skipping window")
            continue

        # Prepare data
        train_df = sample["train_df"].copy()
        test_df = sample["test_df"].copy()

        target_cols = [c for c in train_df.columns if c.startswith("won_")]

        # Multi-target handling: use first target or create combined
        if len(target_cols) == 1:
            target_col = target_cols[0]
        else:
            # Create combined target (won ANY award)
            target_col = "won_any"
            train_df[target_col] = train_df[target_cols].max(axis=1)
            test_df[target_col] = test_df[target_cols].max(axis=1)

        # Extract features
        X_train = train_df[selected_features].copy()
        y_train = train_df[target_col].copy()

        X_test = test_df[selected_features].copy()
        y_test = test_df[target_col].copy()

        # Handle missing values
        X_train = X_train.fillna(X_train.median())
        X_test = X_test.fillna(X_train.median())

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")
        print(f"Features used: {len(selected_features)}")
        print(
            f"Target: {target_col} | Positive rate: {y_train.mean():.3f} (train), {y_test.mean():.3f} (test)"
        )

        # Test each model
        for model_name, model in MODELS.items():

            # Clone model
            clf = model.__class__(**model.get_params())

            # Train
            clf.fit(X_train_scaled, y_train)

            # Predict
            y_pred = clf.predict(X_test_scaled)
            y_pred_proba = (
                clf.predict_proba(X_test_scaled)[:, 1]
                if hasattr(clf, "predict_proba")
                else y_pred
            )

            # Calculate metrics
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)

            try:
                auc = roc_auc_score(y_test, y_pred_proba)
            except:
                auc = np.nan

            # Store results
            windowed_results[dataset_name][model_name].append(
                {
                    "window": window_idx,
                    "train_years": train_years,
                    "test_year": test_year,
                    "accuracy": acc,
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                    "auc": auc,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "n_features": len(selected_features),
                }
            )

            # Store predictions
            model_predictions[dataset_name].append(
                {
                    "window": window_idx,
                    "model": model_name,
                    "test_year": test_year,
                    "y_true": y_test.values,
                    "y_pred": y_pred,
                    "y_proba": y_pred_proba,
                }
            )

            print(
                f"  {model_name:20s} | Acc: {acc:.3f} | Prec: {prec:.3f} | Rec: {rec:.3f} | F1: {f1:.3f} | AUC: {auc:.3f}"
            )

print("\n" + "=" * 100)
print("✅ MODEL TESTING COMPLETED")
print("=" * 100)

# ================================
# SUMMARY STATISTICS
# ================================

print("\n" + "=" * 100)
print("📈 SUMMARY: AVERAGE PERFORMANCE ACROSS ALL WINDOWS")
print("=" * 100)

for dataset_name in windowed_results.keys():

    print(f"\n{'='*50}")
    print(f"DATASET: {dataset_name}")
    print(f"{'='*50}")

    for model_name in MODELS.keys():

        results = windowed_results[dataset_name][model_name]

        if len(results) == 0:
            continue

        # Calculate averages
        avg_acc = np.mean([r["accuracy"] for r in results])
        avg_prec = np.mean([r["precision"] for r in results])
        avg_rec = np.mean([r["recall"] for r in results])
        avg_f1 = np.mean([r["f1"] for r in results])
        avg_auc = np.nanmean([r["auc"] for r in results])

        # Calculate std dev
        std_acc = np.std([r["accuracy"] for r in results])
        std_f1 = np.std([r["f1"] for r in results])

        print(f"\n{model_name}")
        print(f"  Accuracy:  {avg_acc:.3f} ± {std_acc:.3f}")
        print(f"  Precision: {avg_prec:.3f}")
        print(f"  Recall:    {avg_rec:.3f}")
        print(f"  F1 Score:  {avg_f1:.3f} ± {std_f1:.3f}")
        print(f"  AUC:       {avg_auc:.3f}")
        print(f"  Windows:   {len(results)}")

# ================================
# BEST MODEL PER DATASET
# ================================

print("\n" + "=" * 100)
print("🏆 BEST MODEL PER DATASET (by F1 Score)")
print("=" * 100)

for dataset_name in windowed_results.keys():

    best_model = None
    best_f1 = -1

    for model_name in MODELS.keys():
        results = windowed_results[dataset_name][model_name]
        if len(results) == 0:
            continue
        avg_f1 = np.mean([r["f1"] for r in results])
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            best_model = model_name

    print(f"\n{dataset_name:30s} → {best_model:20s} (F1: {best_f1:.3f})")

# ================================
# DETAILED RESULTS DATAFRAME
# ================================

all_results = []

for dataset_name in windowed_results.keys():
    for model_name in MODELS.keys():
        for result in windowed_results[dataset_name][model_name]:
            all_results.append({"dataset": dataset_name, "model": model_name, **result})

results_df = pd.DataFrame(all_results)

print("\n" + "=" * 100)
print("📋 DETAILED RESULTS (First 10 rows)")
print("=" * 100)
print(results_df.head(10))

print("\n💾 Results stored in:")
print("  - windowed_results: dict[dataset][model] -> list of metrics")
print("  - model_predictions: list of predictions per window")
print("  - results_df: DataFrame with all results")

# ================================
# OPTIONAL: EXPORT TO CSV
# ================================

# Uncomment to save results
# results_df.to_csv("windowed_model_results.csv", index=False)
# print("\n✅ Results exported to windowed_model_results.csv")

# ================================
# RANKING-BASED AWARD PREDICTION
# (ONE WINNER PER YEAR)
# ================================

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import top_k_accuracy_score
import warnings

warnings.filterwarnings("ignore")

# ================================
# RANKING MODELS
# ================================

RANKING_MODELS = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced_subsample",
        random_state=42,
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        eval_metric="logloss",
    ),
}

# ================================
# RANKING METRICS
# ================================


def calculate_ranking_metrics(y_true, y_proba, k_values=[1, 3, 5, 10]):
    """
    Calculate ranking metrics for award prediction

    Metrics:
    - Top-K Accuracy: Is the winner in the top K predictions?
    - Mean Reciprocal Rank (MRR): 1/rank of actual winner
    - Average Rank: Where does the winner typically appear?
    """
    results = {}

    # Get predicted ranking (highest probability first)
    predicted_ranks = np.argsort(y_proba)[::-1]

    # Find rank of actual winner
    winner_idx = np.where(y_true == 1)[0]

    if len(winner_idx) == 0:
        # No winner in test set
        return None

    winner_idx = winner_idx[0]
    winner_rank = np.where(predicted_ranks == winner_idx)[0][0] + 1  # 1-indexed

    results["winner_rank"] = winner_rank
    results["winner_score"] = y_proba[winner_idx]
    results["mrr"] = 1.0 / winner_rank

    # Top-K accuracy
    for k in k_values:
        top_k_indices = predicted_ranks[:k]
        results[f"top_{k}_accuracy"] = 1.0 if winner_idx in top_k_indices else 0.0

    # Percentile rank
    results["percentile"] = (1 - (winner_rank / len(y_proba))) * 100

    return results


# ================================
# RANKING PREDICTION PIPELINE
# ================================

ranking_results = defaultdict(lambda: defaultdict(list))
ranking_predictions = defaultdict(list)

for dataset_name, windows in award_samples.items():

    print("\n" + "=" * 100)
    print(f"RANKING PREDICTION → {dataset_name}")
    print("=" * 100)

    for i, sample in enumerate(windows):

        train_years = sample["train_years"]
        test_year = sample["test_year"]

        print(f"\n📊 Window {i+1}: Train {train_years} → Test {test_year}")
        print("-" * 90)

        # Get selected features
        selected_features = windowed_feature_sets[dataset_name][i]["selected_features"]

        if len(selected_features) == 0:
            print("⚠️ No features - skipping")
            continue

        # Prepare data
        train_df = sample["train_df"].copy()
        test_df = sample["test_df"].copy()

        target_cols = [c for c in train_df.columns if c.startswith("won_")]

        if len(target_cols) == 1:
            target_col = target_cols[0]
        else:
            target_col = "won_any"
            train_df[target_col] = train_df[target_cols].max(axis=1)
            test_df[target_col] = test_df[target_cols].max(axis=1)

        X_train = train_df[selected_features].copy()
        y_train = train_df[target_col].copy()
        X_test = test_df[selected_features].copy()
        y_test = test_df[target_col].copy()

        # Handle missing values
        X_train = X_train.fillna(X_train.median())
        X_test = X_test.fillna(X_train.median())

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Check if there's a winner in test set
        n_winners = y_test.sum()
        if n_winners == 0:
            print("⚠️ No winner in test set - skipping")
            continue

        print(f"Test set: {len(y_test)} players, {n_winners} winner(s)")
        print(f"Features: {len(selected_features)}")

        # Train and evaluate each model
        for model_name, model in RANKING_MODELS.items():

            try:
                # Set scale_pos_weight for XGBoost
                if "XGBoost" in model_name:
                    pos_rate = y_train.mean()
                    if pos_rate > 0:
                        scale_pos_weight = (1 - pos_rate) / pos_rate
                        model.scale_pos_weight = scale_pos_weight

                # Train
                clf = model.__class__(**model.get_params())
                clf.fit(X_train_scaled, y_train)

                # Get probability scores (rankings)
                if hasattr(clf, "predict_proba"):
                    y_proba = clf.predict_proba(X_test_scaled)[:, 1]
                else:
                    y_proba = clf.decision_function(X_test_scaled)

                # Calculate ranking metrics
                metrics = calculate_ranking_metrics(y_test.values, y_proba)

                if metrics is None:
                    continue

                # Store results
                ranking_results[dataset_name][model_name].append(
                    {
                        "window": i,
                        "train_years": train_years,
                        "test_year": test_year,
                        **metrics,
                    }
                )

                # Get top 10 predictions
                top_indices = np.argsort(y_proba)[::-1][:10]
                top_players = (
                    test_df.iloc[top_indices]["playerID"].values
                    if "playerID" in test_df.columns
                    else top_indices
                )
                actual_winner = (
                    test_df[y_test == 1]["playerID"].values
                    if "playerID" in test_df.columns
                    else np.where(y_test == 1)[0]
                )

                # Print results
                print(f"\n  {model_name:20s}")
                print(
                    f"    Winner ranked:  #{metrics['winner_rank']:2d} / {len(y_test)} ({metrics['percentile']:.1f}th percentile)"
                )
                print(f"    Winner score:   {metrics['winner_score']:.4f}")
                print(
                    f"    Top-1 correct:  {'✅' if metrics['top_1_accuracy'] == 1.0 else '❌'}"
                )
                print(
                    f"    Top-3 correct:  {'✅' if metrics['top_3_accuracy'] == 1.0 else '❌'}"
                )
                print(
                    f"    Top-5 correct:  {'✅' if metrics['top_5_accuracy'] == 1.0 else '❌'}"
                )
                print(f"    MRR:            {metrics['mrr']:.4f}")

                # Store predictions
                ranking_predictions[dataset_name].append(
                    {
                        "window": i,
                        "model": model_name,
                        "test_year": test_year,
                        "top_10_predictions": top_players,
                        "actual_winner": actual_winner,
                        "winner_rank": metrics["winner_rank"],
                        "all_scores": y_proba,
                    }
                )

            except Exception as e:
                print(f"  ⚠️ {model_name} failed: {e}")
                continue

print("\n" + "=" * 100)
print("✅ RANKING PREDICTION COMPLETED")
print("=" * 100)

# ================================
# RANKING SUMMARY STATISTICS
# ================================

print("\n" + "=" * 100)
print("📈 RANKING PERFORMANCE SUMMARY")
print("=" * 100)

summary_stats = []

for dataset_name in ranking_results.keys():

    print(f"\n{'='*50}")
    print(f"DATASET: {dataset_name}")
    print(f"{'='*50}")

    for model_name in RANKING_MODELS.keys():

        results = ranking_results[dataset_name][model_name]

        if len(results) == 0:
            continue

        # Calculate averages
        avg_rank = np.mean([r["winner_rank"] for r in results])
        avg_mrr = np.mean([r["mrr"] for r in results])
        avg_top1 = np.mean([r["top_1_accuracy"] for r in results])
        avg_top3 = np.mean([r["top_3_accuracy"] for r in results])
        avg_top5 = np.mean([r["top_5_accuracy"] for r in results])
        avg_top10 = np.mean([r["top_10_accuracy"] for r in results])
        avg_percentile = np.mean([r["percentile"] for r in results])

        print(f"\n{model_name}")
        print(f"  Avg Winner Rank:     {avg_rank:.1f}")
        print(f"  Avg Percentile:      {avg_percentile:.1f}th")
        print(f"  Top-1 Accuracy:      {avg_top1*100:.1f}%")
        print(f"  Top-3 Accuracy:      {avg_top3*100:.1f}%")
        print(f"  Top-5 Accuracy:      {avg_top5*100:.1f}%")
        print(f"  Top-10 Accuracy:     {avg_top10*100:.1f}%")
        print(f"  Mean Reciprocal Rank: {avg_mrr:.3f}")
        print(f"  Windows tested:      {len(results)}")

        summary_stats.append(
            {
                "dataset": dataset_name,
                "model": model_name,
                "avg_rank": avg_rank,
                "top1_acc": avg_top1,
                "top3_acc": avg_top3,
                "top5_acc": avg_top5,
                "mrr": avg_mrr,
                "n_windows": len(results),
            }
        )

# ================================
# BEST MODEL PER DATASET
# ================================

print("\n" + "=" * 100)
print("🏆 BEST MODELS (by Top-3 Accuracy)")
print("=" * 100)

summary_df = pd.DataFrame(summary_stats)

if len(summary_df) > 0:
    for dataset in summary_df["dataset"].unique():
        dataset_results = summary_df[summary_df["dataset"] == dataset]
        best_model = dataset_results.loc[dataset_results["top3_acc"].idxmax()]

        print(f"\n{dataset:35s}")
        print(f"  Best Model:      {best_model['model']}")
        print(f"  Top-3 Accuracy:  {best_model['top3_acc']*100:.1f}%")
        print(f"  Avg Rank:        {best_model['avg_rank']:.1f}")
        print(f"  MRR:             {best_model['mrr']:.3f}")

# ================================
# EXPORT SUMMARY
# ================================

print("\n" + "=" * 100)
print("💾 RESULTS STORED IN:")
print("=" * 100)
print("  - ranking_results: Detailed metrics per window")
print("  - ranking_predictions: Top-10 predictions per window")
print("  - summary_df: Summary statistics DataFrame")

# Optional: Export to CSV
# summary_df.to_csv("ranking_model_results.csv", index=False)
# print("\n✅ Summary exported to ranking_model_results.csv")

# ================================
# COMPREHENSIVE VISUALIZATION SUITE
# FOR RANKING MODEL RESULTS
# ================================

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

# Set style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (15, 10)
plt.rcParams["font.size"] = 10

# ================================
# 1. TOP-K ACCURACY COMPARISON
# ================================


def plot_topk_accuracy():
    """Compare Top-K accuracy across models and datasets"""

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Top-K Accuracy by Model and Dataset", fontsize=16, fontweight="bold")

    # Prepare data
    plot_data = []
    for dataset_name in ranking_results.keys():
        for model_name in RANKING_MODELS.keys():
            results = ranking_results[dataset_name][model_name]
            if len(results) > 0:
                plot_data.append(
                    {
                        "Dataset": dataset_name,
                        "Model": model_name,
                        "Top-1": np.mean([r["top_1_accuracy"] for r in results]) * 100,
                        "Top-3": np.mean([r["top_3_accuracy"] for r in results]) * 100,
                        "Top-5": np.mean([r["top_5_accuracy"] for r in results]) * 100,
                        "Top-10": np.mean([r["top_10_accuracy"] for r in results])
                        * 100,
                    }
                )

    df = pd.DataFrame(plot_data)

    if len(df) == 0:
        print("⚠️ No data to plot")
        return

    # Plot each Top-K metric
    k_values = ["Top-1", "Top-3", "Top-5", "Top-10"]
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

    for idx, (k, color) in enumerate(zip(k_values, colors)):
        ax = axes[idx // 2, idx % 2]

        # Group by model
        model_data = df.groupby("Model")[k].mean().sort_values(ascending=False)

        bars = ax.barh(model_data.index, model_data.values, color=color, alpha=0.7)
        ax.set_xlabel("Accuracy (%)", fontweight="bold")
        ax.set_title(f"{k} Accuracy", fontsize=14, fontweight="bold")
        ax.set_xlim(0, 100)

        # Add value labels
        for bar in bars:
            width = bar.get_width()
            ax.text(
                width + 2,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.1f}%",
                ha="left",
                va="center",
                fontweight="bold",
            )

        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.show()


# ================================
# 2. AVERAGE WINNER RANK HEATMAP
# ================================


def plot_winner_rank_heatmap():
    """Heatmap showing average winner rank for each model-dataset combo"""

    # Prepare data
    rank_data = []
    for dataset_name in ranking_results.keys():
        dataset_ranks = {}
        for model_name in RANKING_MODELS.keys():
            results = ranking_results[dataset_name][model_name]
            if len(results) > 0:
                dataset_ranks[model_name] = np.mean([r["winner_rank"] for r in results])
        if dataset_ranks:
            rank_data.append(
                {
                    "Dataset": dataset_name.replace("_", " ").title()[:30],
                    **dataset_ranks,
                }
            )

    df = pd.DataFrame(rank_data).set_index("Dataset")

    if len(df) == 0:
        print("⚠️ No data to plot")
        return

    plt.figure(figsize=(12, 8))
    sns.heatmap(
        df,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn_r",
        cbar_kws={"label": "Average Winner Rank"},
        linewidths=0.5,
        vmin=1,
        vmax=15,
    )
    plt.title(
        "Average Winner Rank by Model and Dataset\n(Lower is Better)",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )
    plt.xlabel("Model", fontweight="bold")
    plt.ylabel("Dataset", fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()


# ================================
# 3. MRR COMPARISON
# ================================


def plot_mrr_comparison():
    """Mean Reciprocal Rank comparison across models"""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Mean Reciprocal Rank (MRR) Analysis", fontsize=16, fontweight="bold")

    # Prepare data
    plot_data = []
    for dataset_name in ranking_results.keys():
        for model_name in RANKING_MODELS.keys():
            results = ranking_results[dataset_name][model_name]
            if len(results) > 0:
                for r in results:
                    plot_data.append(
                        {
                            "Dataset": dataset_name.replace("_", " ").title()[:25],
                            "Model": model_name,
                            "MRR": r["mrr"],
                        }
                    )

    df = pd.DataFrame(plot_data)

    if len(df) == 0:
        print("⚠️ No data to plot")
        return

    # Plot 1: MRR by Model (overall)
    model_mrr = (
        df.groupby("Model")["MRR"]
        .agg(["mean", "std"])
        .sort_values("mean", ascending=False)
    )

    bars = ax1.bar(
        range(len(model_mrr)),
        model_mrr["mean"],
        yerr=model_mrr["std"],
        capsize=5,
        color=sns.color_palette("husl", len(model_mrr)),
        alpha=0.7,
    )
    ax1.set_xticks(range(len(model_mrr)))
    ax1.set_xticklabels(model_mrr.index, rotation=45, ha="right")
    ax1.set_ylabel("Mean Reciprocal Rank", fontweight="bold")
    ax1.set_title("Overall MRR by Model", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, 1)
    ax1.grid(axis="y", alpha=0.3)

    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, model_mrr["mean"])):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.05,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # Plot 2: MRR Distribution by Model (boxplot)
    sns.boxplot(data=df, y="Model", x="MRR", ax=ax2, palette="Set2")
    ax2.set_xlabel("Mean Reciprocal Rank", fontweight="bold")
    ax2.set_ylabel("Model", fontweight="bold")
    ax2.set_title("MRR Distribution by Model", fontsize=12, fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.show()


# ================================
# 4. WINNER RANK DISTRIBUTION
# ================================


def plot_rank_distribution():
    """Distribution of where winners actually ranked"""

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Distribution of Winner Rankings", fontsize=16, fontweight="bold")

    for idx, model_name in enumerate(RANKING_MODELS.keys()):
        ax = axes[idx // 2, idx % 2]

        # Collect all ranks for this model
        ranks = []
        for dataset_name in ranking_results.keys():
            results = ranking_results[dataset_name][model_name]
            ranks.extend([r["winner_rank"] for r in results])

        if len(ranks) == 0:
            ax.text(
                0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes
            )
            continue

        # Create histogram
        bins = range(1, max(ranks) + 2)
        ax.hist(ranks, bins=bins, color="skyblue", edgecolor="black", alpha=0.7)

        # Add statistics
        median_rank = np.median(ranks)
        mean_rank = np.mean(ranks)

        ax.axvline(
            median_rank,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Median: {median_rank:.1f}",
        )
        ax.axvline(
            mean_rank,
            color="orange",
            linestyle="--",
            linewidth=2,
            label=f"Mean: {mean_rank:.1f}",
        )

        # Highlight top-3
        ax.axvspan(0, 3.5, alpha=0.2, color="green", label="Top-3")

        ax.set_xlabel("Winner Rank", fontweight="bold")
        ax.set_ylabel("Frequency", fontweight="bold")
        ax.set_title(f"{model_name}", fontsize=12, fontweight="bold")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        # Add percentage in top-3
        top3_pct = (np.array(ranks) <= 3).sum() / len(ranks) * 100
        ax.text(
            0.98,
            0.98,
            f"Top-3: {top3_pct:.1f}%",
            transform=ax.transAxes,
            ha="right",
            va="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            fontweight="bold",
            fontsize=11,
        )

    plt.tight_layout()
    plt.show()


# ================================
# 5. PERFORMANCE BY DATASET
# ================================


def plot_performance_by_dataset():
    """Compare model performance across different datasets"""

    # Prepare data
    plot_data = []
    for dataset_name in ranking_results.keys():
        for model_name in RANKING_MODELS.keys():
            results = ranking_results[dataset_name][model_name]
            if len(results) > 0:
                plot_data.append(
                    {
                        "Dataset": dataset_name.replace("_", " ").title()[:30],
                        "Model": model_name,
                        "Top-3 Acc": np.mean([r["top_3_accuracy"] for r in results])
                        * 100,
                        "Avg Rank": np.mean([r["winner_rank"] for r in results]),
                        "MRR": np.mean([r["mrr"] for r in results]),
                    }
                )

    df = pd.DataFrame(plot_data)

    if len(df) == 0:
        print("⚠️ No data to plot")
        return

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.suptitle("Model Performance by Award Type", fontsize=16, fontweight="bold")

    # Plot 1: Top-3 Accuracy by Dataset
    pivot1 = df.pivot(index="Dataset", columns="Model", values="Top-3 Acc")
    pivot1.plot(kind="barh", ax=axes[0], width=0.8)
    axes[0].set_xlabel("Top-3 Accuracy (%)", fontweight="bold")
    axes[0].set_ylabel("")
    axes[0].set_title("Top-3 Accuracy by Award Type", fontsize=12, fontweight="bold")
    axes[0].legend(title="Model", bbox_to_anchor=(1.05, 1), loc="upper left")
    axes[0].grid(axis="x", alpha=0.3)

    # Plot 2: Average Rank by Dataset
    pivot2 = df.pivot(index="Dataset", columns="Model", values="Avg Rank")
    pivot2.plot(kind="barh", ax=axes[1], width=0.8, colormap="viridis")
    axes[1].set_xlabel("Average Winner Rank (Lower is Better)", fontweight="bold")
    axes[1].set_ylabel("")
    axes[1].set_title(
        "Average Winner Rank by Award Type", fontsize=12, fontweight="bold"
    )
    axes[1].legend(title="Model", bbox_to_anchor=(1.05, 1), loc="upper left")
    axes[1].invert_xaxis()  # Lower is better
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.show()


# ================================
# 6. TEMPORAL PERFORMANCE TRENDS
# ================================


def plot_temporal_trends():
    """Show how model performance changes over time windows"""

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        "Performance Trends Across Time Windows", fontsize=16, fontweight="bold"
    )

    # Aggregate across all datasets
    temporal_data = []
    for dataset_name in ranking_results.keys():
        for model_name in RANKING_MODELS.keys():
            results = ranking_results[dataset_name][model_name]
            for r in results:
                temporal_data.append(
                    {
                        "Window": r["window"],
                        "Model": model_name,
                        "Test Year": r["test_year"],
                        "Top-3 Acc": r["top_3_accuracy"] * 100,
                        "Winner Rank": r["winner_rank"],
                        "MRR": r["mrr"],
                    }
                )

    df = pd.DataFrame(temporal_data)

    if len(df) == 0:
        print("⚠️ No data to plot")
        return

    metrics = ["Top-3 Acc", "Winner Rank", "MRR"]

    for idx, metric in enumerate(metrics):
        if idx < 3:
            ax = axes[idx // 2, idx % 2]

            # Plot trend for each model
            for model_name in RANKING_MODELS.keys():
                model_data = (
                    df[df["Model"] == model_name].groupby("Window")[metric].mean()
                )
                ax.plot(
                    model_data.index,
                    model_data.values,
                    marker="o",
                    linewidth=2,
                    markersize=6,
                    label=model_name,
                    alpha=0.7,
                )

            ax.set_xlabel("Window Number", fontweight="bold")
            ax.set_ylabel(metric, fontweight="bold")
            ax.set_title(f"{metric} Over Time", fontsize=12, fontweight="bold")
            ax.legend()
            ax.grid(alpha=0.3)

            if metric == "Winner Rank":
                ax.invert_yaxis()  # Lower is better

    # 4th subplot: Test year distribution
    ax = axes[1, 1]
    year_performance = df.groupby("Test Year")["Top-3 Acc"].mean()
    ax.bar(
        year_performance.index,
        year_performance.values,
        color="coral",
        alpha=0.7,
        edgecolor="black",
    )
    ax.set_xlabel("Test Year", fontweight="bold")
    ax.set_ylabel("Average Top-3 Accuracy (%)", fontweight="bold")
    ax.set_title("Performance by Test Year", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()


# ================================
# 7. BEST MODEL SUMMARY
# ================================


def plot_best_model_summary():
    """Summary visualization of best models"""

    # Find best model for each dataset
    best_models = []
    for dataset_name in ranking_results.keys():
        best_acc = -1
        best_model_info = None

        for model_name in RANKING_MODELS.keys():
            results = ranking_results[dataset_name][model_name]
            if len(results) > 0:
                acc = np.mean([r["top_3_accuracy"] for r in results])
                if acc > best_acc:
                    best_acc = acc
                    best_model_info = {
                        "Dataset": dataset_name.replace("_", " ").title()[:35],
                        "Best Model": model_name,
                        "Top-3 Acc": acc * 100,
                        "Avg Rank": np.mean([r["winner_rank"] for r in results]),
                        "MRR": np.mean([r["mrr"] for r in results]),
                    }

        if best_model_info:
            best_models.append(best_model_info)

    df = pd.DataFrame(best_models)

    if len(df) == 0:
        print("⚠️ No data to plot")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    fig.suptitle("Best Model Performance by Dataset", fontsize=16, fontweight="bold")

    # Sort by Top-3 Accuracy
    df = df.sort_values("Top-3 Acc", ascending=True)

    # Plot 1: Top-3 Accuracy with model colors
    colors = [plt.cm.Set3(i / len(RANKING_MODELS)) for i in range(len(df))]
    bars = ax1.barh(
        df["Dataset"], df["Top-3 Acc"], color=colors, alpha=0.7, edgecolor="black"
    )
    ax1.set_xlabel("Top-3 Accuracy (%)", fontweight="bold")
    ax1.set_title("Best Model Top-3 Accuracy", fontsize=12, fontweight="bold")
    ax1.set_xlim(0, 100)
    ax1.grid(axis="x", alpha=0.3)

    # Add value labels and model names
    for i, (bar, model) in enumerate(zip(bars, df["Best Model"])):
        width = bar.get_width()
        ax1.text(
            width + 2,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.1f}% ({model[:10]})",
            ha="left",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    # Plot 2: Average Rank
    bars2 = ax2.barh(
        df["Dataset"], df["Avg Rank"], color=colors, alpha=0.7, edgecolor="black"
    )
    ax2.set_xlabel("Average Winner Rank (Lower is Better)", fontweight="bold")
    ax2.set_title("Best Model Average Rank", fontsize=12, fontweight="bold")
    ax2.invert_xaxis()
    ax2.grid(axis="x", alpha=0.3)

    # Add value labels
    for bar in bars2:
        width = bar.get_width()
        ax2.text(
            width - 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.1f}",
            ha="right",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.show()


# ================================
# GENERATE ALL PLOTS
# ================================

print("\n" + "=" * 100)
print("📊 GENERATING VISUALIZATIONS...")
print("=" * 100)

plot_topk_accuracy()
print("✅ Plot 1: Top-K Accuracy Comparison")

plot_winner_rank_heatmap()
print("✅ Plot 2: Winner Rank Heatmap")

plot_mrr_comparison()
print("✅ Plot 3: MRR Comparison")

plot_rank_distribution()
print("✅ Plot 4: Winner Rank Distribution")

plot_performance_by_dataset()
print("✅ Plot 5: Performance by Dataset")

plot_temporal_trends()
print("✅ Plot 6: Temporal Performance Trends")

plot_best_model_summary()
print("✅ Plot 7: Best Model Summary")

print("\n" + "=" * 100)
print("✅ ALL VISUALIZATIONS COMPLETE")
print("=" * 100)
