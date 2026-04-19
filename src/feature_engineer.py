import pandas as pd

FEATURE_COLS = [
    "form_pts_5gw",
    "form_goals_5gw",
    "form_assists_5gw",
    "form_bonus_5gw",
    "form_ict_5gw",
    "form_minutes_5gw",
    "fixture_difficulty",
    "is_home_next",
    "has_dgw",
    "position_encoded",
    "now_cost",
]

POSITION_MAP = {1: "Goalkeeper", 2: "Defender", 3: "Midfielder", 4: "Forward"}
POSITION_ENCODED = {"Goalkeeper": 1, "Defender": 2, "Midfielder": 3, "Forward": 4}


def build_rolling_form(history_df: pd.DataFrame, window: int = 5, for_inference: bool = False) -> pd.DataFrame:
    df = history_df.copy()
    df["ict_index"] = pd.to_numeric(df["ict_index"], errors="coerce").fillna(0)
    df = df.sort_values(["player_id", "round"])

    stat_cols = {
        "total_points": "form_pts_5gw",
        "goals_scored": "form_goals_5gw",
        "assists": "form_assists_5gw",
        "bonus": "form_bonus_5gw",
        "ict_index": "form_ict_5gw",
        "minutes": "form_minutes_5gw",
    }

    for src_col, out_col in stat_cols.items():
        if src_col not in df.columns:
            df[out_col] = 0.0
            continue
        series = df.groupby("player_id")[src_col]
        if for_inference:
            df[out_col] = series.transform(lambda x: x.rolling(window, min_periods=1).mean())
        else:
            # Shift by 1 to avoid leakage: form at GW N excludes GW N's own result
            df[out_col] = series.transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())

    if for_inference:
        df = df.sort_values(["player_id", "round"]).groupby("player_id").last().reset_index()

    return df


def attach_fixture_difficulty(players_df: pd.DataFrame, fixtures_df: pd.DataFrame) -> pd.DataFrame:
    players_df = players_df.copy()

    team_lookup: dict = {}
    for _, row in fixtures_df.iterrows():
        home_team = int(row["team_h"])
        away_team = int(row["team_a"])
        h_diff = float(row["team_h_difficulty"])
        a_diff = float(row["team_a_difficulty"])

        if home_team not in team_lookup:
            team_lookup[home_team] = {"difficulty_sum": 0.0, "count": 0, "is_home": 1}
        team_lookup[home_team]["difficulty_sum"] += h_diff
        team_lookup[home_team]["count"] += 1

        if away_team not in team_lookup:
            team_lookup[away_team] = {"difficulty_sum": 0.0, "count": 0, "is_home": 0}
        team_lookup[away_team]["difficulty_sum"] += a_diff
        team_lookup[away_team]["count"] += 1

    def _difficulty(team_id):
        t = team_lookup.get(int(team_id))
        return 5.0 if t is None else t["difficulty_sum"] / t["count"]

    def _is_home(team_id):
        t = team_lookup.get(int(team_id))
        return 0 if t is None else t["is_home"]

    def _has_dgw(team_id):
        t = team_lookup.get(int(team_id))
        return 0 if (t is None or t["count"] < 2) else 1

    players_df["fixture_difficulty"] = players_df["team"].apply(_difficulty)
    players_df["is_home_next"] = players_df["team"].apply(_is_home)
    players_df["has_dgw"] = players_df["team"].apply(_has_dgw)

    return players_df


def build_inference_features(
    history_df: pd.DataFrame,
    players_df: pd.DataFrame,
    fixtures_df: pd.DataFrame,
) -> pd.DataFrame:
    form_df = build_rolling_form(history_df, window=5, for_inference=True)
    players_with_fixtures = attach_fixture_difficulty(players_df, fixtures_df)

    form_cols = [
        "player_id", "form_pts_5gw", "form_goals_5gw", "form_assists_5gw",
        "form_bonus_5gw", "form_ict_5gw", "form_minutes_5gw",
    ]
    merged = players_with_fixtures.merge(
        form_df[form_cols],
        left_on="id",
        right_on="player_id",
        how="left",
    )

    merged["position"] = merged["element_type"].map(POSITION_MAP)
    merged["position_encoded"] = merged["position"].map(POSITION_ENCODED).fillna(2).astype(int)

    for col in ["form_pts_5gw", "form_goals_5gw", "form_assists_5gw",
                "form_bonus_5gw", "form_ict_5gw", "form_minutes_5gw"]:
        merged[col] = merged[col].fillna(0.0)

    if "web_name" not in merged.columns:
        merged["web_name"] = merged.get("second_name", "Unknown")
    return merged


def build_training_features(
    history_df: pd.DataFrame,
    teams_df: pd.DataFrame,
) -> pd.DataFrame:
    df = build_rolling_form(history_df, window=5, for_inference=False)

    teams_sub = teams_df[["id", "strength_attack_home", "strength_attack_away"]].copy()
    all_strength = pd.concat([teams_sub["strength_attack_home"], teams_sub["strength_attack_away"]])
    min_s, max_s = all_strength.min(), all_strength.max()

    def _norm(val):
        if max_s == min_s:
            return 3.0
        return 1 + 4 * (val - min_s) / (max_s - min_s)

    teams_sub["opp_strength_home"] = teams_sub["strength_attack_away"].apply(_norm)
    teams_sub["opp_strength_away"] = teams_sub["strength_attack_home"].apply(_norm)

    df = df.merge(
        teams_sub[["id", "opp_strength_home", "opp_strength_away"]],
        left_on="opponent_team",
        right_on="id",
        how="left",
        suffixes=("", "_opp"),
    )

    df["fixture_difficulty"] = df.apply(
        lambda row: row["opp_strength_home"] if row.get("was_home", 0) else row["opp_strength_away"],
        axis=1,
    ).fillna(3.0)

    df["is_home_next"] = df["was_home"].fillna(0).astype(int)
    df["has_dgw"] = 0
    df["position_encoded"] = df.get("element_type", pd.Series([2] * len(df))).fillna(2).astype(int)
    df["now_cost"] = df["value"].fillna(50)

    return df
