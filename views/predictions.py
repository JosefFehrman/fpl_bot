import os
import joblib
import streamlit as st
import pandas as pd
from src.data_fetcher import get_fpl_data
from src.feature_engineer import build_inference_features, build_training_features

TOTAL_BUDGET = 1000
POSITION_MAP = {1: "Goalkeeper", 2: "Defender", 3: "Midfielder", 4: "Forward"}
_MODEL_PKL = "models/week_model.pkl"
_HISTORY_CSV = "data/processed/player_gameweeks.csv"
_FIXTURES_CSV = "data/processed/next_gw_fixtures.csv"
_TEAMS_CSV = "data/processed/teams.csv"


def render():
    st.header("Player Selection — Budget Tracker")

    players, _ = get_fpl_data()
    players["full_name"] = players["first_name"] + " " + players["second_name"]
    players["position"] = players["element_type"].map(POSITION_MAP)
    players["value_per_point"] = players["now_cost"] / players["total_points"].replace(0, 1)
    players = players.sort_values(by="total_points", ascending=False)

    selected_players = st.multiselect(
        "Pick your players",
        options=players["full_name"],
        help="Choose up to 15 players",
    )

    selected_df = players[players["full_name"].isin(selected_players)]
    total_cost = selected_df["now_cost"].sum()
    budget_left = TOTAL_BUDGET - total_cost

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Cost", f"£{total_cost / 10:.1f}M")
    with col2:
        st.metric("Budget Left", f"£{budget_left / 10:.1f}M")

    if not selected_df.empty:
        st.subheader("Selected Players")
        st.dataframe(selected_df[["full_name", "now_cost", "total_points", "minutes", "value_per_point", "position"]])
    else:
        st.info("No players selected yet.")

    st.divider()

    # --- Optimal team now lives in Next GW page ---
    st.info("For the ML-optimised squad for next week, go to the **Next GW** page in the sidebar.")

    st.divider()

    # --- Model predictions on historical data ---
    st.header("Model Predictions on Historical Data")

    missing = []
    if not os.path.exists(_MODEL_PKL):
        missing.append(f"No trained model found at `{_MODEL_PKL}`. Go to **Train** page first.")
    if not os.path.exists(_HISTORY_CSV):
        missing.append(f"No player history found. Go to **Data** page first.")

    if missing:
        for m in missing:
            st.warning(m)
        return

    try:
        model, features = joblib.load(_MODEL_PKL)
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return

    try:
        history_df = pd.read_csv(_HISTORY_CSV)

        # Build engineered features if needed (new model uses FEATURE_COLS)
        if all(f in history_df.columns for f in features):
            # Features already present in CSV (old model)
            df = history_df.copy()
        else:
            # Newer model needs feature engineering
            if os.path.exists(_FIXTURES_CSV) and os.path.exists(_TEAMS_CSV):
                fixtures_df = pd.read_csv(_FIXTURES_CSV)
                teams_df = pd.read_csv(_TEAMS_CSV)
            else:
                from src.data_fetcher import get_fpl_data as _gfd
                _, teams_df = _gfd()
                fixtures_df = pd.DataFrame()

            if not fixtures_df.empty:
                players_df, _ = get_fpl_data()
                df = build_inference_features(history_df, players_df, fixtures_df)
            else:
                df = build_training_features(history_df, teams_df)

        X = df[features].fillna(0)
        df = df.copy()
        df["predicted_points"] = model.predict(X)

        display_cols = [c for c in ["web_name", "name", "round", "total_points", "predicted_points"] if c in df.columns]
        name_col = "web_name" if "web_name" in df.columns else "name"

        st.dataframe(
            df[display_cols]
            .sort_values("predicted_points", ascending=False)
            .head(100),
            use_container_width=True,
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.info("Try retraining the model on the **Train** page.")
