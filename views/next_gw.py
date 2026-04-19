import os
import streamlit as st
import pandas as pd

from src.data_fetcher import get_bootstrap_data, get_next_gw_id, get_fixtures_for_gw
from src.feature_engineer import build_inference_features
from src.model import predict_next_gw
from src.optimizer import select_optimal_team
from src import obsidian_writer

_HISTORY_CSV = "data/processed/player_gameweeks.csv"
_FIXTURES_CSV = "data/processed/next_gw_fixtures.csv"
_TEAMS_CSV = "data/processed/teams.csv"
_MODEL_PKL = "models/week_model.pkl"

_FDR_COLOUR = {1: "🟢", 2: "🟢", 3: "🟡", 4: "🔴", 5: "🔴"}


def _fdr_badge(fdr: float) -> str:
    key = min(5, max(1, round(fdr)))
    return f"{_FDR_COLOUR[key]} {fdr:.1f}"


def render():
    st.title("Best Squad for Next Gameweek")

    # --- Quick fixture refresh ---
    col_refresh, col_info = st.columns([1, 3])
    with col_refresh:
        if st.button("Refresh Fixture Data"):
            with st.spinner("Fetching fixtures..."):
                try:
                    _, _, events = get_bootstrap_data()
                    gw_id = get_next_gw_id(events)
                    get_fixtures_for_gw(gw_id)
                    st.success(f"GW{gw_id} fixtures updated.")
                except Exception as e:
                    st.error(f"Failed: {e}")

    # --- Guard: require data ---
    missing = []
    if not os.path.exists(_HISTORY_CSV):
        missing.append("Player history (`Data` page → Fetch Weekly Player History)")
    if not os.path.exists(_FIXTURES_CSV):
        missing.append("Fixture data (click `Refresh Fixture Data` above)")
    if not os.path.exists(_MODEL_PKL):
        missing.append("Trained model (`Train` page → Train Model)")

    if missing:
        st.warning("Missing required data:")
        for m in missing:
            st.markdown(f"- {m}")
        return

    # --- Load data ---
    try:
        history_df = pd.read_csv(_HISTORY_CSV)
        fixtures_df = pd.read_csv(_FIXTURES_CSV)
        teams_df = pd.read_csv(_TEAMS_CSV)
        players_df, _, events = get_bootstrap_data()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return

    next_gw_id = get_next_gw_id(events)

    with col_info:
        st.info(
            f"**Next GW: GW{next_gw_id}** | "
            f"{len(fixtures_df)} fixtures loaded | "
            f"{history_df['player_id'].nunique()} players in history"
        )

    # --- Build features & predict ---
    with st.spinner("Running predictions..."):
        try:
            feature_df = build_inference_features(history_df, players_df, fixtures_df)
            feature_df = feature_df[feature_df["status"] == "a"].copy()
            feature_df["web_name"] = feature_df.get(
                "web_name",
                feature_df["first_name"] + " " + feature_df["second_name"],
            )

            predicted_df = predict_next_gw(feature_df, model_path=_MODEL_PKL)
            squad_df = select_optimal_team(predicted_df)
            squad_df = squad_df.reset_index(drop=True)
        except Exception as e:
            st.error(f"Prediction / optimisation failed: {e}")
            return

    # --- Captain suggestion ---
    sorted_squad = squad_df.sort_values("predicted_points", ascending=False)
    captain_name = sorted_squad.iloc[0]["web_name"]
    vc_name = sorted_squad.iloc[1]["web_name"]
    captain_pts = sorted_squad.iloc[0]["predicted_points"]

    # --- Summary metrics ---
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Captain", captain_name, f"{captain_pts:.1f} pts predicted")
    c2.metric("Vice Captain", vc_name)
    c3.metric("Total Budget Used", f"£{squad_df['now_cost'].sum() / 10:.1f}M")
    c4.metric("Predicted GW Score", f"{squad_df['predicted_points'].sum():.1f} pts")

    st.divider()

    # --- Squad by position ---
    position_order = ["Goalkeeper", "Defender", "Midfielder", "Forward"]
    for pos in position_order:
        pos_players = squad_df[squad_df["position"] == pos].sort_values("predicted_points", ascending=False)
        if pos_players.empty:
            continue

        st.subheader(pos)
        cols = st.columns(len(pos_players))
        for col, (_, p) in zip(cols, pos_players.iterrows()):
            name = p["web_name"]
            label = name
            if name == captain_name:
                label += " ©"
            elif name == vc_name:
                label += " (vc)"
            with col:
                st.markdown(f"**{label}**")
                st.markdown(f"Predicted: **{p['predicted_points']:.1f} pts**")
                st.markdown(f"FDR: {_fdr_badge(p.get('fixture_difficulty', 3))}")
                st.markdown(f"{'🏠 Home' if p.get('is_home_next', 0) else '✈️ Away'}")
                st.markdown(f"£{p['now_cost'] / 10:.1f}M")

    st.divider()

    # --- Fixture difficulty table ---
    st.subheader("Full Squad — Fixture Difficulty")
    display_cols = ["web_name", "position", "predicted_points", "fixture_difficulty", "is_home_next", "has_dgw", "now_cost", "form_pts_5gw"]
    available_cols = [c for c in display_cols if c in squad_df.columns]
    display_df = squad_df[available_cols].copy()
    display_df["fixture_difficulty"] = display_df["fixture_difficulty"].round(1)
    display_df["predicted_points"] = display_df["predicted_points"].round(1)
    display_df["form_pts_5gw"] = display_df.get("form_pts_5gw", 0)
    display_df["now_cost"] = (display_df["now_cost"] / 10).round(1)
    display_df.columns = [c.replace("_", " ").title() for c in display_df.columns]
    st.dataframe(display_df.sort_values("Predicted Points", ascending=False), use_container_width=True)

    st.divider()

    # --- Obsidian Export ---
    st.subheader("Export to Obsidian")

    vault_path = os.environ.get("OBSIDIAN_VAULT_PATH", "")
    if not vault_path:
        vault_path = st.text_input(
            "Obsidian Vault Path",
            placeholder="/Users/you/Documents/MyVault",
            help="Or set the OBSIDIAN_VAULT_PATH environment variable.",
        )

    if st.button("Export to Obsidian") and vault_path:
        os.environ["OBSIDIAN_VAULT_PATH"] = vault_path
        try:
            written = obsidian_writer.export_to_obsidian(
                squad_df, next_gw_id, captain_name, vc_name, fixtures_df
            )
            st.success(f"Written {len(written)} files to Obsidian vault.")
            for f in written:
                st.code(str(f))
        except Exception as e:
            st.error(f"Export failed: {e}")
    elif not vault_path:
        st.info("Enter your Obsidian vault path above to enable export.")
