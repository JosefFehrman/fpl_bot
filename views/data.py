import streamlit as st
from src.data_fetcher import fetch_weekly_data, get_bootstrap_data, get_next_gw_id, get_fixtures_for_gw


def render():
    st.subheader("Update Gameweek Data")

    st.info(
        "**Fetch Fixtures Only** is fast (seconds) and updates opponent difficulty for the next GW.  \n"
        "**Fetch Weekly Player History** pulls all ~600 active players and takes 8-10 minutes."
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Fetch Fixtures Only"):
            with st.spinner("Fetching next GW fixtures..."):
                try:
                    _, _, events = get_bootstrap_data()
                    gw_id = get_next_gw_id(events)
                    fixtures = get_fixtures_for_gw(gw_id)
                    st.success(f"GW{gw_id} fixtures saved ({len(fixtures)} fixtures).")
                    st.dataframe(fixtures[["team_h", "team_a", "team_h_difficulty", "team_a_difficulty"]].head(10))
                except Exception as e:
                    st.error(f"Failed: {e}")

    with col2:
        if st.button("Fetch Weekly Player History"):
            st.warning("This fetches ~600 players and takes 8-10 minutes. Do not close this tab.")
            progress_bar = st.progress(0)
            status_text = st.empty()

            def _progress(done, total):
                progress_bar.progress(done / total)
                status_text.text(f"Fetched {done}/{total} players...")

            try:
                df = fetch_weekly_data(progress_callback=_progress)
                progress_bar.progress(1.0)
                status_text.text("")
                st.success(
                    f"Downloaded {len(df)} rows for {df['player_id'].nunique()} players. "
                    f"Fixture data also refreshed."
                )
                st.dataframe(df.head())
            except Exception as e:
                st.error(f"Failed: {e}")
