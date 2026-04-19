import requests
import pandas as pd
import time
import os

BASE_API = "https://fantasy.premierleague.com/api"


def get_bootstrap_data() -> tuple:
    url = f"{BASE_API}/bootstrap-static/"
    response = requests.get(url)
    if response.status_code != 200:
        raise Exception(f"Failed to fetch bootstrap data: {response.status_code}")
    data = response.json()
    players_df = pd.DataFrame(data["elements"])
    teams_df = pd.DataFrame(data["teams"])
    events = data["events"]
    return players_df, teams_df, events


def get_fpl_data():
    players_df, teams_df, _ = get_bootstrap_data()
    return players_df, teams_df


def get_next_gw_id(events: list) -> int:
    for event in events:
        if event.get("is_next"):
            return event["id"]
    # Fallback: find current GW
    for event in events:
        if event.get("is_current"):
            return event["id"]
    raise ValueError("Could not determine next gameweek from events data.")


def get_fixtures_for_gw(gw_id: int) -> pd.DataFrame:
    url = f"{BASE_API}/fixtures/?event={gw_id}"
    response = requests.get(url)
    if response.status_code != 200:
        raise Exception(f"Failed to fetch fixtures for GW{gw_id}: {response.status_code}")
    fixtures = pd.DataFrame(response.json())
    if fixtures.empty:
        return fixtures

    os.makedirs("data/processed", exist_ok=True)
    fixtures.to_csv("data/processed/next_gw_fixtures.csv", index=False)

    _, teams_df, _ = get_bootstrap_data()
    teams_df.to_csv("data/processed/teams.csv", index=False)

    print(f"✅ Fixtures for GW{gw_id} saved ({len(fixtures)} fixtures)")
    return fixtures


def get_player_history(player_id):
    url = f"{BASE_API}/element-summary/{player_id}/"
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        if "history" not in data:
            raise ValueError("Missing 'history' key in response")
        return pd.DataFrame(data["history"])
    except Exception as e:
        print(f"❌ Failed to fetch history for player {player_id}: {e}")
        return None


def get_all_players():
    try:
        response = requests.get(f"{BASE_API}/bootstrap-static/")
        response.raise_for_status()
        bootstrap = response.json()
        return pd.DataFrame(bootstrap["elements"])
    except Exception as e:
        print(f"❌ Failed to get all players: {e}")
        return pd.DataFrame()


def fetch_weekly_data(save_path="data/processed/player_gameweeks.csv", progress_callback=None) -> pd.DataFrame:
    """
    Download gameweek history for all active FPL players (~600).
    Takes 8-10 minutes due to rate limiting.
    """
    all_players = get_all_players()
    if all_players.empty:
        raise ValueError("No players found from API.")

    active_players = all_players[all_players["status"] == "a"].copy()
    if active_players.empty:
        raise ValueError("No active players found.")

    total = len(active_players)
    print(f"🔍 Found {total} active players. Fetching all...")

    all_data = []

    for i, (_, player) in enumerate(active_players.iterrows()):
        pid = player["id"]
        name = f"{player['first_name']} {player['second_name']}"

        if i % 50 == 0:
            print(f"⬇️ Progress: {i}/{total} players fetched...")

        history = get_player_history(pid)
        if history is not None and not history.empty:
            history["player_id"] = pid
            history["name"] = name
            all_data.append(history)

        if progress_callback:
            progress_callback(i + 1, total)

        time.sleep(0.8)

    if not all_data:
        raise ValueError("No player history was fetched.")

    df = pd.concat(all_data, ignore_index=True)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"✅ Data saved to {save_path} ({df['player_id'].nunique()} players, {len(df)} rows)")

    # Also refresh fixture data
    try:
        _, _, events = get_bootstrap_data()
        next_gw = get_next_gw_id(events)
        get_fixtures_for_gw(next_gw)
    except Exception as e:
        print(f"⚠️ Could not refresh fixtures: {e}")

    return df
