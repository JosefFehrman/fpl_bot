import pandas as pd
import pytest
from src.feature_engineer import (
    build_rolling_form,
    attach_fixture_difficulty,
    build_inference_features,
    FEATURE_COLS,
    POSITION_MAP,
)


def _make_history(n_players=3, n_rounds=6) -> pd.DataFrame:
    rows = []
    for pid in range(1, n_players + 1):
        for rnd in range(1, n_rounds + 1):
            rows.append({
                "player_id": pid,
                "round": rnd,
                "total_points": rnd * pid,
                "goals_scored": 1 if rnd % 3 == 0 else 0,
                "assists": 1 if rnd % 4 == 0 else 0,
                "bonus": rnd % 2,
                "ict_index": float(rnd * 2),
                "minutes": 90 if rnd % 5 != 0 else 0,
            })
    return pd.DataFrame(rows)


def _make_players(n=5) -> pd.DataFrame:
    return pd.DataFrame([
        {"id": i, "element_type": (i % 4) + 1, "team": i, "now_cost": 50 + i * 10,
         "status": "a", "web_name": f"Player{i}", "first_name": "Test", "second_name": f"Player{i}"}
        for i in range(1, n + 1)
    ])


def _make_fixtures() -> pd.DataFrame:
    return pd.DataFrame([
        {"team_h": 1, "team_a": 2, "team_h_difficulty": 2, "team_a_difficulty": 4},
        {"team_h": 3, "team_a": 4, "team_h_difficulty": 3, "team_a_difficulty": 3},
    ])


class TestBuildRollingForm:
    def test_output_has_form_columns(self):
        df = _make_history()
        result = build_rolling_form(df, window=3, for_inference=True)
        for col in ["form_pts_5gw", "form_goals_5gw", "form_assists_5gw",
                    "form_bonus_5gw", "form_ict_5gw", "form_minutes_5gw"]:
            assert col in result.columns, f"Missing column: {col}"

    def test_inference_returns_one_row_per_player(self):
        df = _make_history(n_players=4, n_rounds=5)
        result = build_rolling_form(df, window=3, for_inference=True)
        assert len(result) == 4

    def test_training_returns_all_rows(self):
        df = _make_history(n_players=2, n_rounds=5)
        result = build_rolling_form(df, window=3, for_inference=False)
        assert len(result) == 10  # 2 players × 5 rounds

    def test_training_no_leakage_first_row_is_nan(self):
        df = _make_history(n_players=1, n_rounds=5)
        result = build_rolling_form(df, window=3, for_inference=False)
        first_row = result[result["round"] == 1]
        # First row should have NaN form (no prior data)
        assert first_row["form_pts_5gw"].isna().all()

    def test_form_values_are_numeric(self):
        df = _make_history()
        result = build_rolling_form(df, window=5, for_inference=True)
        assert pd.api.types.is_numeric_dtype(result["form_pts_5gw"])


class TestAttachFixtureDifficulty:
    def test_adds_difficulty_columns(self):
        players = _make_players()
        fixtures = _make_fixtures()
        result = attach_fixture_difficulty(players, fixtures)
        assert "fixture_difficulty" in result.columns
        assert "is_home_next" in result.columns
        assert "has_dgw" in result.columns

    def test_blank_gw_penalty_is_5(self):
        players = pd.DataFrame([{"id": 99, "team": 99, "now_cost": 50}])
        fixtures = _make_fixtures()  # team 99 not in fixtures
        result = attach_fixture_difficulty(players, fixtures)
        assert result.iloc[0]["fixture_difficulty"] == 5.0

    def test_home_team_gets_correct_difficulty(self):
        players = pd.DataFrame([{"id": 1, "team": 1, "now_cost": 50}])
        fixtures = pd.DataFrame([{"team_h": 1, "team_a": 2, "team_h_difficulty": 2, "team_a_difficulty": 4}])
        result = attach_fixture_difficulty(players, fixtures)
        assert result.iloc[0]["fixture_difficulty"] == 2.0
        assert result.iloc[0]["is_home_next"] == 1

    def test_away_team_gets_correct_difficulty(self):
        players = pd.DataFrame([{"id": 2, "team": 2, "now_cost": 50}])
        fixtures = pd.DataFrame([{"team_h": 1, "team_a": 2, "team_h_difficulty": 2, "team_a_difficulty": 4}])
        result = attach_fixture_difficulty(players, fixtures)
        assert result.iloc[0]["fixture_difficulty"] == 4.0
        assert result.iloc[0]["is_home_next"] == 0

    def test_double_gameweek_detected(self):
        players = pd.DataFrame([{"id": 1, "team": 1, "now_cost": 50}])
        fixtures = pd.DataFrame([
            {"team_h": 1, "team_a": 2, "team_h_difficulty": 2, "team_a_difficulty": 4},
            {"team_h": 3, "team_a": 1, "team_h_difficulty": 3, "team_a_difficulty": 3},
        ])
        result = attach_fixture_difficulty(players, fixtures)
        assert result.iloc[0]["has_dgw"] == 1
        assert result.iloc[0]["fixture_difficulty"] == pytest.approx(2.5)  # avg of 2 and 3


class TestBuildInferenceFeatures:
    def test_all_feature_cols_present(self):
        history = _make_history()
        players = _make_players()
        fixtures = _make_fixtures()
        result = build_inference_features(history, players, fixtures)
        missing = [c for c in FEATURE_COLS if c not in result.columns]
        assert missing == [], f"Missing FEATURE_COLS: {missing}"

    def test_position_mapped_correctly(self):
        history = _make_history()
        players = _make_players()
        fixtures = _make_fixtures()
        result = build_inference_features(history, players, fixtures)
        assert set(result["position"].dropna()).issubset(set(POSITION_MAP.values()))

    def test_no_negative_costs(self):
        history = _make_history()
        players = _make_players()
        fixtures = _make_fixtures()
        result = build_inference_features(history, players, fixtures)
        assert (result["now_cost"] >= 0).all()
