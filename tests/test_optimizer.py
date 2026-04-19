import pandas as pd
import pytest
from src.optimizer import select_optimal_team, TOTAL_BUDGET


def _make_squad_pool(n_per_pos: dict = None) -> pd.DataFrame:
    """Create a pool of players large enough to pick a legal 15-man squad."""
    if n_per_pos is None:
        n_per_pos = {"Goalkeeper": 4, "Defender": 8, "Midfielder": 8, "Forward": 6}

    rows = []
    team_counter = 1
    for pos, count in n_per_pos.items():
        for i in range(count):
            rows.append({
                "id": len(rows) + 1,
                "web_name": f"{pos[:3]}{i}",
                "position": pos,
                "team": (team_counter % 20) + 1,
                "now_cost": 50 + (i * 5),
                "predicted_points": 5.0 + i * 0.5,
            })
            team_counter += 1
    return pd.DataFrame(rows)


class TestSelectOptimalTeam:
    def test_returns_15_players(self):
        pool = _make_squad_pool()
        squad = select_optimal_team(pool)
        assert len(squad) == 15

    def test_position_quotas_respected(self):
        pool = _make_squad_pool()
        squad = select_optimal_team(pool)
        counts = squad["position"].value_counts()
        assert counts.get("Goalkeeper", 0) == 2
        assert counts.get("Defender", 0) == 5
        assert counts.get("Midfielder", 0) == 5
        assert counts.get("Forward", 0) == 3

    def test_budget_not_exceeded(self):
        pool = _make_squad_pool()
        squad = select_optimal_team(pool)
        assert squad["now_cost"].sum() <= TOTAL_BUDGET

    def test_max_3_per_team(self):
        pool = _make_squad_pool()
        squad = select_optimal_team(pool)
        assert squad["team"].value_counts().max() <= 3

    def test_maximises_predicted_points(self):
        # One expensive high-scorer vs many cheap low-scorers
        pool = _make_squad_pool()
        pool.loc[0, "predicted_points"] = 100.0  # make one player unmissable
        squad = select_optimal_team(pool)
        assert pool.loc[0, "web_name"] in squad["web_name"].values

    def test_raises_without_predicted_points_column(self):
        pool = _make_squad_pool()
        pool = pool.drop(columns=["predicted_points"])
        with pytest.raises(ValueError, match="predicted_points"):
            select_optimal_team(pool)

    def test_excludes_zero_cost_players(self):
        pool = _make_squad_pool()
        pool.loc[0, "now_cost"] = 0
        squad = select_optimal_team(pool)
        assert 0 not in squad["now_cost"].values
