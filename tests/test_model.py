import os
import joblib
import tempfile
import pandas as pd
import pytest
from src.feature_engineer import FEATURE_COLS
from src.model import predict_next_gw


def _make_feature_df(n=20) -> pd.DataFrame:
    return pd.DataFrame({
        "form_pts_5gw": [3.0] * n,
        "form_goals_5gw": [0.5] * n,
        "form_assists_5gw": [0.3] * n,
        "form_bonus_5gw": [0.8] * n,
        "form_ict_5gw": [20.0] * n,
        "form_minutes_5gw": [80.0] * n,
        "fixture_difficulty": [3.0] * n,
        "is_home_next": [1] * n,
        "has_dgw": [0] * n,
        "position_encoded": [2] * n,
        "now_cost": [60] * n,
        "web_name": [f"Player{i}" for i in range(n)],
        "team": [i % 20 + 1 for i in range(n)],
        "position": ["Defender"] * n,
    })


class TestPredictNextGw:
    def test_adds_predicted_points_column(self, tmp_model):
        df = _make_feature_df()
        result = predict_next_gw(df, model_path=tmp_model)
        assert "predicted_points" in result.columns

    def test_prediction_count_matches_input(self, tmp_model):
        df = _make_feature_df(15)
        result = predict_next_gw(df, model_path=tmp_model)
        assert len(result) == 15

    def test_predictions_are_numeric(self, tmp_model):
        df = _make_feature_df()
        result = predict_next_gw(df, model_path=tmp_model)
        assert pd.api.types.is_numeric_dtype(result["predicted_points"])

    def test_missing_model_raises_file_not_found(self):
        df = _make_feature_df()
        with pytest.raises(FileNotFoundError):
            predict_next_gw(df, model_path="/nonexistent/model.pkl")

    def test_handles_nan_features_gracefully(self, tmp_model):
        df = _make_feature_df()
        df.loc[0, "form_pts_5gw"] = float("nan")
        result = predict_next_gw(df, model_path=tmp_model)
        assert len(result) == len(df)
        assert not result["predicted_points"].isna().any()


@pytest.fixture
def tmp_model(tmp_path):
    """Train a tiny RandomForest and save it to a temp path."""
    from sklearn.ensemble import RandomForestRegressor
    import numpy as np

    X = pd.DataFrame({col: [float(i % 5)] * 50 for i, col in enumerate(FEATURE_COLS)})
    y = pd.Series([float(i % 10) for i in range(50)])

    model = RandomForestRegressor(n_estimators=5, random_state=42)
    model.fit(X, y)

    path = str(tmp_path / "test_model.pkl")
    joblib.dump((model, FEATURE_COLS), path)
    return path
