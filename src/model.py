import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from src.feature_engineer import FEATURE_COLS, build_training_features


def train_model(
    csv_path="data/processed/player_gameweeks.csv",
    teams_csv="data/processed/teams.csv",
    model_path="models/week_model.pkl",
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    if os.path.exists(teams_csv):
        teams_df = pd.read_csv(teams_csv)
    else:
        from src.data_fetcher import get_fpl_data
        _, teams_df = get_fpl_data()

    feature_df = build_training_features(df, teams_df)
    feature_df = feature_df.dropna(subset=FEATURE_COLS + ["total_points"])

    X = feature_df[FEATURE_COLS].fillna(0)
    y = feature_df["total_points"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        results.append({
            "Model": name,
            "MAE": round(mean_absolute_error(y_test, preds), 3),
            "MSE": round(mean_squared_error(y_test, preds), 3),
            "R²": round(r2_score(y_test, preds), 3),
        })
        if name == "Random Forest":
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            joblib.dump((model, FEATURE_COLS), model_path)

    return pd.DataFrame(results)


def predict_next_gw(feature_matrix_df: pd.DataFrame, model_path="models/week_model.pkl") -> pd.DataFrame:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No trained model found at {model_path}. Train a model first.")
    model, features = joblib.load(model_path)
    X = feature_matrix_df[features].fillna(0)
    out = feature_matrix_df.copy()
    out["predicted_points"] = model.predict(X)
    return out
