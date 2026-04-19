import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from src.feature_engineer import FEATURE_COLS, build_training_features

if __name__ == "__main__":
    df = pd.read_csv("data/processed/player_gameweeks.csv")
    teams_df = pd.read_csv("data/processed/teams.csv")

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
        mae = mean_absolute_error(y_test, preds)
        mse = mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        results.append({"Model": name, "MAE": round(mae, 3), "MSE": round(mse, 3), "R²": round(r2, 3)})
        if name == "Random Forest":
            joblib.dump((model, FEATURE_COLS), "models/week_model.pkl")

    print(pd.DataFrame(results))
