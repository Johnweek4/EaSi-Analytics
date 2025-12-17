import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error


def run_regression(df, target_column):
    numeric_df = df.select_dtypes(include="number")

    X = numeric_df.drop(columns=[target_column])
    y = numeric_df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42
        )
    }

    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        r2 = round(r2_score(y_test, preds), 3)
        rmse = round(np.sqrt(mean_squared_error(y_test, preds)), 3)

        results[name] = {
            "r2": r2,
            "rmse": rmse,
            "predictions": preds.tolist()
        }

    best_model = max(results, key=lambda x: results[x]["r2"])

    explanation = (
        f"{best_model} was selected because it achieved the highest R² score, "
        f"indicating stronger predictive performance compared to other models."
    )

    recommendation = (
        "You can improve results by adding more predictive features, "
        "reducing noise in data, or tuning model hyperparameters."
    )

    return {
        "results": results,
        "best_model": best_model,
        "explanation": explanation,
        "recommendation": recommendation,
        "y_test": y_test.tolist()
    }
