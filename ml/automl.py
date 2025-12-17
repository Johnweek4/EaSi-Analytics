import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier


CORRELATION_THRESHOLD = 0.3


def detect_task(y):
    return "classification" if y.nunique() <= 10 else "regression"


def generate_business_insights(df, target):
    corr = df.corr()[target].drop(target)

    strong_corr = corr[abs(corr) >= CORRELATION_THRESHOLD].sort_values(ascending=False)

    if strong_corr.empty:
        return {
            "has_insights": False,
            "summary_insight": (
                "Negligible or unsatisfactory correlation was detected between the "
                "target variable and available features."
            ),
            "insights": [
                "The analysis did not identify any strong linear relationships "
                "between the target variable and other numerical features."
            ],
            "recommendations": [
                "Consider collecting additional or more relevant data, "
                "engineering new features, or exploring non-linear relationships."
            ],
            "reasoning": (
                "Correlation analysis was performed using numerical variables. "
                "Only relationships exceeding a minimum strength threshold "
                "were considered meaningful."
            )
        }

    insights = []
    recommendations = []

    positive = strong_corr[strong_corr > 0].head(3)
    negative = strong_corr[strong_corr < 0].tail(3)

    for feature in positive.index:
        insights.append(
            f"{feature} shows a strong positive relationship with {target}, "
            f"suggesting that increases in {feature} are associated with higher {target}."
        )
        recommendations.append(
            f"Strengthen or optimize {feature} to positively influence {target}."
        )

    for feature in negative.index:
        insights.append(
            f"{feature} exhibits a strong negative relationship with {target}, "
            f"indicating higher values may reduce {target}."
        )
        recommendations.append(
            f"Control or reduce {feature} to minimize negative impact on {target}."
        )

    drivers = ", ".join(strong_corr.index[:2])

    return {
        "has_insights": True,
        "summary_insight": (
            f"The analysis identified {drivers} as the most influential drivers "
            f"of {target} based on strong statistical relationships."
        ),
        "insights": insights,
        "recommendations": recommendations,
        "reasoning": (
            "The system evaluated correlations between numerical variables and "
            "the selected target. Only statistically strong relationships "
            "were interpreted as actionable business drivers."
        )
    }


def run_automl(df, target):
    numeric_df = df.select_dtypes(include="number")
    X = numeric_df.drop(columns=[target])
    y = numeric_df[target]

    task = detect_task(y)

    if task == "regression":
        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=200,
                random_state=42
            )
        }
        scores = {
            name: np.mean(cross_val_score(model, X, y, cv=5, scoring="r2"))
            for name, model in models.items()
        }
        metric = "R² Score"

    else:
        models = {
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "Random Forest Classifier": RandomForestClassifier(
                n_estimators=200,
                random_state=42
            )
        }
        scores = {
            name: np.mean(cross_val_score(model, X, y, cv=5, scoring="accuracy"))
            for name, model in models.items()
        }
        metric = "Accuracy"

    best_model = max(scores, key=scores.get)
    best_score = round(scores[best_model], 3)

    insight_block = generate_business_insights(numeric_df, target)

    return {
        "task": task,
        "scores": {k: round(v, 3) for k, v in scores.items()},
        "best_model": best_model,
        "metric": metric,
        "best_score": best_score,
        "findings": (
            f"The dataset was analyzed for patterns relevant to {target}. "
            f"Model performance was evaluated using cross-validation."
        ),
        "has_insights": insight_block["has_insights"],
        "insight": insight_block["summary_insight"],
        "business_insights": insight_block["insights"],
        "business_recommendations": insight_block["recommendations"],
        "reasoning": insight_block["reasoning"]
    }
