def generate_insights(correlations):
    insights = []

    for pair, value in correlations.items():
        if abs(value) > 0.7:
            insights.append(f"Strong correlation between {pair} (r={value})")

    return insights or ["No strong correlations found"]
