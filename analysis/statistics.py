from scipy.stats import pearsonr

def run_statistics(df):
    numeric_df = df.select_dtypes(include="number")
    desc = numeric_df.describe().to_dict()
    correlations = {}

    cols = numeric_df.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            corr, _ = pearsonr(numeric_df[cols[i]], numeric_df[cols[j]])
            correlations[f"{cols[i]} vs {cols[j]}"] = round(corr, 3)

    return desc, correlations
