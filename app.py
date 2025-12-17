from flask import Flask, render_template, request
import pandas as pd
import plotly.express as px
import plotly.io as pio

from ml.automl import run_automl

app = Flask(__name__)


@app.route("/", methods=["GET"])
def upload():
    return render_template(
        "upload.html",
        uploaded=False,
        numeric_columns=[]
    )


@app.route("/configure", methods=["POST"])
def configure():
    file = request.files["file"]
    df = pd.read_csv(file)

    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    df.to_csv("temp.csv", index=False)

    return render_template(
        "upload.html",
        uploaded=True,
        numeric_columns=numeric_columns
    )


@app.route("/analyze", methods=["POST"])
def analyze():
    target = request.form.get("target")
    df = pd.read_csv("temp.csv")

    output = run_automl(df, target)

    fig = px.bar(
        x=list(output["scores"].keys()),
        y=list(output["scores"].values()),
        labels={"x": "Model", "y": output["metric"]},
        title="Model Performance Comparison"
    )

    visual_html = pio.to_html(fig, full_html=False)

    return render_template(
        "dashboard.html",
        task=output["task"],
        metric=output["metric"],
        best_score=output["best_score"],
        findings=output["findings"],
        insight=output["insight"],
        business_insights=output["business_insights"],
        business_recommendations=output["business_recommendations"],
        reasoning=output["reasoning"],
        visual=visual_html
    )


if __name__ == "__main__":
    app.run(debug=True)
