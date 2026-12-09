from flask import Flask, request, render_template
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

app = Flask(__name__)

REQUIRED_FIELDS = [
    "City", "Road_Type", "Road_Condition", "Weather_Condition",
    "Visibility_km", "Rainfall_mm", "Temperature_C", "Hour",
    "Day_of_Week", "Is_Weekend", "Traffic_Volume",
    "Average_Speed_kmh", "Vehicle_Density", "Road_Capacity",
    "Traffic_Signal_Delay_min", "Previous_Accidents",
    "Pedestrian_Density", "Emergency_Response_Distance_km"
]

CATEGORICAL_FIELDS = {
    "City", "Road_Type", "Road_Condition",
    "Weather_Condition", "Day_of_Week"
}

INTEGER_FIELDS = {
    "Hour", "Is_Weekend", "Previous_Accidents"
}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = {}

        for field in REQUIRED_FIELDS:
            value = request.form.get(field, "").strip()

            if not value:
                return render_template(
                    "index.html",
                    error=f"Please enter {field.replace('_', ' ')}."
                ), 400

            if field in CATEGORICAL_FIELDS:
                data[field] = value
            elif field in INTEGER_FIELDS:
                data[field] = int(value)
            else:
                data[field] = float(value)

        input_df = CustomData(**data).to_dataframe()

        risk_level, confidence = PredictPipeline().predict(input_df)

        return render_template(
            "index.html",
            result=risk_level,
            probability=confidence
        )

    except (ValueError, TypeError):
        return render_template(
            "index.html",
            error="Please enter valid numerical values."
        ), 400

    except Exception:
        app.logger.exception("Prediction failed")
        return render_template(
            "index.html",
            error="Prediction failed. Please check your inputs."
        ), 500


if __name__ == "__main__":
    app.run(debug=True)
