
from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# تحميل النموذج وأداة التقييس وأسماء الخصائص
with open("model/best_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("model/features.pkl", "rb") as f:
    features = pickle.load(f)


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    probability = None

    if request.method == "POST":
        try:
            # استقبال القيم بنفس ترتيب الخصائص
            values = [float(request.form[name]) for name in features]

            # تحويل البيانات إلى DataFrame بأسماء الخصائص الأصلية
            input_data = pd.DataFrame([values], columns=features)

            # توحيد البيانات
            scaled_data = scaler.transform(input_data)

            # إجراء التنبؤ
            prediction = model.predict(scaled_data)[0]
            probability = model.predict_proba(scaled_data)[0][1] * 100

            # طباعة البيانات والنتيجة في Terminal
            print("Input values:", input_data.to_dict(orient="records"))
            print("Prediction:", prediction)
            print("Probability:", round(probability, 2), "%")

            if prediction == 1:
                result = "تشير نتيجة النموذج إلى احتمال وجود مرض في القلب."
            else:
                result = "تشير نتيجة النموذج إلى عدم وجود مرض في القلب."

        except Exception as e:
            result = f"حدث خطأ: {e}"

    return render_template(
        "index.html",
        features=features,
        result=result,
        probability=probability
    )


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )

