import pickle
import pandas as pd

# تحميل النموذج والـ Scaler
with open("model/best_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("model/features.pkl", "rb") as f:
    features = pickle.load(f)

# قراءة البيانات
df = pd.read_csv("dataset/heart.csv")

# استخراج حالة صحيحة التوقع لكل فئة
for target in [0, 1]:

    for _, row in df.iterrows():

        actual = int(row["target"])

        if actual != target:
            continue

        values = row[features].astype(float).values.reshape(1, -1)
        scaled = scaler.transform(values)

        prediction = int(model.predict(scaled)[0])

        if prediction == target:
            probability = model.predict_proba(scaled)[0][1] * 100

            print("\n" + "=" * 40)
            print("الحالة:", "سليمة" if target == 0 else "مصابة")
            print("القيم التي تدخلها في الموقع:")

            for name, value in zip(features, row[features]):
                print(f"{name}: {value}")

            print("النتيجة المتوقعة:", prediction)
            print(f"احتمالية الفئة المصابة حسب النموذج: {probability:.2f}%")
            break