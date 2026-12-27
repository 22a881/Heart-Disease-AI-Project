
import pickle
import sklearn

print("Scikit-learn:", sklearn.__version__)

with open("model/best_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("model/features.pkl", "rb") as f:
    features = pickle.load(f)

print("Model loaded successfully!")
print("Scaler loaded successfully!")
print("Features:", features)
print("Number of features:", scaler.n_features_in_)
