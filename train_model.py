import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
import joblib

# Small synthetic dataset for initial testing
data = pd.DataFrame({
    "port": [80, 443, 53, 443, 80, 53, 22, 443, 8080, 80],
    "packet_count": [40, 120, 30, 90, 55, 45, 25, 110, 900, 750],
    "flow_duration": [8, 15, 10, 12, 9, 7, 5, 14, 1, 2],
})

model = make_pipeline(
    SimpleImputer(strategy="median"),
    IsolationForest(
        n_estimators=100,
        contamination=0.2,
        random_state=42
    )
)

model.fit(data)
joblib.dump(model, "network_model.joblib")

print("AI model trained successfully!")
print("Saved as network_model.joblib")