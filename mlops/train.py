import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier


def train_model():
    df = pd.read_csv("train.csv")

    df = df[["Survived", "Pclass", "Sex", "Age", "Fare"]]

    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

    X = df.drop("Survived", axis=1)
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.05, random_state=1
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
      ("clf", RandomForestClassifier(
    n_estimators=50,
    random_state=42
))

    ])

    model.fit(X_train, y_train)

    joblib.dump(model, "artifacts/model.joblib")

    return model, X_test, y_test
