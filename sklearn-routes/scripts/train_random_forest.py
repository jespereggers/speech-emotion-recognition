import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
import joblib
import os

def load_data(path):
    df = pd.read_csv(path)
    if 'label' not in df.columns:
        raise ValueError("Die Datei muss eine Spalte 'label' enthalten.")
    X = df.drop(columns=['filename','label'], errors='ignore')
    X = X.select_dtypes(include=[np.number])
    y = df['label'].astype(str)
    return X, y

def main(features_csv, out_model):
    os.makedirs(os.path.dirname(out_model), exist_ok=True)
    X, y = load_data(features_csv)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [None, 20, 40],
        "min_samples_split": [2, 5]
    }
    rf = RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs = GridSearchCV(rf, param_grid, cv=cv, scoring='balanced_accuracy', n_jobs=-1, verbose=2)
    gs.fit(X_train, y_train)

    print("Best params:", gs.best_params_)
    best = gs.best_estimator_

    y_pred = best.predict(X_test)
    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    print("Balanced accuracy:", balanced_accuracy_score(y_test, y_pred))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    importances = best.feature_importances_
    fi = pd.Series(importances, index=X.columns).sort_values(ascending=False)
    print("Top 20 feature importances:")
    print(fi.head(20).to_string())

    save_obj = {
        "model": best,
        "label_encoder": le,
        "feature_columns": list(X.columns)
    }
    joblib.dump(save_obj, out_model)
    print("Saved model to", out_model)

if __name__ == "__main__":
    import argparse
    project_path = os.path.abspath(__file__).split("sklearn-routes/")[0]

    p = argparse.ArgumentParser()
    p.add_argument("--features_csv", default=project_path+"/sklearn-routes/data/combined_features.csv")
    p.add_argument("--out_model", default=project_path+"/sklearn-routes/models/rf_model.joblib")
    args = p.parse_args()
    main(args.features_csv, args.out_model)
