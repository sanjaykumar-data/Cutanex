"""Train a small reproducible classifier on explicitly synthetic data only.

No clinical accuracy is claimed. The public app serves fixed fictional cases
and anonymized class IDs; arbitrary patient inputs are never forwarded.
"""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from train_symptom import create_clean_symptom_dataset

ROOT = Path(__file__).resolve().parent

def main():
    df, features = create_clean_symptom_dataset()
    x = df[features].to_numpy()
    labels = sorted(df.disease.unique())
    y = np.array([labels.index(s) for s in df.disease])
    groups = np.array(["".join(map(str, row)) for row in x])
    train, test = next(GroupShuffleSplit(test_size=.25, n_splits=1, random_state=42).split(x, y, groups))
    assert not set(groups[train]) & set(groups[test])
    search = GridSearchCV(LogisticRegression(max_iter=500, random_state=42),
                          {"C": [.01, .1, 1, 10]}, scoring="f1_macro",
                          cv=StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42))
    search.fit(x[train], y[train], groups=groups[train])
    estimator = search.best_estimator_
    pred = estimator.predict(x[test])
    metrics = {"data_type": "synthetic", "samples": len(x), "train_samples": len(train),
               "test_samples": len(test), "overlapping_feature_patterns": 0,
               "accuracy": round(float(accuracy_score(y[test], pred)), 4),
               "macro_f1": round(float(f1_score(y[test], pred, average="macro")), 4),
               "balanced_accuracy": round(float(balanced_accuracy_score(y[test], pred)), 4),
               "cv_macro_f1": round(float(search.best_score_), 4), "best_C": search.best_params_["C"],
               "clinical_validation": False, "patient_predictions_enabled": False}
    examples = []
    for c in estimator.classes_:
        ix = next(i for i in test if y[i] == c)
        examples.append({"case_id": len(examples)+1, "features": x[ix].astype(int).tolist(),
                         "expected_class": int(c)+1})
    model = {"version": "synthetic-logreg-v1", "features": features,
             "classes": [int(c)+1 for c in estimator.classes_],
             "coef": estimator.coef_.tolist(), "intercept": estimator.intercept_.tolist(),
             "examples": examples, "metrics": metrics}
    (ROOT / "models" / "research_demo.json").write_text(json.dumps(model, indent=2)+"\n")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
