import argparse, json, joblib, warnings
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnxruntime as ort

warnings.filterwarnings("ignore", category=UserWarning)

def build_models(n_classes:int):
    # Strong, diverse baselines
    models = {
        # linear margin
        "LogReg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, n_jobs=None, multi_class="auto"))
        ]),
        # kernel margin
        "SVM-RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=5.0, gamma="scale", probability=True))
        ]),
        # trees
        "RandomForest": RandomForestClassifier(
            n_estimators=400, max_depth=None, min_samples_split=2, n_jobs=-1
        ),
        "GradBoost": GradientBoostingClassifier(
            learning_rate=0.05, n_estimators=500, max_depth=3
        ),
        # boosted trees (usually top on tabular)
        "XGBoost": XGBClassifier(
            n_estimators=600,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            n_jobs=-1,
            tree_method="hist"
        ),
    }
    return models

def main(csv_path:str, out_dir:str):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)

    # split features/label
    if "label" in df.columns: y = df["label"].astype(str); X = df.drop(columns=["label"])
    elif "target" in df.columns: y = df["target"].astype(str); X = df.drop(columns=["target"])
    else:
        # assume last col is label if not numeric
        non_num = [c for c in df.columns if not np.issubdtype(df[c].dtype, np.number)]
        assert len(non_num) >= 1, "No label column found. Add a 'label' column."
        y = df[non_num[0]].astype(str); X = df.drop(columns=[non_num[0]])

    # keep only numeric sensor columns
    X = X.select_dtypes(include=[np.number]).copy()
    assert X.shape[1] > 0, "No numeric feature columns found."

    # encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    classes = le.classes_.tolist()

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    # cross-validate candidates
    models = build_models(n_classes=len(classes))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores = {}
    for name, model in models.items():
        s = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=None)
        scores[name] = (float(np.mean(s)), float(np.std(s)))
        print(f"{name:12s} | CV Acc: {scores[name][0]:.4f} ± {scores[name][1]:.4f}")

    # pick best by mean CV
    best_name = max(scores, key=lambda k: scores[k][0])
    best_model = models[best_name]
    print(f"\nBest model by CV: {best_name} (mean acc={scores[best_name][0]:.4f})")

    # fit best on train, evaluate on test
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    print(f"\nTEST Accuracy ({best_name}): {test_acc:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=classes))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

    # save artifacts
    joblib.dump(best_model, out / "model.pkl")
    joblib.dump(le, out / "label_encoder.pkl")
    (out / "feature_columns.json").write_text(json.dumps(X.columns.tolist(), indent=2))
    meta = {
        "best_model": best_name,
        "cv_scores": scores,
        "test_accuracy": float(test_acc),
        "n_features": int(X.shape[1]),
        "classes": classes
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved: {out/'model.pkl'}, {out/'label_encoder.pkl'}, {out/'feature_columns.json'}, {out/'meta.json'}")

    # ONNX export (skl2onnx works for sklearn pipelines and xgboost-sklearn wrapper)
    try:
        initial_types = [("input", FloatTensorType([None, X.shape[1]]))]
        onnx_model = convert_sklearn(
            best_model,
            initial_types=initial_types,
            options={id(best_model): {"zipmap": False}}
        )
        onnx_path = out / "model.onnx"
        with open(onnx_path, "wb") as f:
            f.write(onnx_model.SerializeToString())
        print(f"Saved ONNX: {onnx_path}")

        # quick sanity test with ONNXRuntime
        sess = ort.InferenceSession(str(onnx_path))
        sample = X_test.iloc[:1].astype(np.float32).to_numpy()
        outputs = sess.run(None, {"input": sample})
        # Try to map: if probability output, take argmax; else it's already labels
        out_arr = outputs[0]
        if out_arr.ndim == 2 and out_arr.shape[1] == len(classes):
            idx = int(np.argmax(out_arr, axis=1)[0])
        else:
            idx = int(out_arr[0])
        print("ONNX test prediction (decoded):", classes[idx])
    except Exception as e:
        print("ONNX export skipped (likely unsupported ops for chosen model). Error:", e)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=str, required=True, help="Path to dataset CSV (with 'label' column).")
    p.add_argument("--out", type=str, default="artifacts", help="Output folder for model files.")
    args = p.parse_args()
    main(args.csv, args.out)
