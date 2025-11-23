# SHAP demo for XAI slides
# analysis/shap_explainer_demo.py
import shap
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from common.utils import load_unsw_dataset


def main():
    X_train, X_test, y_train, y_test = load_unsw_dataset(sample_size=5000)

    print("[XAI] Training RandomForest for SHAP demo...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print("[XAI] Classification report:\n", classification_report(y_test, y_pred))

    print("[XAI] Building SHAP explainer...")
    explainer = shap.TreeExplainer(clf)

    sample = X_test[:1]
    shap_values = explainer.shap_values(sample)
    
    # Handle both old and new SHAP API formats
    # New API: returns array of shape (n_samples, n_features) for binary classification
    # Old API: returns list of arrays [class_0_values, class_1_values]
    if isinstance(shap_values, list):
        # Old API: get class 1 (malicious) contributions
        contrib = shap_values[1][0]
    else:
        # New API: for binary classification, values correspond to positive class
        # Handle both 2D (n_samples, n_features) and 3D (n_samples, n_features, n_classes) arrays
        if shap_values.ndim == 3:
            # 3D array: extract class 1 (malicious) values
            contrib = shap_values[0, :, 1]
        else:
            # 2D array: already flattened for binary classification
            contrib = shap_values[0]

    top_idx = np.argsort(-np.abs(contrib))[:5]
    print("\nTop contributing features for this sample:")
    for idx in top_idx:
        # Use .item() to extract scalar from numpy array
        contrib_val = contrib[idx].item() if hasattr(contrib[idx], 'item') else float(contrib[idx])
        print(f"  Feature {idx}: contribution={contrib_val:.4f}")

    threat_score = clf.predict_proba(sample)[0, 1]
    if threat_score > 0.7:
        print("\nNarrative:")
        print(
            "This flow is likely malicious because several high-impact features "
            f"deviate from normal patterns (features {list(top_idx)})."
        )
    else:
        print("\nNarrative:")
        print(
            "This flow appears mostly benign; key traffic attributes are within "
            "normal ranges, so the model is not strongly suspicious."
        )


if __name__ == "__main__":
    main()