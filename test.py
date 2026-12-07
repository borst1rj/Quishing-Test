
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
import argparse

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from url_feature_extractor import (
    FEATURE_NAMES,
    extract_dataframe,
    extract_features,
    get_registered_domain,
)


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_CSV = "PhiUSIIL_train.csv"
TEST_CSV = "PhiUSIIL_test.csv"

MODEL_PATH = os.path.join(
    "models",
    "quishing_model.keras"
)

SCALER_JSON_PATH = os.path.join(
    "models",
    "scaler.json"
)

OUTPUT_PREDICTIONS = os.path.join(
    "models",
    "test_predictions.csv"
)

CLASSIFICATION_THRESHOLD = 0.50


# ============================================================
# VERIFY REQUIRED FILES
# ============================================================

def check_required_files():

    required_files = [
        TRAIN_CSV,
        TEST_CSV,
        MODEL_PATH,
        SCALER_JSON_PATH,
    ]

    for path in required_files:

        if not os.path.exists(path):

            raise FileNotFoundError(
                f"Required file not found: {path}. "
                "Run split_dataset.py and train.py first."
            )

    os.makedirs("models", exist_ok=True)

#Single URL Testing Code

def test_single_url(url):

    print("\n" + "=" * 60)
    print("SINGLE URL PHISHING TEST")
    print("=" * 60)

    # ------------------------------------------
    # 1. Extract URL features
    # ------------------------------------------

    print("\nExtracting URL features...")

    try:
        features = extract_features(url)

    except Exception as error:
        print(f"ERROR: Could not extract URL features: {error}")
        return

    print(f"\nOriginal URL: {url}")
    print(f"Normalized URL: {features.get('normalized_url', 'N/A')}")

    print("\nExtracted Features:")
    print("-" * 60)

    feature_values = []

    for name in FEATURE_NAMES:
        value = float(features[name])
        feature_values.append(value)

        print(f"{name:25s}: {value}")

    # ------------------------------------------
    # 2. Load scaler
    # ------------------------------------------

    print("\nLoading training scaler...")

    with open(SCALER_JSON_PATH, "r", encoding="utf-8") as file:
        scaler = json.load(file)

    if scaler["feature_names"] != FEATURE_NAMES:
        raise ValueError("Scaler feature order does not match extractor.")

    means = np.array(scaler["mean"], dtype=np.float32)
    scales = np.array(scaler["scale"], dtype=np.float32)

    # ------------------------------------------
    # 3. Scale features
    # ------------------------------------------

    raw_features = np.array(
        feature_values,
        dtype=np.float32
    ).reshape(1, -1)

    scaled_features = (raw_features - means) / scales

    print("\nScaled Features:")
    print("-" * 60)

    print(scaled_features[0])

    # ------------------------------------------
    # 4. Load trained model
    # ------------------------------------------

    print("\nLoading trained model...")

    model = tf.keras.models.load_model(MODEL_PATH)

    # ------------------------------------------
    # 5. Predict phishing probability
    # ------------------------------------------

    prediction = model.predict(
        scaled_features,
        verbose=0
    )

    phishing_probability = float(model.predict(scaled_features, verbose=0)[0][0])

    print("\nDEBUG INFORMATION")
    print("------------------------------")
    print("Model output:", phishing_probability)
    print("Predicted class:", 1 if phishing_probability >= 0.5 else 0)
    print("Expected class for Google: 0 (Legitimate)")
    print("------------------------------")

    # ------------------------------------------
    # 6. Calculate trust score
    # ------------------------------------------

    trust_score = round(
        (1.0 - phishing_probability) * 100
    )

    trust_score = max(0, min(100, trust_score))

    # ------------------------------------------
    # 7. Determine risk level
    # ------------------------------------------

    if phishing_probability >= 0.70:
        risk_level = "HIGH RISK"

    elif phishing_probability >= 0.30:
        risk_level = "MEDIUM RISK"

    else:
        risk_level = "LOW RISK"

    # ------------------------------------------
    # 8. Display results
    # ------------------------------------------

    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)

    print(f"URL: {url}")

    print(
        f"Phishing Probability: "
        f"{phishing_probability * 100:.2f}%"
    )

    print(f"Trust Score: {trust_score}/100")

    print(f"Risk Level: {risk_level}")

    print("=" * 60)

    print("\nSingle URL test completed.")



# ============================================================
# LOAD SCALER
# ============================================================

def load_scaler():

    print("\nLoading saved scaler...")

    with open(
        SCALER_JSON_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        scaler_data = json.load(file)

    saved_features = scaler_data.get("feature_names")

    if saved_features != FEATURE_NAMES:

        raise ValueError(
            "Feature names or feature order do not match "
            "the saved scaler."
        )

    means = np.asarray(
        scaler_data["mean"],
        dtype=np.float32
    )

    scales = np.asarray(
        scaler_data["scale"],
        dtype=np.float32
    )

    if len(means) != len(FEATURE_NAMES):
        raise ValueError("Scaler mean count is incorrect.")

    if len(scales) != len(FEATURE_NAMES):
        raise ValueError("Scaler scale count is incorrect.")

    if not np.all(np.isfinite(means)):
        raise ValueError("Scaler means contain invalid values.")

    if not np.all(np.isfinite(scales)):
        raise ValueError("Scaler scales contain invalid values.")

    if np.any(scales <= 0):
        raise ValueError("Scaler contains zero or negative scales.")

    print("Scaler loaded successfully.")
    print(f"Scaler feature count: {len(FEATURE_NAMES)}")

    return means, scales


# ============================================================
# LOAD AND EXTRACT TEST FEATURES
# ============================================================

def load_test_data():

    print(f"\nLoading held-out test dataset: {TEST_CSV}")

    source_test_df = pd.read_csv(TEST_CSV)

    required_columns = {"URL", "Label"}

    missing = required_columns.difference(
        source_test_df.columns
    )

    if missing:

        raise ValueError(
            f"Test dataset is missing columns: {sorted(missing)}"
        )

    source_test_df = source_test_df[
        ["URL", "Label"]
    ].copy()

    source_test_df["Label"] = pd.to_numeric(
        source_test_df["Label"],
        errors="coerce"
    )

    source_test_df = source_test_df.dropna(
        subset=["URL", "Label"]
    ).copy()

    source_test_df["URL"] = (
        source_test_df["URL"].astype(str).str.strip()
    )

    source_test_df = source_test_df[
        source_test_df["URL"] != ""
    ]

    source_test_df = source_test_df[
        source_test_df["Label"].isin([0, 1])
    ].copy()

    source_test_df["Label"] = (
        source_test_df["Label"].astype("int32")
    )

    print("\nExtracting the 18 test features...")

    test_df, errors = extract_dataframe(
        source_test_df,
        url_column="URL"
    )

    print(f"Rows in test file:         {len(source_test_df):,}")
    print(f"Rows successfully parsed: {len(test_df):,}")
    print(f"Invalid URLs skipped:     {len(errors):,}")

    if errors:

        error_path = os.path.join(
            "models",
            "test_url_errors.json"
        )

        with open(
            error_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                errors[:5000],
                file,
                indent=2
            )

        print(f"URL errors saved to: {error_path}")

    if test_df.empty:

        raise ValueError(
            "No usable test URLs remained after feature extraction."
        )

    test_df = test_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    test_df = test_df.dropna(
        subset=FEATURE_NAMES + ["URL", "Label"]
    ).copy()

    if test_df.empty:

        raise ValueError(
            "No usable test rows remain after removing invalid features."
        )

    if test_df["Label"].nunique() != 2:

        raise ValueError(
            "Test dataset must contain both label classes."
        )

    print(f"Final usable test rows: {len(test_df):,}")

    return test_df


# ============================================================
# VERIFY TRAINING / TEST DOMAIN SEPARATION
# ============================================================

def check_domain_separation(test_df):

    print("\nChecking registered-domain separation...")

    training_df = pd.read_csv(
        TRAIN_CSV,
        usecols=["URL"]
    )

    training_domains = set(
        training_df["URL"]
        .dropna()
        .astype(str)
        .apply(get_registered_domain)
    )

    test_domains = set(
        test_df["URL"]
        .apply(get_registered_domain)
    )

    overlapping_domains = (
        training_domains.intersection(test_domains)
    )

    print(
        f"Training domains: {len(training_domains):,}"
    )

    print(
        f"Test domains:     {len(test_domains):,}"
    )

    print(
        f"Overlapping domains: {len(overlapping_domains):,}"
    )

    if overlapping_domains:

        print(
            "\nWARNING: Some registered domains appear in both "
            "training and test data."
        )

        print(
            "The final evaluation may be affected by domain leakage."
        )

        print(
            "Example overlapping domains:",
            list(overlapping_domains)[:10]
        )

    else:

        print(
            "SUCCESS: No registered domains overlap."
        )


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_model():

    print("\nLoading trained neural network...")

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print("Model loaded successfully.")

    print("Model input shape:", model.input_shape)
    print("Model output shape:", model.output_shape)

    if model.input_shape[-1] != len(FEATURE_NAMES):

        raise ValueError(
            "Model input feature count does not match "
            "the 18 extracted features."
        )

    if model.output_shape[-1] != 1:

        raise ValueError(
            "Expected a single sigmoid output."
        )

    return model


# ============================================================
# SCALE TEST FEATURES
# ============================================================

def scale_test_features(test_df, means, scales):

    print("\nScaling test features...")

    X_test = test_df[
        FEATURE_NAMES
    ].to_numpy(dtype=np.float32)

    X_test = (
        X_test - means
    ) / scales

    if not np.all(np.isfinite(X_test)):

        raise ValueError(
            "Scaled test features contain invalid values."
        )

    print("Test features scaled successfully.")

    return X_test


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(model, test_df, X_test):

    print("\n" + "=" * 60)
    print("FINAL HELD-OUT TEST EVALUATION")
    print("=" * 60)

    y_test = test_df["Label"].to_numpy(
        dtype=np.int32
    )

    # Model output: probability of phishing.
    phishing_probabilities = model.predict(
        X_test,
        verbose=1
    ).flatten()

    # Convert probabilities into predicted classes.
    predictions = (
        phishing_probabilities >= CLASSIFICATION_THRESHOLD
    ).astype(np.int32)

    # Trust score: 100 = most trusted.
    trust_scores = np.rint(
        (1.0 - phishing_probabilities) * 100
    ).astype(np.int32)

    trust_scores = np.clip(
        trust_scores,
        0,
        100
    )

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    roc_auc = roc_auc_score(
        y_test,
        phishing_probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        phishing_probabilities
    )

    brier = brier_score_loss(
        y_test,
        phishing_probabilities
    )

    matrix = confusion_matrix(
        y_test,
        predictions
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\nTEST METRICS")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")
    print(f"Brier:     {brier:.4f}")

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "Legitimate",
                "Phishing"
            ],
            digits=4
        )
    )

    print("CONFUSION MATRIX")

    print(matrix)

    # --------------------------------------------------------
    # Trust score statistics
    # --------------------------------------------------------

    legitimate_mask = (y_test == 0)
    phishing_mask = (y_test == 1)

    print("\nAVERAGE TRUST SCORES")

    print(
        "Legitimate URLs: "
        f"{np.mean(trust_scores[legitimate_mask]):.2f}"
    )

    print(
        "Phishing URLs:   "
        f"{np.mean(trust_scores[phishing_mask]):.2f}"
    )

    # --------------------------------------------------------
    # Save individual predictions
    # --------------------------------------------------------

    results_df = pd.DataFrame({

        "URL": test_df["URL"].to_numpy(),

        "Actual_Label": y_test,

        "Predicted_Label": predictions,

        "Phishing_Probability": phishing_probabilities,

        "Trust_Score": trust_scores,

        "Actual_Class": np.where(
            y_test == 1,
            "Phishing",
            "Legitimate"
        ),

        "Predicted_Class": np.where(
            predictions == 1,
            "Phishing",
            "Legitimate"
        ),

        "Correct_Prediction": (
            predictions == y_test
        )
    })

    results_df.to_csv(
        OUTPUT_PREDICTIONS,
        index=False
    )

    print(
        f"\nIndividual predictions saved to: "
        f"{OUTPUT_PREDICTIONS}"
    )

    return {
        "accuracy": float(accuracy),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "brier_score": float(brier),
        "confusion_matrix": matrix.tolist(),
        "test_rows": int(len(test_df)),
        "threshold": CLASSIFICATION_THRESHOLD
    }


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        type=str,
        help="Test a single URL instead of the entire test dataset."
)

    args = parser.parse_args()

    if args.url:
        test_single_url(args.url)
        return


    print("=" * 60)
    print("QUISHINGTEST MODEL TESTING")
    print("=" * 60)

    print(f"\nExpected feature count: {len(FEATURE_NAMES)}")

    if len(FEATURE_NAMES) != 18:

        raise ValueError(
            "Expected exactly 18 URL features."
        )

    check_required_files()

    # Load test data and extract features.
    test_df = load_test_data()

    # Verify that the split kept domains separate.
    check_domain_separation(test_df)

    # Load the saved training scaler.
    means, scales = load_scaler()

    # Load the trained model.
    model = load_model()

    # Scale using training means and scales.
    X_test = scale_test_features(
        test_df,
        means,
        scales
    )

    # Evaluate the independent test set.
    results = evaluate_model(
        model,
        test_df,
        X_test
    )

    # --------------------------------------------------------
    # Save evaluation summary
    # --------------------------------------------------------

    summary_path = os.path.join(
        "models",
        "test_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("TESTING COMPLETE")
    print("=" * 60)

    print("\nSaved evaluation files:")
    print(" - models/test_predictions.csv")
    print(" - models/test_summary.json")

    print("\nThe model was evaluated using the held-out test set.")


# ============================================================
# RUN TESTING
# ============================================================

if __name__ == "__main__":
    main()