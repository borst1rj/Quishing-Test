
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

from url_feature_extractor import (
    FEATURE_NAMES,
    extract_dataframe,
    get_registered_domain,
)


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_CSV = "PhiUSIIL_train.csv"
TEST_CSV = "PhiUSIIL_test.csv"

OUTPUT_DIR = "models"

RANDOM_SEED = 42
VALIDATION_SIZE = 0.20
VALIDATION_SPLIT_ATTEMPTS = 30

EPOCHS = 100
BATCH_SIZE = 256

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_feature_data(csv_path):

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Could not find {csv_path}."
        )

    print(f"\nLoading {csv_path}...")

    source_df = pd.read_csv(csv_path)

    required = {"URL", "Label"}
    missing = required.difference(source_df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    source_df = source_df[["URL", "Label"]].copy()

    source_df["Label"] = pd.to_numeric(
        source_df["Label"],
        errors="coerce"
    )

    source_df = source_df.dropna(
        subset=["URL", "Label"]
    ).copy()

    source_df["URL"] = (
        source_df["URL"].astype(str).str.strip()
    )

    source_df = source_df[source_df["URL"] != ""]

    source_df = source_df[
        source_df["Label"].isin([0, 1])
    ].copy()

    source_df["Label"] = source_df["Label"].astype("int32")

    print("Extracting the 18 URL features...")

    feature_df, errors = extract_dataframe(
        source_df,
        url_column="URL"
    )

    print(f"Rows in source file:       {len(source_df):,}")
    print(f"Rows successfully parsed: {len(feature_df):,}")
    print(f"Invalid URLs skipped:     {len(errors):,}")

    if errors:

        error_path = os.path.join(
            OUTPUT_DIR,
            os.path.basename(csv_path).replace(
                ".csv",
                "_errors.json"
            )
        )

        with open(error_path, "w", encoding="utf-8") as file:
            json.dump(errors[:5000], file, indent=2)

        print(f"URL errors saved to: {error_path}")

    if feature_df.empty:
        raise ValueError(
            "No usable URLs remained after feature extraction."
        )

    if feature_df["Label"].nunique() != 2:
        raise ValueError(
            "The dataset must contain both label classes."
        )

    feature_df = feature_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    feature_df = feature_df.dropna(
        subset=FEATURE_NAMES + ["URL", "Label"]
    ).copy()

    feature_df["Label"] = feature_df["Label"].astype("int32")

    print(f"Usable rows after cleaning: {len(feature_df):,}")

    print("\nClass distribution:")

    print(
        feature_df["Label"]
        .value_counts()
        .sort_index()
        .rename(index={
            0: "Legitimate",
            1: "Phishing"
        })
    )

    return feature_df


# ============================================================
# DOMAIN-AWARE TRAINING / VALIDATION SPLIT
# ============================================================

def create_validation_split(feature_df):

    print("\nCreating domain-aware validation split...")

    groups = feature_df["URL"].apply(
        get_registered_domain
    ).to_numpy()

    labels = feature_df["Label"].to_numpy()

    overall_phishing_ratio = np.mean(labels)

    splitter = GroupShuffleSplit(
        n_splits=VALIDATION_SPLIT_ATTEMPTS,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_SEED
    )

    best_split = None
    best_score = float("inf")

    for train_indices, validation_indices in splitter.split(
        feature_df,
        labels,
        groups
    ):

        train_labels = labels[train_indices]
        validation_labels = labels[validation_indices]

        # Both portions must contain both classes.
        if len(np.unique(train_labels)) != 2:
            continue

        if len(np.unique(validation_labels)) != 2:
            continue

        validation_ratio = (
            len(validation_indices) / len(feature_df)
        )

        validation_phishing_ratio = np.mean(
            validation_labels
        )

        size_difference = abs(
            validation_ratio - VALIDATION_SIZE
        )

        class_difference = abs(
            validation_phishing_ratio - overall_phishing_ratio
        )

        score = size_difference + class_difference

        if score < best_score:
            best_score = score
            best_split = (
                train_indices,
                validation_indices
            )

    if best_split is None:
        raise ValueError(
            "Could not create a suitable domain-aware "
            "validation split. Check the number of unique domains "
            "and class distribution."
        )

    train_indices, validation_indices = best_split

    training_df = feature_df.iloc[
        train_indices
    ].copy()

    validation_df = feature_df.iloc[
        validation_indices
    ].copy()

    training_domains = set(
        groups[train_indices]
    )

    validation_domains = set(
        groups[validation_indices]
    )

    overlap = training_domains.intersection(
        validation_domains
    )

    if overlap:
        raise RuntimeError(
            "Domain leakage detected between training "
            "and validation data."
        )

    print("\nValidation split complete.")

    print(
        f"Training rows:   {len(training_df):,} "
        f"({len(training_df) / len(feature_df) * 100:.2f}%)"
    )

    print(
        f"Validation rows: {len(validation_df):,} "
        f"({len(validation_df) / len(feature_df) * 100:.2f}%)"
    )

    print(
        f"Training domains:   {len(training_domains):,}"
    )

    print(
        f"Validation domains: {len(validation_domains):,}"
    )

    print(
        f"Overlapping domains: {len(overlap)}"
    )

    return training_df, validation_df


# ============================================================
# BUILD NEURAL NETWORK
# ============================================================

def build_model(input_features):

    model = tf.keras.Sequential([

        tf.keras.layers.Input(
            shape=(input_features,)
        ),

        tf.keras.layers.Dense(
            32,
            activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(0.001)
        ),

        tf.keras.layers.Dropout(0.30),

        tf.keras.layers.Dense(
            16,
            activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(0.001)
        ),

        tf.keras.layers.Dropout(0.30),

        tf.keras.layers.Dense(
            1,
            activation="sigmoid"
        )
    ])

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="binary_crossentropy",

        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            ),

            tf.keras.metrics.Precision(
                name="precision"
            ),

            tf.keras.metrics.Recall(
                name="recall"
            ),

            tf.keras.metrics.AUC(
                name="roc_auc",
                curve="ROC"
            ),

            tf.keras.metrics.AUC(
                name="pr_auc",
                curve="PR"
            )
        ]
    )

    return model


# ============================================================
# SAVE SCALER FILES
# ============================================================

def save_scaler(scaler):

    mean_values = scaler.mean_.astype("float32")
    scale_values = scaler.scale_.astype("float32")

    np.save(
        os.path.join(OUTPUT_DIR, "scaler_mean.npy"),
        mean_values
    )

    np.save(
        os.path.join(OUTPUT_DIR, "scaler_scale.npy"),
        scale_values
    )

    scaler_data = {
        "feature_names": FEATURE_NAMES,
        "mean": mean_values.tolist(),
        "scale": scale_values.tolist()
    }

    with open(
        os.path.join(OUTPUT_DIR, "scaler.json"),
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            scaler_data,
            file,
            indent=4
        )

    with open(
        os.path.join(OUTPUT_DIR, "feature_names.txt"),
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(FEATURE_NAMES))

    print("\nScaler files saved.")


# ============================================================
# MAIN TRAINING PROCESS
# ============================================================

def main():

    print("=" * 60)
    print("QUISHINGTEST MODEL TRAINING")
    print("=" * 60)

    print("\nFeature count:", len(FEATURE_NAMES))

    if len(FEATURE_NAMES) != 18:
        raise ValueError(
            "Expected exactly 18 URL features."
        )

    # --------------------------------------------------------
    # Verify the independent test file exists.
    # Do not use it for training or validation.
    # --------------------------------------------------------

    if not os.path.exists(TEST_CSV):
        raise FileNotFoundError(
            f"Could not find {TEST_CSV}."
        )

    test_urls = pd.read_csv(
        TEST_CSV,
        usecols=["URL"]
    )

    print(
        f"\nIndependent test set available: "
        f"{len(test_urls):,} URLs"
    )

    print(
        "The independent test set will NOT be used "
        "during model training."
    )

    del test_urls

    # --------------------------------------------------------
    # Load training data and extract features.
    # --------------------------------------------------------

    feature_df = load_feature_data(TRAIN_CSV)

    # --------------------------------------------------------
    # Create training and validation portions.
    # --------------------------------------------------------

    training_df, validation_df = create_validation_split(
        feature_df
    )

    # --------------------------------------------------------
    # Separate features and labels.
    # --------------------------------------------------------

    X_train = training_df[FEATURE_NAMES].to_numpy(
        dtype="float32"
    )

    y_train = training_df["Label"].to_numpy(
        dtype="float32"
    )

    X_validation = validation_df[FEATURE_NAMES].to_numpy(
        dtype="float32"
    )

    y_validation = validation_df["Label"].to_numpy(
        dtype="float32"
    )

    # --------------------------------------------------------
    # Feature scaling.
    # IMPORTANT: Fit ONLY on training data.
    # --------------------------------------------------------

    print("\nScaling features...")

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X_train
    ).astype("float32")

    X_validation = scaler.transform(
        X_validation
    ).astype("float32")

    save_scaler(scaler)

    # --------------------------------------------------------
    # Build model.
    # --------------------------------------------------------

    print("\nBuilding neural network...")

    model = build_model(
        input_features=len(FEATURE_NAMES)
    )

    model.summary()

    # --------------------------------------------------------
    # Training callbacks.
    # --------------------------------------------------------

    best_model_path = os.path.join(
        OUTPUT_DIR,
        "best_quishing_model.keras"
    )

    callbacks = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        ),

        tf.keras.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )
    ]

    # --------------------------------------------------------
    # Train model.
    # --------------------------------------------------------

    print("\nStarting model training...")
    print("=" * 60)

    history = model.fit(

        X_train,
        y_train,

        validation_data=(
            X_validation,
            y_validation
        ),

        epochs=EPOCHS,
        batch_size=BATCH_SIZE,

        callbacks=callbacks,

        verbose=1
    )

    # --------------------------------------------------------
    # Load best checkpoint.
    # --------------------------------------------------------

    print("\nLoading best model checkpoint...")

    best_model = tf.keras.models.load_model(
        best_model_path
    )

    # Save the best model under the main model filename.
    model_path = os.path.join(
        OUTPUT_DIR,
        "quishing_model.keras"
    )

    best_model.save(model_path)

    print(f"Best model saved: {model_path}")

    # --------------------------------------------------------
    # Evaluate using validation data.
    # --------------------------------------------------------

    print("\nEvaluating validation data...")

    evaluation = best_model.evaluate(
        X_validation,
        y_validation,
        verbose=0
    )

    for name, value in zip(
        best_model.metrics_names,
        evaluation
    ):

        print(f"{name}: {value:.4f}")

    # --------------------------------------------------------
    # Generate predictions.
    # --------------------------------------------------------

    probabilities = best_model.predict(
        X_validation,
        verbose=0
    ).flatten()

    predictions = (
        probabilities >= 0.5
    ).astype("int32")

    print("\nClassification Report:")

    print(
        classification_report(
            y_validation,
            predictions,
            target_names=[
                "Legitimate",
                "Phishing"
            ],
            digits=4
        )
    )

    print("Confusion Matrix:")

    matrix = confusion_matrix(
        y_validation,
        predictions
    )

    print(matrix)

    roc_auc = roc_auc_score(
        y_validation,
        probabilities
    )

    pr_auc = average_precision_score(
        y_validation,
        probabilities
    )

    print(f"\nValidation ROC-AUC: {roc_auc:.4f}")
    print(f"Validation PR-AUC:  {pr_auc:.4f}")

    # --------------------------------------------------------
    # Save training summary.
    # --------------------------------------------------------

    summary = {

        "dataset": TRAIN_CSV,

        "feature_count": len(FEATURE_NAMES),

        "feature_names": FEATURE_NAMES,

        "label_mapping": {
            "0": "Legitimate",
            "1": "Phishing"
        },

        "training_rows": int(len(training_df)),

        "validation_rows": int(len(validation_df)),

        "epochs_completed": len(history.history["loss"]),

        "validation_roc_auc": float(roc_auc),

        "validation_pr_auc": float(pr_auc),

        "confusion_matrix": matrix.tolist(),

        "classification_report": classification_report(
            y_validation,
            predictions,
            target_names=[
                "Legitimate",
                "Phishing"
            ],
            output_dict=True
        ),

        "history": {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        }
    }

    summary_path = os.path.join(
        OUTPUT_DIR,
        "training_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Finish.
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    print("\nSaved files:")

    print(" - models/quishing_model.keras")
    print(" - models/best_quishing_model.keras")
    print(" - models/scaler.json")
    print(" - models/scaler_mean.npy")
    print(" - models/scaler_scale.npy")
    print(" - models/feature_names.txt")
    print(" - models/training_summary.json")

    print("\nThe independent test set has not been used.")
    print("Use test.py for the final independent evaluation.")


# ============================================================
# RUN TRAINING
# ============================================================

if __name__ == "__main__":
    main()
