
import pandas as pd
import tldextract

from sklearn.model_selection import GroupShuffleSplit

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = "PhiUSIIL_cleaned.csv"

TRAIN_FILE = "PhiUSIIL_train.csv"
TEST_FILE = "PhiUSIIL_test.csv"

TEST_SIZE = 0.30
RANDOM_STATE = 42

# Use the built-in public suffix list.
# This avoids requiring an online download.
extractor = tldextract.TLDExtract(suffix_list_urls=None)


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("Original dataset shape:", df.shape)

# Make sure the required columns exist
required_columns = ["URL", "Label"]

if not all(column in df.columns for column in required_columns):
    raise ValueError("Dataset must contain URL and Label columns.")

df = df[["URL", "Label"]].copy()


# --------------------------------------------------
# EXTRACT REGISTERED DOMAINS
# --------------------------------------------------

def get_registered_domain(url):

    try:
        url = str(url).strip()

        result = extractor(url)

        # Registered domain, such as google.com
        registered_domain = result.top_domain_under_public_suffix

        if registered_domain:
            return registered_domain.lower()

        # Fallback for IP addresses, localhost, or unusual URLs
        return result.domain.lower() or url.lower()

    except Exception:
        return str(url).lower()


df["DomainGroup"] = df["URL"].apply(get_registered_domain)


# --------------------------------------------------
# CHECK DOMAIN GROUPS
# --------------------------------------------------

print("\nUnique registered domains:")
print(df["DomainGroup"].nunique())

print("\nURLs without a usable domain:")
print(
    (df["DomainGroup"] == "").sum()
)


# --------------------------------------------------
# SPLIT DATASET BY DOMAIN
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=30,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

best_split = None
best_difference = float("inf")

# Try multiple domain-based splits and choose the one
# closest to a 70/30 row split and balanced label ratios.

for train_indices, test_indices in splitter.split(
    df,
    groups=df["DomainGroup"]
):

    train_df = df.iloc[train_indices]
    test_df = df.iloc[test_indices]

    size_difference = abs(
        len(test_df) / len(df) - TEST_SIZE
    )

    train_distribution = train_df["Label"].value_counts(
        normalize=True
    )

    test_distribution = test_df["Label"].value_counts(
        normalize=True
    )

    label_difference = sum(
        abs(
            train_distribution.get(label, 0)
            - test_distribution.get(label, 0)
        )
        for label in [0, 1]
    )

    score = size_difference + label_difference

    if score < best_difference:
        best_difference = score
        best_split = (train_indices, test_indices)


train_indices, test_indices = best_split

train_df = df.iloc[train_indices].copy()
test_df = df.iloc[test_indices].copy()


# --------------------------------------------------
# VERIFY NO DOMAIN LEAKAGE
# --------------------------------------------------

train_domains = set(train_df["DomainGroup"])
test_domains = set(test_df["DomainGroup"])

overlapping_domains = train_domains.intersection(test_domains)

if overlapping_domains:
    raise ValueError("Domain leakage detected!")

print("\nDomain overlap:", len(overlapping_domains))


# --------------------------------------------------
# REMOVE HELPER COLUMN
# --------------------------------------------------

train_df = train_df[["URL", "Label"]]
test_df = test_df[["URL", "Label"]]


# --------------------------------------------------
# SAVE DATASETS
# --------------------------------------------------

train_df.to_csv(TRAIN_FILE, index=False)
test_df.to_csv(TEST_FILE, index=False)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n------------------------------")
print("DATASET SPLIT RESULTS")
print("------------------------------")

print("\nTraining dataset:")
print("Rows:", len(train_df))
print("Percentage:", round(len(train_df) / len(df) * 100, 2), "%")
print("Unique domains:", len(train_domains))
print(train_df["Label"].value_counts())

print("\nTesting dataset:")
print("Rows:", len(test_df))
print("Percentage:", round(len(test_df) / len(df) * 100, 2), "%")
print("Unique domains:", len(test_domains))
print(test_df["Label"].value_counts())

print("\nTraining label percentages:")
print(train_df["Label"].value_counts(normalize=True) * 100)

print("\nTesting label percentages:")
print(test_df["Label"].value_counts(normalize=True) * 100)

print("\n------------------------------")
print("FILES SAVED SUCCESSFULLY")
print("------------------------------")

print(TRAIN_FILE)
print(TEST_FILE)
