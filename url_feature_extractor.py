
import ipaddress
import re
import string
from urllib.parse import urlsplit, urlunsplit

import pandas as pd
import tldextract


# ============================================================
# FEATURE NAMES
# MUST MATCH THE ANDROID KOTLIN EXTRACTOR EXACTLY
# ============================================================

FEATURE_NAMES = [
    "LengthOfURL",
    "DomainLengthOfURL",
    "IsDomainIP",
    "TLDLength",
    "LetterCntInURL",
    "URLLetterRatio",
    "DigitCntInURL",
    "URLDigitRatio",
    "EqualCharCntInURL",
    "QuesMarkCntInURL",
    "AmpCharCntInURL",
    "NumberOfHashtags",
    "HavingPath",
    "PathLength",
    "HavingQuery",
    "HavingFragment",
    "HavingAnchor",
    "HasSSL",
]


# ============================================================
# TLD EXTRACTOR
# Uses the local suffix data without requiring an internet
# connection to download the public suffix list.
# ============================================================

TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=None)


# ============================================================
# URL NORMALIZATION
# ============================================================

def normalize_url(url):
    if pd.isna(url):
        raise ValueError("URL is empty or missing.")

    url = str(url).strip()

    if not url:
        raise ValueError("URL is empty.")

    # Add a default scheme if one is missing.
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "https://" + url

    parsed = urlsplit(url)

    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Unsupported URL scheme.")

    if not parsed.hostname:
        raise ValueError("URL does not contain a valid hostname.")

    return url


# ============================================================
# REGISTERED DOMAIN EXTRACTION
# Used by train.py for domain-aware validation splitting.
# ============================================================

def get_registered_domain(url):
    normalized = normalize_url(url)
    parsed = urlsplit(normalized)

    hostname = parsed.hostname.lower().rstrip(".")

    # Handle IP addresses separately.
    try:
        ipaddress.ip_address(hostname)
        return hostname
    except ValueError:
        pass

    # Handle localhost and single-label hostnames.
    extracted = TLD_EXTRACTOR(hostname)

    if extracted.domain and extracted.suffix:
        return f"{extracted.domain}.{extracted.suffix}".lower()

    if extracted.domain:
        return extracted.domain.lower()

    return hostname


# ============================================================
# SINGLE URL FEATURE EXTRACTION
# ============================================================

def extract_features(raw_url):

    normalized = normalize_url(raw_url)
    parsed = urlsplit(normalized)

    # --------------------------------------------------------
    # Basic URL components
    # --------------------------------------------------------

    hostname = parsed.hostname.lower().rstrip(".")
    path = parsed.path
    query = parsed.query
    fragment = parsed.fragment

    # --------------------------------------------------------
    # Domain information
    # --------------------------------------------------------

    try:
        ipaddress.ip_address(hostname)
        is_domain_ip = 1
        tld_length = 0
    except ValueError:
        is_domain_ip = 0

        extracted = TLD_EXTRACTOR(hostname)
        tld_length = len(extracted.suffix)

    domain_length = len(hostname)

    # --------------------------------------------------------
    # Character counts
    # --------------------------------------------------------

    url_length = len(normalized)

    letter_count = sum(
        1 for character in normalized
        if character in string.ascii_letters
    )

    digit_count = sum(
        1 for character in normalized
        if character in string.digits
    )

    letter_ratio = (
        letter_count / url_length if url_length > 0 else 0.0
    )

    digit_ratio = (
        digit_count / url_length if url_length > 0 else 0.0
    )

    # --------------------------------------------------------
    # Special character counts
    # --------------------------------------------------------

    equal_count = normalized.count("=")
    question_count = normalized.count("?")
    ampersand_count = normalized.count("&")
    hashtag_count = normalized.count("#")

    # --------------------------------------------------------
    # Path, query, and fragment information
    # --------------------------------------------------------

    having_path = int(path not in ("", "/"))
    path_length = len(path)

    having_query = int(bool(query))
    having_fragment = int(bool(fragment))

    # HavingAnchor is defined here as the presence of @.
    # Keep this definition identical in the Kotlin extractor.
    having_anchor = int("@" in normalized)

    # --------------------------------------------------------
    # HTTPS information
    # --------------------------------------------------------

    has_ssl = int(parsed.scheme.lower() == "https")

    # --------------------------------------------------------
    # Return features in the exact required order
    # --------------------------------------------------------

    features = {
        "LengthOfURL": url_length,
        "DomainLengthOfURL": domain_length,
        "IsDomainIP": is_domain_ip,
        "TLDLength": tld_length,
        "LetterCntInURL": letter_count,
        "URLLetterRatio": letter_ratio,
        "DigitCntInURL": digit_count,
        "URLDigitRatio": digit_ratio,
        "EqualCharCntInURL": equal_count,
        "QuesMarkCntInURL": question_count,
        "AmpCharCntInURL": ampersand_count,
        "NumberOfHashtags": hashtag_count,
        "HavingPath": having_path,
        "PathLength": path_length,
        "HavingQuery": having_query,
        "HavingFragment": having_fragment,
        "HavingAnchor": having_anchor,
        "HasSSL": has_ssl,
    }

    return features


# ============================================================
# DATAFRAME FEATURE EXTRACTION
# Used by train.py and test.py
# ============================================================

def extract_dataframe(df, url_column="URL"):

    if url_column not in df.columns:
        raise ValueError(
            f"Column '{url_column}' was not found in the dataset."
        )

    valid_indices = []
    feature_rows = []
    errors = []

    for index, raw_url in df[url_column].items():

        try:
            features = extract_features(raw_url)

            valid_indices.append(index)
            feature_rows.append(features)

        except Exception as error:

            errors.append({
                "row": int(index) if str(index).isdigit() else str(index),
                "url": str(raw_url),
                "error": str(error),
            })

    valid_df = df.loc[valid_indices].copy()

    if feature_rows:

        feature_df = pd.DataFrame(
            feature_rows,
            index=valid_indices
        )

        for name in FEATURE_NAMES:
            valid_df[name] = feature_df[name].astype("float64")

    else:

        for name in FEATURE_NAMES:
            valid_df[name] = pd.Series(
                index=valid_df.index,
                dtype="float64"
            )

    return valid_df.reset_index(drop=True), errors


# ============================================================
# SINGLE URL TESTING
# ============================================================

def test_single_url(url):

    normalized = normalize_url(url)
    features = extract_features(url)

    print("\nNormalized URL:")
    print(normalized)

    print("\nRegistered Domain:")
    print(get_registered_domain(url))

    print("\nExtracted Features:")

    for index, name in enumerate(FEATURE_NAMES, start=1):
        print(f"{index:2}. {name:22} = {features[name]}")

    vector = [features[name] for name in FEATURE_NAMES]

    print("\nOrdered Feature Vector:")
    print(vector)

    return features


# ============================================================
# CSV PROCESSING MODE
# ============================================================

def rebuild_dataset(input_file, output_file, url_column="URL"):

    print(f"Reading dataset: {input_file}")

    df = pd.read_csv(input_file)

    print(f"Loaded {len(df):,} rows.")

    processed_df, errors = extract_dataframe(
        df,
        url_column=url_column
    )

    processed_df.to_csv(output_file, index=False)

    print("\nDataset processing complete.")
    print(f"Original rows:        {len(df):,}")
    print(f"Successfully parsed:  {len(processed_df):,}")
    print(f"Invalid URLs skipped: {len(errors):,}")
    print(f"Saved: {output_file}")

    if errors:

        error_file = output_file.rsplit(".", 1)[0] + "_errors.json"

        import json

        with open(error_file, "w", encoding="utf-8") as file:
            json.dump(errors, file, indent=4)

        print(f"Error report saved: {error_file}")


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="QuishingTest 18-feature URL extractor"
    )

    parser.add_argument(
        "url",
        nargs="?",
        help="URL to analyze individually"
    )

    parser.add_argument(
        "--csv",
        help="Input CSV dataset to process"
    )

    parser.add_argument(
        "--output",
        help="Output CSV filename"
    )

    parser.add_argument(
        "--url-column",
        default="URL",
        help="Name of URL column (default: URL)"
    )

    args = parser.parse_args()

    if args.csv:

        if not args.output:
            parser.error("--output is required when using --csv")

        rebuild_dataset(
            args.csv,
            args.output,
            args.url_column
        )

    elif args.url:

        test_single_url(args.url)

    else:

        parser.print_help()
