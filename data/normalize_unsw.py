import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder

def normalize_unsw(
    input_csv="UNSW-NB15_1.csv",
    sample_size=5000,
    output_csv="unsw_normalized.csv"
):
    print("Loading dataset:", input_csv)

    # Load with mixed types allowed
    df = pd.read_csv(input_csv, low_memory=False)

    print(f"Loaded {len(df)} rows.")
    print(f"Sampling {sample_size} rows…")

    # If sample_size > len(df), use full dataset
    df = df.sample(min(sample_size, len(df)), random_state=42).reset_index(drop=True)

    # Remove redundant columns if present
    drop_cols = [col for col in ["id", "attack_cat", "label"] if col not in df.columns]
    # The UNSW dataset usually has:
    # - attack_cat (string)
    # - label (0 or 1)
    # Keep label, drop attack_cat (text)
    if "attack_cat" in df.columns:
        df = df.drop(columns=["attack_cat"])

    # Separate labels
    label = df["label"].astype(int)
    df = df.drop(columns=["label"])

    # Split numerical vs categorical
    num_cols = [col for col in df.columns if df[col].dtype != "object"]
    cat_cols = [col for col in df.columns if df[col].dtype == "object"]

    print(f"Found {len(num_cols)} numerical features.")
    print(f"Found {len(cat_cols)} categorical features.")

    # Fix mixed types in numeric columns
    for col in df.columns:
        if df[col].dtype == "object":
            # Try numeric conversion, else mark as categorical
            try:
                df[col] = pd.to_numeric(df[col])
                num_cols.append(col)
                if col in cat_cols:
                    cat_cols.remove(col)
            except:
                pass

    # Encode categorical columns
    if cat_cols:
        print("Encoding categorical features…")
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        encoded = encoder.fit_transform(df[cat_cols])
        encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(cat_cols))
    else:
        encoded_df = pd.DataFrame()

    # Combine numeric + encoded categorical
    X_num = df[num_cols].astype(float)
    X = pd.concat([X_num, encoded_df], axis=1)

    print("Normalizing with StandardScaler…")
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X)

    final_df = pd.DataFrame(X_norm, columns=X.columns)
    final_df["label"] = label.reset_index(drop=True)

    print("Saving normalized file:", output_csv)
    final_df.to_csv(output_csv, index=False)

    print("DONE. Final shape:", final_df.shape)


if __name__ == "__main__":
    # CHANGE sample_size here
    normalize_unsw(
        input_csv="UNSW-NB15_1.csv",
        sample_size=5000,
        output_csv="unsw_normalized.csv"
    )
