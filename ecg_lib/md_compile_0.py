"""Prepare metadata available independently of diagnostic annotations."""


def mdc_0(in_train, in_val, in_test, cfg, runtime):
    # scp_codes generate the target labels. Only pass independent features.
    features = ["age", "weight"]
    runtime.md_features = features
    runtime.md_features_number = len(features)

    train = in_train.loc[:, features].astype("float32")
    medians = train.median()
    if medians.isna().any():
        missing = medians.index[medians.isna()].tolist()
        raise ValueError(f"No training values for metadata columns {missing}")

    return {
        "out_train": train.fillna(medians),
        "out_val": in_val.loc[:, features].astype("float32").fillna(medians),
        "out_test": in_test.loc[:, features].astype("float32").fillna(medians),
    }, runtime
