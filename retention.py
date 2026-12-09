"""Train, evaluate and batch score the insurance renewal model."""

import argparse
from decimal import Decimal
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SOURCE = "https://data.mendeley.com/datasets/vfchtm5y7j/1"
SOURCE_SHA = "904906d5bd00566bd60af40be7ea12b2cb253c2724799ffa761f77d574354eeb"
DOWNLOAD_API = (
    "https://data.mendeley.com/public-api/datasets/vfchtm5y7j/files/"
    "6a105b8a-fd66-443a-9866-8e7ed11c63e1/file_downloaded"
)
KEY = ["PolID", "year"]
TENURE = "Client_Seniority"
FEATURES = [
    TENURE, "age_of_car_M", "Car_power_M", "Car_2ndDriver_M",
    "num_policiesC", "metro_code", "Policy_PaymentMethodA", "Policy_PaymentMethodH",
    "Insuredcapital_content_re", "Insuredcapital_continent_re", "appartment",
    "NClaims1", "NClaims2", "Claims1", "Claims2",
]
TARGET = "nonrenewal"
PROTOCOL = "v1"


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def download(path):
    if path.exists():
        if digest(path) != SOURCE_SHA:
            raise ValueError(f"Existing source has a different checksum: {path}")
        return
    metadata = requests.get(DOWNLOAD_API, timeout=30)
    metadata.raise_for_status()
    response = requests.get(metadata.json()["url"], timeout=60)
    response.raise_for_status()
    raw = response.content
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Download failed the published SHA-256 check.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        file.write(raw)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def budget(value):
    rate = float(value)
    if not 0 < rate <= 1:
        raise argparse.ArgumentTypeError("Budget must be a fraction greater than 0 and at most 1.")
    return rate


def validate(frame, fields, *, allow_empty=False):
    missing = set(fields) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    frame = frame[fields].copy()
    if frame.empty and not allow_empty:
        raise ValueError("Expected at least one record.")
    if frame[KEY].isna().any().any() or frame["PolID"].str.strip().eq("").any():
        raise ValueError("Customer and year keys must be complete.")
    for column in fields:
        if column != "PolID":
            frame[column] = pd.to_numeric(frame[column], errors="raise")
    if np.isinf(frame.drop(columns="PolID").to_numpy(dtype=float)).any():
        raise ValueError("Infinite numeric values are unsupported.")
    years = frame["year"]
    if not (years.gt(0) & years.mod(1).eq(0)).all() or frame.duplicated(KEY).any():
        raise ValueError("Expected unique customer-year keys with positive integer years.")
    return frame


def load_panel(path, fixture):
    raw = path.read_bytes()
    source_sha = sha256(raw).hexdigest()
    if not fixture and source_sha != SOURCE_SHA:
        raise ValueError("Source checksum mismatch. Use the original data_ex.csv from Mendeley v1.")
    frame = pd.read_csv(io.BytesIO(raw), dtype={"PolID": str}, encoding="utf-8-sig")
    frame = validate(frame, KEY + ["Retention"] + FEATURES)
    if not frame["Retention"].dropna().isin([0, 1]).all():
        raise ValueError("Retention must be 0, 1 or missing.")
    return frame.sort_values(KEY), source_sha


def build_panel(raw):
    previous = raw[KEY + FEATURES].assign(year=lambda data: data["year"] + 1)
    panel = raw[KEY + ["Retention"]].merge(previous, on=KEY, how="left", indicator=True)
    panel["has_prior_snapshot"] = panel.pop("_merge").eq("both")
    following = raw[KEY].assign(year=lambda data: data["year"] - 1, next_observed=True)
    panel = panel.merge(following, on=KEY, how="left")
    panel["next_observed"] = panel["next_observed"].eq(True)
    panel["later_observed"] = panel["year"].lt(panel.groupby("PolID")["year"].transform("max"))
    panel[TARGET] = 1 - panel["Retention"]
    panel["label_check"] = np.select(
        [panel["year"].eq(raw["year"].max()), panel["Retention"].isna(),
         panel["Retention"].eq(1) & panel["next_observed"],
         panel["Retention"].eq(0) & ~panel["later_observed"]],
        ["outside_followup", "missing_label", "renewal_agrees", "nonrenewal_agrees"],
        default="history_disagrees",
    )
    return panel


def fit(frame, regularization):
    if frame[TARGET].nunique() != 2:
        raise ValueError("Training requires both renewal outcomes.")
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          StandardScaler(),
                          LogisticRegression(C=regularization, max_iter=1000))
    return model.fit(frame[FEATURES], frame[TARGET].astype(int))


def rank(frame, values, rate):
    ranked = frame[KEY + [TENURE]].assign(score=values)
    ranked = ranked.sort_values(["score", "PolID"], ascending=[False, True])
    ranks = np.arange(1, len(ranked) + 1)
    ranked["rank"] = ranks
    slots = int(len(ranked) * Decimal(str(rate)))
    ranked["selected"] = ranks <= slots
    return ranked


def evaluate(frame, model, rate, cohort):
    rows = []
    for method, values in [
        ("Tenure rule", -frame[TENURE].fillna(np.inf)),
        ("Logistic regression", model.predict_proba(frame[FEATURES])[:, 1]),
    ]:
        ranked = rank(frame, values, rate)
        rows.append(dict(cohort=cohort, method=method, eligible=len(frame), **outcome_metrics(
            frame.loc[ranked.index, TARGET], ranked["selected"]
        )))
    return rows


def outcome_metrics(outcomes, selected):
    known = outcomes.notna()
    positives = outcomes.eq(1)
    contacted = int(selected.sum())
    selected_known = int((selected & known).sum())
    nonrenewals = int(positives.sum())
    captured = int((selected & positives).sum())
    return dict(
        known_outcomes=int(known.sum()), known_selected_outcomes=selected_known,
        nonrenewals=nonrenewals, contacted=contacted, captured=captured,
        precision=captured / contacted if contacted and selected_known == contacted else None,
        recall=captured / nonrenewals if known.all() and nonrenewals else None,
    )


def train(source, output, rate, fixture):
    raw, source_sha = load_panel(source, fixture)
    if set(raw["year"]) != set(range(1, 6)):
        raise ValueError("Expected all five annual cohorts.")
    panel = build_panel(raw)
    comparable = panel.loc[panel["has_prior_snapshot"] & panel[TARGET].notna()]
    training = comparable.loc[comparable["year"].eq(2)]
    validation = comparable.loc[comparable["year"].eq(3)]
    eligible = panel.loc[panel["has_prior_snapshot"] & panel["year"].eq(4)]
    if training.empty or validation.empty or eligible.empty:
        raise ValueError("Years 2–4 require eligible customers; years 2–3 also need known labels.")
    hashes = eligible["PolID"].map(lambda key: sha256(f"{PROTOCOL}|4|{key}".encode()).hexdigest())
    audit = eligible.loc[hashes.sort_values().index[:1000]]
    golden = audit.loc[audit["label_check"].isin(["renewal_agrees", "nonrenewal_agrees"])]
    if golden.empty:
        raise ValueError("No gold labels agreed with the observed history. Review label timing.")

    # Freeze the audit before fitting or evaluating a model.
    output.mkdir(parents=True, exist_ok=False)
    audit_path = output / "golden_audit.csv"
    golden_path = output / "golden.parquet"
    audit[KEY + ["Retention", "next_observed", "later_observed", "label_check"]].to_csv(
        audit_path, index=False)
    golden[KEY + FEATURES + [TARGET, "label_check"]].to_parquet(golden_path, index=False)
    write_json(output / "golden_manifest.json", dict(
        protocol=PROTOCOL, source=None if fixture else SOURCE, source_sha256=source_sha,
        fixture=fixture, cohort_year=4, sampled=len(audit), included=len(golden),
        audit_status=audit["label_check"].value_counts().to_dict(),
        audit_sha256=digest(audit_path), golden_sha256=digest(golden_path),
    ))
    panel.to_parquet(output / "validated_panel.parquet", index=False)
    panel.groupby(["year", "has_prior_snapshot", "label_check"], observed=True).agg(
        rows=("PolID", "size"), nonrenewals=(TARGET, "sum")
    ).reset_index().to_csv(output / "data_audit.csv", index=False)
    eligible[KEY + FEATURES].to_csv(output / "scoring_snapshot.csv", index=False)

    trials = []
    for strength in (0.01, 0.1, 1.0):
        trial = fit(training, strength)
        result = evaluate(validation, trial, rate, "Validation")[1]
        trials.append((strength, result["captured"]))
    strength = max(trials, key=lambda result: result[1])[0]
    model = fit(pd.concat([training, validation]), strength)
    model_path = output / "model.joblib"
    joblib.dump(model, model_path)
    reviews = evaluate(eligible, model, rate, "Full holdout") + evaluate(
        golden, model, rate, "Golden sample")
    report = pd.DataFrame(reviews)
    report.to_csv(output / "evaluation.csv", index=False)
    write_json(output / "evaluation.json", dict(
        fixture=fixture, source_sha256=source_sha, protocol=PROTOCOL,
        sklearn_version=sklearn.__version__, budget=rate, selected_c=strength,
        train_rows=len(training), validation_rows=len(validation), validation_trials=trials,
        holdout_eligible=len(eligible), holdout_missing_labels=int(eligible[TARGET].isna().sum()),
        holdout_disagreements=int(eligible["label_check"].eq("history_disagrees").sum()),
        model_sha256=digest(model_path), results=reviews,
    ))
    print(report.to_string(index=False))


def score(snapshot, model_path, output, rate):
    frame = validate(pd.read_csv(snapshot, dtype={"PolID": str}), KEY + FEATURES)
    if frame["year"].nunique() != 1:
        raise ValueError("Score one cohort at a time to apply the budget correctly.")
    model = joblib.load(model_path)
    ranking = rank(frame, model.predict_proba(frame[FEATURES])[:, 1], rate)
    segments = pd.cut(ranking[TENURE], [-np.inf, 2, 5, np.inf],
                      labels=["Up to 2 years", "Over 2 to 5 years", "Over 5 years"])
    ranking["tenure_segment"] = segments.astype("string").fillna("Unknown")
    output.mkdir(parents=True, exist_ok=False)
    ranking.to_csv(output / "ranked_customers.csv", index=False)
    ranking.loc[ranking["selected"]].to_csv(output / "outreach.csv", index=False)
    segments = ranking.groupby("tenure_segment", observed=True).agg(
        eligible=("rank", "size"), selected=("selected", "sum")
    ).reset_index()
    segments["coverage"] = segments["selected"] / segments["eligible"]
    segments.to_csv(output / "segments.csv", index=False)
    write_json(output / "scoring_run.json", dict(
        input_sha256=digest(snapshot), model_sha256=digest(model_path),
        budget=rate, cohort_year=int(frame["year"].iloc[0]), rows=len(frame),
        selected=int(ranking["selected"].sum()), missing_features=frame[FEATURES].isna().sum().to_dict(),
        score_quantiles={str(q): value for q, value in
                         ranking["score"].quantile([0, .1, .5, .9, 1]).items()},
    ))


def monitor(ranked, outcomes, output):
    ranking = validate(pd.read_csv(ranked, dtype={"PolID": str}), KEY + ["selected"])
    if not ranking["selected"].isin([0, 1]).all():
        raise ValueError("Expected boolean selected values in the ranked file.")
    observed = validate(pd.read_csv(outcomes, dtype={"PolID": str}), KEY + ["Retention"],
                        allow_empty=True)
    if not observed["Retention"].dropna().isin([0, 1]).all():
        raise ValueError("Retention must be 0, 1 or missing.")
    joined = ranking.merge(observed, on=KEY, how="left", validate="one_to_one")
    metrics = outcome_metrics(1 - joined["Retention"], joined["selected"].astype(bool))
    write_json(output, dict(
        ranked_sha256=digest(ranked), outcomes_sha256=digest(outcomes),
        scored=len(joined), selected=metrics["contacted"], known_outcomes=metrics["known_outcomes"],
        known_selected_outcomes=metrics["known_selected_outcomes"],
        nonrenewals_observed=metrics["nonrenewals"], captured_observed=metrics["captured"],
        precision=metrics["precision"], recall=metrics["recall"],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetching = commands.add_parser("download")
    fetching.add_argument("path", type=Path)
    training = commands.add_parser("train")
    training.add_argument("source", type=Path)
    training.add_argument("output", type=Path)
    training.add_argument("--fixture", action="store_true", help="Allow synthetic test inputs.")
    scoring = commands.add_parser("score")
    scoring.add_argument("snapshot", type=Path)
    scoring.add_argument("model", type=Path)
    scoring.add_argument("output", type=Path)
    monitoring = commands.add_parser("monitor")
    monitoring.add_argument("ranked", type=Path)
    monitoring.add_argument("outcomes", type=Path)
    monitoring.add_argument("output", type=Path)
    for command in (training, scoring):
        command.add_argument("--budget", type=budget, default=.10)
    args = parser.parse_args()
    if args.command == "download":
        download(args.path)
    elif args.command == "train":
        train(args.source, args.output, args.budget, args.fixture)
    elif args.command == "score":
        score(args.snapshot, args.model, args.output, args.budget)
    else:
        monitor(args.ranked, args.outcomes, args.output)


if __name__ == "__main__":
    main()
