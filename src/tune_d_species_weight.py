"""Compare species-balanced sample weights for the D1 LinearSVC model.

Run from the PokemonNLP_Start project root:
    python -m src.tune_d_species_weight

This is an optional improvement experiment. It reads only Train and Valid,
keeps the official species-level split untouched, and never opens Test.

Only changed factor: sample-weight strength by species group.
- alpha=0.0: no sample weighting (baseline D1)
- alpha=0.5: mild species balancing, weight proportional to count(group)^-0.5
- alpha=1.0: full species balancing, weight proportional to 1/count(group)

All per-row weights are normalized to have mean 1. The classifier, TF-IDF
features, vocabulary, IDF fitting split, and train/valid split stay fixed.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

LABEL_ORDER = ["불꽃", "물", "풀", "전기"]
ALPHA_CANDIDATES = [0.0, 0.5, 1.0]
FIXED_C = 1.0
FIXED_CLASS_WEIGHT = "balanced"
FIXED_WORD_WEIGHT = 1.0
FIXED_CHAR_WEIGHT = 1.25
FIXED_CHAR_ANALYZER = "char"
FIXED_CHAR_NGRAM_RANGE = (2, 2)
FIXED_CHAR_MIN_DF = 2
EXPECTED_TRAIN = 766
EXPECTED_VALID = 168
EXPECTED_TRAIN_SPECIES = 120
EXPECTED_VALID_SPECIES = 26
EXPECTED_VOCAB_SIZE = 1495


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"데이터 파일이 없습니다: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_no}: 빈 JSONL 줄이 있습니다.")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: JSON 형식 오류입니다.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: JSON 객체가 필요합니다.")
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"{path}:{line_no}: text가 비어 있습니다.")
            if row.get("label") not in LABEL_ORDER:
                raise ValueError(f"{path}:{line_no}: 올바르지 않은 label입니다.")
            if "group_id" not in row:
                raise ValueError(f"{path}:{line_no}: group_id가 없습니다.")
            rows.append(row)
    if not rows:
        raise ValueError(f"데이터가 비어 있습니다: {path}")
    return rows


def load_train_vocabulary(path: Path) -> dict[str, int]:
    if not path.is_file():
        raise FileNotFoundError(f"단어 사전이 없습니다: {path}")
    vocab_data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(vocab_data, dict):
        raise ValueError("vocab.json 최상위 구조가 객체가 아닙니다.")
    if vocab_data.get("<PAD>") != 0 or vocab_data.get("<UNK>") != 1:
        raise ValueError("vocab.json의 <PAD>/<UNK> ID가 예상과 다릅니다.")
    tokens = [token for token in vocab_data if token not in {"<PAD>", "<UNK>"}]
    # TfidfVectorizer requires contiguous feature indices starting from zero.
    return {token: index for index, token in enumerate(tokens)}


def make_model(vocabulary: dict[str, int], seed: int) -> Pipeline:
    word = TfidfVectorizer(
        analyzer="word",
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        vocabulary=vocabulary,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        analyzer=FIXED_CHAR_ANALYZER,
        ngram_range=FIXED_CHAR_NGRAM_RANGE,
        lowercase=False,
        sublinear_tf=True,
        min_df=FIXED_CHAR_MIN_DF,
    )
    features = FeatureUnion(
        [("word", word), ("char", char)],
        transformer_weights={
            "word": FIXED_WORD_WEIGHT,
            "char": FIXED_CHAR_WEIGHT,
        },
    )
    classifier = LinearSVC(
        C=FIXED_C,
        class_weight=FIXED_CLASS_WEIGHT,
        max_iter=20000,
        random_state=seed,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def make_species_sample_weights(
    group_ids: list[str], alpha: float
) -> list[float]:
    """Return normalized row weights proportional to count(group)^(-alpha)."""
    counts = Counter(group_ids)
    raw = [counts[group_id] ** (-alpha) for group_id in group_ids]
    mean_weight = sum(raw) / len(raw)
    if mean_weight <= 0:
        raise ValueError("표본 가중치 평균이 0 이하입니다.")
    return [weight / mean_weight for weight in raw]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"저장할 데이터가 없습니다: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.json"))
    args = parser.parse_args()
    if not args.config.is_file():
        raise FileNotFoundError(f"설정 파일이 없습니다: {args.config}")

    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    # Intentionally read only Train and Valid; never reference or open Test.
    train_rows = read_jsonl(Path(config["data"]["train"]))
    valid_rows = read_jsonl(Path(config["data"]["valid"]))

    if len(train_rows) != EXPECTED_TRAIN or len(valid_rows) != EXPECTED_VALID:
        raise ValueError(
            f"고정 분할 수가 예상과 다릅니다: Train={len(train_rows)}, Valid={len(valid_rows)} "
            f"(예상 {EXPECTED_TRAIN}/{EXPECTED_VALID})"
        )

    train_groups = {str(row["group_id"]) for row in train_rows}
    valid_groups = {str(row["group_id"]) for row in valid_rows}
    if train_groups & valid_groups:
        raise ValueError("Train/Valid에 동일 포켓몬 종이 포함되어 있습니다.")
    if len(train_groups) != EXPECTED_TRAIN_SPECIES or len(valid_groups) != EXPECTED_VALID_SPECIES:
        raise ValueError(
            f"포켓몬 종 수가 예상과 다릅니다: Train={len(train_groups)}, Valid={len(valid_groups)}"
        )
    if {row["label"] for row in train_rows} != set(LABEL_ORDER):
        raise ValueError("Train에 4개 타입이 모두 포함되어 있지 않습니다.")

    vocabulary = load_train_vocabulary(Path(config["vocab"]["output"]))
    if len(vocabulary) != EXPECTED_VOCAB_SIZE:
        raise ValueError(
            f"Train 전용 어휘 크기가 예상과 다릅니다: {len(vocabulary)} "
            f"(예상 {EXPECTED_VOCAB_SIZE})"
        )

    x_train = [row["text"] for row in train_rows]
    y_train = [row["label"] for row in train_rows]
    x_valid = [row["text"] for row in valid_rows]
    y_valid = [row["label"] for row in valid_rows]
    train_group_ids = [str(row["group_id"]) for row in train_rows]
    seed = int(config.get("seed", 42))

    results_dir = Path(config.get("results_dir", "results"))
    models_dir = Path("models")
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    candidate_results: list[dict[str, Any]] = []
    fitted_models: dict[float, Pipeline] = {}
    predictions_by_alpha: dict[float, list[str]] = {}
    weights_by_alpha: dict[float, list[float]] = {}

    for alpha in ALPHA_CANDIDATES:
        sample_weights = make_species_sample_weights(train_group_ids, alpha)
        model = make_model(vocabulary, seed)
        model.fit(
            x_train,
            y_train,
            classifier__sample_weight=sample_weights,
        )
        predictions = model.predict(x_valid).tolist()
        accuracy = float(accuracy_score(y_valid, predictions))
        macro_f1 = float(
            f1_score(y_valid, predictions, labels=LABEL_ORDER, average="macro", zero_division=0)
        )
        candidate_results.append({
            "experiment": "D1_species_sample_weight",
            "sample_weight_alpha": alpha,
            "sample_weight_rule": "count(group_id)^(-alpha), normalized_mean_1",
            "C": FIXED_C,
            "class_weight": FIXED_CLASS_WEIGHT,
            "word_feature_weight": FIXED_WORD_WEIGHT,
            "character_feature_weight": FIXED_CHAR_WEIGHT,
            "character_analyzer": FIXED_CHAR_ANALYZER,
            "character_ngram_range": "2-2",
            "character_min_df": FIXED_CHAR_MIN_DF,
            "train_descriptions": len(train_rows),
            "valid_descriptions": len(valid_rows),
            "train_species": len(train_groups),
            "valid_species": len(valid_groups),
            "valid_accuracy": accuracy,
            "valid_macro_f1": macro_f1,
            "is_unweighted_baseline": alpha == 0.0,
            "selected": False,
        })
        fitted_models[alpha] = model
        predictions_by_alpha[alpha] = predictions
        weights_by_alpha[alpha] = sample_weights

    best_row = max(
        candidate_results,
        key=lambda row: (
            row["valid_macro_f1"],
            row["valid_accuracy"],
            row["is_unweighted_baseline"],
            -row["sample_weight_alpha"],
        ),
    )
    best_alpha = float(best_row["sample_weight_alpha"])
    best_row["selected"] = True
    best_model = fitted_models[best_alpha]
    best_predictions = predictions_by_alpha[best_alpha]

    model_path = models_dir / "D_word_char_linearsvc_species_weight_tuned.joblib"
    table_path = results_dir / "d_species_weight_tuning_validation.csv"
    selection_path = results_dir / "d_species_weight_tuning_selection.json"
    predictions_path = results_dir / "d_species_weight_validation_predictions.csv"
    report_path = results_dir / "d_species_weight_validation_report.json"

    joblib.dump(best_model, model_path)
    write_csv(table_path, candidate_results)
    prediction_rows = [{
        "id": row.get("id", ""),
        "group_id": row["group_id"],
        "text": row["text"],
        "true_label": row["label"],
        "D_species_weight_prediction": prediction,
    } for row, prediction in zip(valid_rows, best_predictions)]
    write_csv(predictions_path, prediction_rows)

    report = classification_report(
        y_valid, best_predictions, labels=LABEL_ORDER, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_valid, best_predictions, labels=LABEL_ORDER).tolist()
    selected_weights = weights_by_alpha[best_alpha]
    selection = {
        "status": "D_species_sample_weight_tuning_validation_completed_test_not_loaded",
        "selection_metric": "validation_macro_f1",
        "tie_breakers": [
            "validation_accuracy",
            "prefer_unweighted_baseline_on_exact_tie",
            "smaller_weighting_alpha",
        ],
        "changed_factor_only": "species_group_sample_weight_strength",
        "candidate_alpha": ALPHA_CANDIDATES,
        "sample_weight_formula": "count(group_id)^(-alpha), normalized_mean_1",
        "selected_alpha": best_alpha,
        "selected_valid_accuracy": best_row["valid_accuracy"],
        "selected_valid_macro_f1": best_row["valid_macro_f1"],
        "fixed_classifier": "LinearSVC",
        "fixed_C": FIXED_C,
        "fixed_class_weight": FIXED_CLASS_WEIGHT,
        "fixed_word_feature_weight": FIXED_WORD_WEIGHT,
        "fixed_character_feature_weight": FIXED_CHAR_WEIGHT,
        "fixed_character_analyzer": FIXED_CHAR_ANALYZER,
        "fixed_character_ngram_range": list(FIXED_CHAR_NGRAM_RANGE),
        "fixed_character_min_df": FIXED_CHAR_MIN_DF,
        "train_descriptions": len(train_rows),
        "valid_descriptions": len(valid_rows),
        "train_species": len(train_groups),
        "valid_species": len(valid_groups),
        "train_valid_group_overlap": 0,
        "train_only_vocab_size_excluding_special_tokens": len(vocabulary),
        "word_vocabulary_and_idf_fit_on": "train_only",
        "character_idf_fit_on": "train_only",
        "test_used": False,
        "selected_sample_weight_min": min(selected_weights),
        "selected_sample_weight_max": max(selected_weights),
        "selected_sample_weight_mean": sum(selected_weights) / len(selected_weights),
        "saved_model": str(model_path),
        "saved_tuning_table": str(table_path),
        "saved_validation_predictions": str(predictions_path),
        "saved_validation_report": str(report_path),
        "candidate_results": candidate_results,
    }
    selection_path.write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report_obj = {
        **selection,
        "label_order": LABEL_ORDER,
        "valid_confusion_matrix": matrix,
        "classification_report": report,
    }
    report_path.write_text(
        json.dumps(report_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(selection, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
