"""Tune only character TF-IDF min_df for the D1 LinearSVC model.

Run from the PokemonNLP_Start project root:
    python -m src.tune_d_char_min_df

Assignment constraints:
- Keep the existing Train/Valid/Test split unchanged (766/168/170).
- Keep Pokemon species groups disjoint between Train and Valid.
- Use the existing vocabulary built from Train only.
- Fit word and character IDF on Train only.
- Never open or evaluate the Test split in this script.

Only changed factor: character TfidfVectorizer(min_df).
Fixed settings: character ngram_range=(2, 2), LinearSVC(C=1.0,
class_weight='balanced'), and the existing word TF-IDF configuration.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

LABEL_ORDER = ["불꽃", "물", "풀", "전기"]
CHAR_MIN_DF_CANDIDATES = [1,  2, 3, 5]
FIXED_CHAR_NGRAM_RANGE = (2, 2)
FIXED_C = 1.0
FIXED_CLASS_WEIGHT = "balanced"
EXPECTED_TRAIN = 766
EXPECTED_VALID = 168
EXPECTED_TRAIN_SPECIES = 120
EXPECTED_VALID_SPECIES = 26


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
        raise FileNotFoundError(
            f"단어 사전이 없습니다: {path}\n먼저 python -m src.build_vocab 를 실행하세요."
        )
    vocab_data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(vocab_data, dict) or vocab_data.get("<PAD>") != 0 or vocab_data.get("<UNK>") != 1:
        raise ValueError("vocab.json 형식이 예상과 다릅니다.")
    tokens = [token for token in vocab_data if token not in {"<PAD>", "<UNK>"}]
    # TfidfVectorizer requires contiguous zero-based feature indices.
    return {token: index for index, token in enumerate(tokens)}


def make_model(vocabulary: dict[str, int], char_min_df: int, seed: int) -> Pipeline:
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
        analyzer="char",
        ngram_range=FIXED_CHAR_NGRAM_RANGE,
        lowercase=False,
        sublinear_tf=True,
        min_df=char_min_df,
    )
    features = FeatureUnion([("word", word), ("char", char)])
    classifier = LinearSVC(
        C=FIXED_C,
        class_weight=FIXED_CLASS_WEIGHT,
        max_iter=20000,
        random_state=seed,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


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
    # Intentionally read only train and valid. Do not access config['data']['test'].
    train_rows = read_jsonl(Path(config["data"]["train"]))
    valid_rows = read_jsonl(Path(config["data"]["valid"]))

    if len(train_rows) != EXPECTED_TRAIN or len(valid_rows) != EXPECTED_VALID:
        raise ValueError(
            f"고정 분할 수가 예상과 다릅니다: Train={len(train_rows)}, Valid={len(valid_rows)} "
            f"(예상 {EXPECTED_TRAIN}/{EXPECTED_VALID})"
        )
    train_groups = {str(row["group_id"]) for row in train_rows}
    valid_groups = {str(row["group_id"]) for row in valid_rows}
    overlap = train_groups & valid_groups
    if overlap:
        raise ValueError(f"Train/Valid에 동일 포켓몬 종이 있습니다: {sorted(overlap)[:10]}")
    if len(train_groups) != EXPECTED_TRAIN_SPECIES or len(valid_groups) != EXPECTED_VALID_SPECIES:
        raise ValueError(
            f"포켓몬 종 수가 예상과 다릅니다: Train={len(train_groups)}, Valid={len(valid_groups)}"
        )
    if {row["label"] for row in train_rows} != set(LABEL_ORDER):
        raise ValueError("Train에 4개 타입이 모두 포함되어 있지 않습니다.")

    vocabulary = load_train_vocabulary(Path(config["vocab"]["output"]))
    if len(vocabulary) != 1495:
        raise ValueError(f"Train 전용 어휘 크기가 예상과 다릅니다: {len(vocabulary)} (예상 1495)")

    x_train = [row["text"] for row in train_rows]
    y_train = [row["label"] for row in train_rows]
    x_valid = [row["text"] for row in valid_rows]
    y_valid = [row["label"] for row in valid_rows]
    seed = int(config.get("seed", 42))

    results_dir = Path(config.get("results_dir", "results"))
    models_dir = Path("models")
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    candidate_results: list[dict[str, Any]] = []
    fitted_models: dict[int, Pipeline] = {}
    predictions_by_min_df: dict[int, list[str]] = {}

    for min_df in CHAR_MIN_DF_CANDIDATES:
        model = make_model(vocabulary, min_df, seed)
        model.fit(x_train, y_train)  # Word and character IDF are fitted on Train only.
        predictions = model.predict(x_valid).tolist()
        accuracy = float(accuracy_score(y_valid, predictions))
        macro_f1 = float(
            f1_score(y_valid, predictions, labels=LABEL_ORDER, average="macro", zero_division=0)
        )
        candidate_results.append({
            "model": "D1_word_char_linearsvc_char2gram",
            "character_min_df": min_df,
            "character_ngram_range": "2-2",
            "C": FIXED_C,
            "class_weight": FIXED_CLASS_WEIGHT,
            "train_descriptions": len(train_rows),
            "valid_descriptions": len(valid_rows),
            "valid_accuracy": accuracy,
            "valid_macro_f1": macro_f1,
            "is_existing_baseline_min_df_1": min_df == 1,
            "selected": False,
        })
        fitted_models[min_df] = model
        predictions_by_min_df[min_df] = predictions

    # Select by Validation Macro-F1, then Accuracy; exact ties keep simpler baseline min_df=1.
    best_row = max(
        candidate_results,
        key=lambda row: (
            row["valid_macro_f1"],
            row["valid_accuracy"],
            row["is_existing_baseline_min_df_1"],
            -row["character_min_df"],
        ),
    )
    best_min_df = int(best_row["character_min_df"])
    best_row["selected"] = True
    best_model = fitted_models[best_min_df]
    best_predictions = predictions_by_min_df[best_min_df]

    model_path = models_dir / "D_word_char_linearsvc_char2_min_df_tuned.joblib"
    table_path = results_dir / "d_char_min_df_tuning_validation.csv"
    selection_path = results_dir / "d_char_min_df_tuning_selection.json"
    predictions_path = results_dir / "d_char_min_df_validation_predictions.csv"
    report_path = results_dir / "d_char_min_df_validation_report.json"

    joblib.dump(best_model, model_path)
    write_csv(table_path, candidate_results)
    prediction_rows = [{
        "id": row.get("id", ""),
        "group_id": row["group_id"],
        "text": row["text"],
        "true_label": row["label"],
        "D1_prediction": prediction,
    } for row, prediction in zip(valid_rows, best_predictions)]
    write_csv(predictions_path, prediction_rows)

    report = classification_report(
        y_valid, best_predictions, labels=LABEL_ORDER, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_valid, best_predictions, labels=LABEL_ORDER).tolist()
    selection = {
        "status": "D1_character_min_df_tuning_validation_completed_test_not_loaded",
        "selection_metric": "validation_macro_f1",
        "tie_breakers": ["validation_accuracy", "keep_existing_min_df_1_on_exact_tie", "smaller_min_df"],
        "changed_factor_only": "character_tfidf_min_df",
        "candidate_character_min_df": CHAR_MIN_DF_CANDIDATES,
        "fixed_character_ngram_range": list(FIXED_CHAR_NGRAM_RANGE),
        "fixed_C": FIXED_C,
        "fixed_class_weight": FIXED_CLASS_WEIGHT,
        "selected_character_min_df": best_min_df,
        "selected_valid_accuracy": best_row["valid_accuracy"],
        "selected_valid_macro_f1": best_row["valid_macro_f1"],
        "train_descriptions": len(train_rows),
        "valid_descriptions": len(valid_rows),
        "train_species": len(train_groups),
        "valid_species": len(valid_groups),
        "train_valid_group_overlap": 0,
        "train_only_vocab_size_excluding_special_tokens": len(vocabulary),
        "word_idf_fit_split": "train_only",
        "character_idf_fit_split": "train_only",
        "test_used": False,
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
