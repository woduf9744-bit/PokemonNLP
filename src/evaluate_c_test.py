"""Run the one-time final Test evaluation for the selected C model.

Run from the PokemonNLP_Start project root:
    python -m src.evaluate_c_test

This script does NOT train or tune a model. It loads the frozen C pipeline
saved by train_c.py and evaluates it once on test.jsonl.
It reads Train/Valid only to verify the fixed species-level split integrity.
Do not change model settings based on these Test results.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

LABEL_ORDER = ["불꽃", "물", "풀", "전기"]
EXPECTED_COUNTS = {
    "train_rows": 766,
    "valid_rows": 168,
    "test_rows": 170,
    "train_species": 120,
    "valid_species": 26,
    "test_species": 26,
}
DEFAULT_MODEL = Path("models/C_word_char_linearsvc.joblib")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_no}: 빈 줄이 있습니다.")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: JSON 형식이 잘못되었습니다.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: JSON 객체가 필요합니다.")
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"{path}:{line_no}: text가 비어 있습니다.")
            if row.get("label") not in LABEL_ORDER:
                raise ValueError(f"{path}:{line_no}: 허용되지 않은 label입니다: {row.get('label')}")
            if "group_id" not in row:
                raise ValueError(f"{path}:{line_no}: group_id가 없습니다.")
            rows.append(row)
    if not rows:
        raise ValueError(f"데이터가 비어 있습니다: {path}")
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        # Still create a valid empty CSV with a stable schema.
        path.write_text("id,group_id,text,true_label,predicted_label\n", encoding="utf-8-sig")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.json"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()

    if not args.config.is_file():
        raise FileNotFoundError(f"설정 파일이 없습니다: {args.config}")
    if not args.model.is_file():
        raise FileNotFoundError(
            f"선택한 C 모델 파일이 없습니다: {args.model}\n"
            "먼저 python -m src.train_c 를 실행하세요."
        )

    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    data_cfg = config.get("data", {})
    # Load all splits only for integrity checks and the single final Test evaluation.
    train_rows = read_jsonl(Path(data_cfg["train"]))
    valid_rows = read_jsonl(Path(data_cfg["valid"]))
    test_rows = read_jsonl(Path(data_cfg["test"]))

    train_groups = {str(row["group_id"]) for row in train_rows}
    valid_groups = {str(row["group_id"]) for row in valid_rows}
    test_groups = {str(row["group_id"]) for row in test_rows}
    overlaps = {
        "train_valid": sorted(train_groups & valid_groups),
        "train_test": sorted(train_groups & test_groups),
        "valid_test": sorted(valid_groups & test_groups),
    }
    if any(overlaps.values()):
        raise ValueError(f"포켓몬 종 단위 분할 중복이 발견되었습니다: {overlaps}")

    observed_counts = {
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "test_rows": len(test_rows),
        "train_species": len(train_groups),
        "valid_species": len(valid_groups),
        "test_species": len(test_groups),
    }
    if observed_counts != EXPECTED_COUNTS:
        raise ValueError(
            "고정 과제 분할 크기가 예상과 다릅니다. 평가를 중단합니다.\n"
            f"관측값: {observed_counts}\n예상값: {EXPECTED_COUNTS}"
        )

    y_true = [row["label"] for row in test_rows]
    if set(y_true) != set(LABEL_ORDER):
        raise ValueError("Test에 4개 타입이 모두 포함되어 있지 않습니다.")

    # Load the already selected/frozen pipeline. No fit(), refit(), or tuning occurs.
    model = joblib.load(args.model)
    if not hasattr(model, "predict"):
        raise TypeError("저장된 모델에 predict 메서드가 없습니다.")
    x_test = [row["text"] for row in test_rows]
    y_pred = model.predict(x_test).tolist()

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0)
    )
    report = classification_report(
        y_true, y_pred, labels=LABEL_ORDER, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER).tolist()

    prediction_rows = []
    error_rows = []
    for row, predicted in zip(test_rows, y_pred):
        item = {
            "id": row.get("id", ""),
            "group_id": row["group_id"],
            "text": row["text"],
            "true_label": row["label"],
            "predicted_label": predicted,
            "correct": row["label"] == predicted,
        }
        prediction_rows.append(item)
        if row["label"] != predicted:
            error_rows.append(item)

    results_dir = Path(config.get("results_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    selection_path = results_dir / "c_char_weight_tuning_selection.json"
    if not selection_path.is_file():
        raise FileNotFoundError(
            f"C Validation 선택 기록이 없습니다: {selection_path}\\n먼저 python -m src.train_c 를 실행하세요."
        )
    selection = json.loads(selection_path.read_text(encoding="utf-8-sig"))
    predictions_path = results_dir / "c_final_test_predictions.csv"
    errors_path = results_dir / "c_final_test_errors.csv"
    report_path = results_dir / "c_final_test_report.json"
    summary_path = results_dir / "c_final_test_summary.json"
    write_csv(predictions_path, prediction_rows)
    write_csv(errors_path, error_rows)

    summary = {
        "status": "final_test_evaluation_completed_no_tuning",
        "model": "C_word_char_linearsvc",
        "model_file": str(args.model),
        "model_settings_from_selected_experiment": {
            "classifier": "LinearSVC",
            "C": selection["fixed_C"],
            "class_weight": selection["fixed_class_weight"],
            "word_feature_weight": selection["fixed_word_feature_weight"],
            "character_feature_weight": selection["selected_character_feature_weight"],
            "character_analyzer": "char",
            "character_ngram_range": selection["fixed_character_ngram_range"],
            "character_min_df": selection["fixed_character_min_df"],
            "word_vocabulary_and_idf_fit_on": "train_only",
            "character_idf_fit_on": "train_only",
        },
        "selection_metric_used_before_test": "validation_macro_f1",
        "selected_validation_accuracy": selection["selected_valid_accuracy"],
        "selected_validation_macro_f1": selection["selected_valid_macro_f1"],
        "train_descriptions": len(train_rows),
        "valid_descriptions": len(valid_rows),
        "test_descriptions": len(test_rows),
        "train_species": len(train_groups),
        "valid_species": len(valid_groups),
        "test_species": len(test_groups),
        "species_group_overlap": overlaps,
        "test_accuracy": accuracy,
        "test_macro_f1": macro_f1,
        "test_correct_count": int(sum(a == b for a, b in zip(y_true, y_pred))),
        "test_error_count": len(error_rows),
        "test_label_counts": dict(Counter(y_true)),
        "test_prediction_counts": dict(Counter(y_pred)),
        "label_order": LABEL_ORDER,
        "test_confusion_matrix": matrix,
        "classification_report": report,
        "tuning_after_test": False,
        "saved_predictions": str(predictions_path),
        "saved_errors": str(errors_path),
        "saved_report": str(report_path),
        "saved_summary": str(summary_path),
    }
    report_path.write_text(
        json.dumps({**summary, "classification_report": report}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Build the official A/B/C comparison table. A and B are taken from the
    # separate Logistic Regression experiment run; C is this frozen LinearSVC.
    legacy_comparison = results_dir / "model_comparison_lr_experiment.csv"
    if not legacy_comparison.is_file():
        raise FileNotFoundError(
            f"A/B 기준 결과가 없습니다: {legacy_comparison}\n"
            "먼저 python -m src.train 을 실행하세요."
        )
    with legacy_comparison.open("r", encoding="utf-8-sig", newline="") as stream:
        previous_rows = list(csv.DictReader(stream))
    by_name = {row.get("model"): row for row in previous_rows}
    required = ["A_majority_baseline", "B_word_tfidf"]
    if any(name not in by_name for name in required):
        raise ValueError("기존 실험 결과에서 A/B 모델 행을 찾지 못했습니다.")
    comparison = []
    for name in required:
        row = by_name[name]
        comparison.append({
            "model": name,
            "classifier": "Majority" if name.startswith("A_") else "LogisticRegression",
            "valid_accuracy": row["valid_accuracy"],
            "valid_macro_f1": row["valid_macro_f1"],
            "test_accuracy": row["test_accuracy"],
            "test_macro_f1": row["test_macro_f1"],
        })
    comparison.append({
        "model": "C_word_char_linearsvc",
        "classifier": "LinearSVC",
        "valid_accuracy": summary["selected_validation_accuracy"],
        "valid_macro_f1": summary["selected_validation_macro_f1"],
        "test_accuracy": accuracy,
        "test_macro_f1": macro_f1,
    })
    write_csv(results_dir / "model_comparison.csv", comparison)
    print(f"공식 A/B/C 비교표 저장: {results_dir / 'model_comparison.csv'}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
