"""Train and evaluate the official A/B/C LogisticRegression comparison.

Run from the project root:
    python -m src.train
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

LABEL_ORDER = ["불꽃", "물", "풀", "전기"]
C_VALUES = [0.1, 1.0, 10.0]
CLASS_WEIGHTS = [None, "balanced"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"데이터 파일이 없습니다: {path}\n먼저 python -m src.preprocess 를 실행하세요.")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_no}: 빈 JSONL 줄")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: JSON 형식 오류") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: 각 행은 JSON 객체여야 합니다.")
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"{path}:{line_no}: 비어 있지 않은 text가 필요합니다.")
            if not isinstance(row.get("label"), str) or not row["label"].strip():
                raise ValueError(f"{path}:{line_no}: label 문자열이 필요합니다.")
            if "group_id" not in row:
                raise ValueError(f"{path}:{line_no}: group_id가 없습니다. 종 단위 분리 여부를 확인하세요.")
            rows.append(row)
    if not rows:
        raise ValueError(f"데이터가 비어 있습니다: {path}")
    return rows


def validate_splits(train: list[dict], valid: list[dict], test: list[dict]) -> None:
    train_groups = {str(row["group_id"]) for row in train}
    valid_groups = {str(row["group_id"]) for row in valid}
    test_groups = {str(row["group_id"]) for row in test}
    if train_groups & valid_groups or train_groups & test_groups or valid_groups & test_groups:
        raise ValueError("Train/Valid/Test 사이에 같은 group_id가 있습니다. 종 단위 분리를 확인하세요.")
    train_labels = {row["label"] for row in train}
    if train_labels != set(LABEL_ORDER):
        raise ValueError(f"학습 데이터의 타입은 {LABEL_ORDER}이어야 합니다. 현재: {sorted(train_labels)}")
    unknown = ({row["label"] for row in valid + test}) - set(LABEL_ORDER)
    if unknown:
        raise ValueError(f"예상하지 못한 타입이 있습니다: {sorted(unknown)}")


def load_word_vocabulary(config: dict) -> dict[str, int]:
    vocab_path = Path(config["vocab"]["output"])
    if not vocab_path.is_file():
        raise FileNotFoundError(f"단어 사전이 없습니다: {vocab_path}\n먼저 python -m src.build_vocab 를 실행하세요.")
    vocab = json.loads(vocab_path.read_text(encoding="utf-8-sig"))
    if not isinstance(vocab, dict) or vocab.get("<PAD>") != 0 or vocab.get("<UNK>") != 1:
        raise ValueError("vocab.json 형식이 올바르지 않습니다. build_vocab를 다시 실행하세요.")
    words = [token for token, idx in vocab.items() if token not in {"<PAD>", "<UNK>"}]
    # TfidfVectorizer expects feature indices from zero. Keep only real train words.
    return {token: index for index, token in enumerate(words)}


def make_word_vectorizer(vocabulary: dict[str, int]) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="word",
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        vocabulary=vocabulary,
        sublinear_tf=True,
    )


def make_pipeline(model_kind: str, vocabulary: dict[str, int], c_value: float,
                  class_weight: str | None, seed: int) -> Pipeline:
    word = make_word_vectorizer(vocabulary)
    if model_kind == "B":
        features = word
    elif model_kind == "C":
        char = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 3),
            lowercase=False,
            sublinear_tf=True,
            min_df=1,
        )
        features = FeatureUnion([("word", word), ("char", char)])
    else:
        raise ValueError(f"지원하지 않는 모델: {model_kind}")
    classifier = LogisticRegression(
        C=c_value,
        class_weight=class_weight,
        max_iter=3000,
        solver="lbfgs",
        random_state=seed,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABEL_ORDER,
                                    average="macro", zero_division=0)),
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def guess_error_reason(text: str, true_label: str, predicted_label: str) -> str:
    # These are review prompts, not verified explanations of the model's reasoning.
    tokens = text.split()
    if len(tokens) <= 5:
        return "설명이 짧아 타입을 구분할 문맥이 부족했을 가능성"
    if true_label in text and predicted_label in text:
        return "정답·예측 타입과 관련된 표현이 함께 등장해 혼동했을 가능성"
    if true_label in text:
        return "정답 타입 단어가 포함되어도 주변 문맥을 충분히 구분하지 못했을 가능성"
    if predicted_label in text:
        return "예측 타입과 연관된 표현에 영향을 받았을 가능성"
    return "도감 표현과 타입 사이의 연관성이 학습 데이터에서 충분히 학습되지 않았을 가능성"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.json"))
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        train_rows = read_jsonl(Path(config["data"]["train"]))
        valid_rows = read_jsonl(Path(config["data"]["valid"]))
        vocabulary = load_word_vocabulary(config)
        if not vocabulary:
            raise ValueError("vocab.json에 사용할 단어가 없습니다.")

        X_train = [r["text"] for r in train_rows]
        y_train = [r["label"] for r in train_rows]
        X_valid = [r["text"] for r in valid_rows]
        y_valid = [r["label"] for r in valid_rows]
        seed = int(config.get("seed", 42))
        results_dir = Path(config.get("results_dir", "results"))
        models_dir = Path("models")
        results_dir.mkdir(parents=True, exist_ok=True)
        models_dir.mkdir(parents=True, exist_ok=True)

        # A: majority-class baseline. The validation result uses train only.
        majority_train = Counter(y_train).most_common(1)[0][0]
        a_valid_pred = [majority_train] * len(y_valid)
        a_valid_metrics = metrics(y_valid, a_valid_pred)

        tuning_rows: list[dict] = []
        selected: dict[str, dict] = {}
        # Search only on validation. The test set is not read by this loop.
        for model_kind in ("B", "C"):
            candidates = []
            for c_value in C_VALUES:
                for class_weight in CLASS_WEIGHTS:
                    model = make_pipeline(model_kind, vocabulary, c_value, class_weight, seed)
                    model.fit(X_train, y_train)
                    predictions = model.predict(X_valid).tolist()
                    score = metrics(y_valid, predictions)
                    candidate = {
                        "model": model_kind,
                        "C": c_value,
                        "class_weight": class_weight if class_weight is not None else "none",
                        "valid_accuracy": score["accuracy"],
                        "valid_macro_f1": score["macro_f1"],
                    }
                    candidates.append((score["macro_f1"], score["accuracy"], -c_value,
                                       class_weight is None, candidate))
                    tuning_rows.append(candidate)
            best = max(candidates, key=lambda item: item[:4])
            selected[model_kind] = {
                "C": best[4]["C"],
                "class_weight": None if best[4]["class_weight"] == "none" else "balanced",
                "valid_accuracy": best[4]["valid_accuracy"],
                "valid_macro_f1": best[4]["valid_macro_f1"],
            }
            best[4]["selected"] = True

        # Add baseline to the tuning summary for easy comparison.
        tuning_rows.insert(0, {
            "model": "A",
            "C": "",
            "class_weight": "",
            "valid_accuracy": a_valid_metrics["accuracy"],
            "valid_macro_f1": a_valid_metrics["macro_f1"],
            "selected": True,
        })
        for row in tuning_rows:
            row.setdefault("selected", False)
        write_csv(results_dir / "validation_tuning.csv", tuning_rows)

        # Only after all validation-based choices are fixed, load the held-out test set.
        test_rows = read_jsonl(Path(config["data"]["test"]))
        validate_splits(train_rows, valid_rows, test_rows)
        X_test = [r["text"] for r in test_rows]
        y_test = [r["label"] for r in test_rows]
        # Keep the train-only vocabulary and fit final classifiers on train only.
        majority_final = majority_train
        a_test_pred = [majority_final] * len(y_test)
        a_test_metrics = metrics(y_test, a_test_pred)

        comparison = [{
            "model": "A_majority_baseline",
            "selected_C": "",
            "class_weight": "",
            "valid_accuracy": a_valid_metrics["accuracy"],
            "valid_macro_f1": a_valid_metrics["macro_f1"],
            "test_accuracy": a_test_metrics["accuracy"],
            "test_macro_f1": a_test_metrics["macro_f1"],
        }]
        prediction_table = []
        final_models = {}
        for kind, name in (("B", "B_word_tfidf"), ("C", "C_word_char_tfidf")):
            params = selected[kind]
            model = make_pipeline(kind, vocabulary, params["C"], params["class_weight"], seed)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test).tolist()
            score = metrics(y_test, y_pred)
            final_models[kind] = model
            joblib.dump(model, models_dir / f"{name}.joblib")
            comparison.append({
                "model": name,
                "selected_C": params["C"],
                "class_weight": params["class_weight"] or "none",
                "valid_accuracy": params["valid_accuracy"],
                "valid_macro_f1": params["valid_macro_f1"],
                "test_accuracy": score["accuracy"],
                "test_macro_f1": score["macro_f1"],
            })
            for row, predicted in zip(test_rows, y_pred):
                prediction_table.append({
                    "id": row.get("id", ""),
                    "group_id": row.get("group_id", ""),
                    "text": row["text"],
                    "true_label": row["label"],
                    f"{kind}_prediction": predicted,
                })
            report = classification_report(y_test, y_pred, labels=LABEL_ORDER,
                                            output_dict=True, zero_division=0)
            report_name = "c_final_test_report.json" if kind == "C" else "b_final_test_report.json"
            (results_dir / report_name).write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        # Include A/B/C predictions in one row per held-out description.
        b_pred = final_models["B"].predict(X_test).tolist()
        c_pred = final_models["C"].predict(X_test).tolist()
        all_predictions = []
        for row, pa, pb, pc in zip(test_rows, a_test_pred, b_pred, c_pred):
            all_predictions.append({
                "id": row.get("id", ""),
                "group_id": row.get("group_id", ""),
                "text": row["text"],
                "true_label": row["label"],
                "A_prediction": pa,
                "B_prediction": pb,
                "C_prediction": pc,
            })
        write_csv(results_dir / "model_comparison.csv", comparison)
        write_csv(results_dir / "test_predictions.csv", all_predictions)

        # Store the official C predictions and all C errors separately.
        c_final_predictions = []
        c_final_errors = []
        for row, predicted in zip(test_rows, c_pred):
            item = {
                "id": row.get("id", ""),
                "group_id": row.get("group_id", ""),
                "text": row["text"],
                "true_label": row["label"],
                "predicted_label": predicted,
                "correct": row["label"] == predicted,
            }
            c_final_predictions.append(item)
            if not item["correct"]:
                c_final_errors.append(item)
        write_csv(results_dir / "c_final_test_predictions.csv", c_final_predictions)
        write_csv(results_dir / "c_final_test_errors.csv", c_final_errors)

        # Error analysis is generated for the model with the highest validation macro-F1.
        validation_winner = max(
            [("A", a_valid_metrics["macro_f1"]),
             ("B", selected["B"]["valid_macro_f1"]),
             ("C", selected["C"]["valid_macro_f1"])],
            key=lambda item: item[1],
        )[0]
        winner_predictions = {
            "A": a_test_pred,
            "B": b_pred,
            "C": c_pred,
        }[validation_winner]
        errors = []
        for row, predicted in zip(test_rows, winner_predictions):
            if predicted != row["label"]:
                errors.append({
                    "model_selected_by_valid": validation_winner,
                    "id": row.get("id", ""),
                    "group_id": row.get("group_id", ""),
                    "text": row["text"],
                    "true_label": row["label"],
                    "predicted_label": predicted,
                    "reason_hypothesis_to_review": guess_error_reason(
                        row["text"], row["label"], predicted),
                })
        write_csv(results_dir / "test_errors.csv", errors[:10], [
            "model_selected_by_valid", "id", "group_id", "text", "true_label",
            "predicted_label", "reason_hypothesis_to_review",
        ])

        best_params = {
            "selection_metric": "validation_macro_f1",
            "tie_breakers": ["validation_accuracy", "smaller_C", "class_weight_none"],
            "models": selected,
            "final_fit_splits": ["train"],
            "test_used_only_for_final_evaluation": True,
            "word_vocabulary_size_excluding_special_tokens": len(vocabulary),
            "character_features": {"analyzer": "char", "ngram_range": [2, 3]},
        }
        (results_dir / "best_params.json").write_text(
            json.dumps(best_params, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (models_dir / "A_baseline.json").write_text(
            json.dumps({"model": "A_majority_baseline", "label": majority_final},
                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        summary = {
            "status": "training_and_test_evaluation_completed",
            "train_descriptions": len(train_rows),
            "valid_descriptions": len(valid_rows),
            "test_descriptions": len(test_rows),
            "validation_winner_for_error_analysis": validation_winner,
            "model_comparison": comparison,
            "saved_models": [
                "models/B_word_tfidf.joblib",
                "models/C_word_char_tfidf.joblib",
                "models/A_baseline.json",
            ],
            "results": [
                "results/validation_tuning.csv",
                "results/model_comparison.csv",
                "results/test_predictions.csv",
                "results/test_errors.csv",
                "results/c_final_test_predictions.csv",
                "results/c_final_test_errors.csv",
                "results/c_final_test_report.json",
                "results/best_params.json",
            ],
        }
        c_report = classification_report(
            y_test, c_pred, labels=LABEL_ORDER, output_dict=True, zero_division=0
        )
        c_summary = {
            "status": "official_c_logistic_regression_test_completed",
            "model": "C_word_char_tfidf",
            "model_file": "models/C_word_char_tfidf.joblib",
            "model_settings_from_validation_selection": {
                "classifier": "LogisticRegression",
                "C": selected["C"]["C"],
                "class_weight": selected["C"]["class_weight"] or "none",
                "word_features": "word TF-IDF",
                "character_features": "character TF-IDF",
                "character_analyzer": "char",
                "character_ngram_range": [2, 3],
                "character_min_df": 1,
                "word_idf_fit_split": "train_only",
                "character_idf_fit_split": "train_only",
            },
            "selection_metric_used_before_test": "validation_macro_f1",
            "selected_validation_accuracy": selected["C"]["valid_accuracy"],
            "selected_validation_macro_f1": selected["C"]["valid_macro_f1"],
            "train_descriptions": len(train_rows),
            "valid_descriptions": len(valid_rows),
            "test_descriptions": len(test_rows),
            "train_species": len({str(row["group_id"]) for row in train_rows}),
            "valid_species": len({str(row["group_id"]) for row in valid_rows}),
            "test_species": len({str(row["group_id"]) for row in test_rows}),
            "test_accuracy": metrics(y_test, c_pred)["accuracy"],
            "test_macro_f1": metrics(y_test, c_pred)["macro_f1"],
            "test_correct_count": int(sum(a == b for a, b in zip(y_test, c_pred))),
            "test_error_count": len(c_final_errors),
            "test_label_counts": dict(Counter(y_test)),
            "test_prediction_counts": dict(Counter(c_pred)),
            "label_order": LABEL_ORDER,
            "test_confusion_matrix": confusion_matrix(
                y_test, c_pred, labels=LABEL_ORDER
            ).tolist(),
            "classification_report": c_report,
            "tuning_after_test": False,
            "saved_predictions": "results/c_final_test_predictions.csv",
            "saved_errors": "results/c_final_test_errors.csv",
            "saved_report": "results/c_final_test_report.json",
            "saved_summary": "results/c_final_test_summary.json",
        }
        (results_dir / "c_final_test_summary.json").write_text(
            json.dumps(c_summary, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        parser.exit(1, f"학습/평가 실패: {error}\n")


if __name__ == "__main__":
    main()
