"""Predict types with B/C LogisticRegression or the additional D1 LinearSVC experiment.

Examples:
    python -m src.predict --model C --text "몸속에 전기를 모아 둔다."
    python -m src.predict --model C --input configs/demo_texts.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import joblib


def load_texts(path: Path) -> list[str]:
    raw: Any = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict) and "examples" in raw:
        raw = raw["examples"]
    if not isinstance(raw, list):
        raise ValueError("입력 JSON은 문자열 배열이거나 {'examples': [...]} 형식이어야 합니다.")
    texts = []
    for index, item in enumerate(raw, 1):
        text = item if isinstance(item, str) else item.get("text") if isinstance(item, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"입력 {index}번에 비어 있지 않은 text가 필요합니다.")
        texts.append(text.strip())
    if not texts:
        raise ValueError("예측할 문장이 없습니다.")
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["B", "C", "D1"], default="C")
    parser.add_argument("--text", action="append", help="예측할 설명. 여러 번 지정할 수 있습니다.")
    parser.add_argument("--input", type=Path, help="문장 배열이 들어 있는 JSON 파일")
    parser.add_argument("--output", type=Path, help="예측 결과 CSV 경로. 생략하면 모델별 기본 경로 사용")
    args = parser.parse_args()
    try:
        if bool(args.text) == bool(args.input):
            parser.error("--text 또는 --input 중 하나만 지정하세요.")
        texts = [text.strip() for text in args.text] if args.text else load_texts(args.input)
        if any(not text for text in texts):
            raise ValueError("빈 설명은 예측할 수 없습니다.")
        model_files = {
            "B": "B_word_tfidf.joblib",
            "C": "C_word_char_tfidf.joblib",
            "D1": "D_word_char_linearsvc_char2_min_df2_weight_tuned.joblib",
        }
        model_path = Path("models") / model_files[args.model]
        if not model_path.is_file():
            train_hint = {
                "B": "python -m src.train",
                "C": "python -m src.train",
                "D1": "python -m src.tune_d_char_weight",
            }[args.model]
            raise FileNotFoundError(f"저장된 모델이 없습니다: {model_path}\n먼저 {train_hint} 를 실행하세요.")
        output_path = args.output or (
            Path("results/d1_demo_predictions.csv") if args.model == "D1"
            else Path("results/demo_predictions.csv")
        )
        model = joblib.load(model_path)
        predictions = model.predict(texts).tolist()
        rows = [{"model": args.model, "text": text, "predicted_type": pred}
                for text, pred in zip(texts, predictions)]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["model", "text", "predicted_type"])
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps({
            "status": "prediction_completed",
            "model": args.model,
            "predictions": rows,
            "saved_to": str(output_path),
        }, ensure_ascii=False, indent=2))
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"예측 실패: {error}\n")


if __name__ == "__main__":
    main()
