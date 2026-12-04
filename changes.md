# Changes / 작업 기록

이 문서는 실제 구현과 기존 실험 결과를 제출 기준에 맞춰 구분해 기록합니다.

## 1. 데이터 및 어휘

- PokéAPI CSV 고정 revision `de6760be38b60a3024f1d9054330ff265f0dc619` 사용
- 한국어 도감 설명 추출, 공백 정리, 빈 설명과 동일 종 내부 중복 처리
- 포켓몬 종(`group_id`) 단위 Train/Validation/Test 분할, seed 42
- 공백 기준 토큰화, Train only 어휘 구축, min_freq=2
- `<PAD>` ID 0, `<UNK>` ID 1
- Validation OOV 통계와 문장→토큰→ID 예시 저장
- 단어 TF-IDF 및 문자 TF-IDF의 IDF는 Train에서만 적합

## 2. 공식 모델 구성 및 추가 실험

- A: Train 최빈 타입을 예측하는 Majority Baseline
- B: Word TF-IDF + Logistic Regression
- C: Word + Character TF-IDF + Logistic Regression
- 공식 B/C 비교의 변경 요인: C에 Character TF-IDF 특징을 추가
- B와 C 모두 Validation에서 Logistic Regression `C=10`, `class_weight=balanced` 설정 선택
- D1: Word + Character TF-IDF + LinearSVC 추가 실험. 공식 one-factor A/B/C 비교와 구분해 별도 보고
- 기존 D1 Test 결과는 재학습이나 재튜닝 없이 `d1_final_test_*` 파일과 D1 분석 자료로 보존
- `src.train`은 공식 A/B/C 학습·Validation 설정 선택·고정 Test 평가·예측 및 결과 저장을 수행
- `src.tune_d_char_weight`와 `src.evaluate_d1_test`는 별도 D1 실험을 재현
- `src.predict`는 B, C, D1 모델을 각각 선택해 새 문장을 예측

## 3. 기록된 성능

| 모델 | 분류기 | Validation Accuracy | Validation Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---|---:|---:|---:|---:|
| A | Majority | 51.19% | 0.1693 | 48.82% | 0.1640 |
| B | Logistic Regression | 71.43% | 0.6790 | 61.76% | 0.5580 |
| C | Logistic Regression | 82.74% | 0.8017 | 69.41% | 0.6247 |
| D1 (추가) | LinearSVC | 86.90% | 0.8572 | 67.06% | 0.6248 |

C의 Test 결과는 이미 수행한 Logistic Regression 실험 기록을 공식 C로 정리한 것이다. Test 결과를 확인한 뒤 C의 하이퍼파라미터를 새로 조정하지 않았다. D1도 기존에 완료한 별도 Test 결과를 보존했다.

## 4. 주요 결과 파일

- 공식 비교표: `results/model_comparison.csv`
- D1 포함 보충 비교표: `results/model_comparison_d1_supplementary.csv`
- 공식 C Test 예측·오류·요약: `results/c_final_test_predictions.csv`, `results/c_final_test_errors.csv`, `results/c_final_test_summary.json`
- 공식 C 오류 사례 10개: `results/error_analysis_10.md`
- D1 Test 예측·오류·요약: `results/d1_final_test_predictions.csv`, `results/d1_final_test_errors.csv`, `results/d1_final_test_summary.json`
- D1 오류 사례 10개: `results/d1_error_analysis_10.md`
- Validation 후보 비교: `results/validation_tuning.csv`

## 5. 제출 전 재현 확인

- [x] 기존 공식 A/B/C Logistic Regression 실험의 비교 결과와 Test 예측 기록 확인
- [x] 기존 D1 LinearSVC Test 결과 보존
- [x] 공식 모델·추가 실험 명칭과 결과 파일을 분리
- [ ] 새 환경에서 `python -m src.train` 전체 실행
- [ ] 새 환경에서 `python -m src.tune_d_char_weight` 및 `python -m src.evaluate_d1_test` 실행
- [ ] C 및 D1 새 입력 예측을 각각 재생성해 확인
- [ ] README의 설치·실행 절차를 처음부터 검증
- [ ] 오류 분석 10개를 문장 원문과 정답·예측 기준으로 최종 검토

자동으로 작성된 가능한 원인 문구는 모델 내부 판단을 확인한 사실이 아니라 사람이 검토할 가설로 취급합니다.

## 6. AI 도구 사용 내역

- 사용한 도구: OpenAI ChatGPT
- 도움받은 작업: 실험 설계 검토, Python 코드 초안 및 오류 해결, 실행 절차 설명, 결과 해석 보조, README와 보고서 정리
- 직접 수행한 작업: 프로젝트 주제·데이터 구성, 로컬 실행과 결과 확인, GitHub 저장소 관리, 최종 보고서 제출 내용 검토
- AI가 제안한 내용은 실제 코드와 저장된 실행 결과를 기준으로 확인

## 7. 참고 자료

- PokéAPI CSV: https://github.com/PokeAPI/pokeapi/tree/de6760be38b60a3024f1d9054330ff265f0dc619/data/v2/csv
- scikit-learn: https://scikit-learn.org/stable/
- TfidfVectorizer: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- LogisticRegression: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- LinearSVC: https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html
- joblib: https://joblib.readthedocs.io/

## 8. 역할

개인 과제 기준: 본인 — 주제·데이터 정의, 코드 실행과 결과 확인, GitHub 저장소 관리, 보고서 작성.


## 9. 제출 전 저장소 점검 (2026-12-04)

- 공식 비교 CSV와 `src.train`이 같은 열 구성(`model`, `classifier`, Validation/Test Accuracy·Macro-F1)을 기록하도록 정리
- 기능 시연 예측 파일이 이전 Logistic Regression 실험 기록임을 README와 설정 파일에 명시
- 토큰화와 포켓몬 종 단위 분할을 확인하는 표준 라이브러리 기반 단위 테스트 추가
- GitHub Actions에서 Python 문법 검사와 단위 테스트를 수행하도록 설정
- 중복된 이전 README 패키지와 오래된 제출 체크리스트를 저장소에서 제거
- 전체 모델 학습/Test 평가 재현은 이번 점검에서 수행하지 않음: 저장소에는 데이터와 모델 바이너리가 포함되지 않으며, 이 실행 환경에서는 GitHub/PokeAPI 원본 다운로드 경로에 접근할 수 없었음

## 10. 코드 및 저장소 정리 (2026-12-04)

- 공식 A/B/C 실행 경로와 D1 최종 실험 재현에 사용하지 않는 구형 D 실험 스크립트 8개 제거
- 해당 구형 스크립트가 생성하던 중간 Validation 결과 파일 제거
- 공식 A/B/C 성능, 최종 C 오류 분석, 최종 D1 Test 결과와 D1 문자 가중치 튜닝 결과는 유지
- 사용하지 않던 `prediction_table` 생성 코드 제거
- D1 최종 평가에서 요약 JSON에 이미 포함된 분류 보고서를 별도 중복 파일로 저장하지 않도록 정리
- README 프로젝트 구조와 실제 유지 파일 목록을 일치시킴
