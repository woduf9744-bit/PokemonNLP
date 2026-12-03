# Changes / 작업 기록

이 문서는 PokemonNLP 프로젝트에서 구현·실행한 내용과 AI 도구 활용 내역을 기록합니다. 체크 항목은 실제 수행 여부를 기준으로 제출 전에 최종 확인합니다.

## 1. 구현 및 변경 내용

### 데이터 전처리
- PokéAPI CSV의 고정 revision `de6760be38b60a3024f1d9054330ff265f0dc619`을 사용하도록 데이터 출처를 고정했습니다.
- 한국어(`ko`) 도감 설명을 추출하고 공백을 정리했습니다.
- 빈 설명과 동일 포켓몬 종 내 중복 설명을 처리했습니다.
- 분류 대상은 단일 타입이 불꽃·물·풀·전기인 포켓몬 종으로 제한했습니다.
- 동일 포켓몬 종의 설명이 Train/Validation/Test에 나뉘지 않도록 종(`group_id`) 단위로 분할하고, seed 42를 사용했습니다.

### 토큰화 및 어휘 구축
- 공백 기준 토큰화(`whitespace`)를 사용했습니다.
- Train 데이터에서만 토큰 빈도를 계산하고 `min_freq=2`로 어휘를 구축했습니다.
- `<PAD>`는 ID 0, `<UNK>`는 ID 1로 지정했습니다.
- Validation 데이터의 OOV 비율과 문장→토큰→ID 예시를 저장하도록 구현했습니다.
- TF-IDF 단어 어휘 및 IDF는 학습 데이터에만 적합하도록 구성했습니다.

### 모델 및 평가
- A: Train 다수 클래스 예측 기준선을 구현했습니다.
- B: 단어 TF-IDF + Logistic Regression 모델을 구현했습니다.
- B: 단어 TF-IDF + Logistic Regression 모델을 구현했습니다.
- 이전 C 실험: 단어·글자 TF-IDF + Logistic Regression을 추가 실험으로 보존했습니다.
- 최종 C: 단어·글자 TF-IDF + LinearSVC를 공식 모델로 정리했습니다. 기존 D1 모델을 C로 이름만 바꾼 것이 아니라, 학습 스크립트·모델 파일 경로·예측 경로·평가 결과 파일명을 함께 분리했습니다.
- Validation 결과로 설정을 선택하고, 선택 이후 Test를 최종 평가에 사용했습니다.
- Accuracy, Macro-F1, 클래스별 분류 결과와 혼동행렬, 예측·오류 CSV를 저장하도록 구성했습니다.
- `src.train_c`에서 Train 기반 TF-IDF 학습과 Validation 설정 선택을 수행하고, `src.evaluate_c_test`에서 고정된 C 모델의 Test 평가를 수행하도록 분리했습니다.
- `src.predict`에서 C 선택 시 LinearSVC 모델 파일을 불러오도록 수정했습니다. 이전 Logistic Regression 예측 결과는 별도 legacy 파일로 보존했습니다.

## 2. 실행 결과 및 제출 전 확인

현재 저장소에서 확인되는 결과 파일:
- 데이터 분할 통계: `results/data_stats.json`
- 어휘 및 OOV 통계: `results/vocab_stats.json`
- 토큰화 예시: `results/tokenization_examples.json`
- 공식 A/B/C 모델 비교: `results/model_comparison.csv` (C는 LinearSVC)
- 이전 Logistic Regression 비교: `results/model_comparison_lr_experiment.csv`
- C 최종 Test 예측 및 오답: `results/c_final_test_predictions.csv`, `results/c_final_test_errors.csv`
- 이전 Logistic Regression 데모: `results/demo_predictions_legacy_logistic.csv`
- C 데모: `python -m src.predict --model C --input configs/demo_texts.json` 실행 후 `results/demo_predictions.csv` 생성

실행 및 검토 여부:
- [x] 전처리 결과와 데이터 분할 통계 파일 생성 확인
- [x] Train 기반 어휘 및 Validation OOV 통계 파일 생성 확인
- [x] A/B 및 이전 Logistic Regression 실험 결과 분리
- [x] 최종 LinearSVC 결과를 C 명칭으로 별도 정리
- [ ] 새 환경에서 `python -m src.train_c` 및 `python -m src.evaluate_c_test` 재실행 검증
- [ ] C 모델을 이용한 신규 입력 5개 예측 재생성 및 결과 확인
- [ ] Test 오답 중 최소 10개를 원문·정답·예측과 함께 직접 읽고, 각 사례의 원인 설명을 검토
- [ ] 새 환경에서 README의 설치·전체 실행 명령을 처음부터 끝까지 재검증

위의 미완료 항목은 제출 전에 직접 확인한 뒤 체크합니다. 자동 생성된 오류 원인 문구는 모델의 실제 내부 판단을 설명하는 사실이 아니라, 사람이 검토할 가설로 취급합니다.

## 3. AI 도구 사용 내역

- 사용한 도구: OpenAI ChatGPT
- 도움받은 작업: 프로젝트 구성과 실험 설계 논의, Python 코드 초안 작성 및 오류 수정 지원, 실행 명령 설명, 실험 결과 해석 보조, README와 Git 사용 절차 정리.
- 직접 수행·확인한 작업: 로컬 환경에서 스크립트를 실행하고 출력 결과를 확인했으며, Git 저장소 구성과 커밋·GitHub 업로드를 진행했습니다.
- 검토 원칙: AI가 제안한 코드와 설명을 그대로 사실로 간주하지 않고, 실제 실행 결과와 과제 요구사항을 기준으로 확인합니다. 특히 오분류 원인과 최종 보고서 내용은 원문 및 결과 파일을 직접 확인한 뒤 확정합니다.

## 4. 참고 자료 및 라이브러리

- PokéAPI CSV 데이터: https://github.com/PokeAPI/pokeapi/tree/de6760be38b60a3024f1d9054330ff265f0dc619/data/v2/csv
- scikit-learn 공식 문서: https://scikit-learn.org/stable/
- TfidfVectorizer: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- LogisticRegression: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- LinearSVC: https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html
- joblib: https://joblib.readthedocs.io/

## 5. 팀원별 역할

- 개인 과제 기준: 본인 — 주제 및 데이터 정의, 코드 실행과 결과 확인, GitHub 저장소 관리, 보고서 작성.
- 팀 과제인 경우에는 위 문장을 삭제하고 실제 팀원 이름과 각자의 담당 업무로 바꿉니다.
