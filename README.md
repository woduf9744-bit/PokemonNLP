![PokemonNLP 프로젝트 목적](assets/pokemonnlp-banner.png)

<h1 align="center">PokemonNLP</h1>
<p align="center">한국어 포켓몬 도감 설명을 활용한 자연어처리 기반 타입 분류 프로젝트</p>
<p align="center"><b>한국어 문장 → 텍스트 특징 추출 → 분류 모델 → 불꽃 · 물 · 풀 · 전기</b></p>

![PokemonNLP 프로젝트 전체 개요: 데이터 구성, NLP 처리 과정, 모델 평가 및 구현 내용](assets/project-overview.svg)

---

## 목차
- [프로젝트 소개](#프로젝트-소개)
- [데이터 수집 및 전처리](#데이터-수집-및-전처리)
- [데이터 분할](#데이터-분할)
- [어휘 구축 및 토큰화](#어휘-구축-및-토큰화)
- [모델 작동 과정](#모델-작동-과정)
- [모델 및 비교 실험](#모델-및-비교-실험)
- [오분류 분석](#오분류-분석)
- [새로운 입력 예측](#새로운-입력-예측)
- [설치 및 실행](#설치-및-실행)
- [한계 및 참고 자료](#한계-및-참고-자료)

## 프로젝트 소개

PokemonNLP는 포켓몬의 한국어 도감 설명을 입력받아 불꽃·물·풀·전기 중 하나의 타입으로 분류하는 한국어 텍스트 분류 프로젝트입니다.

이 프로젝트의 목적은 포켓몬 타입을 단순히 맞히는 데 그치지 않고, **한국어 문장에서 단어 및 글자 특징을 추출했을 때 분류 결과가 어떻게 달라지는지 비교하는 것**입니다. 데이터 전처리, Train 기반 어휘 구축, 토큰화, TF-IDF 특징 추출, 모델 학습·평가, 새로운 문장 예측 과정을 구현했습니다.

| 항목 | 내용 |
|---|---|
| NLP 태스크 | 한국어 문장 단일 레이블 분류 |
| 입력 | 포켓몬 한국어 도감 설명 |
| 출력 | 불꽃 / 물 / 풀 / 전기 |
| 데이터 출처 | [PokeAPI CSV](https://github.com/PokeAPI/pokeapi/tree/de6760be38b60a3024f1d9054330ff265f0dc619/data/v2/csv) (고정 revision) |
| 데이터 분할 단위 | 포켓몬 종(`group_id`) |
| 난수 시드 | `42` |
| 평가 지표 | Accuracy, Macro-F1 |

## 데이터 수집 및 전처리

한국어 포켓몬 도감 설명이 포함된 CSV 자료를 사용했습니다. 한국어 설명을 추출한 뒤 공백과 중복 항목을 정리해 분류 데이터를 만들었습니다.

전처리 과정:
1. 한국어 도감 설명 추출
2. 줄바꿈과 불필요한 공백 정리
3. 빈 설명 확인
4. 동일 포켓몬 종 내부의 반복 설명 제거
5. 여러 종에서 공유되는 문구 확인
6. 분류 대상을 불꽃·물·풀·전기 중 하나의 단일 타입을 가진 포켓몬 종으로 제한

| 항목 | 개수 |
|---|---:|
| 정리 전 한국어 행 | 1,465 |
| 빈 설명 | 0 |
| 동일 종 내부 중복 행 | 361 |
| 서로 다른 종 간 중복으로 제외한 문구 | 0 |
| 최종 포켓몬 종 | 172 |
| 최종 도감 설명 | 1,104 |

## 데이터 분할

같은 포켓몬 종에 속한 설명이 Train, Validation, Test에 나뉘어 들어가지 않도록 **포켓몬 종 단위로 분할**했습니다. 난수 시드는 `42`입니다.

![포켓몬 종 단위 데이터 분할](assets/data-split.png)

| 분할 | 포켓몬 종 | 도감 설명 | 사용 목적 |
|---|---:|---:|---|
| Train | 120 | 766 | 모델 학습, 어휘 및 IDF 구축 |
| Validation | 26 | 168 | 모델 및 하이퍼파라미터 선택 |
| Test | 26 | 170 | 최종 성능 평가 |
| 합계 | 172 | 1,104 | |

| 타입 | Train | Validation | Test |
|---|---:|---:|---:|
| 불꽃 | 110 | 23 | 31 |
| 물 | 347 | 86 | 83 |
| 풀 | 169 | 26 | 34 |
| 전기 | 140 | 33 | 22 |
| 합계 | 766 | 168 | 170 |

## 어휘 구축 및 토큰화

어휘는 Train 데이터에서만 토큰 빈도를 계산해 구축했습니다. Validation과 Test는 어휘 구성에 사용하지 않았습니다.

| 설정 | 값 |
|---|---|
| 토큰화 | 공백 기준 분리(`whitespace`) |
| 최소 빈도(`min_freq`) | `2` |
| 최대 어휘 크기 | 제한 없음 |
| 어휘 구축 데이터 | Train only |
| `<PAD>` ID | `0` |
| `<UNK>` ID | `1` |

### 어휘 통계

| 항목 | 결과 |
|---|---:|
| Train 문장 수 | 766 |
| Train 토큰 수 | 8,837 |
| Train 고유 토큰 수(필터 전) | 4,329 |
| 어휘 크기(특수 토큰 포함) | 1,497 |
| 일반 토큰 수 | 1,495 |
| Validation 토큰 수 | 1,929 |
| Validation 미등록 토큰 수 | 1,048 |
| Validation OOV 비율 | **54.33%** |

OOV(Out-of-Vocabulary)는 Validation 토큰 중 Train에서 구축한 어휘에 포함되지 않은 토큰의 비율입니다.

\[
OOV = \frac{1,048}{1,929} \times 100 \approx 54.33\%
\]

### 문장 → 토큰 → ID 예시

아래는 `results/tokenization_examples.json`에 저장된 실제 예시입니다. ID `1`은 `<UNK>`입니다.

**예시 1**
- 문장: `꼬리 끝의 불꽃은 건강할 때라면 조금 젖어도 꺼지지 않고 활활 타오른다.`
- 토큰: `["꼬리", "끝의", "불꽃은", "건강할", "때라면", "조금", "젖어도", "꺼지지", "않고", "활활", "타오른다."]`
- ID: `[474, 1, 105, 458, 1, 1, 1352, 853, 46, 1481, 714]`

**예시 2**
- 문장: `꼬리에서 타오르는 불꽃은 생명력의 상징. 기운이 없으면 불꽃이 약해진다.`
- 토큰: `["꼬리에서", "타오르는", "불꽃은", "생명력의", "상징.", "기운이", "없으면", "불꽃이", "약해진다."]`
- ID: `[167, 1417, 105, 271, 1, 232, 1, 21, 1229]`

**예시 3**
- 문장: `꼬리의 불꽃은 기분을 표현한다. 즐거울 때는 흔들흔들 불꽃이 흔들리고 화가 났을 때는 활활 맹렬히 불타오른다.`
- 토큰: `["꼬리의", "불꽃은", "기분을", "표현한다.", "즐거울", "때는", "흔들흔들", "불꽃이", "흔들리고", "화가", "났을", "때는", "활활", "맹렬히", "불타오른다."]`
- ID: `[62, 105, 320, 1, 1, 41, 1, 21, 1, 306, 881, 41, 1481, 1, 587]`

`vocab.json`은 토큰을 ID로 변환하고 미등록 토큰을 확인하는 데 사용합니다. TF-IDF 모델은 토큰 ID 숫자를 입력으로 사용하는 것이 아니라 Train에서 학습한 단어 및 글자 특징의 가중치 벡터를 사용합니다. B와 C에서 사용하는 단어 TF-IDF 및 C의 문자 TF-IDF 어휘와 IDF도 Train 데이터에만 적합했습니다.

## 모델 작동 과정

![PokemonNLP NLP 처리 흐름](assets/nlp-pipeline.png)

문장이 입력되면 공백 기준으로 토큰화하고, 학습 데이터에서 적합한 TF-IDF 변환기를 이용해 특징 벡터를 생성합니다. 이후 분류기가 특징 벡터를 바탕으로 네 가지 타입 중 하나를 예측합니다.

- **A:** Train 최빈 타입을 예측하는 Majority Baseline
- **B:** 단어 TF-IDF + Logistic Regression
- **C:** 단어 + 글자 TF-IDF + Logistic Regression (B에서 문자 TF-IDF 특징만 추가)
- **D1 추가 실험:** 단어 + 글자 TF-IDF + LinearSVC

공식 A/B/C 비교에서는 B와 C의 분류기를 모두 Logistic Regression으로 통일했습니다. 두 모델 모두 Validation에서 `C=10`, `class_weight=balanced`가 선택됐으며, C에는 문자 n-gram TF-IDF 특징만 추가했습니다. LinearSVC는 이미 수행한 별도 D1 실험으로 보존합니다.

## 관련 연구

본 프로젝트의 모델 구성을 이해하기 위해 자동 텍스트 분류, 문자 n-gram, SVM 기반 텍스트 분류 연구를 참고했습니다. 아래 논문은 방법론을 선택할 때 참고한 선행 연구이며, 각 논문의 데이터와 본 프로젝트 데이터는 다르므로 논문에 보고된 점수를 본 프로젝트의 성능과 직접 비교하지 않습니다.

| 논문 | 본 프로젝트와의 관련성 |
|---|---|
| Sebastiani (2002), [Machine Learning in Automated Text Categorization](https://doi.org/10.1145/505282.505283) | 지도학습 텍스트 분류에서 문서 표현과 분류 알고리즘을 정리한 리뷰 논문으로, 전처리·특징 표현·분류기 평가라는 전체 흐름의 배경이 됩니다. |
| Cavnar & Trenkle (1994), [N-Gram-Based Text Categorization](https://www.cis.lmu.de/~stef/seminare/sprachenidentifizierung/cavnar_trenkle.pdf) | 문자 n-gram 빈도 프로파일로 문서를 범주화한 초기 연구로, 단어 전체가 아닌 문자 조각을 특징으로 활용하는 접근과 관련됩니다. |
| Joachims (1998), [Text Categorization with Support Vector Machines](https://doi.org/10.1007/BFB0026683) | SVM을 텍스트 범주화에 적용한 연구로, 추가 실험 D1에서 LinearSVC를 사용한 배경 자료입니다. |
| Piskorski & Jacquet (2020), [TF-IDF Character N-grams versus Word Embedding-based Models](https://aclanthology.org/2020.aespen-1.6/) | 짧은 텍스트 분류에서 TF-IDF 가중 문자 n-gram과 SVM을 실험한 연구로, 단어·문자 TF-IDF의 특징 설계와 추가 실험 D1의 배경에 연결됩니다. |

공식 C는 단어·문자 TF-IDF와 Logistic Regression을 사용합니다. D1은 문자 n-gram과 LinearSVC를 결합한 추가 실험입니다. 선행 연구의 설정이나 실험 결과를 그대로 재현한 것은 아니며, 성능은 본 프로젝트의 고정된 Train/Validation/Test 분할에서 별도로 측정했습니다.

## 모델 및 비교 실험

공식 비교 모델은 A, B, C 세 가지입니다. A는 기준선, B는 단어 특징 기반 Logistic Regression, C는 B에 문자 TF-IDF 특징을 추가한 Logistic Regression입니다. LinearSVC는 별도 D1 추가 실험입니다.

| 모델 | 구성 | 목적 |
|---|---|---|
| A | Train 다수 클래스 예측 | 기준선 |
| B | Word TF-IDF + Logistic Regression | 단어 특징 기반 기본 분류기 |
| C | Word + Character TF-IDF + Logistic Regression | B에 문자 특징만 추가한 확장 분류기 |

### Test 성능

![A, B, C 모델의 Test Accuracy와 Macro-F1 비교](assets/model-comparison-final.svg)

| 모델 | Validation Accuracy | Validation Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|---:|
| A. Majority Baseline | 51.19% | 0.1693 | 48.82% | 0.1640 |
| B. Word TF-IDF + Logistic Regression | 71.43% | 0.6790 | 61.76% | 0.5580 |
| C. Word + Character TF-IDF + Logistic Regression | **82.74%** | **0.8017** | **69.41%** | **0.6247** |

C는 B보다 Test Accuracy가 약 7.65%p 높았고, Macro-F1은 약 0.0668 높았습니다. Test 170개 중 118개를 정확히 분류했습니다. B와 C 모두 Logistic Regression을 사용하고 선택된 분류기 설정도 `C=10`, `class_weight=balanced`로 같으며, C에서 문자 TF-IDF 특징을 추가한 차이를 비교했습니다.

### 추가 실험 D1: LinearSVC

D1은 공식 A/B/C 비교와 별도로 수행한 Word + Character TF-IDF + LinearSVC 실험입니다. 이미 완료한 Test 결과는 Accuracy 67.06%, Macro-F1 0.6248입니다. D1은 B에서 문자 특징만 추가한 비교가 아니라 분류기까지 달라지는 별도 실험이므로 공식 one-factor 비교표에는 포함하지 않고 참고 결과로 제시합니다.

| 모델 | Validation Accuracy | Validation Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|---:|
| D1. Word + Character TF-IDF + LinearSVC | 86.90% | 0.8572 | 67.06% | 0.6248 |

### C Validation 하이퍼파라미터 선택

C의 설정은 Test가 아닌 Validation 결과를 기준으로 선택했습니다.

| 구분 | B | C |
|---|---|---|
| 분류기 | Logistic Regression | Logistic Regression |
| `C` | 10.0 | 10.0 |
| `class_weight` | `balanced` | `balanced` |
| 단어 특징 | Word TF-IDF | Word TF-IDF |
| 문자 특징 | 미사용 | Character TF-IDF 추가 |
| 문자 분석기 | - | `char` |
| 문자 n-gram | - | (2,3) |
| 문자 `min_df` | - | 1 |

`validation_tuning.csv`에서 B와 C 각각의 후보 설정을 Validation Macro-F1로 비교했습니다. 두 모델의 최종 선택 분류기 설정은 같고, 공식 비교에서 의도적으로 바꾼 특징 요소는 C의 문자 TF-IDF 추가입니다.

## 오분류 분석

C 최종 Test 결과는 170개 중 118개를 맞혔고 52개를 틀렸습니다. Test Accuracy는 69.41%, Macro-F1은 0.6247입니다.

혼동행렬의 클래스 순서는 불꽃, 물, 풀, 전기입니다.

| 실제 타입 | 불꽃 예측 | 물 예측 | 풀 예측 | 전기 예측 |
|---|---:|---:|---:|---:|
| 불꽃 | 10 | 18 | 2 | 1 |
| 물 | 0 | 79 | 2 | 2 |
| 풀 | 2 | 16 | 16 | 0 |
| 전기 | 1 | 7 | 1 | 13 |

| 타입 | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 불꽃 | 0.7692 | 0.3226 | 0.4545 | 31 |
| 물 | 0.6583 | 0.9518 | 0.7783 | 83 |
| 풀 | 0.7619 | 0.4706 | 0.5818 | 34 |
| 전기 | 0.8125 | 0.5909 | 0.6842 | 22 |

### 대표 오분류 사례

| 실제 → 예측 | 문장 일부 | 가능한 원인 |
|---|---|---|
| 불꽃 → 물 | `등의 불꽃으로 공격해올 것이라는 뜻이다.` | 불꽃 단서와 주변의 일반적인 행동 표현이 함께 반영됐을 가능성 |
| 전기 → 물 | `몸의 털은 점점 자란다. 여름이 되면...` | 전기 타입을 드러내는 표현이 부족하고 일반적인 상태 묘사가 중심임 |
| 풀 → 물 | `태양을 부르는 의식이라 전해진다.` | 식물·꽃·잎 등 풀 타입을 직접 나타내는 단서가 제한적임 |

위 원인은 가능한 설명이며 특정 단어 하나가 오분류의 원인이라고 단정할 수 없습니다. D1의 LinearSVC 오분류 10개는 [`results/d1_error_analysis_10.md`](results/d1_error_analysis_10.md)에 따로 보존했습니다.

상세 오분류 10개: [`results/error_analysis_10.md`](results/error_analysis_10.md) · 전체 결과: [`results/c_final_test_errors.csv`](results/c_final_test_errors.csv)

## 새로운 입력 예측

새로운 한국어 문장을 입력하면 저장된 모델로 타입을 예측할 수 있습니다. 보고서에서는 Train, Validation, Test에 포함되지 않은 문장 5개를 별도로 예측했으며, 이 결과는 Test 성능 계산에 포함하지 않았습니다. 공식 C는 Logistic Regression 모델 파일 `models/C_word_char_tfidf.joblib`을 불러옵니다.

```powershell
python -m src.predict --model C --input configs/demo_texts.json
```

실행 결과는 `results/demo_predictions.csv`에 저장됩니다. 저장소의 `results/demo_predictions_legacy_logistic.csv`는 공식 C 모델 명칭을 정리하기 전의 Logistic Regression 실험에서 저장한 기능 시연 기록입니다. 이 파일은 현재 코드로 다시 생성한 결과가 아니므로, 최신 실행 결과가 필요하면 위 명령을 직접 실행해 `demo_predictions.csv`를 생성합니다.

| 새 입력 문장의 핵심 내용 | 예측 |
|---|---|
| 몸속에 불꽃을 모아 위급할 때 방출 | 불꽃 |
| 꼬리 끝의 작은 불꽃으로 밤길을 밝힘 | 불꽃 |
| 등의 잎이 햇빛을 받고 향기를 냄 | 풀 |
| 몸속 주머니에 물을 저장 | 물 |
| 온도·습도에 따라 무늬와 움직임이 변함 | 물 |

이 예측은 기능 확인용이며 Test 성능 계산에는 포함하지 않습니다. D1 모델은 `--model D1`로 선택할 수 있으며 별도 결과 파일에 저장됩니다.

## 설치 및 실행

### 환경 준비

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 기본 코드 점검

아래 명령은 Python 문법과 토큰화·데이터 분할의 기본 동작을 확인합니다. 전체 모델 학습이나 Test 점수를 다시 계산하는 검사는 아닙니다.

```powershell
python -m compileall -q src tests
python -m unittest discover -s tests -v
```

### 전처리 및 어휘 구축

```powershell
python -m src.preprocess
python -m src.build_vocab
```

### 공식 A/B/C 학습 및 Test 평가

```powershell
python -m src.train
```

이 명령은 A/B/C의 Validation 설정 선택, 최종 학습, 고정 Test 평가를 수행합니다. 공식 비교표는 `results/model_comparison.csv`에 저장됩니다. C는 Word + Character TF-IDF + Logistic Regression입니다.

### 추가 실험 D1 재현

이미 완료한 LinearSVC 실험은 아래 명령으로 별도 재현할 수 있습니다.

```powershell
python -m src.tune_d_char_weight
python -m src.evaluate_d1_test
```

- `tune_d_char_weight.py`: Train/Validation만 사용해 문자 특징 가중치를 선택합니다.
- `evaluate_d1_test.py`: 선택된 D1 모델을 고정 Test에서 평가합니다.
- D1의 결과는 `results/d1_final_test_*.csv/json`에 저장되며 공식 A/B/C 결과와 구분합니다.

### 새로운 입력 예측

```powershell
python -m src.predict --model C --input configs/demo_texts.json
# LinearSVC 추가 실험을 이용한 예측
python -m src.predict --model D1 --input configs/demo_texts.json
```

C 예측은 `results/demo_predictions.csv`, D1 예측은 `results/d1_demo_predictions.csv`에 저장됩니다. 두 결과 모두 기능 시연용이며 공식 Test 성능에는 포함하지 않습니다.

**평가 원칙:** Train은 학습, Validation은 설정 선택, Test는 최종 평가에 사용합니다. Test 결과를 확인한 뒤 설정을 변경하지 않습니다.

## 프로젝트 구조

```text
PokemonNLP/
├── assets/
│   ├── pokemonnlp-banner.png
│   ├── project-overview.svg
│   ├── data-split.png
│   ├── nlp-pipeline.png
│   └── model-comparison-final.svg
├── configs/
│   ├── config.json
│   └── demo_texts.json
├── data/                    # 원본·전처리 데이터는 업로드 제외
├── models/                  # 모델 바이너리는 업로드 제외
├── results/
│   ├── data_stats.json
│   ├── vocab_stats.json
│   ├── tokenization_examples.json
│   ├── model_comparison.csv           # 공식 A/B/C 비교 (C=LogisticRegression)
│   ├── model_comparison_d1_supplementary.csv
│   ├── model_comparison_lr_experiment.csv # 이전 기록 보존
│   ├── demo_predictions.csv
│   ├── c_final_test_predictions.csv
│   ├── c_final_test_errors.csv
│   ├── d1_final_test_predictions.csv
│   ├── d1_final_test_errors.csv
│   ├── demo_predictions_legacy_logistic.csv # 이전 C Logistic Regression 시연 기록
│   ├── error_analysis_10.md            # 공식 C 오류 분석
│   └── d1_error_analysis_10.md         # D1 추가 실험 오류 분석
├── tests/
│   └── test_project_logic.py
├── .github/
│   └── workflows/python-checks.yml
├── src/
│   ├── preprocess.py
│   ├── build_vocab.py
│   ├── tokenization.py
│   ├── train.py                 # 공식 A/B/C Logistic Regression 실험
│   ├── tune_d_char_weight.py    # D1 추가 실험의 Validation 설정 선택
│   ├── evaluate_d1_test.py      # 선택된 D1 모델의 최종 Test 평가
│   └── predict.py
├── models/
│   └── README.md                # 모델 파일 생성 방법
├── vocab.json
├── requirements.txt
├── changes.md
└── README.md
```

## 한계 및 참고 자료

### 한계
1. **데이터 규모와 분포:** 전체 설명은 1,104개이며 Test 타입별 개수도 물 83개, 전기 22개로 차이가 있습니다. Accuracy만으로 타입별 성능을 판단하지 않고 Macro-F1과 클래스별 Recall을 함께 확인해야 합니다.
2. **OOV와 형태 변화:** Validation OOV 비율 54.33%는 공백 토큰화와 `min_freq=2`의 한계를 보여줍니다. 형태소 분석, 서브워드 또는 문자 특징의 추가 비교가 개선 방향입니다.
3. **문맥 이해 부족:** TF-IDF는 단어·문자 조각의 통계적 중요도를 반영하지만 문장 내 의미 관계나 단서 간 부정·조건 관계를 직접 이해하지 못합니다.
4. **Validation 선택의 한계:** 여러 설정을 Validation으로 비교했기 때문에 해당 점수가 Test에서도 그대로 나오지는 않을 수 있습니다. 실제로 C의 Validation 점수와 Test 점수 사이에 차이가 있었습니다.

### 관련 논문
1. Sebastiani, F. (2002). *Machine Learning in Automated Text Categorization*. ACM Computing Surveys, 34(1), 1–47. https://doi.org/10.1145/505282.505283
2. Cavnar, W. B., & Trenkle, J. M. (1994). *N-Gram-Based Text Categorization*. Proceedings of SDAIR-94. [논문 원문](https://www.cis.lmu.de/~stef/seminare/sprachenidentifizierung/cavnar_trenkle.pdf)
3. Joachims, T. (1998). *Text Categorization with Support Vector Machines: Learning with Many Relevant Features*. Proceedings of ECML, 137–142. https://doi.org/10.1007/BFB0026683
4. Piskorski, J., & Jacquet, G. (2020). *TF-IDF Character N-grams versus Word Embedding-based Models for Fine-grained Event Classification: A Preliminary Study*. AESPEN 2020, 26–34. [ACL Anthology](https://aclanthology.org/2020.aespen-1.6/)

### 참고 자료
- [scikit-learn](https://scikit-learn.org/stable/)
- [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)
- [joblib](https://joblib.readthedocs.io/)

보고서에 기록한 실행 환경은 Python 3.13.5입니다. 원본 CSV와 모델 바이너리는 저장소에 포함하지 않았습니다. `src.preprocess`는 고정 revision의 원본 CSV가 로컬에 없으면 PokeAPI 저장소에서 내려받으므로 최초 전처리 시 인터넷 연결이 필요합니다. 전체 결과를 재현하려면 README의 순서대로 데이터와 모델을 생성해야 합니다. GitHub Actions는 문법 검사와 기본 단위 테스트만 실행하며, 전체 학습 및 Test 점수를 자동 재생성하지 않습니다.

이 저장소는 자연어처리 과제 프로젝트를 정리한 자료입니다.

## 자동 점검 범위

GitHub Actions는 `compileall`과 `unittest`를 실행해 Python 파일의 문법, 공백 토큰화, 미등록 토큰 처리, 포켓몬 종 단위 분할의 중복 여부를 확인합니다. 원본 데이터 다운로드, 모델 학습, 저장된 Test 점수 재현은 별도 실행이 필요합니다.
