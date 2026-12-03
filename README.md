<p align="center">
  <img src="assets/pokemonnlp-banner.png" width="100%" alt="PokemonNLP 프로젝트 목적">
</p>

<h1 align="center">PokemonNLP</h1>
<p align="center">한국어 포켓몬 도감 설명을 활용한 자연어처리 기반 타입 분류 프로젝트</p>
<p align="center"><b>한국어 문장 → 텍스트 특징 추출 → 분류 모델 → 불꽃 · 물 · 풀 · 전기</b></p>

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
| 데이터 출처 | [PokéAPI CSV](https://github.com/PokeAPI/pokeapi/tree/de6760be38b60a3024f1d9054330ff265f0dc619/data/v2/csv) (고정 revision) |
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

<p align="center"><img src="assets/data-split.png" width="85%" alt="포켓몬 종 단위 데이터 분할"></p>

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

`vocab.json`은 토큰을 ID로 변환하고 미등록 토큰을 확인하는 데 사용합니다. TF-IDF 모델은 토큰 ID 숫자를 입력으로 사용하는 것이 아니라 Train에서 학습한 단어 및 글자 특징의 가중치 벡터를 사용합니다. C에서 사용하는 단어 TF-IDF와 글자 TF-IDF의 어휘 및 IDF도 Train 데이터에만 적합했습니다.

## 모델 작동 과정

<p align="center"><img src="assets/nlp-pipeline.png" width="100%" alt="PokemonNLP NLP 처리 흐름"></p>

문장이 입력되면 공백 기준으로 토큰화하고, 학습 데이터에서 적합한 TF-IDF 변환기를 이용해 특징 벡터를 생성합니다. 이후 분류기가 특징 벡터를 바탕으로 네 가지 타입 중 하나를 예측합니다.

- **A:** Train 최빈 타입을 예측하는 Majority Baseline
- **B:** 단어 TF-IDF + Logistic Regression
- **C:** 단어 + 글자 TF-IDF + LinearSVC (Train/Validation으로 선택한 최종 모델)

기존 실험 과정에서 Word + Character TF-IDF + Logistic Regression을 C로 부른 기록이 남아 있습니다. 현재 제출 기준의 공식 C는 LinearSVC이며, 이전 Logistic Regression 결과는 `*_lr_experiment` 또는 `*_legacy_logistic` 파일로 분리했습니다.

## 관련 연구

본 프로젝트의 모델 구성을 이해하기 위해 자동 텍스트 분류, 문자 n-gram, SVM 기반 텍스트 분류 연구를 참고했습니다. 아래 논문은 방법론을 선택할 때 참고한 선행 연구이며, 각 논문의 데이터와 본 프로젝트 데이터는 다르므로 논문에 보고된 점수를 본 프로젝트의 성능과 직접 비교하지 않습니다.

| 논문 | 본 프로젝트와의 관련성 |
|---|---|
| Sebastiani (2002), [Machine Learning in Automated Text Categorization](https://doi.org/10.1145/505282.505283) | 지도학습 텍스트 분류에서 문서 표현과 분류 알고리즘을 정리한 리뷰 논문으로, 전처리·특징 표현·분류기 평가라는 전체 흐름의 배경이 됩니다. |
| Cavnar & Trenkle (1994), [N-Gram-Based Text Categorization](https://www.cis.lmu.de/~stef/seminare/sprachenidentifizierung/cavnar_trenkle.pdf) | 문자 n-gram 빈도 프로파일로 문서를 범주화한 초기 연구로, 단어 전체가 아닌 문자 조각을 특징으로 활용하는 접근과 관련됩니다. |
| Joachims (1998), [Text Categorization with Support Vector Machines](https://doi.org/10.1007/BFB0026683) | SVM을 텍스트 범주화에 적용한 연구로, C에서 LinearSVC를 사용한 선택의 배경 자료입니다. |
| Piskorski & Jacquet (2020), [TF-IDF Character N-grams versus Word Embedding-based Models](https://aclanthology.org/2020.aespen-1.6/) | 짧은 텍스트 분류에서 TF-IDF 가중 문자 n-gram과 SVM을 실험한 연구로, C의 단어·문자 TF-IDF와 LinearSVC 조합에 가장 직접적으로 연결됩니다. |

C의 단어 특징·문자 n-gram·LinearSVC 조합은 이러한 선행 연구와 방법론적 접점이 있습니다. 다만 해당 논문의 설정이나 실험 결과를 그대로 재현한 것은 아니며, 최종 성능은 본 프로젝트의 고정된 Train/Validation/Test 분할에서 별도로 측정했습니다.

## 모델 및 비교 실험

최종 문서의 비교 모델은 A, B, C 세 가지입니다. A는 기준선, B는 단어 특징 기반 분류기, C는 단어·문자 특징과 LinearSVC를 결합한 확장 모델입니다.

| 모델 | 구성 | 목적 |
|---|---|---|
| A | Train 다수 클래스 예측 | 기준선 |
| B | Word TF-IDF + Logistic Regression | 단어 특징 기반 기본 분류기 |
| C | Word + Character TF-IDF + LinearSVC | 단어·문자 특징을 결합한 확장 분류기 |

### Test 성능

<p align="center"><img src="assets/model-comparison-final.svg" width="100%" alt="A, B, C 모델의 Test Accuracy와 Macro-F1 비교"></p>

| 모델 | Validation Accuracy | Validation Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|---:|
| A. Majority Baseline | 51.19% | 0.1693 | 48.82% | 0.1640 |
| B. Word TF-IDF + Logistic Regression | 71.43% | 0.6790 | 61.76% | 0.5580 |
| C. Word + Character TF-IDF + LinearSVC | **86.90%** | **0.8572** | **67.06%** | **0.6248** |

선택한 세 모델 중 C가 Test Accuracy와 Test Macro-F1 모두 가장 높았습니다. C는 B보다 Accuracy가 약 5.30%p, Macro-F1이 약 0.0669 높았습니다. Test 170개 중 114개를 정확히 분류했으며, 이 결과는 Validation에서 선택한 설정을 고정한 뒤 산출했습니다.

### C Validation 하이퍼파라미터 선택

C의 설정은 Test가 아닌 Validation 결과를 기준으로 선택했습니다.

| 변경 요소 | 후보 및 선택 결과 | 선택 Validation Macro-F1 |
|---|---|---:|
| 분류기 / C | LinearSVC, C=1.0 (C≥1 후보는 동률) | 0.8074 |
| 문자 n-gram | (2,2) 선택 | 0.8311 |
| 문자 `min_df` | 2 선택 | 0.8445 |
| 문자 특징 가중치 | 1.25 선택 | 0.8572 |
| 문자 분석기 | `char` 선택 (`char_wb`보다 높음) | 0.8572 |
| Word Bigram | 미사용 선택 (추가 시 0.8293) | 0.8572 |
| 종별 sample weight | 미적용 선택 (α=0) | 0.8572 |
| class weight | `balanced` 선택 (β=1) | 0.8572 |

일부 후보는 성능을 높이지 못했습니다. 후보별 전체 결과는 각 실험 CSV에서 확인할 수 있습니다.

## 오분류 분석

C 최종 Test 결과는 170개 중 114개를 맞혔고 56개를 틀렸습니다. Test Accuracy는 67.06%, Macro-F1은 0.6248입니다.

혼동행렬의 클래스 순서는 불꽃, 물, 풀, 전기입니다.

| 실제 타입 | 불꽃 예측 | 물 예측 | 풀 예측 | 전기 예측 |
|---|---:|---:|---:|---:|
| 불꽃 | 12 | 16 | 3 | 0 |
| 물 | 1 | 72 | 7 | 3 |
| 풀 | 2 | 16 | 16 | 0 |
| 전기 | 1 | 6 | 1 | 14 |

| 타입 | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 불꽃 | 0.7500 | 0.3871 | 0.5106 | 31 |
| 물 | 0.6545 | 0.8675 | 0.7461 | 83 |
| 풀 | 0.5926 | 0.4706 | 0.5246 | 34 |
| 전기 | 0.8235 | 0.6364 | 0.7179 | 22 |

### 대표 오분류 사례

| 실제 → 예측 | 문장 일부 | 가능한 원인 |
|---|---|---|
| 불꽃 → 물 | `등의 불꽃으로 공격해올 것이라는 뜻이다.` | 불꽃 표현 외에 주변의 일반적인 표현도 특징 점수에 영향을 주었을 가능성 |
| 전기 → 불꽃 | `동료가 질 것 같으면 몸에서 나오는 불꽃의 수가 점점 늘어난다.` | `불꽃` 표현이 불꽃 타입과 강하게 연관된 특징으로 작용했을 가능성 |
| 불꽃 → 물 | `석탄을 태워서 에너지로 사용한다. ... 까만 그을음을 뿜어낸다.` | 학습 데이터에서 충분히 보지 못한 표현의 영향 가능성 |

위 원인은 문장과 모델 특징 점수를 바탕으로 한 해석이며, 특정 단어가 오분류의 유일한 원인이라고 단정하지 않습니다.

상세 오분류 10개: [`results/error_analysis_10.md`](results/error_analysis_10.md) · 전체 결과: [`results/c_final_test_errors.csv`](results/c_final_test_errors.csv)

## 새로운 입력 예측

새로운 한국어 문장을 입력하면 저장된 모델로 타입을 예측할 수 있습니다. 보고서에서는 Train, Validation, Test에 포함되지 않은 문장 5개를 별도로 예측했으며, 이 결과는 Test 성능 계산에 포함하지 않았습니다. 공식 C는 LinearSVC 모델 파일 `models/C_word_char_linearsvc.joblib`을 불러옵니다.

```powershell
python -m src.predict --model C --input configs/demo_texts.json
```

실행 결과는 `results/demo_predictions.csv`에 저장됩니다. 보고서에 기록된 새 문장 5개의 예측은 다음과 같습니다.

| 새 입력 문장의 핵심 내용 | 예측 |
|---|---|
| 몸속에 불꽃을 모아 위급할 때 방출 | 불꽃 |
| 꼬리 끝의 작은 불꽃으로 밤길을 밝힘 | 불꽃 |
| 등의 잎이 햇빛을 받고 향기를 냄 | 풀 |
| 몸속 주머니에 물을 저장 | 물 |
| 온도·습도에 따라 무늬와 움직임이 변함 | 물 |

이 예측은 기능 확인용이며 Test 성능 계산에는 포함하지 않습니다. 이전 Logistic Regression 모델의 예측 기록은 [`results/demo_predictions_legacy_logistic.csv`](results/demo_predictions_legacy_logistic.csv)에 별도로 보존했습니다.

## 설치 및 실행

### 환경 준비

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 전처리 및 어휘 구축

```powershell
python -m src.preprocess
python -m src.build_vocab
```

### A/B 기준 실험 및 이전 Logistic Regression 기록

```powershell
python -m src.train
```

이 명령은 A/B 기준 결과와 이전 Word + Character Logistic Regression 실험을 생성합니다. 결과는 `model_comparison_lr_experiment.csv` 등에 저장되며 공식 C 비교표를 덮어쓰지 않습니다.

### 공식 C 모델 학습 및 최종 평가

```powershell
python -m src.train_c
python -m src.evaluate_c_test
```

- `train_c.py`: Train 데이터로 Word/Character TF-IDF와 LinearSVC를 학습하고 Validation Macro-F1 기준으로 문자 특징 가중치를 선택합니다. Test는 읽지 않습니다.
- `evaluate_c_test.py`: 저장된 C 모델을 불러와 고정 Test에서 한 번 평가합니다. 결과는 `c_final_test_*.csv/json`과 공식 `model_comparison.csv`에 저장됩니다.
- 과거 실험 스크립트 `tune_d*.py`, `evaluate_d1_test.py`는 실험 이력을 위해 저장소에 남겨 두었습니다. 제출 및 재현의 기본 경로는 위의 C 전용 스크립트입니다.

### 새로운 입력 예측

```powershell
python -m src.predict --model C --input configs/demo_texts.json
```

결과는 `results/demo_predictions.csv`에 저장됩니다. 이 예측은 기능 시연용이며 공식 Test 성능에는 포함하지 않습니다.

**평가 원칙:** Train은 학습, Validation은 설정 선택, Test는 최종 평가에 사용합니다. Test 결과를 확인한 뒤 설정을 변경하지 않습니다.

## 프로젝트 구조

```text
PokemonNLP/
├── assets/
│   ├── pokemonnlp-banner.png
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
│   ├── model_comparison.csv           # 공식 A/B/C 비교 (C=LinearSVC)
│   ├── model_comparison_lr_experiment.csv
│   ├── demo_predictions.csv           # C 모델 실행 후 생성
│   ├── demo_predictions_legacy_logistic.csv
│   ├── c_final_test_predictions.csv
│   ├── c_final_test_errors.csv
│   └── error_analysis_10.md
├── src/
│   ├── preprocess.py
│   ├── build_vocab.py
│   ├── tokenization.py
│   ├── train.py                 # A/B 및 이전 LR 실험
│   ├── predict.py
│   ├── train_c.py
│   ├── evaluate_c_test.py
│   └── tune_d*.py                 # 이전 D1 실험 기록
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

보고서에 기록한 실행 환경은 Python 3.13.5입니다. 원본 CSV와 모델 바이너리는 저장소에 포함하지 않았습니다. 따라서 새 환경에서 결과를 재현하려면 원본 데이터와 모델을 생성하는 실행 절차를 따라야 합니다.

이 저장소는 자연어처리 과제 프로젝트를 정리한 자료입니다.