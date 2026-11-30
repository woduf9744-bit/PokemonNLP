<p align="center">
  <img src="assets/pokemonnlp-banner.png" width="100%" alt="PokemonNLP project banner">
</p>

<h1 align="center">🎮 PokemonNLP</h1>

<p align="center">
  한국어 포켓몬 도감 설명을 활용한 자연어처리(NLP) 타입 분류 프로젝트
</p>

<p align="center">
  <b>Input</b> 한국어 도감 설명 한 문장 &nbsp;→&nbsp;
  <b>Output</b> 불꽃 · 물 · 풀 · 전기 중 하나
</p>

---

## 목차

- [프로젝트 소개](#프로젝트-소개)
- [데이터 수집 및 전처리](#데이터-수집-및-전처리)
- [데이터 분할](#데이터-분할)
- [어휘 구축 및 토큰화](#어휘-구축-및-토큰화)
- [NLP 처리 과정](#nlp-처리-과정)
- [모델 구성](#모델-구성)
- [실험 및 성능 비교](#실험-및-성능-비교)
- [오분류 분석](#오분류-분석)
- [새로운 입력 예측](#새로운-입력-예측)
- [설치 및 실행](#설치-및-실행)
- [프로젝트 구조](#프로젝트-구조)
- [한계 및 개선 방향](#한계-및-개선-방향)
- [참고 자료](#참고-자료)

## 프로젝트 소개

PokemonNLP는 포켓몬의 한국어 도감 설명을 입력받아 해당 포켓몬의 타입을 **불꽃, 물, 풀, 전기** 중 하나로 분류하는 텍스트 분류 프로젝트입니다.

단순히 사전 학습 모델을 사용하는 대신, 데이터 전처리부터 Train 데이터 기반 어휘 구축, TF-IDF 특징 추출, 분류 모델 학습, 평가 및 새로운 문장 예측까지 NLP의 기본 처리 과정을 구현하고 비교합니다.

| 구분 | 내용 |
|---|---|
| NLP 태스크 | 한국어 문장 단일 레이블 분류 |
| 입력 데이터 | 포켓몬 한국어 도감 설명 |
| 예측 클래스 | 불꽃 / 물 / 풀 / 전기 |
| 데이터 출처 | PokéAPI 공개 CSV |
| 난수 시드 | `42` |
| 데이터 분할 단위 | 포켓몬 종(`group_id`) |
| 평가 지표 | Accuracy, Macro-F1 |
| 주요 모델 | Majority Baseline, Logistic Regression, LinearSVC |

## 데이터 수집 및 전처리

데이터는 PokéAPI의 공개 CSV에서 가져왔으며, 재현성을 위해 특정 revision을 고정했습니다.

- 데이터 저장소: [PokéAPI CSV](https://github.com/PokeAPI/pokeapi/tree/de6760be38b60a3024f1d9054330ff265f0dc619/data/v2/csv)
- 고정 revision: `de6760be38b60a3024f1d9054330ff265f0dc619`
- 한국어 식별자 `ko`를 확인한 뒤 한국어 도감 설명을 추출했습니다.
- 줄바꿈과 불필요한 공백을 정리하고 빈 설명을 확인했습니다.
- 같은 포켓몬 종 안에서 반복되는 설명을 제거했습니다.
- 여러 종에서 공유되는 문구는 데이터 누출 가능성을 고려해 별도로 확인했습니다.
- 분류 대상을 단일 타입이 불꽃·물·풀·전기인 포켓몬 종으로 제한했습니다.

### 전처리 결과

| 항목 | 개수 |
|---|---:|
| 정리 전 한국어 행 | 1,465 |
| 빈 행 | 0 |
| 동일 종 내부 중복 행 | 361 |
| 서로 다른 종에서 공유되어 제외한 문구 | 0 |
| 최종 포켓몬 종 | 172 |
| 최종 도감 설명 | 1,104 |

## 데이터 분할

같은 포켓몬 종에 속한 모든 도감 설명이 Train, Validation, Test 중 여러 분할에 섞이지 않도록 **포켓몬 종 단위**로 분리했습니다. 타입별 종 수를 기준으로 약 70% / 15% / 15% 비율을 사용했으며, 난수 시드는 `42`입니다.

<p align="center">
  <img src="assets/data-split.png" width="100%" alt="Train Validation Test split diagram">
</p>

| 분할 | 포켓몬 종 | 도감 설명 | 사용 목적 |
|---|---:|---:|---|
| Train | 120 | 766 | 모델 학습, 어휘 및 IDF 구축 |
| Validation | 26 | 168 | 모델 및 하이퍼파라미터 선택 |
| Test | 26 | 170 | 최종 성능 평가 |
| 합계 | 172 | 1,104 | |

타입별 설명 수는 다음과 같습니다.

| 타입 | Train | Validation | Test |
|---|---:|---:|---:|
| 불꽃 | 110 | 23 | 31 |
| 물 | 347 | 86 | 83 |
| 풀 | 169 | 26 | 34 |
| 전기 | 140 | 33 | 22 |
| 합계 | 766 | 168 | 170 |

## 어휘 구축 및 토큰화

어휘는 **Train 데이터에서만** 토큰 빈도를 계산하여 구축했습니다. Validation 및 Test 데이터는 어휘 구성에 사용하지 않습니다.

| 설정 | 값 |
|---|---|
| 토큰화 방식 | 공백 기준 분리 (`whitespace`) |
| 최소 토큰 빈도 (`min_freq`) | `2` |
| 최대 어휘 크기 | 제한 없음 |
| 어휘 구축 데이터 | Train only |
| `<PAD>` ID | `0` |
| `<UNK>` ID | `1` |

### 어휘 통계

| 항목 | 결과 |
|---|---:|
| Train 문장 수 | 766 |
| Train 토큰 수 | 8,837 |
| Train 고유 토큰 수 (빈도 필터 전) | 4,329 |
| 어휘 크기 (특수 토큰 포함) | 1,497 |
| 일반 토큰 수 (특수 토큰 제외) | 1,495 |
| Validation 토큰 수 | 1,929 |
| Validation 미등록 토큰 수 | 1,048 |
| Validation OOV 비율 | **54.33%** |

OOV(Out-of-Vocabulary) 비율은 Validation 토큰 중 Train에서 만든 어휘에 포함되지 않은 토큰의 비율입니다.

\[
OOV = \frac{1,048}{1,929} \times 100 \approx 54.33\%
\]

### 문장 → 토큰 → ID 예시

공백 토큰화는 문장을 공백 기준으로 분리합니다. 예를 들어 `불꽃을 모아 둔다.`라는 문자열은 공백을 기준으로 토큰 단위로 분리되며, 각 토큰은 `vocab.json`에서 ID를 찾습니다. 어휘에 없는 토큰은 `<UNK>`의 ID인 `1`로 변환됩니다.

**실제 문장 3개와 토큰 ID 전체 값은 실행 시 생성되는 `results/tokenization_examples.json`에 저장됩니다.** 이 파일의 ID는 현재 `vocab.json`과 반드시 함께 사용해야 하므로 README에 확인되지 않은 숫자를 임의로 적지 않았습니다.

```powershell
python -m src.build_vocab
```

생성된 3개 예시를 확인하는 명령:

```powershell
python -c "import json; p=json.load(open('results/tokenization_examples.json', encoding='utf-8')); print(json.dumps(p, ensure_ascii=False, indent=2))"
```

`results/tokenization_examples.json`에는 각 항목별로 다음 값이 포함됩니다.

- `text`: 원본 문장
- `tokens`: 공백 기준으로 분리한 토큰 목록
- `ids`: `vocab.json`을 이용해 변환한 실제 토큰 ID 목록

### TF-IDF 누출 방지

B, C, D1 모델의 단어 어휘와 IDF는 Train 데이터만으로 적합했습니다. 글자 TF-IDF를 사용하는 경우 글자 특징의 IDF 역시 Train에서만 학습했습니다. Validation은 설정 선택에, Test는 최종 평가에만 사용합니다.

## NLP 처리 과정

<p align="center">
  <img src="assets/nlp-pipeline.png" width="100%" alt="PokemonNLP processing pipeline">
</p>

전체 과정은 다음과 같습니다.

1. 한국어 도감 설명을 입력합니다.
2. 공백 기준 토큰화로 단어 단위를 분리합니다.
3. Train 데이터만으로 만든 어휘 및 단어·글자 TF-IDF 특징을 생성합니다.
4. 학습된 분류 모델이 특징을 이용해 타입을 예측합니다.
5. 불꽃, 물, 풀, 전기 중 하나를 출력합니다.

## 모델 구성

### A. Majority Baseline

Train에서 가장 많이 나타난 타입을 모든 입력에 동일하게 예측하는 기준선입니다. 복잡한 특징 추출 없이 단순 다수 클래스 예측만으로 얻을 수 있는 성능을 확인하기 위해 사용했습니다.

### B. Word TF-IDF + Logistic Regression

공백 기준 단어 TF-IDF 특징을 만들고 Logistic Regression으로 타입을 분류합니다. 단어의 출현 빈도와 문서 간 중요도를 반영하는 기본 모델입니다.

### C. Word + Character TF-IDF + Logistic Regression

B의 단어 TF-IDF 특징에 글자 단위 n-gram TF-IDF 특징을 추가한 모델입니다. 한국어 조사나 어미가 붙은 표현처럼 단어 단위로는 달라지는 형태가 글자 조각을 통해 일부 공유될 수 있는지 비교합니다. B와 C의 핵심 변경 요소는 글자 특징 추가 여부입니다.

### D1. Word + Character TF-IDF + LinearSVC

A/B/C 비교 이후 추가로 진행한 실험 모델입니다. LinearSVC를 사용하고 Validation Macro-F1을 기준으로 설정을 선택했습니다.

| 설정 | 선택값 |
|---|---|
| 분류기 | LinearSVC |
| `C` | `1.0` |
| `class_weight` | `balanced` |
| 단어 특징 가중치 | `1.0` |
| 글자 특징 가중치 | `1.25` |
| 글자 분석기 | `char` |
| 글자 n-gram 범위 | `(2, 2)` |
| 글자 `min_df` | `2` |
| Word Bigram | 사용 안 함 |
| 종별 sample weight | 사용 안 함 |

D1은 과제에서 요구한 A/B/C 비교와 별도로 수행한 추가 개선 실험입니다.

## 실험 및 성능 비교

모든 모델은 동일한 데이터 분할을 사용했습니다. Accuracy와 Macro-F1을 함께 확인했으며, Macro-F1은 클래스별 F1을 동일한 비중으로 평균하므로 타입별 성능 차이를 확인하는 데 활용했습니다.

### A/B/C/D1 전체 결과

<p align="center">
  <img src="assets/model-comparison.png" width="100%" alt="Validation and Test performance comparison">
</p>

| 모델 | Validation Accuracy | Validation Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|---:|
| A. Majority Baseline | 51.19% | 0.1693 | 48.82% | 0.1640 |
| B. Word TF-IDF + LR | 71.43% | 0.6790 | 61.76% | 0.5580 |
| C. Word + Char TF-IDF + LR | 82.74% | 0.8017 | **69.41%** | 0.6247 |
| D1. Word + Char TF-IDF + LinearSVC | **86.90%** | **0.8572** | 67.06% | **0.6248** |

### 추가 하이퍼파라미터 실험

D1의 설정은 Validation에서 한 번에 여러 요소를 바꾸지 않고, 가능한 한 한 가지 요소를 바꾸는 방식으로 비교했습니다.

| 실험 요소 | 후보 | 선택 결과 | Validation Accuracy | Validation Macro-F1 |
|---|---|---|---:|---:|
| 분류기 | Logistic Regression / LinearSVC | LinearSVC | 82.74% | 0.8074 |
| LinearSVC `C` | 0.1, 1, 3, 10, 30, 100 | 1.0 (1~100 동률 중 작은 값) | 82.74% | 0.8074 |
| 글자 n-gram | (2,2), (2,3), (2,4) | (2,2) | 84.52% | 0.8311 |
| 글자 `min_df` | 1, 2, 3, 5 | 2 | 85.71% | 0.8445 |
| 글자 특징 가중치 | 0.5, 0.75, 1.0, 1.25, 1.5 | 1.25 | **86.90%** | **0.8572** |
| 글자 분석기 | `char`, `char_wb` | `char` | 86.90% | 0.8572 |
| Word Bigram | 미사용 / 사용 | 미사용 | 86.90% | 0.8572 |
| 종별 sample weight | α=0, 0.5, 1.0 | α=0 (미적용) | 86.90% | 0.8572 |
| 타입별 가중치 강도 | β=0, 0.5, 1.0 | β=1.0 (`balanced`) | 86.90% | 0.8572 |

일부 설정 변경은 Validation 성능을 높이지 못했으며, Word Bigram이나 종별 sample weight는 기존 설정보다 낮은 점수를 보였습니다. 성능이 개선되지 않은 실험도 결과에 포함해 비교했습니다.

### 결과 해석

- B는 단어 TF-IDF만 사용한 기본 통계 모델입니다.
- C는 글자 특징을 추가하여 B보다 Validation과 Test 성능이 높아졌습니다.
- D1은 Validation 성능이 가장 높았지만 Test Accuracy는 C보다 낮았습니다.
- C와 D1의 Test Macro-F1은 각각 0.6247, 0.6248로 거의 같습니다.

따라서 D1이 모든 평가 기준에서 C보다 우수하다고 결론 내릴 수 없습니다. Validation에서의 점수 향상이 새로운 데이터에 대한 일반화 성능 향상으로 이어지지 않을 수 있음을 확인했습니다.

## 오분류 분석

D1 최종 Test 결과는 170개 중 114개를 맞혔고 56개를 틀렸습니다. Test Accuracy는 67.06%, Macro-F1은 0.6248입니다.

<p align="center">
  <img src="assets/d1-confusion-matrix.png" width="78%" alt="D1 final Test confusion matrix">
</p>

혼동행렬의 행은 실제 타입, 열은 예측 타입입니다.

| 실제 타입 | 불꽃으로 예측 | 물로 예측 | 풀로 예측 | 전기로 예측 | 실제 개수 |
|---|---:|---:|---:|---:|---:|
| 불꽃 | 12 | 16 | 3 | 0 | 31 |
| 물 | 1 | 72 | 7 | 3 | 83 |
| 풀 | 2 | 16 | 16 | 0 | 34 |
| 전기 | 1 | 6 | 1 | 14 | 22 |

### 타입별 Test 성능

| 타입 | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 불꽃 | 0.7500 | 0.3871 | 0.5106 | 31 |
| 물 | 0.6545 | 0.8675 | 0.7461 | 83 |
| 풀 | 0.5926 | 0.4706 | 0.5246 | 34 |
| 전기 | 0.8235 | 0.6364 | 0.7179 | 22 |
| Macro average | 0.7052 | 0.5904 | 0.6248 | 170 |

주요 오분류 패턴은 다음과 같습니다.

| 오류 사례 묶음 | 실제 타입 | 예측 타입 | 사례 수 | 검토할 원인 가설 |
|---|---|---|---:|---|
| Group 156 | 불꽃 | 물 | 2 | 불꽃을 직접 나타내는 단서가 약하거나, 다른 자연 관련 표현과 겹쳤을 가능성 |
| Group 179 | 전기 | 물 | 2 | 전기 관련 표현이 학습 어휘에서 충분히 대표되지 않았을 가능성 |
| Group 182 | 풀 | 물 | 3 | 식물·자연 관련 단어가 다른 타입 설명과 겹쳤을 가능성 |
| Group 218 | 불꽃 | 물 또는 풀 | 3 | 도감 문장에 타입을 직접 구분할 단어가 부족했을 가능성 |
| **합계** |  |  | **10** |  |

위 표는 확인된 오분류 10건을 포켓몬 종 그룹별로 묶어 요약한 것입니다. 가능한 원인은 텍스트를 읽고 검토해야 할 가설이며, 모델 내부의 실제 판단 근거로 단정하지 않습니다. 문장 원문과 개별 예측은 `results/d1_final_test_errors.csv`에서 확인할 수 있습니다. 보고서에 사례를 옮길 때는 이 CSV의 실제 문장, 정답, 예측을 함께 제시하고 원인을 직접 검토해야 합니다.

## 새로운 입력 예측

다음 문장들은 학습·검증·Test에 포함되지 않은 기능 시연용으로 직접 작성한 예시입니다. 예측 결과는 모델 동작을 보여주는 자료이며 Test 점수에 포함하지 않습니다.

| 새 입력 문장 | B 예측 | C 예측 |
|---|---|---|
| 몸속에 불꽃을 모아 두었다가 위급할 때 한꺼번에 방출한다. | 불꽃 | 불꽃 |
| 꼬리 끝에서 꺼지지 않는 작은 불꽃을 피우며 밤길을 밝힌다. | 불꽃 | 불꽃 |
| 등에 자라는 잎은 햇빛을 받으면 더욱 싱싱해지고 향기를 내뿜는다. | 풀 | 풀 |
| 몸속에 물을 저장하는 주머니가 있어 오랜 시간 비가 오지 않아도 버틴다. | 물 | 물 |
| 주변의 온도와 습도에 따라 몸의 무늬와 움직임이 달라진다. | 물 | 물 |

실제 프로젝트에서 다시 확인하려면 `configs/demo_texts.json`의 문장을 사용해 다음 명령을 실행합니다. 예측 결과는 `results/demo_predictions.csv`에 저장됩니다.

```powershell
python -m src.predict --model B --input configs/demo_texts.json
python -m src.predict --model C --input configs/demo_texts.json
```

## 설치 및 실행

### 개발 환경

- Python 3.10 이상 권장
- Windows PowerShell 또는 VS Code 터미널
- 최초 데이터 수집 시 인터넷 연결 필요

### 패키지 설치

프로젝트 최상위 폴더에서 실행합니다.

```powershell
python --version
python -m pip install -r requirements.txt
```

### 전처리 및 어휘 구축

```powershell
python -m src.preprocess
python -m src.build_vocab
```

생성되는 주요 파일:

| 경로 | 설명 |
|---|---|
| `data/processed/train.jsonl` | 학습 데이터 |
| `data/processed/valid.jsonl` | 검증 데이터 |
| `data/processed/test.jsonl` | 최종 평가 데이터 |
| `vocab.json` | Train에서만 구축한 어휘 사전 |
| `results/data_stats.json` | 데이터 통계 |
| `results/vocab_stats.json` | 어휘 및 OOV 통계 |
| `results/tokenization_examples.json` | 문장·토큰·ID 예시 3개 |

### A/B/C 학습 및 평가

```powershell
python -m src.train
```

### D1 추가 실험

D1 관련 모듈 파일이 `src/`에 포함된 프로젝트에서 실행합니다.

```powershell
python -m src.train_d
python -m src.tune_d
python -m src.tune_d_char_range
python -m src.tune_d_char_min_df
python -m src.tune_d_char_weight
python -m src.tune_d_char_analyzer
python -m src.tune_d_word_bigram
python -m src.tune_d_species_weight
python -m src.tune_d_class_weight
```

최종 D1 Test 평가 스크립트가 `src/evaluate_d1_test.py`에 포함되어 있고, 선택한 모델 파일이 존재할 때 실행합니다.

```powershell
python -m src.evaluate_d1_test
```

**주의:** Test는 최종 평가 전용입니다. Test 결과를 확인한 다음 모델이나 하이퍼파라미터를 변경하지 않습니다. 추가 실험은 Train/Validation으로 진행합니다.

## 프로젝트 구조

```text
PokemonNLP/
├── assets/
│   ├── pokemonnlp-banner.png
│   ├── data-split.png
│   ├── nlp-pipeline.png
│   ├── model-comparison.png
│   └── d1-confusion-matrix.png
├── configs/
│   ├── config.json
│   └── demo_texts.json
├── data/
│   ├── raw/                  # 원본 CSV (GitHub 업로드 제외)
│   └── processed/            # 전처리 데이터 (프로젝트 정책에 따라 업로드 제외)
├── models/                   # 학습 모델 (대용량 파일 업로드 제외)
├── results/
│   ├── data_stats.json
│   ├── vocab_stats.json
│   ├── tokenization_examples.json
│   ├── model_comparison.csv
│   ├── d1_final_test_predictions.csv
│   ├── d1_final_test_errors.csv
│   └── d1_final_test_summary.json
├── src/
│   ├── preprocess.py
│   ├── build_vocab.py
│   ├── tokenization.py
│   ├── train.py
│   ├── predict.py
│   ├── train_d.py
│   ├── tune_d.py
│   ├── tune_d_char_range.py
│   ├── tune_d_char_min_df.py
│   ├── tune_d_char_weight.py
│   ├── tune_d_char_analyzer.py
│   ├── tune_d_word_bigram.py
│   ├── tune_d_species_weight.py
│   ├── tune_d_class_weight.py
│   └── evaluate_d1_test.py
├── vocab.json
├── requirements.txt
├── changes.md
└── README.md
```

## 한계 및 개선 방향

1. **타입별 데이터 수 차이:** Test에서 물 타입은 83개인 반면 전기 타입은 22개입니다. Accuracy만으로 전체 성능을 판단하기 어렵기 때문에 Macro-F1과 타입별 Recall을 함께 확인했습니다.
2. **OOV 비율:** Validation OOV 비율이 54.33%로 높습니다. 공백 토큰화와 최소 빈도 기준 때문에 학습에서 보지 못한 단어가 `<UNK>`로 처리되는 한계가 있습니다.
3. **한국어 형태 변화:** 조사와 어미가 붙은 단어를 서로 다른 토큰으로 처리합니다. 형태소 분석기 등을 비교하면 개선 가능성이 있습니다.
4. **문맥 이해의 한계:** TF-IDF는 단어 및 글자 조각의 통계적 중요도를 활용하므로 문장 전체의 의미와 문맥을 깊게 이해하지는 못합니다.
5. **Validation 과적합 가능성:** 여러 하이퍼파라미터를 Validation 기준으로 반복 선택했기 때문에 Validation 성능이 Test에서 그대로 재현되지 않을 수 있습니다.
6. **일반화 범위:** 포켓몬 종 단위로 분할했지만 데이터 규모가 제한적이므로 다른 설명 스타일이나 추가 타입으로 일반화하려면 데이터 확장이 필요합니다.

## GitHub 업로드 및 재현성

GitHub에는 코드, `requirements.txt`, 설정 및 난수 시드, `vocab.json`, 결과 요약, `changes.md`, README와 시각 자료를 포함합니다. 원본 CSV 전체, 가상환경, 캐시 및 대용량 모델 파일은 업로드하지 않는 것을 권장합니다. 모델 파일을 제외하는 경우 README의 재학습 방법을 함께 제공합니다.

`changes.md`에는 실제로 수행한 직접 구현·수정 사항, 변경 이유, 참고한 외부 코드, AI 도구를 사용한 부분과 본인이 검토한 부분, 팀원별 역할을 기록합니다. 체크박스와 역할은 실제 작업 내용에 맞게 작성해야 합니다.

## 참고 자료

- [PokéAPI CSV 데이터](https://github.com/PokeAPI/pokeapi/tree/de6760be38b60a3024f1d9054330ff265f0dc619/data/v2/csv)
- [scikit-learn 공식 문서](https://scikit-learn.org/stable/)
- [scikit-learn TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [scikit-learn LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [scikit-learn LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)
- [joblib 공식 문서](https://joblib.readthedocs.io/)
