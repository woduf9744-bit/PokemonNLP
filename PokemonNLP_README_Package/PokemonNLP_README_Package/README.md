<p align="center">
  <img src="assets/pokemonnlp-banner.png" width="100%" alt="PokemonNLP retro pixel banner">
</p>

<p align="center">
  <b>Korean Pokédex Text Classification</b><br>
  한국어 포켓몬 도감 설명을 이용한 NLP 타입 분류 프로젝트
</p>

<p align="center">
  🔥 불꽃 &nbsp; · &nbsp; 💧 물 &nbsp; · &nbsp; 🌿 풀 &nbsp; · &nbsp; ⚡ 전기
</p>

---

## 프로젝트 소개

포켓몬의 **한국어 도감 설명**을 입력받아 해당 포켓몬의 타입을 **불꽃·물·풀·전기** 중 하나로 분류하는 자연어처리(NLP) 프로젝트입니다.

데이터 수집과 전처리부터 Train 데이터만을 이용한 어휘 구축, TF-IDF 특징 추출, 모델 학습·평가, 하이퍼파라미터 비교, 새로운 문장 예측까지 구현했습니다.

| 항목 | 내용 |
|---|---|
| 문제 유형 | 한국어 문장 단일 레이블 분류 |
| 입력 | 한국어 포켓몬 도감 설명 |
| 출력 | 불꽃 / 물 / 풀 / 전기 |
| 데이터 출처 | PokéAPI 공개 CSV |
| 분할 단위 | 포켓몬 종(`group_id`) |
| 난수 시드 | `42` |
| 평가 지표 | Accuracy, Macro-F1, 클래스별 Precision·Recall·F1 |

## 전체 처리 흐름

<p align="center">
  <img src="assets/nlp-pipeline.png" width="100%" alt="PokemonNLP NLP pipeline">
</p>

입력 문장을 공백 기준으로 토큰화한 후, Train에서 만든 어휘와 TF-IDF 특징을 이용해 분류합니다. Validation은 설정 선택에 사용하고, Test는 설정을 확정한 뒤 최종 평가에만 사용합니다.

## 1. 데이터 출처 및 전처리

데이터는 [PokéAPI 공개 CSV의 고정 revision](https://github.com/PokeAPI/pokeapi/tree/de6760be38b60a3024f1d9054330ff265f0dc619/data/v2/csv)에서 수집했습니다.

- 사용 revision: `de6760be38b60a3024f1d9054330ff265f0dc619`
- `pokemon.csv`와 `pokemon_types.csv`를 연결해 기본 형태와 모든 폼의 타입이 동일한 종을 선별했습니다.
- `languages.csv`에서 한국어 식별자 `ko`를 확인하고 `pokemon_species_flavor_text.csv`에서 한국어 도감 설명을 추출했습니다.
- 줄바꿈과 공백을 정리하고 빈 설명을 제거했습니다.
- 같은 포켓몬 종 안에서 반복되는 설명을 제거했습니다.
- 서로 다른 종이 공유하는 설명은 데이터 누출 가능성을 방지하기 위해 제외했습니다.
- 네 가지 대상 타입 중 단일 타입에 해당하는 종을 분류 대상으로 사용했습니다.

### 전처리 결과

| 항목 | 개수 |
|---|---:|
| 정리 전 한국어 행 | 1,465 |
| 빈 설명 | 0 |
| 동일 종 내부 중복 설명 | 361 |
| 서로 다른 종이 공유해 제외한 문구 | 0 |
| 최종 포켓몬 종 | 172 |
| 최종 도감 설명 | 1,104 |

### Train / Validation / Test 분할

타입별 **포켓몬 종 수**를 기준으로 약 70% / 15% / 15%로 분할했습니다. 같은 종에 속한 모든 설명은 반드시 하나의 분할에만 포함되도록 했습니다.

<p align="center">
  <img src="assets/data-split.png" width="100%" alt="PokemonNLP species-disjoint data split">
</p>

| 분할 | 포켓몬 종 | 설명 수 | 사용 목적 |
|---|---:|---:|---|
| Train | 120 | 766 | 모델 학습, 어휘 및 IDF 구축 |
| Validation | 26 | 168 | 하이퍼파라미터 및 설정 선택 |
| Test | 26 | 170 | 최종 평가 |
| **합계** | **172** | **1,104** | |

타입별 도감 설명 수:

| 타입 | Train | Validation | Test |
|---|---:|---:|---:|
| 불꽃 | 110 | 23 | 31 |
| 물 | 347 | 86 | 83 |
| 풀 | 169 | 26 | 34 |
| 전기 | 140 | 33 | 22 |
| **합계** | **766** | **168** | **170** |

Train·Validation·Test 사이의 포켓몬 종 중복은 없도록 구성했습니다.

## 2. 어휘 구축 및 토큰화

어휘 사전은 **Train 데이터만 사용**해 구축했습니다. Validation과 Test 문장은 어휘 생성에 사용하지 않았습니다.

| 설정 | 값 |
|---|---|
| 토큰화 | 공백 기준 분리(`whitespace`) |
| 최소 빈도 | `min_freq = 2` |
| 최대 어휘 크기 | 제한 없음 |
| `<PAD>` | ID `0` |
| `<UNK>` | ID `1` |
| 어휘 구축 데이터 | Train only |

### 어휘 통계

| 항목 | 결과 |
|---|---:|
| Train 문장 수 | 766 |
| Train 전체 토큰 수 | 8,837 |
| Train 고유 토큰 수 | 4,329 |
| 어휘 크기(특수 토큰 포함) | 1,497 |
| 일반 어휘 크기(특수 토큰 제외) | 1,495 |
| Validation 토큰 수 | 1,929 |
| Validation 미등록 토큰 수 | 1,048 |
| Validation OOV 비율 | **54.33%** |

OOV 비율은 `1,048 / 1,929 × 100`으로 계산했습니다. 어휘에 없는 토큰은 `<UNK>` ID로 변환합니다.

### 문장 → 토큰 → ID 예시

`python -m src.build_vocab` 실행 시 실제 Train 문장 3개에 대한 문장·토큰·ID 예시가 [`results/tokenization_examples.json`](results/tokenization_examples.json)에 생성됩니다. 이 파일을 저장소의 `results/` 폴더에 함께 올리면 실제 어휘 ID를 확인할 수 있습니다. README에 표시되는 ID는 반드시 해당 JSON과 `vocab.json`의 값으로 확인해야 합니다.

> 공백 기준 토큰화는 형태소 분석을 하지 않으므로 조사나 어미가 붙은 단어를 서로 다른 토큰으로 처리할 수 있습니다. 이로 인해 Validation OOV 비율이 높아질 수 있다는 점을 한계로 기록했습니다.

TF-IDF를 사용하는 모든 모델은 단어 어휘와 IDF를 Train에만 적합했습니다. 글자 특징의 IDF 역시 Train 데이터만 사용했습니다.

## 3. 모델 구성

### A. 최빈 타입 기준선

Train에서 가장 자주 등장한 타입을 모든 입력에 예측하는 단순 기준선입니다. 현재 Train의 최빈 타입은 물입니다.

### B. 단어 TF-IDF + Logistic Regression

공백 단위 단어 TF-IDF 특징을 추출해 Logistic Regression으로 분류합니다.

### C. 단어 + 글자 TF-IDF + Logistic Regression

B의 단어 특징에 글자 단위 n-gram TF-IDF 특징을 추가한 모델입니다. 기본 비교에서는 글자 2~3-gram을 사용했습니다. B와 비교해 글자 특징 추가 효과를 확인합니다.

### D1. 추가 개선 실험: LinearSVC

A/B/C 필수 비교 후 별도로 수행한 추가 실험입니다. Validation Macro-F1을 기준으로 설정을 선택했습니다.

| 설정 항목 | 최종 선택 |
|---|---|
| 분류기 | `LinearSVC` |
| `C` | `1.0` |
| `class_weight` | `balanced` |
| 단어 특징 가중치 | `1.0` |
| 글자 특징 가중치 | `1.25` |
| 글자 분석기 | `char` |
| 글자 n-gram | `(2, 2)` |
| 글자 `min_df` | `2` |
| Word Bigram | 사용하지 않음 |
| 포켓몬 종별 sample weight | 적용하지 않음 |

D1은 과제에서 요구하는 A/B/C 비교를 대체하지 않고 추가 개선 실험으로 구분했습니다.

## 4. 비교 실험 및 성능

모델과 하이퍼파라미터는 Validation 성능을 기준으로 선택했습니다. Test 결과를 확인한 뒤 설정을 다시 변경하지 않았습니다.

### A/B/C 필수 비교와 D1 추가 모델

| 모델 | Validation Accuracy | Validation Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|---:|
| A. 최빈 타입 | 51.19% | 0.1693 | 48.82% | 0.1640 |
| B. 단어 TF-IDF + Logistic Regression | 71.43% | 0.6790 | 61.76% | 0.5580 |
| C. 단어 + 글자 TF-IDF + Logistic Regression | 82.74% | 0.8017 | **69.41%** | 0.6247 |
| D1. 단어 + 글자 TF-IDF + LinearSVC | **86.90%** | **0.8572** | 67.06% | **0.6248** |

<p align="center">
  <img src="assets/model-comparison.png" width="100%" alt="Validation and test model comparison">
</p>

### D 모델의 Validation 하이퍼파라미터 실험

각 실험은 변경 요인을 한 번에 하나씩 비교하고, 나머지 설정은 고정했습니다. 아래 결과는 Validation 기준입니다.

| 실험 요소 | 비교 후보 | 선택 결과 | Validation Accuracy | Validation Macro-F1 |
|---|---|---|---:|---:|
| 분류기 | Logistic Regression / LinearSVC | LinearSVC | 82.74% | 0.8074 |
| LinearSVC `C` | 0.1, 1, 3, 10, 30, 100 | 1.0 (1~100 동률 중 작은 값) | 82.74% | 0.8074 |
| 글자 n-gram | 2~2, 2~3, 2~4 | 2~2 | 84.52% | 0.8311 |
| 글자 `min_df` | 1, 2, 3, 5 | 2 | 85.71% | 0.8445 |
| 글자 특징 가중치 | 0.5, 0.75, 1.0, 1.25, 1.5 | 1.25 | **86.90%** | **0.8572** |
| 글자 분석기 | `char`, `char_wb` | `char` | 86.90% | 0.8572 |
| Word Bigram | 미사용 / 사용 | 미사용 | 86.90% | 0.8572 |
| 종별 sample weight 강도 | α = 0, 0.5, 1.0 | α = 0 (미적용) | 86.90% | 0.8572 |
| 타입별 class weight 강도 | β = 0, 0.5, 1.0 | β = 1.0 (`balanced`) | 86.90% | 0.8572 |

Word Bigram 추가와 종별 가중치는 성능을 낮췄으므로 최종 모델에 적용하지 않았습니다. 모든 실험이 성능 향상으로 이어진 것은 아니며, 선택하지 않은 설정도 기록했습니다.

## 5. 최종 Test 결과 및 오분류 분석

D1의 설정은 Validation으로 확정한 뒤 Test 170개를 한 번 평가했습니다. 최종 결과는 다음과 같습니다.

| 모델 | 정답 수 | 오답 수 | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|---:|
| A. 최빈 타입 | 83 / 170 | 87 | 48.82% | 0.1640 |
| B. 단어 TF-IDF | 105 / 170 | 65 | 61.76% | 0.5580 |
| C. 단어 + 글자 TF-IDF | **118 / 170** | **52** | **69.41%** | 0.6247 |
| D1. LinearSVC | 114 / 170 | 56 | 67.06% | **0.6248** |

D1은 Validation Macro-F1이 가장 높았지만 Test Accuracy는 C보다 낮았습니다. Test Macro-F1은 C와 거의 같은 수준이며, 두 값의 차이는 약 0.0001입니다. 따라서 D1이 Test 일반화 성능을 뚜렷하게 개선했다고 단정하지 않았습니다.

### D1 클래스별 Test 성능

| 실제 타입 | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 불꽃 | 0.7500 | 0.3871 | 0.5106 | 31 |
| 물 | 0.6545 | 0.8675 | 0.7461 | 83 |
| 풀 | 0.5926 | 0.4706 | 0.5246 | 34 |
| 전기 | 0.8235 | 0.6364 | 0.7179 | 22 |
| Macro average | 0.7052 | 0.5904 | 0.6248 | 170 |

### D1 혼동행렬

<p align="center">
  <img src="assets/d1-confusion-matrix.png" width="75%" alt="D1 final test confusion matrix">
</p>

행은 실제 타입, 열은 모델 예측 타입이며 순서는 불꽃·물·풀·전기입니다.

### 오분류 패턴

혼동행렬에서 확인되는 10가지 비정답 방향별 빈도는 다음과 같습니다. 이는 문장별 10개 사례 분석과는 다른 **타입 간 오분류 빈도 요약**입니다.

| 실제 타입 | 예측 타입 | 오분류 수 |
|---|---|---:|
| 불꽃 | 물 | 16 |
| 불꽃 | 풀 | 3 |
| 물 | 불꽃 | 1 |
| 물 | 풀 | 7 |
| 물 | 전기 | 3 |
| 풀 | 불꽃 | 2 |
| 풀 | 물 | 16 |
| 전기 | 불꽃 | 1 |
| 전기 | 물 | 6 |
| 전기 | 풀 | 1 |

물 타입은 실제 정답 83개 중 72개를 맞혀 Recall이 86.75%로 높았습니다. 반면 불꽃은 31개 중 12개, 풀은 34개 중 16개만 맞혔습니다. 특히 불꽃과 풀을 물로 예측한 사례가 각각 16개로 나타났습니다. 혼동행렬만으로 개별 문장의 원인을 단정할 수는 없으며, 실제 오답 문장을 확인해 가능한 원인을 별도로 검토해야 합니다.

실제 오답 전체와 정답·예측은 [`results/d1_final_test_errors.csv`](results/d1_final_test_errors.csv)에 저장됩니다. 과제 제출 전에는 이 파일에서 **대표 10개 문장을 직접 선택**해 원문, 정답 타입, 예측 타입, 문장별 가능한 원인을 표로 정리해야 합니다. 원문이 확인되지 않은 상태에서 오류 원인을 임의로 작성하지 않았습니다.

## 6. 직접 작성한 새 입력 5개 예측

아래 5개 문장은 기능 시연을 위해 직접 작성한 입력입니다. Test 평가에는 포함하지 않았습니다. B와 C 모델의 실행 결과는 다음과 같습니다.

| 번호 | 직접 작성한 문장 | B 예측 | C 예측 |
|---:|---|---|---|
| 1 | 몸속에 불꽃을 모아 두었다가 위급할 때 한꺼번에 방출한다. | 불꽃 | 불꽃 |
| 2 | 꼬리 끝에서 꺼지지 않는 작은 불꽃을 피우며 밤길을 밝힌다. | 불꽃 | 불꽃 |
| 3 | 등에 자라는 잎은 햇빛을 받으면 더욱 싱싱해지고 향기를 내뿜는다. | 풀 | 풀 |
| 4 | 몸속에 물을 저장하는 주머니가 있어 오랜 시간 비가 오지 않아도 버틴다. | 물 | 물 |
| 5 | 주변의 온도와 습도에 따라 몸의 무늬와 움직임이 달라진다. | 물 | 물 |

첫 번째 문장은 조사 표현을 `불꽃를`에서 `불꽃을`로 수정한 뒤 다시 예측한 결과를 사용했습니다. 이 사례는 공백 단위 토큰화에서 조사 결합 형태가 다른 토큰으로 처리될 수 있음을 보여줍니다.

실제 실행 명령:

```powershell
python -m src.predict --model B --input configs/demo_texts.json
python -m src.predict --model C --input configs/demo_texts.json
```

## 7. 한계 및 개선 방향

1. **높은 OOV 비율:** 공백 기준 토큰화는 조사·어미가 결합된 단어를 별도 토큰으로 처리해 Validation OOV 비율이 54.33%로 높게 나타났습니다.
2. **타입별 성능 차이:** 물 타입 Recall은 높지만 불꽃과 풀 타입 Recall은 상대적으로 낮았습니다.
3. **문맥 이해의 한계:** TF-IDF는 단어와 문자 조각의 출현 빈도에 기반하므로 문장 전체의 의미 관계를 직접 이해하지 못합니다.
4. **데이터 규모:** 총 172종, 1,104개 설명으로 데이터가 제한적이며 새로운 종의 설명에 대한 일반화 성능을 더 확인할 필요가 있습니다.
5. **Validation 선택 편향 가능성:** 여러 설정을 Validation으로 선택했으므로 Validation 점수가 새로운 데이터에서 그대로 재현된다고 보장할 수 없습니다.

## 8. 설치 및 실행

### 환경

- Python 3.10 이상
- Windows PowerShell 또는 VS Code 터미널
- 최초 데이터 수집 시 인터넷 연결 필요

### 패키지 설치

프로젝트 최상위 폴더에서 실행합니다.

```powershell
python --version
python -m pip install -r requirements.txt
```

### 데이터 전처리 및 어휘 구축

```powershell
python -m src.preprocess
python -m src.build_vocab
```

### A/B/C 학습 및 평가

```powershell
python -m src.train
```

### D1 추가 실험

아래 실험 코드는 기존 Train/Validation 분할에서 설정을 비교합니다. Test는 실험 설정 선택에 사용하지 않습니다.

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

최종 Test 평가를 재현할 때는 이미 확정된 D1 모델을 불러와 평가하는 절차를 사용합니다. 설정 선택을 위해 Test를 반복 조회하지 않습니다.

### 새 문장 예측

```powershell
python -m src.predict --model C --input configs/demo_texts.json
```

문장 한 개를 직접 넣을 수도 있습니다.

```powershell
python -m src.predict --model C --text "몸속에 전기를 모아 두었다가 방출한다."
```

## 9. 프로젝트 구조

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
│   ├── raw/                  # 원본 CSV: GitHub 업로드 제외
│   └── processed/            # 원본 문장 데이터: GitHub 업로드 제외
├── models/                   # 재학습 또는 다운로드 방법 안내
├── results/
│   ├── data_stats.json
│   ├── vocab_stats.json
│   ├── tokenization_examples.json
│   ├── model_comparison.csv
│   ├── d1_final_test_report.json
│   └── d1_final_test_errors.csv
├── src/
│   ├── preprocess.py
│   ├── build_vocab.py
│   ├── tokenization.py
│   ├── train.py
│   ├── predict.py
│   ├── train_d.py
│   └── tune_d_*.py
├── vocab.json
├── requirements.txt
├── changes.md
└── README.md
```

## 10. 재현성 및 GitHub 업로드 안내

GitHub에는 다음 자료를 포함합니다.

- 전처리·어휘 구축·학습·평가·예측 코드
- `requirements.txt`, 설정 파일, 난수 시드
- `README.md`, `changes.md`, `vocab.json`
- 실험 비교표, 평가 요약, 토큰화 예시
- 직접 작성한 새 입력 5개와 예측 결과
- 대표 오답 10개의 문장·정답·예측·검토한 원인

원본 데이터 전체, 대용량 가공 데이터, 가상환경, 패키지 캐시 및 불필요하게 큰 모델 파일은 업로드하지 않습니다. 모델 바이너리를 올리지 않는 경우 재학습 방법을 README에 안내합니다.

`changes.md`에는 실제로 직접 구현하거나 수정한 부분, 변경 이유, 참고한 외부 코드, AI 도구 사용 내역과 본인이 검토·수정한 내용, 팀원별 역할을 사실에 맞게 작성해야 합니다.

## 참고 자료

- [PokéAPI 공개 CSV — 고정 revision](https://github.com/PokeAPI/pokeapi/tree/de6760be38b60a3024f1d9054330ff265f0dc619/data/v2/csv)
- [scikit-learn 공식 문서](https://scikit-learn.org/stable/)
- [joblib 공식 문서](https://joblib.readthedocs.io/)

---

<p align="center">
  PokemonNLP · Korean Pokédex Text Classification
</p>
