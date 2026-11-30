# README 최종 제출 전 마무리 체크

현재 README와 이미지 자료는 확인된 프로젝트 수치로 작성했습니다. 아래 항목은 현재 공유된 파일에서 실제 값을 확인할 수 없거나, 과제 요구상 개별 검토가 필요한 부분입니다.

## 반드시 프로젝트 폴더에서 확인할 것

1. `results/tokenization_examples.json`을 GitHub 저장소에도 올린다. 이 파일에 생성된 실제 문장 3개, 토큰, 토큰 ID가 들어 있는지 확인한다. README의 어휘 예시 링크가 작동하는지도 확인한다.
2. `results/d1_final_test_errors.csv`를 열어 오답 원문을 확인한다. 대표 10개를 선정해 실제 문장, 정답 타입, 예측 타입, 사람이 검토한 가능한 원인을 README에 추가한다. 현재 README의 오분류 표는 혼동행렬에서 계산한 타입 간 빈도 요약이며, 이 10개 사례를 대체하지 않는다.
3. `configs/demo_texts.json`의 다섯 문장이 README 표와 일치하는지 확인하고, 예측 출력도 다시 대조한다.
4. `changes.md`에 실제 본인 작업, AI 도움을 받은 부분, 직접 검토·수정한 부분, 역할을 기록한다.
5. README의 설치·실행 명령이 저장소에 실제로 들어 있는 파일명과 일치하는지 최종 확인한다.

## 포함된 이미지

- `assets/pokemonnlp-banner.png`: 레트로 픽셀 배너
- `assets/data-split.png`: Train / Validation / Test 분할 도식
- `assets/nlp-pipeline.png`: NLP 처리 흐름도
- `assets/model-comparison.png`: Validation / Test 성능 비교 그래프
- `assets/d1-confusion-matrix.png`: D1 최종 Test 혼동행렬

이미지는 README의 상대 경로로 연결되어 있으므로 `assets/` 폴더 구조를 그대로 유지해야 한다.
