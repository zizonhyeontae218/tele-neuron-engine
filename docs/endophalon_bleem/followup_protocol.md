# Bleem A/B 통합과 연산 영역 확장 실험

## 한 물리계의 A/B 통합

A와 B는 동일한 입력 인코더와 하나의 물리 상태를 사용한다. A의 네 연산은 B의 기존 8개 연산에 포함된다. A/B가 교차하는 스트림에서 기억 연산의 기준은 바로 앞의 전역 이벤트다. 물리에는 현재 연산의 opcode와 두 입력 비트를 주입한다. Bleem 판독기는 연속 16-zone 관측의 차이로 출력한다. 3A/B의 개별 실행과 판독기는 기존 모델에서 보존한다.

원래 3B 물리의 Bleem과 처음부터 학습한 물리의 Bleem을 검증에서 비교한다. 독립 A/B 프로그램과 혼합 A/B 프로그램을 모두 평가한 뒤 한 모델을 고른다. 기존 저장 A/B와 동일한 독립 입력 스트림을 사용해 레벨별 전체 정확도 하락 3%p 이내를 우선한다. 이 조건을 충족한 모델 중 혼합 A/B 정확도로 선택한다. 공통 물리 자원은 144노드, 2 substeps, 16 zones, gap16, delay12, warmup32, pulse4다.

## 16개 연산과 최대 432노드

선택된 통합 물리계의 좌표를 확대해 144노드와 432노드를 비교한다. 기존 격자 간격을 유지하며 격자를 6×6×4에서 9×8×6으로 확대한다. 노드 수 이외에 전체 공간의 크기와 자극·관측 위치가 함께 달라진다. 두 비교군 모두 기존 6채널과 네 번째 opcode bit용 자극점 한 개를 사용한다. 연산은 기존 8개와 NAND, NOR, XNOR, implication, copy-a, b의 1/2 lag recall, a xor 이전 b를 합한 16개다. 시간과 관측 개수는 통합 단계와 같다.

각 크기에서 같은 구조의 Bleem MLP를 학습한다. 두 optimizer 시드와 각각 100 epochs를 고정하고, 모델마다 표준화와 가중치는 train만 사용한다. 검증에서 A/B 전체 3%p 보존 기준을 우선하고, 신규 8개 연산의 pooled 정확도로 크기와 체크포인트를 고른다. 시험 보고서에는 두 크기의 A/B, 혼합, 확장 전체와 신규 연산별 정확도를 함께 기록한다. 확대된 물리는 검증으로 재튜닝하지 않는다.

## 재현과 기록

설정과 ID 범위는 [followup.json](../../configs/endophalon_bleem/followup.json)에 있다. 기존 판독기 파일을 체크섬으로 연결하고, 최종 시험 시작 전에 선택을 저장한다. 검증 스트림에서 저장 모델을 재로드하고, 스트림 중간에서 복원한 실행과 연속 실행의 출력·최종 상태가 일치하는지 검사한다. 판정 미달도 실측값과 함께 남긴다.

GitHub Actions의 `Endophalon Bleem follow-up`은 `endophalon3`의 이 실험 관련 변경으로 시작한다. Actions 요약에 주요 결과를 기록하고 `endophalon-bleem-followup` artifact에 로그·검증 선택·모델·시험 관측·연산별 점수를 저장한다.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=outputs/bleem-followup-reproduction
python scripts/evaluate_endophalon_bleem_followup.py unify --output "$out"
python scripts/evaluate_endophalon_bleem_followup.py expand --output "$out"
```
