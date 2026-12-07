# 통합 Endophalon 5 · 4비트 직렬 산술 실험 결과

세 후보 모두 검증 단계에서 A/B 보존 기준에 미달했다. 두 정확도 중 더 큰 하락 폭이 가장 작았던 `base48`을 시험 전에 선택했다. 시험에서도 A 하락 3.44%p, B 하락 4.48%p로 보존 기준을 넘었고 덧셈·뺄셈도 목표에 미달했다. 판정은 **실험용 프로토타입**이다. [GitHub Actions 실행](https://github.com/zizonhyeontae218/tele-neuron-engine/actions/runs/47739299045)

모델당 18,682개 학습 관측으로 2시드 × 100 epochs를 학습했고, 매 epoch 검증 점수를 기록했다. 모든 후보가 432노드·공유 상태·동일 입력 자극 프로토콜을 사용한다. 5번째 opcode 비트와 시작 펄스를 추가했고, 현재 관측과 직전 차분에서 결과 비트 및 자리올림·빌림을 판독한다. 자리올림·빌림 판독 출력은 물리 입력으로 돌아가지 않는다. Actions에서 32·48구역의 공용 물리 관측과 학습 작업은 3분 12초, 연결형은 2분 22초, 시험 작업은 2분 42초였다. 두 학습 작업은 별도 러너에서 병렬로 실행했다.

## 같은 시험 입력에서 비교

| 구성 | 덧셈 단어 | 뺄셈 단어 | 혼합 내 논리 | 기존 16연산 | A | B | 보존 | 산술 99% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 원본 Bleep2 | — | — | — | 98.80% | 99.90% | 99.43% | 기준 | — |
| base32 | 83.00% | 77.31% | 93.73% | 93.59% | 93.33% | 91.46% | 미달 | 미달 |
| base48 | 79.25% | 80.49% | 96.00% | 95.18% | 96.46% | 94.95% | 미달 | 미달 |
| modular48 | 80.12% | 76.16% | 94.13% | 94.30% | 93.75% | 91.72% | 미달 | 미달 |

정확한 단어는 결과 네 비트와 최종 carry 또는 borrow가 모두 맞은 경우다. 기존 논리 A/B 보존은 원본 Bleep2 대비 각 3%p 이내를 적용했다. 검증·시험의 연산별 정답률과 표본 수는 [실측 데이터](serial_metrics.json)에 있다.

## 관측 구역과 모듈 비교

| 짝비교 | 연산 | 정확한 단어 변화 | 스트림 부트스트랩 95% 구간 |
| --- | --- | --- | --- |
| base48_minus_base32 | add | -3.75%p | -5.47%p~-2.17%p |
| base48_minus_base32 | sub | +3.18%p | +0.86%p~+5.74%p |
| modular48_minus_base48 | add | +0.86%p | -1.44%p~+3.29%p |
| modular48_minus_base48 | sub | -4.34%p | -6.63%p~-2.05%p |

base32와 base48은 같은 물리 궤적에서 관측 차원과 이에 맞춘 판독기 폭을 비교했다. modular48은 관측 배치와 물리 결합을 함께 바꿨다. 구간은 이번 고정 학습 시드·피연산자 시험 집합에 조건부다.

## 긴 carry·borrow와 입력 개입

| 구성 | 연산 | 채점 단어 | 결과 비트 | 최종 플래그 | 3자리 전파 단어 |
| --- | --- | --- | --- | --- | --- |
| base32 | add | 694 | 96.00% | 88.62% | 0.00% (n=70) |
| base32 | sub | 692 | 94.40% | 91.76% | 0.00% (n=73) |
| base48 | add | 694 | 94.56% | 88.90% | 1.43% (n=70) |
| base48 | sub | 692 | 95.38% | 90.17% | 0.00% (n=73) |
| modular48 | add | 694 | 95.06% | 88.90% | 2.86% (n=70) |
| modular48 | sub | 692 | 94.26% | 90.17% | 1.37% (n=73) |

| 구성 | 두 피연산자 쌍 | 두 경우 모두 마지막 비트·플래그 정답 |
| --- | --- | --- |
| base32 | add_0 [[14, 1], [15, 1]] | 0.00% |
| base32 | add_1 [[6, 1], [7, 1]] | 0.00% |
| base32 | sub_0 [[0, 0], [0, 1]] | 0.00% |
| base32 | sub_1 [[8, 0], [8, 1]] | 0.00% |
| base48 | add_0 [[14, 1], [15, 1]] | 0.00% |
| base48 | add_1 [[6, 1], [7, 1]] | 0.00% |
| base48 | sub_0 [[0, 0], [0, 1]] | 0.00% |
| base48 | sub_1 [[8, 0], [8, 1]] | 0.00% |
| modular48 | add_0 [[14, 1], [15, 1]] | 0.00% |
| modular48 | add_1 [[6, 1], [7, 1]] | 0.00% |
| modular48 | sub_0 [[0, 0], [0, 1]] | 4.17% |
| modular48 | sub_1 [[8, 0], [8, 1]] | 0.00% |

개입 비교는 각 쌍에서 첫 자리 입력만 바꾸고 마지막 자리의 현재 입력 및 소음 스트림을 고정한 24개 문맥의 결과다.

## 저장 및 재현

저장 체크포인트를 불러와 연속/재개 실행의 물리 상태와 예측을 확인했다. Actions의 검증 전체 기록으로 선택을 다시 계산했고 저장 시험 관측으로 모든 점수를 복원했다. [실측 데이터와 체크섬](serial_metrics.json) · [사전 프로토콜](serial_protocol.md)

- [base32 체크포인트](../../models/endophalon5/serial/base32.json)
- [base48 체크포인트](../../models/endophalon5/serial/base48.json)
- [modular48 체크포인트](../../models/endophalon5/serial/modular48.json)

```bash
python -m tele_neuron.endophalon5 --model models/endophalon5/serial/base48.json --program commands.txt
```

프로그램은 `A xor 1 0`, `ADD 7 1`, `SUB 8 1`처럼 한 줄에 한 명령을 받는다. 산술 출력의 `low`는 하위 네 비트의 수치이고 `flag`는 덧셈 carry 또는 뺄셈 borrow다. 실험 체크포인트는 `7+1`과 `8−1` 같은 연속 전파에서 틀릴 수 있다.

Actions와 같은 Python 3.12 환경에서 학습과 시험을 다시 실행한다. 모델별 체크포인트는 `runs` 아래에, 시험 점수와 재채점용 관측은 `comparison` 아래에 저장된다.

```bash
python -m pip install -e . -r requirements.txt numpy==2.3.5
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run_dir=$(mktemp -d)
python scripts/train_endophalon5.py train --profile woven_bridge --output "$run_dir/runs/woven_bridge"
python scripts/train_endophalon5.py train --profile modular --output "$run_dir/runs/modular"
python scripts/train_endophalon5.py test --runs "$run_dir/runs" --output "$run_dir/comparison"
```
