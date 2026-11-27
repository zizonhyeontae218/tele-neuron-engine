# Tele-Neuron Engine

[English README](README.md)

Tele-Neuron Engine은 AI 연산의 민주화라는 목표에서 출발한 개인 연구 프로젝트입니다. Python과 NumPy로 단일 PC에서 물리계를 시뮬레이션하고, 그 상태 변화로 작은 논리 연산과 입력 기억이 가능한지 실험합니다.

## 작업 과정

1. **입자 시뮬레이터.** 입력 비트를 3차원 공간의 입자에 가하는 힘으로 바꿉니다. 정해진 스텝 동안 입자를 움직이고 충돌시킨 뒤, 판독 영역의 입자 수로 출력 비트를 정합니다. 시드를 탐색해 첫 XOR 모델을 찾았습니다.
2. **판독기와 물리 파라미터 학습.** 고정된 물리계에 선형 판독기를 학습시킨 뒤, 물리 프리셋을 골라 쓰거나 적은 판독 특성으로도 풀 수 있는 물리 파라미터를 탐색했습니다.
3. **상태를 유지한 채 연산.** 물리계를 초기화하지 않고 입력 펄스를 이어 넣었습니다. 충돌을 비선형 스프링으로 바꾸고 이전 입력 회상, 불규칙 입력 간격, 연산 선택을 실험했습니다.
4. **독립 물리계 연결.** Endophalon 3은 A/B의 예측 비트를 소프트웨어 레지스터로 전달합니다. Endophalon 4는 별도 브랜치에서 물리적 결합과 지연 회상을 실험했습니다.

## 메인 브랜치의 모델

| 모델 | 실험 내용 | 재현 |
| --- | --- | --- |
| [TeleNeuron-001](models/examples/tele_neuron_001.json) | 입자 수를 읽어 2비트 XOR을 푸는 시드 탐색 기준 모델입니다. | [XOR 설정](configs/xor_first_model.json) |
| [Endophalon](models/examples/endophalon) | 물리를 고정하고 선형 판독기를 학습시켜 XOR, 패리티, 전가산기를 풉니다. | [안내](reproduction/endophalon/README.md) |
| [Endophalon Plus](models/examples/endophalon_plus) | 입자 시뮬레이션을 배치로 실행하고, 학습한 게이트로 고정 물리 프리셋을 고릅니다. | [안내](reproduction/endophalon_plus/README.md) |
| [Endophalon Pro](models/examples/endophalon_pro) | 작은 판독기로 논리 연산을 풀 수 있도록 물리 파라미터를 탐색합니다. | [안내](reproduction/endophalon_pro/README.md) |
| [Endophalon 2](models/examples/endophalon2) | 입자 상태를 계속 유지하면서 XOR과 이전 펄스 회상을 처리합니다. | [안내](reproduction/endophalon2/README.md) |
| [Endophalon 2 Pro](models/examples/endophalon2_pro) | 비선형 스프링 리저버에서 규칙적·불규칙적 입력 간격을 비교합니다. | [안내](reproduction/endophalon2_pro/README.md) |
| [Endophalon 2 ProMax8 / ProMax16](models/examples/endophalon2_promax) | 입력 연산 코드에 따라 하나의 판독기가 여러 연산을 처리합니다. 판독 영역은 각각 8개와 16개입니다. | [안내](reproduction/endophalon2_promax/README.md) |
| [Endophalon 3](models/examples/endophalon3_software) | 상태와 시계가 독립적인 A/B를 실제 예측 출력 레지스터로 연결합니다. | [안내](reproduction/endophalon3_software/README.md) |

## 별도 연구 브랜치

| 프로젝트 | 실험 내용 |
| --- | --- |
| [Endophalon 4](https://github.com/zizonhyeontae218/tele-neuron-engine/tree/endophalon3) | A/B 사이의 단방향 물리 결합과 수신 측의 지연 회상을 실험합니다. |
| [Roop](https://github.com/zizonhyeontae218/tele-neuron-engine/tree/Roop) | Reconfigurable Loop 언어 모델입니다. 공유 Transformer를 반복하면서 토큰별 저랭크 보정을 적용하고 Titans 기억을 사용합니다. |
| [DynaMath](https://github.com/zizonhyeontae218/tele-neuron-engine/tree/DynaMath) | 수식 기반 순환 모델로 텍스트와 대화 과제를 실험합니다. |

## 로컬 실행

Python 3.11 이상에서 저장소 루트를 기준으로 실행합니다.

```bash
python -m pip install -e . -r requirements.txt
python -m tele_neuron.experiment --config configs/xor_first_model.json
python scripts/smoke_models.py
```

저장된 XOR 설정으로 네 입력 조합을 재현할 수 있습니다. [기본 설정 폴더](configs)에 AND, OR, XOR 예제가 있고, 버전별 학습과 재현 명령은 [재현 문서](reproduction/README.md)에 있습니다.

| 도구 | 명령 |
| --- | --- |
| 실시간 시뮬레이션 | `python -m tele_neuron.experiment --config configs/xor_tiny.json --display --bits 01` |
| Config Lab | `python -m tele_neuron.config_lab` |
| Learner Lab | `python -m tele_neuron.learner_lab` |

실시간 명령에 `--save outputs/xor_01.gif`를 붙이면 GIF로 저장합니다. `--display` 대신 `--snapshot outputs/xor_01_final.png`를 쓰면 최종 위치를 이미지로 저장합니다. Config Lab은 `configs/lab/`과 `outputs/lab/`을 사용합니다. Learner Lab은 `Vanila_learner/Algorithm/`의 알고리즘을 읽고 모델을 `models/lab/`에 저장합니다.

[보존 기록](docs/integration/2026-11-01.md) · [기여 안내](CONTRIBUTING.md) · [MIT 라이선스](LICENSE)
