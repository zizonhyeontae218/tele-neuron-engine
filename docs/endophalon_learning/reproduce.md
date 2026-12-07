# Endophalon 학습법 비교 재현

기준 커밋은 `6e8f78e32f811917d297b3e3628b27ab8e2f5a06`이다. 저장소 루트에서 Python 3.12.14, NumPy 2.3.5, OpenBLAS/OMP 단일 스레드 환경을 사용했다. 각 세대의 후보 평가는 Python 프로세스 두 개로 수행했다. 아래 명령은 Linux 기준이다.

게시 당시 체크포인트의 소스 해시를 검증하려면 `9839de9`의 별도 작업 트리에서 실행한다. `master`에는 점수, 선택 및 재개 증거와 모델이 보관돼 있다. [게시 당시 트리](https://github.com/zizonhyeontae218/tele-neuron-engine/tree/9839de9)

```bash
python -m pip install -e . -r requirements.txt numpy==2.3.5
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python scripts/audit_endophalon3_independent.py docs/endophalon3_software_runs/20261102/independent120/A
python scripts/audit_endophalon3_independent.py docs/endophalon3_software_runs/20261102/independent120/B
```

## 게시한 결과 검증

아래 명령은 보존한 10개 optimizer 체크포인트의 후보 순서, RNG 전이, 검증 선택을 다시 검사한다. 이어서 채택 또는 인계 대상의 저장 Ridge를 검증 스트림으로 재현하고, 짧은 동일 시드 학습을 연속 및 별도 프로세스 재개 방식으로 실행한다. 최종 시험 스트림은 사용하지 않는다.

```bash
work=$(mktemp -d)
cp -R models/endophalon_learning/. "$work/"
python scripts/finish_endophalon_learning.py verify --output "$work"
python scripts/finish_endophalon_learning.py audit-test --output "$work"
```

`test.json`의 기존 모델과 후보 점수는 `A_test_observations.npz`와 `B_test_observations.npz`에 보존한 동일 입력의 관측에서 계산했다. 시험 단계에서 시험 관측을 디스크에서 읽고 저장한 모델을 다시 로드해 각 전체·연산별 점수가 동일한지도 검사했다. `verification.json`, `test.json`, `baseline_validation.json`, 각 `checkpoint.json`에서 본문은 SHA-256을 포함한 JSON의 `payload`에 있다. `selection.json`은 독립된 검증 판정 기록이다.

## 새 출력 경로에서 비교 재현

```bash
out=outputs/endophalon-learning-reproduction
python scripts/compare_endophalon_learning.py --output "$out"
python scripts/finish_endophalon_learning.py confirm --output "$out"
python scripts/finish_endophalon_learning.py select --output "$out"
python scripts/finish_endophalon_learning.py verify --output "$out"
```

`--stop-generation 1` 같은 옵션으로 세대 경계에서 정지한 뒤 같은 출력 경로와 동일 시드·방법·레벨로 정지 옵션 없이 다시 실행하면 이어서 학습한다. 체크포인트에는 후보 좌표, 후보별 검증 점수, 세대, RNG 상태, 선택된 모델과 실행 시간을 기록한다. 이미 완료한 세대를 다시 평가하지 않는다. 환경이나 기준 모델, 설정 또는 학습 소스 해시가 다르면 재개를 거부한다. 실행 시간은 복제 실행에서 달라질 수 있어 근소한 순위 역전 시 시간 기준 판정에 영향을 줄 수 있다.

새 비교 세션의 전체 절차에는 선택과 검증이 끝난 뒤 `python scripts/finish_endophalon_learning.py test --output "$out"`를 한 번 실행하는 단계가 있다. 이 명령은 시험 전에 선택 SHA-256을 기록하고 선택한 시드 A/B와 기존 모델만 평가한다. 같은 출력에 시험 시작 파일이 있으면 두 번째 시험을 거부한다. 게시한 비교를 점검하려면 위 검증 명령과 저장 시험 관측을 사용한다.

## 인계 설정 실행

`configs/endophalon_learning/handoff.json`의 `training_command` 배열을 저장소 루트에서 실행하면 선택 방법과 시드만 학습한다. 새 출력 경로에는 A/B 판독기와 optimizer 체크포인트가 각각 저장된다. 기존 실행 코드에서 인계 모델을 로드할 때는 다음 형식을 사용한다.

```python
import json
from pathlib import Path

from tele_neuron.endophalon3_software.router import SoftwareModel

handoff = json.loads(Path("configs/endophalon_learning/handoff.json").read_text())
models = handoff["models"]
model = SoftwareModel.from_cards(models["A"]["model"], models["B"]["model"])
```
