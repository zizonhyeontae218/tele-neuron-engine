# Endophalon Bleem 재현

저장소 루트에서 Python 3.12, NumPy 2.3.5 및 단일 BLAS/OMP 스레드를 사용한다. 학습과 시험은 별도 명령이다. 시험 명령은 선택 SHA-256을 기록한 뒤 시험 자료를 한 번 수집한다.

```bash
python -m pip install -e . -r requirements.txt numpy==2.3.5
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

out=outputs/bleem-reproduction
python scripts/train_endophalon_bleem.py train --output "$out"
python scripts/train_endophalon_bleem.py verify --output "$out"
python scripts/train_endophalon_bleem.py test --output "$out"
python scripts/train_endophalon_bleem.py audit-test --output "$out"
```

게시한 3B 판독기 비교는 새 시뮬레이션 없이 저장 시험 자료로 다시 채점할 수 있다. 검증 명령은 검증 스트림 연속·재개도 검사한다.

```bash
saved=$(mktemp -d)
cp -R models/endophalon_bleem/. "$saved/"
python scripts/train_endophalon_bleem.py verify --output "$saved"
python scripts/train_endophalon_bleem.py audit-test --output "$saved"
```

3B와 같은 자원에서 처음부터 물리와 판독기를 학습한다. 탐색은 세대 경계마다 체크포인트를 쓰고, 동일 출력으로 재실행하면 이어서 진행한다. `--stop-generation 2`로 2세대에서 정지한 뒤 같은 출력 경로에 기본 명령을 다시 실행할 수 있다.

```bash
out=outputs/bleem-from-scratch-reproduction
python scripts/train_endophalon_bleem_from_scratch.py --output "$out"
python scripts/evaluate_endophalon_bleem_from_scratch.py fit --output "$out"
python scripts/evaluate_endophalon_bleem_from_scratch.py verify --output "$out"
python scripts/evaluate_endophalon_bleem_from_scratch.py test --output "$out"
python scripts/evaluate_endophalon_bleem_from_scratch.py audit-test --output "$out"
```

저장한 Bleem을 CLI에서 실행한다. 입력은 줄마다 B 명령 하나이며 `#` 주석을 사용할 수 있다. MLP는 직전 이벤트의 16개 관측 차이를 입력으로 사용한다.

```bash
program=$(mktemp)
printf '%s\n' 'B xor 1 0' 'B recall1 0 0' 'B parity3w 1 1' > "$program"
python -m tele_neuron.endophalon_bleem --model models/endophalon_bleem/model.json --program "$program"
```

모델 JSON에서 판독기 가중치·표준화·물리 설정을 찾을 수 있다. `selection.json`, `verification.json`, `test.json`과 물리 탐색 체크포인트의 본문은 SHA-256 envelope의 `payload`에 있다.

게시한 새 물리계 모델을 검증할 때는 아래 명령을 사용한다. 검증에는 저장된 검증 자료와 짧은 스트림 재개만 쓰고, 시험 재채점에는 저장된 시험 관측만 쓴다.

```bash
saved=$(mktemp -d)
cp -R models/endophalon_bleem/from_scratch/. "$saved/"
python scripts/evaluate_endophalon_bleem_from_scratch.py verify --output "$saved"
python scripts/evaluate_endophalon_bleem_from_scratch.py audit-test --output "$saved"
python -m tele_neuron.endophalon_bleem --model models/endophalon_bleem/from_scratch/learned_model.json --program "$program"
```
