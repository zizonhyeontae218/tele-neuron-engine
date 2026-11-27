# TeleNeuron Roop 001 (140)

[English README](README.md)

Roop은 **Reconfigurable Loop**에서 따온 이름이다. 공유 Transformer를 반복 실행하며 토큰별 저랭크 보정을 갱신하는 PyTorch 언어 모델이다. 이전 청크를 기록한 Titans 기억은 Transformer와 Weight Controller의 입력으로 사용된다. 설계는 [아키텍처](ARCHITECTURE.md), 요청 범위는 [개발 명세](ROOP_001_SPEC.md)에 있다.

| 설정 | 용도 | 파라미터 |
| --- | --- | ---: |
| [`140`](roop/roop_001/configs/roop_001_140.toml) | 메인 모델 | 140,089,428 |
| [`540`](roop/roop_001/configs/roop_001_540.toml) | 확장 모델 | 538,386,516 |
| [`tiny`](roop/roop_001/configs/roop_001_tiny.toml) | 오프라인 기능 검증 | 62,246 |

## CPU에서 tiny 검증

프로젝트 루트에서 Python 3.11 이상을 사용한다. 로컬 검증 환경은 Python 3.11.9와 PyTorch 2.12.0+cpu였다. CPU용 PyTorch와 테스트 의존성을 설치한 뒤 실행한다.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
```

CUDA 학습에는 환경에 맞는 [CUDA용 PyTorch](https://pytorch.org/get-started/locally/)를 먼저 설치한다. WikiText‑2 전처리와 GPT‑2 비교 의존성은 `python -m pip install -e '.[data,eval]'`로 함께 설치할 수 있다.

```powershell
python -m pytest -q roop/roop_001/tests/test_smoke.py
python -m roop.roop_001.evaluation counts --config 140
python -m roop.roop_001.train --config tiny --steps 12 --device cpu --output .runs/tiny.pt
python -m roop.roop_001.generate .runs/tiny.pt --prompt "A small" --max-new-tokens 16
```

학습과 재개가 같은 스케줄을 사용하도록 `--steps`에 전체 목표를 지정하고 `--stop-after`에서 중단한다. 재개 시 데이터 파일 경로와 바이트가 일치해야 한다.

```powershell
python -m roop.roop_001.train --config tiny --device cpu --steps 12 --accum-steps 2 --gradient-checkpointing --stop-after 5 --checkpoint-every 2 --output .runs/replay.pt
python -m roop.roop_001.train --resume .runs/replay.pt
```

## WikiText‑2 준비

WikiText‑2 raw의 고정 버전에서 학습과 검증 원문을 가져온다. 전처리기가 검증과 일치하는 학습 레코드를 걸러 내고, BPE는 정리된 학습 레코드로만 훈련한다. 배포 출처와 라이선스는 메타데이터와 체크포인트에 기록된다. 별도 말뭉치는 동일한 방식으로 UTF‑8 `train.txt`와 `valid.txt`를 제공한다. [Salesforce WikiText 데이터 카드](https://huggingface.co/datasets/Salesforce/wikitext)

```powershell
python -m pip install pyarrow tokenizers
python -m roop.roop_001.wikitext .runs/wikitext2
$wikitext = Get-Content .runs/wikitext2/provenance.json -Raw | ConvertFrom-Json
$corpus = @('--train-file', '.runs/wikitext2/train.txt', '--valid-file', '.runs/wikitext2/valid.txt',
           '--source', $wikitext.source, '--license', $wikitext.license,
           '--dataset-version', $wikitext.dataset_version)
python -m roop.roop_001.data train-bpe @corpus --output .runs/wikitext2/tokenizer.json
```

## 메인 모델 140 학습 및 재개

140은 물리 레이어 18개, 기본 4루프의 실행 깊이 54개, 512토큰 어텐션 윈도우, 128토큰 기억 청크, 32,768개 BPE 어휘를 사용한다. 은닉 폭은 768, 동적 변조 rank는 16이다. FP32 모델·그래디언트·AdamW 상태의 합은 약 2.09 GiB다. 기존 CLI 이름 `inTiny`도 140 설정을 선택한다.

로컬 CPU 4스레드에서 WikiText‑2 256토큰 배치 한 개로 FP32 forward, backward, AdamW 1스텝을 완료했다. 모델 초기화와 토큰 준비 이후 6.14초가 걸렸으며, 동적 Controller와 Titans 기록 경로에 0이 아닌 기울기를 확인했다.

35스텝 파일럿은 위의 WikiText‑2 `$corpus`와 BPE 토크나이저를 사용한다. 입력 시퀀스가 128토큰을 초과하면 다음 청크에서 이전 청크의 기억을 조회하는 학습 경로를 거친다.

```powershell
python -m roop.roop_001.train --config 140 @corpus --tokenizer .runs/wikitext2/tokenizer.json --device cpu --dtype fp32 --gradient-checkpointing --batch-size 1 --seq-len 256 --steps 35 --warmup-steps 4 --accum-steps 1 --threads 4 --val-batches 4 --eval-every 5 --checkpoint-every 10 --output .runs/roop-001-140-35.pt --verify
```

`--extend-to`는 완료된 체크포인트의 전체 목표 스텝을 늘린다. 모델, AdamW 모멘트, 데이터 샘플러 상태를 이어받고 새 구간에서 학습률 warmup과 cosine 감쇠를 시작한다. 새 구간 도중 중단했다면 그 구간의 최신 체크포인트에 `--resume`만 적용해 기존 스케줄을 이어간다.

```powershell
python -m roop.roop_001.train --resume .runs/roop-001-140-35.pt --extend-to 105 --config 140 --checkpoint-every 15 --output .runs/roop-001-140-105.pt --verify
```

`--verify`는 최종 스텝의 체크포인트를 디스크에서 다시 읽고, 같은 검증 배치에서 손실을 재계산한다. 기록된 손실과 비교한 결과를 체크포인트 옆의 `.verification.json`에 저장한다.

## 확장 모델 540 CUDA BF16 학습

```powershell
python -m roop.roop_001.train --config 540 --training-config roop/roop_001/configs/training_540.toml @corpus --tokenizer .runs/wikitext2/tokenizer.json --checkpoint-every 100 --output .runs/540.pt --verify
```

[540 학습 설정](roop/roop_001/configs/training_540.toml)은 처음부터 학습하는 단일 GPU 실험의 출발점이다. 1,000스텝에서 총 4,096,000개 target token을 처리한다. FP32 모델 파라미터, 그래디언트, AdamW 모멘트의 합만 약 8.02 GiB이며 activation과 기타 런타임 할당이 추가된다.

## 평가

```powershell
python -m roop.roop_001.evaluation profile --config tiny --device cpu --prompt-length 4 --new-tokens 16
python -m roop.roop_001.evaluation profile --checkpoint .runs/roop-001-140-105.pt --device cpu --prompt-length 128 --new-tokens 8
python -m pip install transformers
python -m roop.roop_001.evaluation score --checkpoint .runs/roop-001-140-105.pt --files .runs/wikitext2/valid.txt --ablate --diagnostics --gpt2 openai-community/gpt2 --gpt2-revision 607a30d783dfa663caf39e06633721c8d4cfcd7e --device cpu
python -m roop.roop_001.evaluation recall --checkpoint .runs/roop-001-140-105.pt --cases .runs/recall.json --device cpu
```

`score`는 같은 UTF‑8 원문으로 NLL과 bits per byte를 비교한다. perplexity는 모델별 토크나이저 단위로 기록하며 `--prompt`로 생성 샘플도 얻을 수 있다. `recall`의 케이스 파일은 `kind`, `evidence`, `filler`, `query` 필드가 있는 JSON 객체 배열이다. `kind: "exact"`는 문자열 `answer`가 필요하다. `kind: "semantic"`은 문자열 배열 `choices`의 정답 후보를 0부터 세는 `correct`로 지정한다. `filler`는 단일 attention window 이상을 확보할 길이로 만들고 출력의 레이어 누적 수용 범위도 확인한다.

## 첫 검증 결과

| 검증 | 결과 |
| --- | --- |
| 140 WikiText‑2 CPU FP32 학습 | 35스텝에서 이어서 총 105스텝, 26,880 target token. 고정 검증 배치 손실 10.6196 → 7.9474 → 7.7057 |
| tiny 통합 smoke | 5건 통과. 인과성, 스트리밍 일치, 세션 격리, 입력·루프별 저랭크 변조, 추론 중 메모리 갱신, 유한한 gradient 및 손실 감소 확인 |
| tiny CPU FP32 체크포인트 | 12 step 연속 실행과 5 step에서 재개한 실행의 최종 모델·AdamW·스케줄러·RNG 값이 정확히 일치. 고정 검증 배치 손실 5.5877 → 4.6173 |
| 학습 구간 확장 회귀 테스트 | 확장 구간을 중단 후 재개한 실행에서 연속 실행과 모델, AdamW 상태, 학습률 스케줄러가 일치 |
| 공개 WikiText‑2 및 BPE | 학습 22,410개, 검증 2,461개 레코드. 교집합 1,357개 학습 레코드 제거. vocab 32,768 토크나이저 재학습 산출 SHA‑256 일치 |
| WikiText‑2 tiny CPU 학습 | tiny 폭에 BPE vocab을 연결해 12 step, 768 target token 학습. 고정 검증 배치 손실 10.4128 → 10.1354. 체크포인트에서 생성 성공 |
| GPT‑2 평가 경로 | 같은 검증 원문 1,651바이트에서 WikiText‑2 tiny 3.5739 BPB, GPT‑2 Small(124,439,808 파라미터) 1.2152 BPB. GPT‑2는 WebText 사전학습 체크포인트다. [GPT‑2 모델 카드](https://huggingface.co/openai-community/gpt2) |
| 540 파라미터 및 비용 | meta 장치에서 538,386,516개 집계. 실제 540 BF16 가중치를 CPU에 올려 54개 가상 레이어에서 2토큰 순차 추론 확인. 4루프, 가득 찬 윈도우 기준 토큰당 행렬 연산 약 3.27 GFLOPs 추정 |

WikiText‑2 tiny 실험에는 `roop_001_tiny.toml`에서 `vocab_size`만 32768로 바꾸고 `--steps 12 --batch-size 2 --seq-len 32 --warmup-steps 2 --lr 0.003 --device cpu --dtype fp32 --no-gradient-checkpointing`을 적용했다. 이번 실행의 체크포인트와 평가 JSON은 로컬 실행 폴더에 있다.

140 학습의 105스텝 체크포인트, 손실 곡선, 자동 검증 결과는 로컬 실행 폴더에 있다.

이 환경의 PyTorch는 CPU 빌드다. 540 실제 학습, CUDA VRAM·처리량, 에너지 실측은 미검증이다. WikiText‑2 tiny 모델의 장거리 회상 예제는 문자열·의미 선택 각 1건 모두 실패했다. GPT‑2 비교 수치는 tiny 평가 경로의 실행 결과이며, 540의 성능 비교와 각 모델의 실제 사전학습 연산 예산 비교는 후속 실험 범위다.

## 3,000스텝 학습 결과

고정 검증 손실은 6.4339 nats/token이며 체크포인트 재로드 검증을 통과했다. [학습 그래프와 기록](results/wikitext2-cpu-3000/README.md)을 참고한다.
