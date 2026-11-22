# DynaMath 003b — reproduction and status

See `GOAL.md`, `architecture.md`, `tokenizer-report.json`, `training-report.md`
and `results.json`. Completion requires implementation, **50,000 actual updates**,
full evaluation, raw free generation and reproducible artifact preservation.
Partial checkpoint status is never equivalent to completion.

## Install and run

Python >=3.11; CPU or CUDA PyTorch >=2.5, NumPy, pytest, matplotlib.
The executed CPU versions are pinned in configs/dynamath/environment-003b.txt;
the Actions runner installs these constraints for repeatable segment resumes.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/train_dynamath_003b.py --seconds 14400
python scripts/train_dynamath_003b.py --seconds 14400 --resume models/dynamath/003b/latest.pt
python scripts/evaluate_dynamath_003b.py --checkpoint models/dynamath/003b/latest.pt --mode validation
python scripts/evaluate_dynamath_003b.py --checkpoint models/dynamath/003b/latest.pt --mode generate
python scripts/evaluate_dynamath_003b.py --checkpoint models/dynamath/003b/latest.pt --mode memory
python scripts/filetree_index.py update
python scripts/filetree_index.py lint
```

Use an appropriate CUDA PyTorch install and `--device cuda` on a GPU host; auto
uses CUDA if available, otherwise CPU. GPU execution is supported in code but
only the actually tested device is claimed in results. No pretrained embedding
or alternate tokenizer is installed. `--seconds` caps each segment, never the
50,000-step target. Resume the same checkpoint until complete.

DailyDialog is fetched to ignored work/dailydialog/data.zip from the same pinned
Hugging Face revision and SHA-256 as 003a. Attribution/license (CC BY-NC-SA 4.0),
IDs, removed dialogues with reasons, before/after overlaps, OOV, hashes and full
train-only tokenizer frequencies/rules are saved independently. No raw corpus
archive is added to Git. tokenizer.json reproduces exact IDs and decode rules.

## Model usage

```python
from dynamath.v003b import Model, WordTokenizer
from dynamath.v003b.evaluation import generate
model, payload = Model.load('models/dynamath/003b/latest.pt')
tok = WordTokenizer.load('docs/dynamath/experiment-003b/tokenizer.json')
result, session = generate(model, tok, 'Hello, how are you?', response_slots=96)
print(result['text'])
next_turn, session = generate(model, tok, 'What did I just ask?', 96, session, turn=1)
print(next_turn['text'])
```

Only trusted checkpoints should be loaded. Original character checkpoints still
load with their versioned model classes; no character model is converted to
word dimensions. Free output may be repetitive, silent, malformed or incorrect;
raw output is retained without repair.

## Actions continuation

`DynaMath 003b word training` starts on the initial workflow push to this branch
or via workflow_dispatch. Four sequential reusable jobs each budget four hours
of training and reserve time for full validation, final test and artifact upload.
Later jobs skip when the previous segment reaches 50,000. Every new segment
downloads the immediately preceding checkpoint artifact; a missing checkpoint
fails explicitly rather than starting over. Segments upload checkpoints and
evidence with 90-day retention, and commit small reports/index to this branch.

For manual recovery, dispatch with previous `resume_run_id` and `resume_segment`
matching the artifact suffix, e.g. run ID and `0` restore
`dynamath-003b-checkpoints-0`. First recover/download the artifacts if a run failed.
Starting with both inputs blank intentionally begins from seed 43; do not do
this when continuation is intended. concurrency prevents overlapping main runs.
If four segments do not reach 50,000, results remain incomplete and another
explicit dispatch can resume from the last successful artifact.

```sh
gh workflow run dynamath-003b-train.yml --ref feature/dynamath-003b \
  -f resume_run_id=RUN_ID -f resume_segment=3
gh run download RUN_ID -n dynamath-003b-checkpoints-3 -D models/dynamath/003b
```

The final step was preselected. Full validation is performed at 5k/20k/35k/50k;
full test is only run after saving immutable final selection. The evaluator CLI
does not expose interim test scoring. The final runner preserves test JSON and
refuses to overwrite it with a different selected checkpoint.

`DynaMath 003b full-corpus final evaluation` waits for the recorded production
run and downloads its last cumulative checkpoint artifact. It adds actual FIFO
generation for **every** Q/A pair in the complete validation split at all four
milestones and every test pair for the frozen final model. This supplements the
22 fixed English prompt samples and the full teacher-forced metrics. This bulk
generation protocol uses a fresh Session per Q/A pair, so a runaway feedback
queue from one failed answer cannot consume later prompts' compute budget.
It measures independent-prompt behavior; teacher-forced dialogue context and
the explicit multi-turn/follow-up memory probes retain their session state. Corpus
results preserve IDs, text, controls, premature emissions, EOS failure and queues
in `closed-loop-<split>-<step>.json.gz`; only these corpus files omit the very
large per-tick trace. Fixed-prompt samples retain that trace. The test model is
never reselected or retrained. To recover this stage without any training:

```sh
gh workflow run dynamath-003b-finalize.yml --ref feature/dynamath-003b \
  -f training_run_id=RUN_ID
```

The waiting job has a five-hour bound plus evaluation time; if training takes
longer, dispatch that final-evaluation workflow after training completes.
After successful final evaluation, checkpoint assets are archived without an
expiry in the owner-visible release draft `dynamath-003b-checkpoints`. The draft
is not published automatically; the previous branches and public releases stay
untouched. Repeating finalization reuses cached corpus measurements and preserves
the fixed checkpoint/test selection.
The workflow then generates `003b-final-summary.md` with all ten requested report
items and the actual committed evidence SHA. It appears in the Actions job
summary, the final-summary artifact, and the checkpoint release draft; it is
never generated for an incomplete run.

## 003b가 끝까지 응답을 내지 못한 근거

이 버전의 질문은 **단어 토큰과 큰 학습량으로 영어 응답이 가능해지는가**였다.
9개 AST는 모두 `tanh(z)`로 고정했고, 단어 어휘 8,192개로 상태 주소
16,448개와 파라미터 4,441,203개를 새로 초기화했다. 003a 문자 가중치를
이어 쓰지 않았다. 데이터 중복 제거, 독립 대화 시계, 응답/SILENCE
0.75/0.25 목적도 함께 바뀌었으므로 토큰화 하나의 효과는 분리하지 않았다.

50,000스텝의 응답 CE는 검증 5.98451, 테스트 5.99181이다. 테스트 정답
문맥에서도 응답 정확도 0%, 누락률 100%, EOS 정확도 0%였다. 실제 FIFO
평가도 3,688쌍 전체에서 응답 토큰·EOS가 0이었고, 네 체크포인트의 전체
검증 생성에서도 응답이 나오지 않았다. 따라서 자유 생성에서 자기 출력을
되먹임하기 때문에만 생긴 실패로 설명할 수 없다. 고정 출력 주소에서의
점수 분포, SILENCE 감독, 어휘·상태 규모 변화는 가능한 설명이며, 어느
하나를 원인으로 확정한 단일 요인 대조는 없었다. OOV, 메모리 조건,
정답 문맥과 FIFO를 구분해 보려면 [결과](results.json), [최종 테스트](test-final.json),
[원본 FIFO](closed-loop-test-50000.json.gz)를 함께 확인한다.

### 외부 독자용 재학습 경로

Linux CPU에서 [고정 환경](../../../configs/dynamath/environment-003b.txt)을
설치하고 동일 DailyDialog 해시와 체크포인트 예산을 사용한다. 새 경로에서
시작하는 예시는 다음과 같다. 4시간 제한에 걸리면 같은 결과·모델 경로를
유지하고 다음 호출에 `--resume work/003b-repro/models/latest.pt`를 붙인다.
출력 폴더의 목표 파일 복사본은 전체 평가 러너가 업데이트한다.

```sh
python -m pip install 'torch==2.15.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r configs/dynamath/environment-003b.txt
python -m pip install -e .
mkdir -p work/003b-repro/results
cp docs/dynamath/experiment-003b/GOAL.md work/003b-repro/results/GOAL.md
python scripts/train_dynamath_003b.py --device cpu --seconds 14400 --models work/003b-repro/models --output work/003b-repro/results
# training-report.md에 50000/50000이 기록된 뒤 실행
python scripts/finalize_dynamath_003b.py --models work/003b-repro/models --output work/003b-repro/results
```

원래 가중치로 재생할 때는 [체크포인트 해시](checkpoint-manifest.json)를
대조한다. Git 브랜치의 공개 파일에는 원래 가중치 바이너리가 없다.
기존 [학습 Actions 실행](https://github.com/zizonhyeontae218/tele-neuron-engine/actions/runs/43787925276)의
산출물 보존 기간과 릴리스 초안 읽기 권한에 따라 다운로드 가능 여부가 달라진다.
원래 가중치에 접근할 수 없는 독자에게는 위 재학습 경로와 공개 원본 평가가
제공된다. [003 계열 비교](../003-series-closeout.md).
