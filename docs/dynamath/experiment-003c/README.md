# DynaMath 003 C·Ca·Cb·Cc — 순환 수식과 문장 완성

C는 002 기반 모델과 독립된 파일럿이다. **첫 단어** 하나에서 문장을 이어 쓰고, 출력 규칙을 고정한 채 수식만 바꿀 수 있는지 시험했다. 이 페이지는 003 계열 전체의 [종결 기록](../003-series-closeout.md)에 연결된다.

## 공통 실행기

입력은 한국어 단어·문장부호를 분리한 토큰 ID다. EOS, UNK 뒤에 훈련 어휘가 붙는다. 시드 43의 NumPy 난수 생성기로 고정 출력 벡터를 먼저, 고정 입력 벡터를 다음에 만든다. S는 48차원 FP32 0벡터로 시작한다. 한 토큰을 받을 때 S에 해당 입력 벡터를 더하고 [-2,2]로 자른다. 틱 t에는 6개 중 t mod 6 번째 식 하나를 적용한다. 3틱 후 S와 각 출력 벡터의 내적을 읽고 argmax로 토큰을 정한다. 실제 생성은 그 토큰을 다음 입력으로 쓰며 EOS 또는 최대 토큰 수에서 멈춘다. 정답 문맥 CE는 정답 토큰을 차례대로 넣어 다른 조건을 평가한다.

수식은 `x`, sin, cos, tanh, square, neg, sigmoid, add, sub, mul로 구성된 AST다. 각 비항등 연산의 값은 [-2,2]로 제한한다. 매 스텝 깊이 3의 생성기에서 서로 다른 AST 60개를 만든다. 한 배치는 6개 슬롯의 배열이며 20개 배치를 평가한다. 각 스텝의 전 배열을 완전탐색하는 방식은 아니다.

## C — 부분 중첩

학습 256문장, 검증 96문장을 Song Ys의 고정 분할에서 답변만 뽑아 구성했다. Song Ys의 원본에는 [MIT 라이선스](../../../data/dynamath/001a/songys-LICENSE.txt)가 적용된다. 표본 시드 111, 세 라벨별 학습 86/85/85개, 검증 32개씩이다. 단어 토큰이 3~10개인 답변을 사용하고 토큰열이 같은 문장은 분할 사이에서도 제외했다. 훈련 빈도 상위 254토큰과 EOS/UNK로 어휘 256개를 고정했다.

첫 스텝은 6개 식의 순서를 정한다. 다음 9스텝은 새 식을 각 기존 트리에서 선택한 **x 발생 위치 하나**에만 넣는다. 예를 들어 `sin(x)+square(x)`의 제곱 쪽 x를 cos(x)로 바꾸면 `sin(x)+square(cos(x))`다. 각 스텝의 가장 낮은 훈련 CE를 택하고, 전체 훈련 CE의 최저 스텝으로 생성한다. 동일 후보 순서의 평면 대조는 하위 삽입 없이 6개 식을 실행한다.

| 조건 | 검증 CE |
|---|---:|
| 항등 6개 | 6.26672 |
| 평면 순서 탐색 | 5.38223 |
| C의 훈련 CE 최저, 9스텝 | 5.30935 |
| C 마지막, 10스텝 | 5.32411 |
| 라플라스 평활 단어 빈도 대조 | 2.30837 |

검증 정답 499토큰에서 C의 정확도는 0, UNK 비율은 42.89%였다. 첫 단어를 넣은 예시 16개가 모두 같은 두 단어를 반복했고 EOS는 0/16이었다. 높은 UNK 비중은 단어 빈도 대조의 해석에도 영향을 주므로 이 숫자를 언어 품질로 읽을 수 없다.

## Ca·Cb·Cc — 모든 x에 적용하는 5층

입력에 따라 이어질 문장이 달라지는 세 한국어 훈련 문장만 사용한다. 어휘는 세 문장의 전체 토큰과 EOS/UNK다. 여섯 슬롯을 항등식 x로 시작하고, 각 층에 40스텝을 배정한다. 활성층의 후보는 **자유 생성 완전 일치 → 처음부터 연속 일치한 정답 토큰 수 → 정답 문맥 CE**의 사전식 순서로 평가한다. 완전 일치와 접두 토큰에는 EOS가 포함된다. 이득이 없는 자리·층은 항등으로 남긴다.

- **Ca:** 기존 식 F의 모든 x에 새 식 g를 넣어 F(g(x))로 만든다.
- **Cb:** 새 식 g의 모든 x에 기존 식 F 결과를 넣어 g(F(x))로 만든다.
- **Cc:** Ca 방향을 유지하며 후보 한 개가 활성층의 슬롯 **하나**만 바꾼다. Ca와 같은 난수 풀을 생성하고 그중 서로 다른 20개 식을 6슬롯에 순환 배정한다. Ca는 후보당 6자리이므로 동일한 단위는 수식 개별 평가 횟수가 아니라 **배치 평가 4,000회**다.

모든 x가 같은 하위 결과를 사용하므로 `compose(outer, inner)`는 inner를 한 번 계산한 뒤 outer에 넘긴다. 동일 계산을 각 x 위치에 복사해 AST를 지수적으로 키울 필요가 없다. 각 스텝 로그, 층 종료 스냅샷, `layer_formulas`와 `executable_formulas`를 가진 최종 모델을 보존했다.

| 모델 | 완성 | 접두 토큰 | 정답 문맥 CE | EOS | 채택된 층 |
|---|---:|---:|---:|---:|---:|
| Ca, 200스텝 | 0/3 | 1/20 | 2.93274 | 3/3 | 2/5 |
| Cb, 200스텝 | 0/3 | 1/20 | 2.93339 | 3/3 | 2/5 |
| Cc, 200스텝 | 0/3 | 2/20 | 2.78536 | 1/3 | 4/5 |

Ca·Cb의 1,000스텝 재시작은 층당 200스텝을 써 모델당 20,000회 평가했다. 두 방향 모두 완성 0/3, 접두 2/20이었다. 상수 수식 필터 대조는 [-2,2]의 33개 지점에서 식별 출력 범위가 0.001 미만인 후보를 제외했다. 200스텝 예산에서 두 모델 모두 0/3이었다. 이 수치 검사는 전 구간의 정보 보존을 보장하지 않는다.

저장된 200스텝 Ca·Cb는 20개 정답 문맥 상태가 11개로 줄었고, 그중 9개가 동일 상태·동일 수식 위상에서 다른 정답을 요구했다. 상태와 위상만 보는 결정적 판독은 최대 13/20을 맞힐 수 있다. 1,000스텝 모델은 상태 20개를 구별해도 고정 출력에서 0/3이었다. 진단용 선형 릿지(λ=0.0001, 로짓 ×10)는 그 모델들과 항등 대조를 같은 훈련 문장에서 3/3으로 맞췄다. 200스텝 저장식은 릿지만으로 0/3, 매 틱에 이전 상태 25%를 보존하고 릿지를 결합하면 3/3이었다. 릿지는 공식 탐색 결과물에 들어가지 않는다. 별도 문장과 다른 시드의 일반화는 측정하지 않았다.

## 재현

Python 3.11.9, NumPy 2.4.6, Windows CPU에서 실행했다. 아래 명령은 저장소 루트의 POSIX 셸 기준으로 경로를 제시한다. Windows에서는 환경 변수를 PowerShell 문법으로 설정할 수 있다. `--out` 디렉터리는 새로 지정한다.

```sh
python -m pip install numpy==2.4.6
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUTF8=1
mkdir -p work/003c-raw
tar -xzf docs/dynamath/experiment-003c/evidence.tar.gz -C work/003c-raw
python scripts/dynamath_003c/chaos.py train --train work/003c-raw/train.txt --validation work/003c-raw/validation.txt --steps 10 --trials 20 --out work/003c-repro/pilot.json
python scripts/dynamath_003c/train_ca_cb.py --steps 200 --models Ca Cb --out work/003c-repro/ca-cb
python scripts/dynamath_003c/train_ca_cb.py --steps 200 --models Ca Cc --out work/003c-repro/cc
python scripts/dynamath_003c/train_ca_cb.py --steps 1000 --models Ca Cb --out work/003c-repro/research/budget-1000
python scripts/dynamath_003c/train_ca_cb.py --steps 200 --models Ca Cb --reject-constant --out work/003c-repro/research/guard-200
python scripts/dynamath_003c/diagnose.py work/003c-repro work/003c-repro/diagnostic.json
python scripts/dynamath_003c/chaos.py complete work/003c-raw/cc/Cc/model.json 우산을
```

원본 데이터부터 표본을 재생성하려면 [고정 한국어 원본과 분할 안내](../../../data/dynamath/001a/source-report.json)를 참고해 CSV를 두고 `python scripts/dynamath_003c/prepare_pilot.py --source data/dynamath/001a/ChatbotData.csv --out work/003c-data`를 실행한다. SHA-256 검증 후 기록된 행 ID와 표본을 재생성한다.

- [압축 원본](evidence.tar.gz) · [파일별 SHA-256](artifact-manifest.json) · [Ca/Cb 보고서](ca-cb-report.ko.md) · [Cc 보고서](cc-report.ko.md) · [상태·판독 진단](diagnostic.json)
