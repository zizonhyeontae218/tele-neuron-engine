# TeleNeuron Roop 001 (540)
### Recurrent Adaptive Weight & Neural Memory Language Model

## 0. 개발 지시

기존 TeleNeuron 프로젝트 내에 독립적인 신규 언어모델 아키텍처인 **TeleNeuron Roop 001 (540)**을 구현하라.

단순한 설계 제안이나 의사 코드 작성으로 끝내지 말고, 실제로 학습과 추론이 가능한 모델 및 학습 파이프라인을 구현하라.

기존 TeleNeuron의 코드를 먼저 파악하되, 기존 아키텍처와 실험 결과를 훼손하지 않는다. 기존 구현을 무리하게 재사용할 필요는 없다.

---

## 1. 프로젝트의 근본 목적

TeleNeuron Roop은 다음과 같은 설계 철학을 검증하기 위한 실험적 언어모델이다.

- 공간적인 파라미터 확장보다 시간적인 반복 연산을 통한 지능 확장.
- 절대적인 가중치 집합보다 상대적인 가중치 변화량을 중심으로 하는 컴퓨팅.
- 고정된 전문가를 선택하는 대신 필요한 연산 특성을 모델 스스로 구성.
- 기억과 연산 구조의 결합.
- 기억한 정보에 따라 다음 연산 방식 자체를 변경.
- 가중치 저장 및 데이터 이동 비용 최소화.
- 기존 Transformer 학습 체계와 AI 가속기 생태계를 최대한 활용.

일반적인 Transformer를 단순히 경량화하는 것이 목적이 아니다.

**공유 가중치를 반복적으로 사용하면서도, 이전 연산 결과에 따라 다음 연산의 가중치를 변화시킴으로써 입력에 적합한 동적 Transformer를 구성하는 것**이 핵심이다.

이러한 설계가 실제 언어모델의 학습에 유효하며, 동일한 성능을 달성하는 데 필요한 저장 용량과 에너지 소비를 줄일 가능성이 있는지 검증한다.

---

## 2. 모델 기본 사양

| 항목 | 설정 |
|---|---|
| 모델명 | TeleNeuron Roop 001 (540) |
| 모델 유형 | Decoder-only autoregressive language model |
| 목표 파라미터 | 약 540M |
| 1차 성능 목표 | GPT-2 Small 124M |
| 학습 방식 | Next Token Prediction |
| 구현 프레임워크 | PyTorch |
| 기본 정밀도 | BF16 |
| 실행 방식 | 독립적인 단발성 세션 |

GPT-2는 최종적인 설계 목적이 아니라 아키텍처의 유효성을 확인하기 위한 최초의 성능 기준이다.

---

## 3. 핵심 기술

다음 세 가지 기술을 하나의 아키텍처로 결합한다.

### 3.1 Looped Transformer

동일한 Transformer 블록을 깊이 방향으로 반복 실행한다.

반복 횟수를 증가시키더라도 기본 Transformer 가중치의 저장량이 비례하여 증가하지 않아야 한다.

### 3.2 Ouroboros 기반 동적 가중치 변조

이전 루프의 연산 결과와 현재 가중치 변조 상태를 이용하여 다음 루프의 유효 가중치를 동적으로 결정한다.

단순한 가중치 공유를 넘어, 각 반복 단계가 서로 다른 연산 특성을 갖도록 한다.

### 3.3 Titans Neural Memory

장거리 컨텍스트를 무제한으로 증가하는 KV 캐시에 보존하는 대신, 추론 중에도 갱신되는 신경망 가중치에 압축하여 저장한다.

Titans의 기억 조회 결과는 Transformer뿐 아니라 동적 가중치 생성기에도 입력한다.

세 기술이 독립적으로 작동하는 것이 아니라 상호작용하며 하나의 정보 처리 시스템을 형성하도록 설계한다.

---

## 4. 전체 아키텍처

```text
Input Tokens
     │
Token Embedding
     │
Prelude (3 Layers)
     │
     ▼
┌─────────────────────────────────┐
│ Recurrent Transformer           │
│                                 │
│ Shared Transformer (12 Layers)  │
│          │                      │
│          ▼                      │
│ Hidden State h                  │
│          │                      │
│          ▼                      │
│ Weight Controller ◄─────────┐   │
│          │                  │   │
│          ▼                  │   │
│ Relative Weight Update      │   │
│          │                  │   │
│          └── Next Loop      │   │
└─────────────────────────────┼───┘
          ▲                   │
          │                   │
          └── Titans Memory ──┘
                   ▲
                   │
            Context Update
     │
     ▼
Coda (3 Layers)
     │
LM Head
     │
Output
```

기본 반복 횟수는 4회로 한다.

- 실제 Transformer 레이어 수: 18개
- 기본 실행 깊이: 54개 레이어
- 최대 지원 반복 횟수: 8회
- 최대 실행 깊이: 102개 레이어

가중치를 공유하는 반복 블록은 하나의 물리적인 모듈로 구현한다. 반복 횟수만큼 동일한 모듈을 복제하여 저장하지 않는다.

---

## 5. 초기 하이퍼파라미터

| 항목 | 설정 |
|---|---:|
| Hidden dimension | 1536 |
| Vocabulary size | 32768 |
| Query heads | 12 |
| KV heads | 4 |
| Head dimension | 128 |
| FFN intermediate dimension | 4096 |
| Prelude layers | 3 |
| Recurrent layers | 12 |
| Coda layers | 3 |
| Default loops | 4 |
| Maximum loops | 8 |
| Dynamic modulation rank | 32 |
| Controller hidden dimension | 576 |
| Local Attention Window | 512 |
| Titans memory dimension | 1536 |
| Titans memory hidden dimension | 4096 |
| Memory update chunk size | 128 |
| Normalization | RMSNorm |
| Activation | SwiGLU |
| Position encoding | RoPE |
| Embedding weight tying | Enabled |
| Attention bias | Disabled |
| Linear bias | Disabled by default |

초기 학습은 4회 반복을 기준으로 수행한다.

모든 주요 설정은 외부 configuration 파일로 제어할 수 있도록 한다.

---

## 6. 파라미터 예산

| 구성 | 목표 규모 |
|---|---:|
| Token Embedding / LM Head | 50.33M |
| 기본 Transformer 18개 레이어 | 453.04M |
| 동적 가중치 변조 기저 | 10.42M |
| Weight Controller | 약 5M |
| Titans Memory | 약 20M |
| 전체 | 약 539~540M |

기본 Transformer 가중치는 GQA, SwiGLU 및 embedding weight tying을 기준으로 계산하였다.

위 예산은 구현 목표이며, 실제 구현 후 파라미터 수를 프로그램으로 계산하고 보고한다.

총 파라미터 수를 맞추기 위해 핵심 기능을 제거하지 않는다.

다음 항목을 서로 구분하여 기록한다.

- 전체 저장 파라미터
- 학습 가능 파라미터
- 추론 중 불변인 파라미터
- 추론 중 갱신되는 상태의 크기
- 실제 연산량
- KV 캐시 사용량
- Titans 상태 메모리 사용량

반복 횟수에 따른 연산량 증가를 숨기거나 저장 파라미터 감소를 연산량 감소와 동일시하지 않는다.

---

## 7. 상대값 기반 동적 가중치 시스템

### 7.1 기본 원리

기본 가중치 W는 사전학습 과정에서 학습되지만, 추론 중에는 변경하지 않는다.

각 반복 단계에서는 다음과 같은 유효 가중치를 사용한다.

```text
W_eff(t) = W + B · diag(g_t) · A
```

각 변수의 의미:

- W: 기본 공유 가중치
- A, B: 학습 가능한 저랭크 변조 기저
- g_t: 현재 루프의 동적 변조 계수
- W_eff(t): 현재 루프에서 사용되는 유효 가중치

A와 B는 사전학습 과정에서 학습하며 추론 중에는 고정한다.

### 7.2 상대값 연산

전체 유효 가중치 행렬을 매 루프마다 새로 생성하거나 저장하지 않는다.

반드시 다음과 같이 분리하여 계산한다.

```text
y = Wx + B(g_t ⊙ Ax)
```

기본 가중치 연산과 상대적인 보정 연산을 분리하는 것은 단순한 구현상의 최적화가 아니라 TeleNeuron Roop의 핵심 설계 원칙이다.

### 7.3 변조 적용 범위

반복 블록 내부의 다음 선형 변환에 동적 가중치 변조를 적용한다.

- Attention Query
- Attention Key
- Attention Value
- Attention Output
- FFN Gate
- FFN Up Projection
- FFN Down Projection

각 레이어 및 행렬은 독립적인 동적 변조 계수를 갖는다.

12개 반복 레이어, 7개 선형 변환, rank 32를 기준으로 하나의 토큰이 한 루프에서 사용하는 동적 계수는 총 2688개다.

변조 여부와 rank는 configuration을 통해 제어할 수 있도록 한다.

---

## 8. 재귀적 Weight Controller

단순히 현재 내부 상태에서 새로운 변조값을 생성하는 것만으로는 충분하지 않다.

이전 루프에서 형성된 연산 특성을 계승하고 점진적으로 수정할 수 있도록 재귀적인 상대값 갱신을 구현한다.

```text
Δg_t = G(h_t, g_t, m_t)

α_t = sigmoid(Gate(h_t, g_t, m_t))

g_(t+1) = Bound(α_t · g_t + Δg_t)
```

- h_t: 현재 루프의 연산 결과
- g_t: 현재 동적 가중치 변조 상태
- m_t: Titans에서 조회한 기억
- α_t: 기존 변조 상태의 유지 비율
- Δg_t: 새로운 변화량
- Bound: 변화량 발산을 제한하는 함수

첫 번째 루프는 g=0을 기본값으로 시작한다.

초기화 과정에서 보정 경로의 모든 요소를 동시에 0으로 만들어 학습 기울기가 사라지는 문제가 발생하지 않도록 한다.

Controller는 다음의 정보를 함께 활용한다.

1. 현재 처리하고 있는 정보.
2. 현재까지 형성된 연산 방식.
3. 과거 컨텍스트에서 조회한 기억.
4. 현재 반복 단계.

Controller는 원칙적으로 모든 반복 단계에서 공유한다.

학습 안정성을 위해 다음을 고려한다.

- Gated recurrence
- Loop-wise normalization
- Residual connection
- Bounded modulation
- Gradient clipping
- 안정적인 초기화

Controller가 단순히 반복 번호에 따른 고정된 가중치 집합을 학습하는 것이 아니라 입력 내용에 의존하는 동적 변조를 수행하도록 한다.

---

## 9. 동적 전문가 구성

고정된 MoE 전문가 집합이나 별도의 전문가 Router를 구성하지 않는다.

공유 Transformer와 동적 가중치 변조 기저가 생성 가능한 연산 특성의 공간을 형성하고, Weight Controller가 현재 입력에 적합한 연산 특성을 구성하도록 한다.

```text
Expert(t) = W + B · diag(g_t) · A
```

여기서 Expert는 실제로 별도로 저장된 독립 신경망이 아니라 현재 상태로부터 구성되는 유효 연산 구조를 의미한다.

모델에 수학 전문가, 언어 전문가, 검증 전문가 등의 역할을 인위적으로 지정하지 않는다.

언어모델 학습 목표를 통해 필요한 연산 특성이 자발적으로 형성될 수 있도록 한다.

다음 정보를 기록하여 동적 전문가 형성 가능성을 관찰한다.

- 입력별 변조 계수 차이
- 반복 단계별 변조 계수 차이
- 변조값의 분산과 크기
- 유효 변조 행렬의 norm
- Titans 기억이 Controller에 미치는 영향
- 변조 기능 활성화 여부에 따른 출력 및 성능 차이

단순히 변조값이 다르다는 이유만으로 전문화가 입증되었다고 주장하지 않는다.

---

## 10. Titans Neural Memory

### 10.1 기억 구조

Titans의 핵심 원리인 추론 중 학습 가능한 신경망 기억을 구현한다.

최근 컨텍스트는 Local Attention이 담당하며, 장거리 컨텍스트는 Neural Memory가 담당한다.

기존 전체 컨텍스트 KV 캐시를 무제한으로 유지하는 구조를 사용하지 않는다.

기억 모듈은 약 20M 파라미터를 목표로 한다.

초기 구현은 다음의 구조를 고려한다.

- Memory query projection
- Memory key projection
- Memory value projection
- Deep associative memory network
- Surprise-based memory update
- Momentum
- Adaptive forgetting

기억 네트워크는 단순한 선형 상태 저장소가 아니라 비선형 MLP 기반의 연상 기억 구조로 구현한다.

### 10.2 기억 조회

```text
q = W_query · h

m = Memory(q; M)
```

조회된 기억 m은 다음 두 곳에 제공한다.

- Recurrent Transformer
- Weight Controller

기억 정보는 게이트가 적용된 residual 또는 이에 준하는 학습 가능한 결합 구조로 Transformer의 연산에 반영한다.

### 10.3 기억 기록

Titans 논문을 참고하여 surprise 기반 갱신을 구현한다.

기본적인 갱신 형태는 다음과 같다.

```text
k = W_key · h
v = W_value · h

L_mem = ||Memory(k; M) - v||²

S_new = η · S_old - θ · ∇M L_mem

M_new = (1 - λ) · M_old + S_new
```

- M: 현재 기억 네트워크의 가중치
- S: 기억 갱신 momentum
- η: momentum 유지율
- θ: 기억 학습률
- λ: 망각 계수

각 계수는 안정적인 범위 안에서 학습 가능하도록 구현한다.

기억 갱신은 언어모델 전체에 대한 optimizer update와 별개의 내부 상태 갱신이다.

추론 중에는 기본 Transformer, Controller, 기억 초기화 파라미터를 optimizer로 수정하지 않는다.

### 10.4 기억 갱신 주기

깊이 방향의 반복 연산과 컨텍스트 방향의 기억 갱신을 분리한다.

- 동적 가중치 변조: 매 루프 갱신
- Titans Memory: 청크 단위 갱신
- 기본 모델 파라미터: 학습 optimizer step에서 갱신

동일한 입력을 여러 루프에서 중복 기록하지 않는다.

한 청크의 반복 연산을 모두 완료한 후 해당 청크의 대표 내부 상태를 이용하여 기억을 한 번 갱신한다.

### 10.5 기억 용량

Titans는 손실 없는 데이터베이스가 아니라 유한한 용량의 압축 기억임을 전제로 한다.

컨텍스트 길이가 증가함에 따라 과거 KV 캐시가 무제한으로 증가해서는 안 된다.

실제 Titans 구현과 논문의 단순화된 변형을 명확하게 구분하고, 변경한 기억 갱신 방식과 그 이유를 문서화한다.

---

## 11. 인과성 보장

자기회귀 언어모델에서 미래 토큰 정보가 이전 토큰의 연산에 유입되는 것은 심각한 오류다.

다음 조건을 반드시 만족한다.

### Weight Controller

- 각 토큰의 Controller 입력은 해당 위치까지의 정보만 포함한다.
- 전체 시퀀스의 평균값을 이용하여 과거 토큰의 가중치를 조정하지 않는다.
- 기본 구현에서는 토큰별 동적 변조 계수를 생성한다.
- 미래 토큰으로부터 생성된 변조 상태를 이전 토큰에 적용하지 않는다.

### Titans Memory

청크 C를 처리할 때에는 이전 청크까지 기록된 기억만 조회한다.

현재 청크의 정보는 해당 청크의 연산이 완료된 후 기록하며, 이후 청크부터 조회할 수 있다.

### Attention

- Causal sliding-window attention을 사용한다.
- RoPE 위치는 청크 경계에서 초기화하지 않는다.
- 로컬 윈도우 밖의 KV를 제거한다.
- 서로 다른 가상 반복 깊이의 KV를 임의로 혼용하지 않는다.

학습 시 전체 시퀀스를 처리하는 결과와 추론 시 순차적으로 처리하는 결과가 동일한 의미를 갖도록 설계한다.

---

## 12. 상태 관리

다음 상태를 명확하게 분리한다.

| 상태 | 역할 |
|---|---|
| Model Parameters | 사전학습된 기본 모델 |
| Hidden State | 현재 연산 중인 정보 |
| Modulation State | 깊이 방향의 동적 가중치 변화 |
| Neural Memory State | 컨텍스트 기억 |
| Memory Momentum | 기억 갱신 상태 |
| Local KV Cache | 단기 컨텍스트 |

각 독립적인 세션은 동일한 학습된 초기 상태에서 시작한다.

동적 변조 상태는 반복 연산 동안 유지되며, Titans와 KV 캐시는 동일 세션의 컨텍스트 처리 동안 유지된다.

서로 독립적인 학습 샘플과 배치 항목 사이에서 상태가 섞이지 않도록 한다.

모델 파라미터와 실행 중 상태를 분리된 객체로 관리한다.

---

## 13. 학습 체계

### 13.1 기본 학습

표준 자기회귀 언어모델 사전학습을 사용한다.

```text
Input:  x_1, x_2, ..., x_n
Target: x_2, x_3, ..., x_(n+1)

L_LM = CrossEntropy(logits, target)
```

기본 Transformer, 동적 변조 기저, Weight Controller, Titans 관련 학습 가능 파라미터를 공동 학습한다.

기본 가중치를 무작위 초기화하여 학습하는 것을 기본 실험으로 설정한다.

### 13.2 Optimizer 및 학습 설정

- AdamW
- Learning rate warmup
- Cosine decay
- Gradient accumulation
- Gradient clipping
- BF16 mixed precision
- 필요시 FP32 memory update 및 accumulation
- Gradient checkpointing
- Checkpoint save/resume
- 재현 가능한 random seed

학습률, 배치 크기, 총 토큰 수는 실제 하드웨어와 데이터셋에 맞게 configuration으로 지정한다.

### 13.3 반복 학습 및 내부 기억 갱신

깊이 방향 반복은 역전파가 가능하도록 구현한다.

Titans의 내부 기억 갱신은 일반적인 optimizer와 분리하며, 기억 사용 및 갱신 규칙이 외부 언어모델 학습 목표로부터 학습 신호를 받을 수 있도록 한다.

필요한 경우 differentiable inner-loop update를 사용한다.

메모리 절감을 위해 truncated backpropagation 또는 gradient approximation을 사용한다면 적용 위치, 계산상의 영향 및 제한점을 명시한다.

---

## 14. 데이터셋 및 토크나이저

언어모델 학습에 적합한 공개 텍스트 데이터셋을 사용한다.

- 데이터 출처와 라이선스 기록.
- 학습 및 검증 데이터 분리.
- 영어를 중심으로 초기 언어모델 성능 검증.
- 검증 데이터가 학습 데이터로 유입되지 않도록 관리.
- 재현 가능한 데이터 전처리 구현.

Vocabulary 32768 규모의 BPE 계열 토크나이저를 기본으로 한다.

기존 토크나이저를 사용할 경우 출처를 기록하고, 별도로 학습한다면 학습 스크립트와 결과를 함께 저장한다.

---

## 15. 하드웨어 효율 및 상대값 컴퓨팅

본 프로젝트에서는 파라미터 절감과 실제 연산 효율을 별개의 문제로 취급한다.

다음 구현 원칙을 지킨다.

- 전체 동적 가중치 행렬을 생성하지 않는다.
- 반복 블록의 기본 가중치를 복제하지 않는다.
- 저랭크 보정 연산을 별도로 실행한다.
- 가능한 범위에서 fused kernel과 효율적인 attention 구현을 활용한다.
- 불필요한 CPU-GPU 데이터 이동을 피한다.
- 토큰별 전체 변조 행렬을 저장하지 않는다.
- 장거리 컨텍스트 KV 캐시를 무제한 유지하지 않는다.
- 실제 메모리 접근 및 연산 비용을 측정한다.

다음 항목을 보고한다.

- 모델 저장 용량
- Peak VRAM
- Tokens/s
- Time to first token
- 토큰당 추정 FLOPs
- KV 캐시 사용량
- Titans 내부 갱신 비용
- 동적 변조 연산 비용
- 가능한 경우 토큰당 또는 평가 작업당 에너지 소비량

에너지 측정이 불가능한 환경이라면 이를 명시하고, FLOPs 및 데이터 이동량을 대리지표로 보고한다.

동일한 가중치를 재사용한다는 사실만으로 가중치가 GPU의 온칩 메모리에 유지된다고 가정하지 않는다.

전력 효율의 우위는 동일하거나 유사한 모델 성능을 기준으로 평가한다.

---

## 16. 평가 목표

### 16.1 GPT-2 성능 비교

1차 성능 기준은 GPT-2 Small 124M으로 설정한다.

가능한 한 동일한 평가 데이터와 원문을 사용한다.

- Validation loss
- Perplexity
- Bits per byte
- 기본 언어 생성 능력
- 문장 및 문맥 일관성

토크나이저가 다를 경우 perplexity의 직접 비교를 주요 성능 판단 기준으로 사용하지 않고 bits per byte를 활용한다.

모델 규모, 학습 데이터 규모 및 실제 연산 예산 차이를 함께 보고한다.

### 16.2 핵심 아키텍처 평가

다음 세 가지 가설을 검증한다.

**H1. 반복 연산 가설**

동일한 저장 파라미터에서 반복 깊이를 증가시키는 것이 모델 성능에 유의미한 영향을 미칠 수 있다.

**H2. 동적 전문가 가설**

입력 및 이전 내부 상태에 따른 가중치 변조가 단순 공유 가중치 반복보다 유연한 연산 구조를 제공할 수 있다.

**H3. 학습형 기억 가설**

Titans Neural Memory가 제한적인 Local Attention의 범위를 넘어서는 과거 정보 활용에 기여할 수 있다.

평가 시 다음 기능을 독립적으로 활성화하거나 비활성화할 수 있도록 한다.

- 반복 횟수
- 동적 가중치 변조
- Titans Memory

초기에는 동일 체크포인트를 이용한 기능 비활성화 평가로 각 구성 요소의 영향을 관찰한다. 이것을 독립적으로 학습된 대조군과의 엄밀한 비교로 과장하지 않는다.

### 16.3 장거리 기억 평가

Local Attention Window인 512토큰을 넘어서는 위치에 정보를 제공한 후 해당 정보를 회상할 수 있는지 평가한다.

정확한 문자열 회상과 의미적 정보 회상을 구분한다.

---

## 17. 최소 검증 원칙

초기 구현에서 불필요하게 많은 실험을 수행하지 않는다.

소형 configuration을 이용한 최소 기능 검증을 먼저 수행한다.

필수 검증 항목:

1. Forward 및 backward 정상 작동.
2. 미래 토큰 변경이 이전 위치 출력에 영향을 주지 않는지 확인.
3. 독립 세션 사이의 상태가 섞이지 않는지 확인.
4. 반복 단계와 입력에 따라 동적 변조가 실제로 변화하는지 확인.
5. Titans가 실제로 내부 기억 가중치를 갱신하는지 확인.
6. 소규모 학습에서 손실 감소 및 수치 안정성 확인.

가능하면 위 검증을 하나의 통합 smoke test로 구성한다.

최소 검증을 통과하면 본 학습을 위한 설정과 실행 명령을 준비한다.

실험 결과를 얻지 못한 상태에서 성공을 주장하지 않는다.

---

## 18. 구현 결과물

기존 저장소 구조를 확인한 후 적절한 위치에 독립 모듈을 구성한다.

권장 구조:

```text
roop/
└── 001/
    ├── README.md
    ├── ARCHITECTURE.md
    ├── configs/
    │   ├── roop_001_540.yaml
    │   └── roop_001_tiny.yaml
    ├── model/
    │   ├── transformer.py
    │   ├── recurrent.py
    │   ├── modulation.py
    │   ├── controller.py
    │   ├── titans.py
    │   ├── state.py
    │   └── roop.py
    ├── training/
    │   ├── train.py
    │   ├── dataset.py
    │   └── checkpoint.py
    ├── evaluation/
    │   ├── evaluate.py
    │   ├── benchmark_gpt2.py
    │   └── profile.py
    ├── tests/
    │   └── smoke_test.py
    └── generate.py
```

실제 저장소의 구조 및 기존 코딩 규칙에 따라 경로는 조정할 수 있다.

필수 결과물:

- 실제 학습 가능한 모델 코드
- 540M 기본 configuration
- 소형 검증용 configuration
- 학습 스크립트
- 추론 스크립트
- 평가 스크립트
- 체크포인트 저장 및 재개 기능
- 실제 파라미터 계산 결과
- 최소 검증 결과
- 클라우드 또는 로컬 학습 실행 명령
- 알려진 한계 및 구현상 변경 사항

---

## 19. 참고 연구

### Ouroboros

Dynamic Weight Generation for Recursive Transformers via Input-Conditioned LoRA Modulation

https://arxiv.org/abs/2604.02051

https://github.com/RightNow-AI/ouroboros

동적 저랭크 변조, Controller, 반복 학습 안정화 구조를 참고한다.

### Titans

Learning to Memorize at Test Time

https://arxiv.org/abs/2501.00663

Neural Memory, surprise 기반 갱신, momentum, adaptive forgetting을 참고한다.

### Relaxed Recursive Transformers

Effective Parameter Sharing with Layer-wise LoRA

https://arxiv.org/abs/2410.20672

반복 Transformer와 가중치 공유의 표현력 한계를 참고한다.

### GPT-2

Language Models are Unsupervised Multitask Learners

https://github.com/openai/gpt-2

언어모델 학습 및 초기 성능 평가의 기준으로 사용한다.

각 선행 연구의 실제 구현 및 한계를 확인한다. 논문에서 검증되지 않은 결과를 기정사실로 취급하지 않는다.

---

## 20. 최종 작업 지시

먼저 기존 저장소와 실행 환경을 조사한다.

이후 TeleNeuron Roop 001 (540)의 핵심 아키텍처를 실제 코드로 구현하고, 최소 검증을 수행한다.

구현 과정에서 발생하는 기술적 문제는 프로젝트의 근본적인 목적을 훼손하지 않는 범위에서 해결한다.

특히 다음 세 가지를 다른 일반적인 방식으로 조용히 대체하지 않는다.

1. 이전 연산 결과와 변조 상태에 기반한 재귀적 동적 가중치 갱신.
2. 가중치 전체의 재생성을 방지하는 상대값 기반 연산.
3. 추론 중 실제로 갱신되며 다음 연산 방식에도 영향을 미치는 Titans Neural Memory.

본 학습을 수행할 하드웨어에 접근할 수 없다면 구현, 최소 검증 및 재현 가능한 학습 명령을 완료하고 실제 학습 여부를 명시한다.

완료 후 구현된 아키텍처, 실제 파라미터 수, 검증 결과, 변경 사항, 알려진 문제 및 실행 명령을 보고한다.

**TeleNeuron Roop 001 (540)의 궁극적인 평가 기준은 기존 Transformer의 단순한 경량화가 아니라, 공유 가중치와 상대적인 변화량을 활용하여 자신의 연산 방식을 동적으로 구성하는 언어모델의 실현 가능성이다.**