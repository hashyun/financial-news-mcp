# tail-risk-allocation

불확실성 국면에 따라 자산 수익률의 꼬리가 얼마나 달라지는지 극단값 이론(EVT)으로 추정하고, 그 추정치를 자산 비중으로 연결한다.

흐름은 이렇다.

1. 경제정책 불확실성 지수(EPU)로 지금이 어느 국면인지 정한다.
2. 자산별 손실 꼬리를 GPD로 추정한다. 임계값은 하나로 두고 국면마다 초과확률과 (ξ, β)를 따로 추정한다.
3. 국면 간 꼬리가 정말 다른지 가능도비로 검정한다. 국면 경계를 사람이 정하지 않고 트리가 찾게 할 수도 있다.
4. 국면별 결합 시나리오를 만들어 ES(기대손실) 기준 비중을 계산한다. 꼬리위험 예산, 최소 CVaR, 그리고 기준선 세 가지(동일가중, 60/40, 변동성 ERC).
5. 내 보유 종목을 넣으면 현재 국면과 평온 국면의 VaR·ES, 종목별 꼬리 기여도를 보여준다.

주 출력은 현재 시점의 국면, 꼬리 추정치, 비중이다. 워크포워드 백테스트는 추정 방식이 표본 밖에서 맞는지 확인하는 보조 자료다.

계산 결과를 보여주는 도구이고 투자 권유가 아니다.

## 먼저 알아둘 것

**실데이터 로더(Yahoo, FinanceDataReader, FRED)는 이 프로젝트를 만든 환경에서 한 번도 실행하지 못했다.** 빌드 환경이 시장 데이터 호스트에 접속할 수 없었다. 그래서

- 아래 출력 예시와 검증 수치는 전부 시드를 고정한 합성 데이터에서 나온 것이다. 합성 데이터에는 "불확실성이 높을수록 꼬리가 두껍다"는 구조를 일부러 심어 놓았으므로, 거기서 국면 차이가 잡힌다는 것은 방법이 작동한다는 뜻이지 실제 시장이 그렇다는 증거가 아니다.
- 네트워크 로더는 가짜 모듈을 끼워 코드 경로와 캐시만 테스트했다. 기본 설정의 티커(`^KS11`, `^GSPC`, `IEF`, `TLT`, `GLD`)와 예시 포트폴리오의 티커도 실제로 내려받아 확인한 적이 없다.
- `source: csv` 경로(가격 CSV + EPU 파일)는 합성 데이터를 파일로 저장한 뒤 끝까지 돌려 확인했다.

처음 실데이터로 돌릴 때는 로더 쪽에서 오류가 날 수 있다고 보고 시작하는 게 맞다.

## 실행

```bash
cd projects/tail-risk-allocation
pip install -e ".[dev]"            # 실데이터까지 쓰려면 ".[dev,data]", 그림은 ".[plot]"
pytest -q                          # 네트워크 없이 통과, 89개, 10~15초

python -m tail_risk_allocation report --demo                 # 합성 데이터, 약 10초
python -m tail_risk_allocation report --demo --plots         # 임계값 진단 그림까지 (matplotlib 필요)
python -m tail_risk_allocation report --config examples/config.example.yaml
python -m tail_risk_allocation report --config my.yaml --portfolio portfolio.local.yaml
```

설치 없이 돌리려면 `PYTHONPATH=src python3 -m tail_risk_allocation report --demo`.

결과는 터미널 요약과 `out/tail_risk_report_<기준일>.md`로 나온다. 월 1회 돌려서 보는 방식을 기준으로 만들었다.

### 내 포트폴리오

`examples/portfolio.example.yaml`을 `portfolio.local.yaml`로 복사해서 실제 보유 내역을 적는다. `*.local.yaml`은 gitignore 대상이다. 저장소에는 지어낸 예시만 있다.

```yaml
base_currency: KRW
holdings:
  - name: 국내 대형주 ETF
    ticker: 069500.KS
    value: 14000000
    demo_asset: KR_EQ      # --demo 에서만 쓰는 합성 자산 이름
  - name: 현금
    ticker: CASH           # 수익률 0 으로 처리
    value: 3000000
```

`--portfolio`를 주지 않으면 실데이터 실행에서는 `portfolio.local.yaml`이 있을 때만, `--demo`에서는 예시 파일을 쓴다.

### 데이터 소스

| 항목 | 설정 | 비고 |
|---|---|---|
| 가격 | `data.source: yahoo \| fdr \| csv \| synthetic` | `csv`는 첫 열 날짜, 나머지 열이 티커(또는 자산 이름)인 넓은 형식 |
| 미국 EPU 일별·월별 | `epu.source: fred`, `series: USEPUINDXD` 또는 `USEPUINDXM` | pandas-datareader가 없거나 실패하면 FRED 공개 CSV 주소로 받는다 |
| 한국 EPU | `epu.source: csv`, `path: <받아 둔 파일>` | policyuncertainty.com 파일(Year, Month, 값) 또는 FRED 내보내기 형식. FRED의 `KOREAEPUINDXM`을 `series`로 지정해도 된다 |

월별 지수는 해당 월 값이 다음 달에야 알려진다고 보고 한 달 밀어서 쓴다. 일별 지수는 후행 21일 평균을 쓰고 하루 늦춘다. 내려받은 데이터는 `data/`에 CSV로 캐시한다.

## 출력 예시 (`--demo`, 합성 데이터)

```
[tail-risk-allocation] 2025-12-31 기준  (합성 데이터 demo)
현재 국면: 상승(elevated), 20영업일째 | 국면 판정값 116.0 (백분위 65%)

자산별 꼬리 (ES 99%, 1일): 현재 국면 vs 평온 국면
  KR_EQ      xi +0.14 [+0.01, +0.30]  ES 3.66% vs 2.82%  국면차 p=0.010
  US_EQ      xi +0.20 [-0.01, +0.51]  ES 3.29% vs 2.53%  국면차 p=0.184
  KR_BOND    xi +0.04 [-0.07, +0.19]  ES 1.07% vs 0.89%  국면차 p=0.005
  US_BOND    xi +0.04 [-0.07, +0.18]  ES 1.55% vs 1.25%  국면차 p=0.005
  GOLD       xi +0.03 [-0.09, +0.19]  ES 3.12% vs 2.76%  국면차 p=0.055

현재 국면 비중 (ES 97.5% 기준)
                                     KR_EQ     US_EQ   KR_BOND   US_BOND      GOLD       ES
  꼬리위험 예산 (ES 기여도)           9.9%      8.9%     39.4%     29.0%     12.8%    1.04%
  최소 CVaR (LP)                      3.1%      5.9%     40.0%     40.0%     11.0%    0.94%
  동일가중                           20.0%     20.0%     20.0%     20.0%     20.0%    1.59%
  60/40                              30.0%     30.0%     20.0%     20.0%      0.0%    2.05%
  변동성 ERC                         10.1%      9.1%     40.3%     26.4%     14.1%    1.05%

내 포트폴리오 (43,000,000 KRW)
  상승(elevated)        99%  VaR 2.32%  ES 2.83% [2.56%, 3.31%]
  상승(elevated)      99.5%  VaR 2.68%  ES 3.18% [2.83%, 3.87%]
  평온(calm)            99%  VaR 1.85%  ES 2.23% [2.09%, 2.45%]
  평온(calm)          99.5%  VaR 2.12%  ES 2.50% [2.31%, 2.79%]
  꼬리 기여 상위: 국내 개별주 A 41%, 국내 대형주 ETF 34%, 미국 주식 ETF 23%

이 리포트는 투자 권유가 아니라 계산 결과다.
```

마크다운 리포트의 자산별 표는 이런 모양이다 (대괄호는 95% 프로파일 가능도 구간).

| 국면 | 일수 | 초과수 | ξ | VaR 99% | ES 99% |
|---|---|---|---|---|---|
| 평온(calm) | 2515 | 353 | -0.01 [-0.10, 0.10] | 2.31% [2.18%, 2.48%] | 2.82% [2.61%, 3.17%] |
| 상승(elevated) (현재) | 1509 | 249 | 0.14 [0.01, 0.30] | 2.75% [2.50%, 3.13%] | 3.66% [3.16%, 4.68%] |
| 스트레스(stress) | 1006 | 153 | 0.17 [0.02, 0.38] | 3.13% [2.75%, 3.77%] | 4.36% [3.58%, 6.25%] |

리포트 전체 구성: 1 현재 국면, 2 자산별 꼬리 추정(국면별), 3 국면 간 차이 검정, 4 오늘 변동성 기준 조건부 EVT, 5 트리가 찾은 분할, 6 꼬리 의존성, 7 비중(현재 국면, 국면별), 8 내 포트폴리오, 9 워크포워드 검증, 10 읽을 때 주의.

이 예시에서 꼬리위험 예산 비중과 변동성 ERC 비중이 거의 같다는 점은 그대로 봐야 한다. 합성 데이터가 다변량 t 분포라 타원형에 가깝고, 그런 분포에서는 ES가 변동성에 비례한다. 두 방법이 갈리려면 자산마다 꼬리 모양이나 꼬리 의존성이 달라야 한다.

## 방법

### EVT 핵심 (`gpd.py`, `pot.py`, `threshold.py`, `decluster.py`)

- **GPD 적합.** 최대가능도. θ = ξ/β에 대한 1차원 프로파일 가능도(Davison 1984, Grimshaw 1993)를 격자로 훑고 Brent로 다듬는다. 초기값이 필요 없다. ξ는 기본 [-0.5, 2] 범위로 제한하고 경계에 걸리면 `at_bound`로 표시한다. 확률가중적률(Hosking & Wallis 1987) 추정량은 교차 확인용으로 따로 둔다. 표준오차는 기대정보행렬의 역행렬(Smith 1987).
- **꼬리 추정량.** 임계값 u, 초과확률 ζ = N_u/n 일 때
  VaR_q = u + (β/ξ)[((1-q)/ζ)^(-ξ) - 1],  ES_q = VaR_q/(1-ξ) + (β - ξu)/(1-ξ)  (McNeil, Frey & Embrechts 2005, 7.2.3절).
- **신뢰구간.** 기본은 프로파일 가능도 구간이다. GPD 가능도를 (VaR_q, ξ) 또는 (ES_q, ξ)로 다시 써서 ξ를 프로파일한다. 꼬리가 두꺼우면 위쪽이 길게 늘어나는 비대칭 구간이 나온다. ζ는 고정값으로 취급한다. 부트스트랩 구간(`bootstrap_tail_ci`)은 표본 전체를 재표집해 초과 개수의 변동까지 반영하고, `block` 옵션으로 원형 블록 부트스트랩을 쓸 수 있다.
- **임계값 선택 도구.** 평균잔여수명 그림, 임계값별 모수 안정성(ξ와 수정 척도 β - ξu), 자동 규칙 하나.
  자동 규칙(`select_threshold(method="stability")`)은 모수 안정성 그림을 숫자로 읽는 방식이다. 후보 임계값 u_k의 ξ_k가 더 높은 후보들의 ξ_j와 어긋나지 않으면 u_k를 받아들이고, 받아들여진 것 중 가장 낮은 임계값을 쓴다. 어긋남은 z = (ξ_j - ξ_k) / sqrt((1+ξ_k)²(1/N_j - 1/N_k))로 재고 기본 기준은 |z| ≤ 2.5다. GPD가 u_k 위에서 맞다면 ξ_k가 효율 추정량이고 ξ_j는 같은 자료의 부분집합을 쓰는 덜 효율적인 추정량이라 차이의 분산이 분산의 차가 된다는 Hausman(1978)의 논리를 빌렸다. 이름 붙은 기존 절차가 아니라 이 프로젝트에서 만든 선별 규칙이다. 다중비교 보정은 없다.
- **군집 제거.** runs 방식(Coles 2001, 5.3절)과 극단지수 runs 추정량. 리포트 기본값은 군집 제거 없이 모든 초과분으로 적합하고 극단지수만 진단값으로 보여준다. 1일 주변분포의 분위수가 목표라서다. `fit_pot(decluster_runs=...)`로 군집 최대값만 쓸 수 있고, 그때도 ζ는 전체 초과 개수로 계산한다.
- **조건부 EVT** (`volfilter.py`, `conditional.py`). McNeil & Frey(2000) 방식. 변동성 필터(GARCH(1,1) 가우시안 QML 또는 EWMA λ=0.94)로 표준화한 잔차에 GPD를 맞추고 다음 날 변동성 예측치를 곱한다. 원 논문은 AR(1)-GARCH(1,1)인데 여기서는 평균을 상수로 뒀다.

### 국면별 꼬리 (`regimes.py`, `tree.py`)

- **분위수 국면.** 평활한 로그 EPU의 표본 분위수(기본 50%, 80%)로 평온/상승/스트레스를 나눈다.
- **공통 임계값.** 임계값은 전체 표본에서 하나를 정한다. 국면마다 임계값을 따로 잡으면 스트레스 국면의 초과 관측이 오히려 줄고 국면끼리 손실 크기를 비교하기 어렵다. 초과 관측이 25개(기본) 미만인 국면은 초과확률만 자기 것을 쓰고 (ξ, β)는 전체 표본 것을 빌린다. 리포트에 `*`로 표시된다.
- **검정.** (ξ, β)가 국면 간 같다는 가능도비 검정(자유도 2(R-1)), ξ만 같다는 검정(자유도 R-1), 초과확률이 같다는 χ² 검정. 첫 번째는 모수적 부트스트랩 p값도 같이 낸다.
- **트리 분할기** (`GPDTree`). 공변량과 초과분만 받는 범용 구현이다. 각 노드에서 모든 공변량의 후보 분할점에 대해 "자식 둘의 GPD 로그가능도 합 - 부모 로그가능도"를 계산해 가장 큰 분할을 고른다. 자식 노드 최소 초과 개수 제약이 있다. 분할점을 탐색해서 얻은 가능도비는 χ²(2)를 따르지 않으므로 정지 기준을 세 가지 뒀다.
  - `bic` (기본): 2·gain > 3·log(n). 3은 GPD 모수 2개와 분할점 1개.
  - `lrt`: χ²(2) p값에 후보 분할 수만큼 Bonferroni 보정.
  - `permutation`: 노드 안에서 공변량 행을 섞어 최대 gain의 분포를 직접 만든다. 탐색 과정을 그대로 반영하지만 느리다.
  리포트에서는 평활 로그 EPU와 그 63일 변화를 공변량으로 주고, 트리가 고른 분할점을 분위수 경계와 나란히 보여준다.

### 의존성과 시나리오 (`dependence.py`, `scenarios.py`)

- **꼬리 의존 계수.** 수준 q에서의 경험적 추정량 λ̂(q) = #{두 손실 모두 상위 (1-q)} / k (Schmidt & Stadtmüller 2006)를 국면 안에서 순위를 매겨 계산한다. 독립이면 0이 아니라 약 1-q가 나온다.
- **결합 시나리오: 필터드 역사적 시뮬레이션(FHS)을 골랐다.** 자산별 변동성 필터 잔차 벡터를 해당 국면의 날짜에서 통째로 복원추출하고(Barone-Adesi 외 1999), 주변분포는 가운데는 경험분포, 양쪽 꼬리는 GPD로 둔다. 뽑힌 날의 순위를 순위 칸 안에서 균등하게 흔든 뒤 이 분위수 함수에 넣기 때문에 순위 구조(경험적 코퓰라)는 유지되고, 표본 최댓값보다 큰 값도 나올 수 있다.
  t-코퓰라 대신 이걸 고른 이유는 셋이다.
  1. t-코퓰라는 자유도 하나로 모든 자산 쌍의 꼬리 의존을 정하고 위아래 꼬리가 대칭이다. 주식-주식과 주식-채권의 꼬리 의존이 같을 이유가 없고, 손실 쪽이 더 강한 비대칭도 표현하지 못한다.
  2. 국면별로 나누면 표본이 500~2500일이다. 여기서 코퓰라 자유도를 추정하면 불확실성이 크고, 그 불확실성이 결과에 드러나지 않는다.
  3. 조건부 EVT와 같은 필터를 쓰므로 "지금 변동성"을 시나리오에 그대로 곱할 수 있다.
  대가는 분명하다. 그 국면의 과거에 없던 순위 조합(예: 모든 자산이 동시에 사상 최악)은 만들어지지 않는다.
- 변동성 수준은 두 가지다. 국면별 비중 표는 그 국면 날짜들의 필터 변동성 RMS를, 현재 비중 표는 다음 날 변동성 예측치를 쓴다. 기대수익률은 0으로 둔다. 일별 표본평균은 잡음에 가깝다.

### 배분 (`allocation.py`)

- **ES와 Euler 기여도.** 시나리오 ES는 Acerbi-Tasche 형태(경계 시나리오에 분수 가중)로 계산하고, 기여도는 w_i·E[-R_i | 꼬리]다. 합이 포트폴리오 ES와 정확히 같다.
- **꼬리위험 예산.** 각 자산의 ES 기여도가 같도록(또는 `allocation.budgets` 비율대로) 하는 비중. min ES(y) - Σ b_i log y_i 를 풀고(Roncalli 2013), 시나리오 ES가 구간별 선형이라 고정점 반복으로 다듬는다.
- **최소 CVaR.** Rockafellar & Uryasev(2000)의 선형계획을 `scipy.optimize.linprog`(HiGHS)로 푼다. 롱온리, 자산별 상하한(기본 0~40%).
- **기준선.** 동일가중, 60/40(`class: equity`와 `bond`에 균등 배분), 변동성 ERC(Maillard 외 2010).

### 내 포트폴리오 (`portfolio.py`)

현재 비중을 과거 수익률에 적용한 가상 손실 이력에 국면별 POT를 적용해 99%, 99.5% VaR·ES와 프로파일 구간을 낸다. 종목별 꼬리 기여도는 국면 시나리오에서 Euler 분해로 구한다. 기여도는 시나리오 ES의 분해라 표의 EVT ES와 수치가 조금 다를 수 있어 비중(%)으로만 보여준다.

### 워크포워드 검증 (`backtest.py`)

직전 1000일로 추정하고 이후 21일의 1일 VaR을 예측한다. 임계값은 창마다 고정 분위수(90%)라 임계값을 사후에 고르는 문제가 없다. 국면별 EVT는 창 안의 공변량 분위수로 경계를 정하고, 예측일의 국면은 그 전날까지의 값으로 정한다. 비교 대상은 정규분포, 역사적 시뮬레이션, EWMA+정규다. Kupiec 비율 검정과 Christoffersen 독립성 검정, 초과일 평균 손실 대 ES 예측 비율을 낸다. "미래 수익률을 바꿔도 그 이전 예측이 변하지 않는다"는 것을 테스트로 확인한다.

## 검증한 것

테스트 89개(`pytest -q`, 10~15초)가 다음을 확인한다.

- GPD 모수 복원, scipy `genpareto`와 로그가능도 일치, Student-t 꼬리지수 1/ν.
- VaR·ES 공식이 GPD 닫힌 해와 일치, Student-t의 VaR·ES 닫힌 해 근사.
- 프로파일 구간의 포함률, 국면 검정의 크기, 트리가 심어 둔 분할을 찾는지와 동질 자료를 쪼개지 않는지.
- ES 기여도의 합, LP 해의 제약 충족과 표본 내 최적성(기준선·무작위 포트폴리오 대비), 꼬리위험 예산의 기여도 일치.
- 변동성 필터·불확실성 지수 정렬·워크포워드에 미래 정보가 섞이지 않는 것.

테스트보다 반복 수를 늘려 따로 돌린 시뮬레이션 결과는 다음과 같다. 전부 정확한 GPD 또는 t 분포에서 뽑은 독립 표본이라 실제 수익률보다 유리한 조건이다.

| 항목 | 설정 | 결과 |
|---|---|---|
| 95% 프로파일 구간 포함률 | GPD(ξ=0.2), n=1500, 초과 150개, 300회 | VaR 99% 0.93, ES 99% 0.95, ξ 0.95 |
| 같은 구간, 모형이 근사일 때 | t(4), n=2500, 초과 125개, 300회 | VaR 99% 0.90, ES 99% 0.95 |
| 국면 동일성 LR 검정 크기(명목 5%) | 3개 국면, 초과 120/80/60개, 400회 | (ξ, β) 0.075, ξ 0.08 |
| 트리의 잘못된 분할 비율 | 동질 GPD, 초과 300개, 공변량 2개, 200회 | bic 0.01, lrt 0.035 |
| 트리가 심은 분할을 찾는 비율 | ξ 0.05→0.45, β 1→2, 초과 400개, 100회 | 1.00 (분할점 ±0.1 이내) |
| 임계값 자동 규칙이 맞는 임계값을 버리는 비율 | 정확한 GPD, n=3000, 후보 15개, 200회 | 0.17 |

LR 검정은 χ² 근사로 보면 명목 5%에서 7~8%를 기각한다. 초과 관측이 수십 개일 때 약간 과하게 기각한다는 뜻이고, 그래서 리포트에 부트스트랩 p값을 같이 싣는다.

## 한계

**국면별 초과 관측이 적다.** 10~20년 일별 자료를 세 국면으로 나누면 국면당 초과 관측은 수십에서 수백 개다. 데모에서 ξ의 95% 구간 폭은 0.2~0.7이고, ES 99.5%의 상한은 점추정치의 두 배를 넘기도 한다. ξ가 1에 가까우면 ES 상한이 발산한다. 국면 간 ξ 구간이 겹치면 "꼬리지수가 다르다"고 말할 수 없다. 데모에서도 (ξ, β) 동시 검정은 기각되는데 ξ만의 검정은 기각되지 않는 자산이 있다. 그 경우 달라진 것은 꼬리 모양이 아니라 척도(변동성)일 수 있다.

**임계값에 민감하다.** 임계값을 바꾸면 ξ와 높은 분위수가 움직인다. 자동 규칙은 그림을 대신 읽어 주는 휴리스틱일 뿐이고, 시뮬레이션에서 맞는 임계값을 17% 비율로 버렸고, 모든 낮은 후보가 기각되면 가장 높은 후보로 올라간다. 국면이 섞인 자료는 임계값이 올라갈수록 스트레스 국면 관측의 비중이 커져 ξ가 계속 올라가는 모양이 되기 쉽고, 이때 단일 GPD의 "안정 구간"은 애초에 없을 수 있다. `--plots`로 그림을 직접 보고 `threshold_method: quantile`과 결과를 비교하는 것이 좋다.

**국면 라벨은 표본 내에서 추정했다.** 분위수 경계와 트리 분할은 전체 표본으로 정한다. 2~8절의 국면별 수치는 그래서 표본 내 결과다. 경계를 창 안에서만 정하는 워크포워드(9절)만 표본 외 결과이고, 데모의 동일가중 유니버스에서 99.5% VaR 초과는 기대 20.2회에 국면별 EVT 27회, 단순 EVT 19회였다. 국면을 나눈다고 예측이 자동으로 좋아지지 않는다. 또 EPU로 읽은 국면은 실제 상태를 잡음 섞어 본 것이라 국면 간 차이가 희석된다. 합성 데이터에서 참 상태로 나누면 잡히는 차이가 지수 기반 국면으로는 유의하지 않게 나오는 경우가 있다.

**EPU 자료는 사후에 바뀐다.** EPU는 신문 기사 집계를 정규화한 값이라 대상 신문이나 정규화 기간이 바뀌면 과거 값도 다시 계산된다. 오늘 내려받은 과거 시계열은 당시에 알 수 있던 값이 아니다. 발표 시차는 월별 한 달, 일별 하루로 가정했는데 실제 시차와 다를 수 있다. 한국 EPU는 월별뿐이라 국면이 한 달 단위로만 바뀐다. 미국 EPU로 한국 자산의 국면을 정하는 것도 가정이다. 리포트의 "현재 국면"은 이런 자료의 최신 값에 달려 있고, 다음 달에 그 값이 수정될 수 있다.

**독립 가정.** 프로파일 구간, LR 검정, 초과확률 검정은 초과 관측이 서로 독립이라고 본다. 변동성 군집이 있으면 구간은 실제보다 좁고 p값은 실제보다 작다. 프로파일 구간은 초과확률 ζ의 표본오차도 무시한다. 블록 부트스트랩 구간은 구현돼 있지만 리포트 기본값이 아니다. 전체 표본 모수를 빌린 국면(`*`)의 구간은 그 국면 고유의 불확실성을 담지 않는다.

**트리.** 탐욕적 분할이고 노드마다 따로 판정하므로 트리 전체의 오류율은 통제하지 않는다. BIC 벌점 3·log(n)은 시뮬레이션에서 보수적이었지만 이론적으로 유도한 값이 아니다. 가지치기는 없다. 결측 공변량은 처리하지 않는다.

**시나리오와 비중.**
- 1일 손실 분포로 계산한 비중이다. 월 1회 리밸런싱한다면 보유 기간과 위험 측정 기간이 다르다.
- 국면별 표는 국면 평균 변동성 하나를 곱하므로 국면 안의 변동성 변화가 빠진다.
- 기대수익률을 0으로 두므로 최소 CVaR은 위험이 가장 낮은 자산으로 몰리고, 결과는 상한 제약(기본 40%)이 사실상 정한다.
- 거래비용, 세금, 환헤지 비용은 없다.
- 꼬리위험 예산은 분포가 타원형에 가까우면 변동성 ERC와 거의 같은 답을 낸다.

**자료 정렬.** 휴장일이 다른 시장은 최대 3일 앞 값으로 채운 뒤 수익률을 계산한다. 한국과 미국은 장 마감 시각이 달라 같은 날짜의 수익률이 같은 정보를 반영하지 않는다. 그래서 한-미 자산 간 상관과 꼬리 의존은 실제보다 낮게 나온다. 환율 변환은 하지 않는다. 달러 자산은 달러 수익률 그대로다. `^KS11` 같은 지수는 배당을 뺀 가격지수다.

**내 포트폴리오.** 현재 비중을 과거에 그대로 적용한 가상 이력이다. 상장 기간이 짧은 종목이 하나 있으면 전체 표본이 그 길이로 줄어든다. 개별 종목의 고유 사건(실적, 공시)은 EPU 국면과 무관하게 일어난다.

**변동성 모형.** GARCH(1,1)은 평균 상수, 가우시안 QML, 레버리지 효과 없음. EWMA λ는 0.94 고정이다.

## 설정

기본값은 `src/tail_risk_allocation/config.py`, 예시는 `examples/config.example.yaml`. 자주 바꿀 만한 것:

| 키 | 기본 | 뜻 |
|---|---|---|
| `regimes.quantiles` | `[0.5, 0.8]` | 국면 경계 분위수. `[0.7]`처럼 하나만 주면 두 국면 |
| `evt.threshold_method` | `stability` | `quantile`이면 `threshold_quantile` 고정 |
| `evt.threshold_min_exceedances` | 100 | 후보 임계값이 전체 표본에서 남겨야 하는 초과 개수 |
| `evt.min_exceedances` | 25 | 국면별 최소 초과 개수 |
| `evt.lr_bootstrap` | 200 | LR 검정 부트스트랩 횟수 |
| `tree.criterion` | `bic` | `lrt`, `permutation` |
| `scenarios.vol_model` | `ewma` | `garch`, `none`(필터 없이 국면별 원수익률) |
| `allocation.level` | 0.975 | 배분에 쓰는 ES 수준 |
| `allocation.upper` | 0.40 | 최소 CVaR의 자산별 상한 |
| `allocation.budgets` | 없음(균등) | 자산별 꼬리위험 예산 |

## 코드 구조

```
src/tail_risk_allocation/
  gpd.py          GPD 분포 함수, MLE, PWM
  pot.py          POT 꼬리 추정량, VaR/ES, 프로파일·부트스트랩 구간
  threshold.py    평균잔여수명, 모수 안정성, 자동 임계값 규칙
  decluster.py    runs 군집 제거, 극단지수
  volfilter.py    EWMA, GARCH(1,1) 필터
  conditional.py  조건부 EVT (McNeil-Frey)
  regimes.py      불확실성 지수 정렬, 분위수 국면, 국면별 적합, LR 검정
  tree.py         GPD 가능도 기반 트리 분할기
  dependence.py   꼬리 의존 계수
  scenarios.py    국면별 FHS 시나리오 (GPD 꼬리)
  allocation.py   ES 기여도, 꼬리위험 예산, 최소 CVaR LP, 기준선
  portfolio.py    내 포트폴리오 분석
  backtest.py     워크포워드 VaR 검증
  data.py         가격·EPU 로더, 합성 시장
  analysis.py     전체 파이프라인
  report.py       마크다운 리포트, 터미널 요약
  plots.py        임계값 진단 그림 (선택)
  cli.py, config.py
```

다른 프로젝트의 코드를 import 하지 않는다. 이 폴더만 떼어 내도 돌아간다.

## 참고문헌

- Acerbi, C., Tasche, D. (2002). On the coherence of expected shortfall. *Journal of Banking & Finance* 26.
- Baker, S., Bloom, N., Davis, S. (2016). Measuring economic policy uncertainty. *Quarterly Journal of Economics* 131(4).
- Barone-Adesi, G., Giannopoulos, K., Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. *Journal of Futures Markets* 19.
- Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review* 39.
- Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer.
- Embrechts, P., Klüppelberg, C., Mikosch, T. (1997). *Modelling Extremal Events*. Springer.
- Grimshaw, S. (1993). Computing maximum likelihood estimates for the generalized Pareto distribution. *Technometrics* 35(2).
- Hosking, J., Wallis, J. (1987). Parameter and quantile estimation for the generalized Pareto distribution. *Technometrics* 29(3).
- Hothorn, T., Hornik, K., Zeileis, A. (2006). Unbiased recursive partitioning. *JCGS* 15.
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives* 3.
- Maillard, S., Roncalli, T., Teiletche, J. (2010). The properties of equally weighted risk contribution portfolios. *Journal of Portfolio Management* 36(4).
- McNeil, A., Frey, R. (2000). Estimation of tail-related risk measures for heteroscedastic financial time series. *Journal of Empirical Finance* 7.
- McNeil, A., Frey, R., Embrechts, P. (2005). *Quantitative Risk Management*. Princeton University Press.
- Rockafellar, R. T., Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk* 2(3).
- Roncalli, T. (2013). *Introduction to Risk Parity and Budgeting*. Chapman & Hall.
- Schmidt, R., Stadtmüller, U. (2006). Non-parametric estimation of tail dependence. *Scandinavian Journal of Statistics* 33.
- Smith, R. (1987). Estimating tails of probability distributions. *Annals of Statistics* 15.
- Zeileis, A., Hothorn, T., Hornik, K. (2008). Model-based recursive partitioning. *JCGS* 17.
