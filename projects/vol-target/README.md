# vol-target

보유 종목의 **지금 변동성 예측**과, 그 예측에서 나오는 **포지션 크기**를 계산한다.
한 달에 한 번 돌려서 "지금 변동성이 평소 대비 어느 수준인지, 목표 위험에 맞추려면 비중을 얼마로 해야 하는지"만 보는 용도다.
과거 성과표를 만드는 도구가 아니다. 백테스트는 예측 모형이 쓸 만한지 확인하는 보조 자료로만 들어 있다.

주식 몇 종목에 집중된 포트폴리오 + 채권 ETF 구성을 기준으로 만들었다.

## 무엇을 계산하나

| 블록 | 내용 | 파일 |
|---|---|---|
| 데이터 | OHLC 로더 `source = yahoo / fdr / csv / synthetic`. 합성 데이터는 GJR-GARCH 분산 과정 위에서 일중 경로를 만들어 고가·저가와 종가 수익률이 같은 분산에서 나온다 | `data.py` |
| 범위 추정량 | Parkinson, Garman-Klass, Rogers-Satchell + 야간 갭 | `estimators.py` |
| 변동성 예측 | EWMA(RiskMetrics), GARCH(1,1), GJR-GARCH(1,1), HAR. 모두 `forecast(h)` 로 h일 앞 연율 변동성을 준다 | `models.py` |
| 예측 평가 | 워크포워드 표본외 예측, QLIKE, MSE, Mincer-Zarnowitz 회귀, Diebold-Mariano 검정 | `evaluation.py` |
| 변동성 타게팅 | 노출 = 목표 / 예측, 상한, 무거래 구간, 평활 | `targeting.py` |
| 위험예산 | 동일위험기여, 사용자 지정 예산 (롱온리) | `risk_budget.py` |
| 포지션 크기 | 포트폴리오 변동성 목표 또는 최대손실 한도 → 종목별 제안 비중, 현재 비중과의 차이 | `sizing.py` |
| 리포트 | 터미널 요약 + `out/` 마크다운 | `report.py`, `cli.py` |

### 모형 메모

- **EWMA**: `s²(t+1) = λ s²(t) + (1-λ) r²(t)`, λ = 0.94. 기간구조가 평평하다 (1일 예측 = 21일 예측).
- **GARCH / GJR-GARCH**: 가우시안 준최우도를 scipy(SLSQP)로 직접 최대화한다. `arch` 패키지에 의존하지 않는다.
  제약은 ω > 0, α ≥ 0, β ≥ 0, α + γ ≥ 0, 지속성 α + β + γ/2 < 1 (상한 0.9995).
  분산 재귀는 1차 IIR 필터라서 `scipy.signal.lfilter` 로 계산한다. 다기간 예측은 장기 평균으로 돌아가는 닫힌 꼴을 쓴다.
- **HAR**: Garman-Klass 일간 분산(+ 야간 갭 제곱)을 일·주·월 평균에 회귀. 다기간은 직접 회귀.
  범위 추정량은 종가-종가 분산보다 낮게 나오는 경향이 있어, 추정 표본의 `mean(r²)/mean(범위 분산)` 비율을 곱해 수준을 맞춘다.
- **사용 모형**: 기본값 `mean` 은 네 모형 분산 예측의 단순 평균이다. `max` 로 두면 가장 높은 값을 쓴다 (보수적).

출처는 각 함수 주석에 적었다: RiskMetrics (1996), Bollerslev (1986), Glosten-Jagannathan-Runkle (1993), Corsi (2009),
Parkinson (1980), Garman-Klass (1980), Rogers-Satchell (1991), Patton (2011), Mincer-Zarnowitz (1969), Diebold-Mariano (1995),
Harvey-Leybourne-Newbold (1997), Moreira-Muir (2017), Spinu (2013), Maillard-Roncalli-Teiletche (2010), McNeil-Frey-Embrechts (2015).

### 포지션 크기를 정하는 방식

1. 종목별 예측 변동성과 상관행렬(5일 수익률 기준, 단위행렬 쪽으로 10% 축소)로 공분산을 만든다.
2. 목표 변동성을 정한다. `target_vol` 과, 손실 한도(`loss_budget`)를 변동성으로 환산한 값 중 낮은 쪽.
   손실 한도 환산: `ES배수 × σ × sqrt(h/252) ≤ max_loss`. ES 배수는 정규 또는 분산 1 로 맞춘 Student-t.
3. 제안 두 가지를 낸다.
   - **A (구성 유지)**: 종목 간 비율은 그대로 두고 위험자산 전체 크기만 줄이거나 늘린다.
   - **B (위험예산)**: 위험기여가 예산과 같아지는 비중을 구한 뒤 목표에 맞춘다. 예산을 안 주면 동일위험기여.
4. 위험자산 합 상한(`max_leverage`), 종목별 상한(`max_weight`)을 넘는 부분은 현금으로 돌린다.

## 설치와 실행

Python 3.10 이상.

```bash
cd projects/vol-target
pip install -e ".[dev]"          # 테스트까지
pip install -e ".[data]"         # 실제 데이터(yfinance, FinanceDataReader)를 쓸 때

# 합성 데이터로 바로 실행 (네트워크 불필요)
python -m vol_target report --demo

# 내 포트폴리오
cp examples/portfolio.example.yaml portfolio.local.yaml   # 실제 보유 내역은 여기에만 적는다
python -m vol_target report --portfolio portfolio.local.yaml
```

옵션: `--out 폴더` (기본 `out`), `--no-eval` (표본외 검증 생략, 빠름), `--config` 는 `--portfolio` 와 같다.
`--demo --portfolio 파일` 처럼 같이 쓰면 그 파일의 종목 구성에 합성 데이터를 쓴다.

설치하지 않고 돌릴 때:

```bash
PYTHONPATH=src python3 -m vol_target report --demo
PYTHONPATH=src python3 -m pytest -q
```

`*.local.yaml` 은 저장소 `.gitignore` 에 들어 있어 커밋되지 않는다. 내려받은 가격은 `data/` 에 12시간 캐시된다.

### 설정 파일

`examples/portfolio.example.yaml` 참고. 종목마다 `weight`(비중) 또는 `value`(금액) 중 한 가지로 적는다.
위험예산은 `settings.class_budgets` (자산군별) 또는 종목별 `risk_budget` 으로 준다.

CSV 를 쓰려면 `source: csv`, `csv_dir: 폴더` 로 두고 `<티커>.csv` (첫 열 날짜, open/high/low/close 열)를 넣는다.

## 출력 예시

`python -m vol_target report --demo` (합성 데이터. 숫자는 실제 시장과 무관하다)

```
[vol_target] 기준일 2026-11-30 | 데이터 synthetic | 21일 예측, 모형 mean

                EWMA  GARCH    GJR    HAR     사용 백분위    노출
DEMO_STOCK_A   27.1%  27.6%  30.8%  32.8%  29.7%  44  0.51
DEMO_STOCK_B   31.0%  34.3%  33.6%  35.2%  33.6%  17  0.45
DEMO_STOCK_C   26.3%  24.5%  25.0%  27.3%  25.8%  84  0.58
DEMO_BOND_10Y  12.8%  12.2%  12.1%  12.2%  12.3%  75  1.00
DEMO_BOND_3Y    6.8%   8.0%   7.9%   8.2%   7.8%  10  1.00

포트폴리오 예측 변동성 15.5% / 적용 목표 7.6% / 손실지표 현재 12.2% (한도 6.0%)
                  현재   A 제안     A 차이   B 제안     B 차이 B 조치
DEMO_STOCK_A   30.0%  14.8%  -15.2%p  10.9%  -19.1%p   축소
DEMO_STOCK_B   20.0%   9.9%  -10.1%p   8.8%  -11.2%p   축소
DEMO_STOCK_C   15.0%   7.4%   -7.6%p  11.8%   -3.2%p   축소
DEMO_BOND_10Y  20.0%   9.9%  -10.1%p  19.5%   -0.5%p   유지
DEMO_BOND_3Y   10.0%   4.9%   -5.1%p  30.0%  +20.0%p   확대
현금: 현재 5.0% → A 53.2% / B 19.0%
```

마크다운 리포트(`out/vol_target_<기준일>.md`)에는 여기에 더해 위험기여, 상관행렬, GJR 모수, 표본외 검증표가 들어간다.

- **백분위**: 같은 모형으로 과거 각 시점에 냈을 예측값들 가운데 지금 값의 위치. 90 이상이면 드물게 높은 구간.
- **노출**: 그 자산 하나만 놓고 `min(상한, 자산 목표 변동성 / 예측 변동성)`.

## 테스트

네트워크 없이 통과한다. 주요 확인 항목:

- 모의 GARCH / GJR 자료에서 모수 복원 (α, β, γ), 우도 국소 최적, 정상성 제약
- `lfilter` 재귀와 반복문 재귀 일치, 다기간 예측의 닫힌 꼴
- 워크포워드 예측이 미래 자료에 영향받지 않는지 (뒤쪽 가격을 바꿔도 앞쪽 예측 불변)
- QLIKE·MSE 가 진짜 분산에서 최소, MZ 가 치우친 예측을 기각, DM 검정의 귀무가설 하 기각률
- 타게팅한 수익률의 실현 변동성이 목표에 더 가까운지
- 위험예산 해의 위험기여가 예산과 일치 (무작위 공분산 10개, 해석해가 있는 경우 포함)
- ES 배수를 수치적분과 비교, 상한 처리, CLI 실행

`arch` 패키지가 깔려 있으면 GJR 추정값을 그것과 비교하는 테스트가 추가로 돈다 (없으면 건너뜀).

## 한계와 검증하지 못한 것

- **실제 데이터 로더(`yahoo`, `fdr`)는 빌드 환경에서 실행하지 못했다.** 빌드 환경이 시세 서버에 접속할 수 없어서
  모든 검증은 `synthetic` 소스와 CSV 로만 했다. yfinance / FinanceDataReader 의 열 이름이나 반환 형식이 바뀌어 있으면
  `clean_ohlc` 에서 오류가 날 수 있다. 처음 쓸 때 한 종목으로 먼저 확인할 것.
- FinanceDataReader 가격은 수정주가가 아닐 수 있다. 배당락·액면분할 날에 가짜 변동성이 잡힌다. Yahoo 는 `auto_adjust=True` 로 받는다.
- 합성 데이터는 GJR-GARCH 로 만들었으므로, 데모의 표본외 검증에서 GARCH 계열이 잘 나오는 것은 당연하다. 실제 자료에서의 모형 우열은 따로 봐야 한다.
- 백분위는 **지금 추정한 모수**로 과거를 다시 필터링한 값과 비교한다. 과거 시점에 실제로 냈을 예측과는 다르다.
- GARCH 모수의 표준오차는 계산하지 않는다. 분포는 가우시안 준최우도만 있다 (Student-t 우도 없음).
- HAR 은 수준(level) OLS 다. 로그 변환이나 가중회귀, 점프 분리는 없다. 5분봉 실현분산이 아니라 일봉 범위를 쓰므로 원 논문보다 잡음이 크다.
- 포트폴리오 공분산은 종목별 단변량 예측 + 고정 상관이다. DCC 같은 동적 상관은 없다. 급락기에는 상관이 올라가므로 위험이 낮게 잡힐 수 있다.
  한국·미국 종목을 섞으면 거래 시간이 달라서 5일 수익률로 상관을 구하지만, 공통 거래일만 쓰므로 휴일이 엇갈린 날은 빠진다.
- 손실 한도 환산은 평균 0, 제곱근 시간 규칙, 설정값으로 준 꼬리 두께(df)에 의존한다. df 를 자료에서 추정하지 않는다.
- 연율화는 252일 고정이다. 환율은 다루지 않는다 (미국 종목의 원화 기준 변동성이 아니라 현지 통화 기준).
- 거래비용, 세금, 최소 주문 단위는 반영하지 않는다. 제안 비중은 계산 결과일 뿐이다.

이 저장소의 출력은 투자 권유가 아니라 계산 결과다.
