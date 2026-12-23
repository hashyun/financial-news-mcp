# risk-attribution

KOSPI 를 벤치마크로 두는 소수 종목 집중 포트폴리오의 위험을 뜯어보는 도구다.
한 달에 한 번 돌려서 "지금 내 포트폴리오 위험이 어디서 나오는가"를 본다.

- 벤치마크 대비 베타, 추적오차, 집중도(HHI, 유효 종목 수), 섹터 비중 차이
- 팩터 회귀 (Newey-West 표준오차), 체계적 분산과 고유 분산 분리
- Ledoit-Wolf 축소 공분산과 Euler 분해: 종목별 변동성 기여, ES 기여 (합이 전체와 일치)
- VaR / ES 네 가지: 역사적, 정규 모수, Cornish-Fisher, 필터드 역사적 시뮬레이션(EWMA)
- 백테스트: Kupiec POF, Christoffersen 독립성·조건부 커버리지, Acerbi-Szekely Z2 (ES)
- 스트레스: 과거 구간 재현, 팩터 충격

투자 권유가 아니라 계산 결과다. 매수·매도 신호는 내지 않는다.

## 빌드 환경에서 확인하지 못한 것

이 코드를 만든 환경은 Yahoo, FRED, Ken French 사이트 접속이 막혀 있었다. 그래서

- **실데이터 로더(`yahoo`, `fdr`, Ken French 다운로드)는 한 번도 실제로 실행해 보지 못했다.**
  yfinance, FinanceDataReader, pandas-datareader 는 설치조차 하지 않은 상태로 작성했다.
  테스트는 다운로드 함수를 가짜로 바꿔 캐시·파싱 경로만 확인한다.
- 아래 출력 예시를 포함해 모든 검증은 `synthetic`(시드 고정 난수) 데이터로 했다.
- 예시 YAML 의 ETF 코드(대용 팩터용)는 기억에 의존해 적었다. 상장폐지나 코드 오류가 있을 수 있으니 쓰기 전에 확인해야 한다.

처음 실데이터로 돌릴 때는 종가 몇 개를 증권사 화면과 대조해 보는 것을 권한다.

## 실행

```bash
cd projects/risk-attribution
pip install -e ".[dev,data]"        # data 는 yahoo/fdr/Ken French 를 쓸 때만 필요

python -m risk_attribution report --demo                 # 예시 포트폴리오 + 합성 데이터, 네트워크 불필요
cp examples/portfolio.example.yaml portfolio.local.yaml  # 실제 보유 내역은 여기에만
python -m risk_attribution report                        # ./portfolio.local.yaml 을 읽는다
python -m risk_attribution report --portfolio 경로.yaml --out out
```

설치 없이 돌리려면 `PYTHONPATH=src python3 -m risk_attribution report --demo`.

결과는 터미널 요약과 `out/risk_report_YYYYMMDD.md` 로 나온다.

`portfolio.local.yaml` 은 gitignore 대상이다 (`*.local.yaml`). 저장소에는 지어낸 종목·비중이 담긴
`examples/portfolio.example.yaml` 만 있다.

## 포트폴리오 파일

`examples/portfolio.example.yaml` 에 모든 항목과 설명이 있다. 요점만 적으면:

| 항목 | 내용 |
|---|---|
| `holdings` | `ticker` 와 `weight` 또는 `quantity` (둘 중 하나로 통일). `sector` 는 선택. `CASH` 는 수익률 0 인 현금 |
| `benchmark` | 기본 `^KS11` (KOSPI 가격지수). 배당까지 반영하려면 `069500.KS` 같은 KOSPI200 ETF |
| `data.source` | `yahoo` · `fdr` · `csv` · `synthetic` |
| `factors.source` | `proxy` (ETF 로 만든 대용 팩터) · `ken_french` · `csv` · `synthetic` |
| `risk` | 추정 창, 신뢰수준, EWMA λ, 축소 타깃, 백테스트 수준 |
| `stress` | 재현할 과거 구간, 팩터 충격 시나리오 |

CSV 가격 파일은 첫 열이 날짜, 나머지 열이 티커별 수정주가인 넓은 형식이다.

## 출력 예시 (`--demo`, 합성 데이터)

종목명은 예시 파일에서 가져온 표시일 뿐이고 숫자는 전부 난수 시계열에서 나온 것이다.

```
기준일: 2026-11-30 · 데이터: 합성 데이터 (실제 시세 아님)
표본: 2019-01-03 ~ 2026-11-30 (2063거래일), 추정 창: 최근 500거래일
벤치마크: KODEX 200 (069500.KS) · 보유 8종목 + 현금 5.0%

[벤치마크 대비 노출과 집중도]
  베타                               1.13
  연 변동성 (포트폴리오 / 벤치마크)  19.9% / 15.6%
  추적오차 (연)                      9.4%
  HHI / 유효 종목 수                 0.147 / 6.8 (보유 8종목)

[VaR / ES (손실률, 양수가 손실)]
  방법            VaR 95%  ES 95%  VaR 97.5%  ES 97.5%  VaR 99%  ES 99%
  역사적          1.84%    2.57%   2.27%      3.08%     3.19%    3.77%
  정규 모수       2.02%    2.54%   2.41%      2.89%     2.87%    3.30%
  Cornish-Fisher  1.90%    2.67%   2.41%      3.21%     3.12%    3.96%
  FHS(EWMA)       1.51%    2.09%   1.83%      2.50%     2.32%    3.22%

[백테스트 (표본 밖 1일 예측)]
  방법            위반 실제/기대  Kupiec p  독립성 p  조건부 p  Z2     Z2 p   판정 (5% 유의수준)
  역사적          18 / 15.6       0.556     0.016     0.045     -0.01  0.452  기각: 독립성, CC
  정규 모수       23 / 15.6       0.080     0.045     0.029     -0.25  0.067  기각: 독립성, CC
  Cornish-Fisher  15 / 15.6       0.872     0.007     0.026     0.08   0.704  기각: 독립성, CC
  FHS(EWMA)       16 / 15.6       0.925     0.565     0.844     -0.00  0.488  통과
```

합성 데이터에 변동성 군집(GARCH)을 넣었기 때문에, 변동성을 따라가지 않는 세 방법은 위반이 몰려서
독립성 검정에 걸리고 FHS 만 통과한다. 의도한 모습이다.

## 방법과 출처

| 블록 | 방법 | 출처 |
|---|---|---|
| 베타, 추적오차 | Cov/Var, 초과수익률 표준편차 | Sharpe (1964); Grinold & Kahn (2000) |
| 팩터 회귀 | OLS + Bartlett 커널 HAC, 시차 `floor(4(T/100)^(2/9))` | Newey & West (1987, 1994) |
| 공분산 | 선형 축소. 타깃: 상수상관(기본) 또는 `μI` | Ledoit & Wolf (2004, JPM); Ledoit & Wolf (2004, JMVA) |
| 위험 기여 | Euler 분해. 변동성: `w_i (Σw)_i / σ`, ES: `w_i E[-r_i | 꼬리]` | Litterman (1996); Tasche (1999, 2002) |
| 역사적 ES | 꼬리 `(1-α)T` 개(소수 부분 포함) 평균 | Acerbi & Tasche (2002) |
| Cornish-Fisher | 4차 모멘트 전개. ES 는 CF 분위수 함수의 꼬리 평균을 닫힌 식으로 적분 | Cornish & Fisher (1938); Maillard (2012) |
| FHS | EWMA(λ=0.94) 로 표준화 후 현재 변동성으로 재조정 | Hull & White (1998); Barone-Adesi 외 (1999); RiskMetrics (1996) |
| VaR 백테스트 | POF, 독립성, 조건부 커버리지 우도비 | Kupiec (1995); Christoffersen (1998) |
| ES 백테스트 | Z2 통계량, 몬테카를로 p 값 | Acerbi & Szekely (2014) |
| 팩터 충격 전파 | 충격 팩터 조건부 기댓값 | Kupiec (1998) |

구현 메모:

- Newey-West 는 직접 구현했고 테스트에서 statsmodels `cov_type="HAC"` 결과와 맞춘다.
- Ledoit-Wolf `identity` 타깃은 scikit-learn `LedoitWolf` 와 같은 값이 나오는지 테스트한다 (scikit-learn 이 있을 때만). 의존성에는 넣지 않았다.
- Z2 의 p 값은 원 논문에서는 모형의 예측분포에서 뽑는다. 역사적·FHS 방법은 예측분포를 따로 내놓지 않으므로,
  날마다 예측한 (VaR, ES) 쌍에 맞춘 위치-척도 정규분포를 귀무가설로 두고 시뮬레이션한다. 근사다.
  T=250, 2.5% 꼬리에서 5% 임계값이 논문이 말하는 -0.70 근처로 나오는 것은 테스트로 확인했다.

## 테스트

```bash
cd projects/risk-attribution
PYTHONPATH=src python3 -m pytest -q
```

네트워크 없이 통과한다. 백테스트 블록은 올바르게 지정된 모의 데이터에서 기각률이 명목 5% 근처인지(크기),
위험을 낮게 잡은 데이터에서 기각률이 높은지(검정력)를 느슨한 범위로 확인한다.

## 한계

- 실데이터 로더 미검증 (위 참고).
- 모든 수치는 **현재 비중을 과거에 그대로 적용한 가상 포트폴리오** 기준이다. 실제 매매 이력의 성과가 아니다.
- 상장이 늦은 종목이 하나라도 있으면 공통 표본이 그만큼 짧아진다. 리포트 '주의'에 표시된다.
- 20일 환산 VaR 은 √t 를 곱한 값이다. 수익률이 독립·동일분포일 때만 맞고 변동성 군집이 있으면 틀린다.
- Cornish-Fisher 는 왜도·첨도가 크면 분위수 함수가 단조가 아니게 된다. 그 경우 '주의'에 경고가 뜬다.
- Z2 검정은 위험 수준(척도)을 낮게 잡은 경우는 잘 잡지만, 분산이 같고 꼬리만 두꺼운 경우(예: 같은 분산의 t(3))는
  97.5% 수준에서 거의 못 잡았다 (모의실험 기각률 12% 안팎).
- 백테스트 표본이 몇 년 치라도 99% VaR 위반 기대 횟수는 십수 번이다. 검정력이 낮다.
- ETF 대용 팩터는 순수 팩터가 아니다. 보수, 롱온리 틸트, 시장과의 상관이 섞여 있다. `orthogonalize: true` 로 시장 성분만 뺄 수 있다.
- Ken French 팩터는 미국 주식·달러 기준이다. 한국 종목에 쓰면 통화와 거래시간 차이(하루 어긋남)가 섞인다.
- 팩터 충격은 종목 고유 충격을 0 으로 둔다. 종목 수가 적을수록 실제 손실보다 작게 나온다.
- 과거 구간 재현에서 그때 상장 전이던 종목은 `베타 × 벤치마크 수익률`로 대신한다. 실데이터 비중이 함께 표시된다.
- `^KS11` 은 배당을 뺀 가격지수라 수정주가 기준 종목과 비교하면 초과수익이 조금 부풀려진다.
- `fdr` 소스의 KRX 종가는 배당 조정이 안 되어 있을 수 있다.
- 현금은 수익률 0 으로 둔다. 공매도, 파생상품, 외화 자산의 환위험은 다루지 않는다.
- 무위험 수익률은 고정값 하나다.
