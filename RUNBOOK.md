# 실전 사용 순서

지금까지 모든 검증은 합성 데이터로만 했다. 실제 시세로는 한 번도 돌리지 않았다. 아래는 처음 실데이터로 돌릴 때의 순서와, 그 전에 직접 채워야 하는 값이다.

증권사 API는 이 저장소에서 부르지 않는다. 주문 기능도 없다. 계산 결과를 보고 매매는 직접 판단한다.

## 0. 설치 (한 번)

```bash
python -m venv .venv && source .venv/bin/activate
for p in macro-regime-taa risk-attribution vol-target rates-barbell tail-risk-allocation portfolio-hub; do
  pip install -e "projects/$p[data,dev]"
done
export FRED_API_KEY=...   # fred.stlouisfed.org 무료 발급
export ECOS_API_KEY=...   # ecos.bok.or.kr 무료 발급
```

`pip install -e` 는 만든 환경에서 시험하지 못했다. 설치가 실패하면 `PYTHONPATH=projects/<이름>/src` 방식으로 돌린다.

## 1. 첫 실행 전에 직접 확인할 값

코드에 "미확인"으로 표시해 둔 것들이다. 틀려도 대부분 멈추거나 경고가 나오지만, 조용히 틀린 숫자가 나올 수 있는 것부터 적는다.

| 순서 | 무엇 | 어디 | 확인 방법 |
|---|---|---|---|
| 1 | 채권 ETF 듀레이션·만기수익률·보수 (전부 비어 있음) | `projects/rates-barbell/src/rates_barbell/etf_meta.yaml` | 운용사 상품 페이지의 팩트시트. `python -m rates_barbell check-meta` 가 빈 항목을 나열한다 |
| 2 | 채권 ETF 만기 구성(사다리) 가정 | 같은 파일 | 팩트시트의 만기별 비중과 비교 |
| 3 | 달러 자산의 `currency: USD` | 각 `portfolio.local.yaml` | 빠지면 현지 통화 기준 변동성이 나온다 |
| 4 | 환율 티커 `KRW=X` | vol-target, risk-attribution, rates-barbell 설정 | 야후에서 시세가 받아지는지 |
| 5 | ECOS 통계표·항목 코드 | macro-regime-taa, rates-barbell 설정 | `python -m macro_regime_taa ecos-items <통계표코드>`, `python -m rates_barbell check-ecos` |
| 6 | 인버스 ETF `114800.KS`, 대용 팩터 ETF 4개, 국내 단기채 ETF `153130.KS` | risk-attribution 예시 YAML, macro-regime-taa `--cash` | 종목 코드와 상장 여부 |

## 2. 보유 내역 가져오기

nhops 서버(VM)에서 스냅샷을 저장한 뒤, 그 DB 파일을 읽기 전용으로 읽는다. 계좌번호는 읽지 않는다.

```bash
cd projects/portfolio-hub
python -m portfolio_hub import-nhops --db /경로/nhops/data/nhops.sqlite3      # holdings.local.json 생성
cp examples/tickers.example.yaml tickers.local.yaml                          # 종목별 섹터·자산군·통화 채우기
python -m portfolio_hub export --mapping tickers.local.yaml                  # 5개 프로젝트에 portfolio.local.yaml 생성
```

- nhops 스키마 버전 12만 지원한다. 다른 버전이면 멈춘다.
- 다른 증권사는 `import-csv` (code, name, quantity, price, currency).
- `*.local.*` 파일은 커밋되지 않는다.

## 3. 프로젝트 하나씩 실데이터로

한꺼번에 돌리기 전에 2번(risk-attribution)부터 하나씩 돌려 로더 오류를 잡는다. 순서는 2 → 3 → 4 → 1 → 5.

```bash
cd projects/risk-attribution
python -m risk_attribution report --portfolio portfolio.local.yaml
```

처음 나온 숫자는 다음과 대조한다.

- 베타, 연 변동성: HTS·MTS의 보유 종목 베타, 최근 1년 변동성과 자릿수가 맞는지.
- 원화 환산: 달러 종목 평가액이 MTS와 맞는지.
- 경고 줄: 시세 공백, 기준일이 앞당겨짐, 표본이 짧은 종목.

## 4. 매달 (월말 다음 영업일 이후)

```bash
cd projects/portfolio-hub
python -m portfolio_hub import-nhops --db ... --force
python -m portfolio_hub export --mapping tickers.local.yaml --force
python -m portfolio_hub run-all
```

`out/brief_<기준일>.html` 한 장을 휴대폰에서 본다. 읽는 순서:

1. **자료 기준**: 기준일이 서로 다르거나 합성 데이터인 프로젝트가 있으면 그 숫자는 버린다.
2. **위험 분해**: 비중보다 위험 기여가 큰 종목이 무엇인지. 줄일 생각이 있으면 `risk_attribution whatif --trade "종목:-5%"` 로 전후를 본다.
3. **변동성**: 평소보다 높은 자산, 포트폴리오 변동성이 목표의 몇 배인지.
4. **꼬리위험**: 지금 국면의 1일 ES 99%가 평온기의 몇 배인지.
5. **금리·바벨**: 채권이 지금 주식을 헤지하는지(상관 부호), 장기채 손익분기.
6. **국면·헤지 신호**: 방향 블록과 헤지 ON/OFF. 세 조건이 다 맞을 때만 ON 이다.

## 5. 이 도구가 말해 주지 않는 것

- 어떤 종목이 오를지. 종목 선정은 다루지 않는다.
- 세금, 거래비용, 호가 단위.
- 표본에 없던 크기의 충격. 시뮬레이션은 과거 표본을 다시 뽑는다.
- 합성 데이터에서 나온 성과 숫자(초과수익 등)는 코드가 의도대로 도는지의 확인일 뿐이다.
