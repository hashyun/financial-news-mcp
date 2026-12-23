# portfolio-hub

보유 내역을 한 번만 입력하고, 다섯 분석 프로젝트의 결과를 휴대폰에서 읽는 한 장으로 묶는다.

하는 일은 세 가지다.

1. 보유 내역을 한 가지 중립 형식(`holdings.local.json`)으로 받는다. nhops 원장, CSV, 기존 프로젝트 YAML 에서 가져올 수 있다.
2. 그 파일 하나에서 다섯 프로젝트 각각의 형식으로 `portfolio.local.yaml` 을 만들어 준다.
3. 다섯 프로젝트의 `--json` 출력을 읽어 월간 브리프(마크다운 + 단일 HTML)를 만든다. `run-all` 은 다섯 프로젝트를 차례로 돌린 뒤 브리프까지 만든다.

하지 않는 일: 증권사 API 호출, 네트워크 호출, 주문. API 키도 쓰지 않는다. 다른 프로젝트의 코드를 import 하지 않는다 (CLI 를 하위 프로세스로 부르고 JSON 파일만 읽는다).

## 설치와 테스트

```bash
cd projects/portfolio-hub
pip install -e ".[dev]"
PYTHONPATH=src python3 -m pytest -q     # 네트워크 없이 몇 초
```

의존성은 pyyaml 하나다.

## 한 달에 한 번 쓰는 순서

```bash
cd projects/portfolio-hub

# 1) 보유 내역 가져오기 (셋 중 하나)
python -m portfolio_hub import-nhops --db /path/to/nhops.sqlite3 --force
python -m portfolio_hub import-csv broker_export.csv --fx USD=1400 --cash KRW=3000000 --force
python -m portfolio_hub import-yaml ../vol-target/portfolio.local.yaml --force

# 2) 다섯 프로젝트 형식으로 내보내기
python -m portfolio_hub export --mapping tickers.local.yaml --force

# 3) 다섯 프로젝트를 돌리고 브리프 만들기
python -m portfolio_hub run-all
#    또는 이미 돌려 둔 결과로 브리프만
python -m portfolio_hub brief
```

결과는 `out/brief_<기준일>.md` 와 `out/brief_<기준일>.html` 이다. HTML 은 파일 하나로 끝나고 (스타일 내장, 외부 요청 없음) 휴대폰으로 보내서 바로 열 수 있다. 밝은 화면과 어두운 화면을 기기 설정에 따라 고른다.

네트워크 없이 흐름만 보려면 `python -m portfolio_hub run-all --demo`.

## 중립 형식 holdings.local.json

`examples/holdings.example.json` 이 예시다 (지어낸 값).

```json
{
  "schema": 1,
  "as_of": "2026-11-30",
  "base_currency": "KRW",
  "cash": {"KRW": "3000000", "USD": "500"},
  "fx": {"USD": "1400"},
  "positions": [
    {"code": "005930", "name": "예시종목A", "market": "KRX", "currency": "KRW",
     "quantity": "100", "price": "70000", "value_base": "7000000"}
  ],
  "source": "manual"
}
```

- `cash` 는 통화별 금액(그 통화 기준), `fx` 는 그 통화 1단위당 기준 통화 값이다. 외화 현금이나 외화 종목이 있는데 환율이 없으면 멈춘다. 환율을 추측하지 않는다.
- `price` 는 현지 통화 단가, `value_base` 는 기준 통화 평가금액이다.
- `market` 은 `KRX | KOSDAQ | US | OTHER`, `source` 는 `nhops-sqlite | csv | yaml | manual` 중 하나다.
- 숫자는 내부에서 Decimal 로 다루고 파일에는 문자열로 적는다. 손으로 적을 때는 숫자로 적어도 읽는다.
- 음수 수량·금액은 받지 않는다.

### 계좌 식별자

계좌번호, 마스킹된 계좌번호, 계좌 지문 같은 것은 이 형식에 자리가 없다. 위에 적은 키만 꺼내 쓰기 때문에 입력에 그런 열이나 키가 있어도 출력으로 넘어가지 않는다. nhops 원장에서는 필요한 열만 SELECT 하고 `account_masked` 는 읽지 않는다. 종목 코드나 이름 칸에 계좌번호처럼 보이는 숫자열(숫자 8자리 이상)이 들어오면 열이 밀린 것으로 보고 멈춘다. 테스트(`tests/test_importers.py`)가 이것을 확인한다.

보유 내역 파일과 내보낸 YAML 은 권한 600 으로 쓴다 (Windows 에서는 효과가 없다). `*.local.json`, `*.local.yaml` 은 gitignore 대상이다.

## 가져오기

### import-nhops

nhops 가 저장해 둔 SQLite 원장에서 가장 최근 잔고 스냅샷을 읽는다. 원장을 만드는 것(증권사 조회)은 nhops 의 일이고, 여기서는 파일만 읽는다.

- 읽기 전용으로만 연다 (`file:...?mode=ro`). `file:` URI 를 직접 줄 때 `mode=ro` 가 없으면 거부한다. 원장에 아무것도 쓰지 않는다.
- 지원하는 nhops 스키마 버전은 **12 하나**다. `metadata.schema_version` 이 다르거나, `position_snapshots` · `positions` 의 열 구성이 스키마 12 와 하나라도 다르면 읽지 않고 멈춘다. nhops 스키마가 올라가면 `importers.py` 의 버전과 열 목록을 확인하고 고쳐야 한다.
- 읽는 열: `position_snapshots` 의 `id, captured_at, cash, usd_cash, fx_usd_krw` (조건에 `env`), `positions` 의 `code, name, quantity, current_price, market_value, currency, local_price`.
- `--env live`(기본) 또는 `mock`. 그 환경의 가장 최근 스냅샷 하나만 읽는다.
- 기준일은 `captured_at` 을 한국 시간으로 바꾼 날짜다.
- 원화 종목의 단가는 `current_price`, 외화 종목의 단가는 `local_price`, 평가금액은 둘 다 `market_value`(원화 환산값)다. 비어 있으면 값을 만들어 내지 않고 멈춘다.

nhops 원장은 nhops 가 도는 PC 나 서버에 있다. 원장 파일을 다른 곳으로 복사하지 말고, 그 기계에서 이 명령을 돌려 `holdings.local.json` 만 만드는 쪽을 권한다.

### import-csv

다른 증권사에서 내려받은 표를 다음 다섯 열로 맞춘 CSV (UTF-8) 를 읽는다. 다른 열은 무시한다.

```
code,name,quantity,price,currency
005930,예시종목A,100,70000,KRW
SPY,예시 미국 주식 ETF,10,600,USD
CASH,현금,1,3000000,KRW
```

- `currency` 가 없으면 기준 통화로 본다. 외화 종목이 있으면 `--fx USD=1400` 처럼 환율을 줘야 한다.
- `code` 가 `CASH` 인 줄은 현금이다. `--cash KRW=3000000` 으로 줘도 된다.
- 코스닥 여부는 CSV 로 알 수 없다. 매핑 파일의 `kosdaq` 목록에 적는다.

### import-yaml

프로젝트 형식 YAML 의 `holdings[]`(또는 `equity.holdings[]`)에서 `ticker`, `name`, 그리고 `value`·`amount`·`weight` 중 하나를 읽는다. 비중만 적힌 파일은 총액이 있어야 금액이 된다 (`--total` 또는 `portfolio_value` 키). 수량만 적힌 파일은 가격이 없어 받지 않는다. YAML 에는 수량·가격이 없으므로 `quantity`, `price` 는 0 으로 두고 `value_base` 만 채운다.

## 내보내기

```bash
python -m portfolio_hub export [--holdings holdings.local.json] [--mapping tickers.local.yaml] \
    [--projects-root ..] [--only vol-target ...] [--force]
```

`<projects-root>/<프로젝트>/portfolio.local.yaml` 을 쓴다. 이미 있는 파일은 `--force` 없이는 건드리지 않고, `--force` 로 덮어쓸 때는 같은 폴더에 `portfolio.local.yaml.bak.<날짜-시각>` 백업을 남긴다. 한 프로젝트가 실패해도 나머지는 내보낸다.

보유 내역만 적는다. 벤치마크·창 길이 같은 분석 설정은 적지 않으므로 각 프로젝트의 기본값이 쓰인다. 설정을 손으로 더했다면 다시 내보낼 때 덮어써지고 이전 파일은 백업에 남는다.

| 프로젝트 | 쓰는 키 | 값 |
|---|---|---|
| risk-attribution | `currency`, `holdings[{ticker, name, weight, sector}]`, `portfolio_value` | 비중(합 1). 현금은 `ticker: CASH` 줄. `sector` 는 매핑에 있을 때만 |
| vol-target | `cash`, `holdings[{ticker, name, asset_class, value}]` | 금액. `asset_class` 는 매핑 값, 없으면 `defaults.asset_class` |
| rates-barbell | `equity.holdings[{ticker, name, amount}]` | 금액. `asset_class` 가 `equity` 인 종목만. 뺀 종목은 파일 머리 주석에 적는다 |
| tail-risk-allocation | `base_currency`, `holdings[{name, ticker, value, demo_asset}]` | 금액. 현금은 `ticker: CASH` 줄. `demo_asset` 은 매핑에 있을 때만 |
| macro-regime-taa | `portfolio.current_weights{유니버스 티커: 비중}` | 종목을 매핑의 `taa_ticker` 로 묶은 비중(합 1). 현금은 `taa.cash_ticker`(기본 BIL) |

macro-regime-taa 는 자기 유니버스에 있는 티커만 받는다. 그래서 종목마다 "유니버스의 어느 자산에 해당하는지"를 매핑 파일에 적어야 한다. `taa_ticker` 가 없는 종목은 빼고 나머지를 합 1 로 다시 맞추며, 빠진 비율을 파일 머리 주석과 터미널에 적는다. 하나도 없으면 그 파일은 만들지 않는다.

### 티커 규칙과 매핑 파일

- 한국 종목: 코드 뒤에 `.KS` (`005930` → `005930.KS`). `market` 이 `KOSDAQ` 이거나 매핑의 `kosdaq` 목록에 있으면 `.KQ`.
- 미국 종목: 코드 그대로. 표기가 다르면 매핑의 `tickers` 에 직접 적는다 (`BRK.B` → `BRK-B`).
- 종목별 `sector`, `asset_class`, `demo_asset`, `taa_ticker` 는 매핑의 `meta` 에 적는다. 전부 선택이다.

`examples/tickers.example.yaml` 을 `tickers.local.yaml` 로 복사해 고쳐 쓴다.

## 브리프

```bash
python -m portfolio_hub brief [--projects-root ..] [--json vol-target=/다른/경로.json] [--json-dir DIR] [--out-dir out]
```

기본으로 `../<프로젝트>/out/latest.json` 을 읽는다. 형식은 저장소 `CONVENTIONS.md` 의 "기계가 읽는 출력"이다.

브리프 구성:

1. 이번 달 한눈에: 각 프로젝트 `headline` 의 첫 줄부터 돌아가며 최대 7줄.
2. 프로젝트별: 요약 줄과 신호. 중첩된 신호는 `이름 · 하위이름: 값` 으로 펴고, 14줄을 넘으면 나머지 개수만 적는다.
3. 제안 비중 비교: 비중을 낸 프로젝트를 옆으로 나란히 놓은 표.
4. 경고 모음: 모든 프로젝트의 `warnings`.
5. 자료 기준: 프로젝트별 기준일과 데이터 출처. 기준일이 다른 프로젝트, 합성 데이터로 계산한 프로젝트, 출처 표기가 없는 프로젝트를 따로 적는다.

브리프 기준일은 프로젝트들 사이에서 가장 많이 나온 `as_of` 다 (같은 수면 늦은 날짜).

결과 파일이 없거나, JSON 이 깨졌거나, 선택 항목이 빠져 있어도 멈추지 않는다. 그 프로젝트 자리에 "결과 없음"과 사유를 적고 나머지로 브리프를 만든다.

출력 예시 (지어낸 입력으로 만든 것):

```
# 월간 브리프 2026-11-30

투자 권유가 아니라 계산 결과다.

## 이번 달 한눈에

- [거시 국면·전술배분] 국면은 골디락스(확률 46%), 지난달과 같다
- [위험 분해] 20일 97.5% ES 는 -9.8%, 위험의 61%가 IT 두 종목에서 나온다
- [변동성 타게팅] 예측 변동성 13.9%, 목표 10% 에 맞추려면 위험자산 72%
...

## 제안 비중 비교

| 자산 | 거시 국면·전술배분 | 변동성 타게팅 |
|---|---:|---:|
| IEF | 15.0% | 11.0% |
| TLT | 8.0% | 19.0% |
...

## 자료 기준

- 금리·바벨: 기준일이 2026-10-31 로 다르다 (브리프 기준일 2026-11-30)
- 꼬리위험 배분: 합성 데이터로 계산했다. 실제 시장 숫자가 아니다
```

## run-all

```bash
python -m portfolio_hub run-all [--demo] [--timeout 900] [--only ...] [--json-dir DIR] [--report-dir DIR]
```

프로젝트마다 그 폴더를 작업 폴더로, `PYTHONPATH=<프로젝트>/src` 로 아래 명령을 하위 프로세스로 돌린다.

```
python -m <패키지> report [--demo] [<보유 내역 옵션> portfolio.local.yaml] --json <경로>
```

- `--demo` 는 그대로 넘긴다. `--demo` 가 아니고 그 폴더에 `portfolio.local.yaml` 이 있으면 그 프로젝트의 옵션(`--portfolio` 또는 `--config`)으로 넘긴다.
- 프로젝트 하나가 실패하거나 제한 시간을 넘겨도 나머지는 계속 돈다. 종료 코드와 걸린 시간을 한 줄씩 보여 준다.
- 실패한 프로젝트는 예전에 남은 JSON 이 있어도 쓰지 않고 브리프에 "결과 없음"으로 적는다. 종료 코드가 0 인데 JSON 이 새로 쓰이지 않은 경우도 실패로 본다.
- 하나라도 실패하면 종료 코드 1 이다. 브리프는 그래도 만든다.
- `--json-dir`, `--report-dir` 를 주면 JSON 과 각 프로젝트 리포트를 그 폴더 아래에 모은다.

## 한계

- nhops 스키마 12 에만 맞춰져 있다. 실제 원장으로는 확인하지 못했고, 열 구성을 옮겨 적은 합성 DB 로만 테스트했다.
- 브리프는 다섯 프로젝트가 내는 JSON 에 달려 있다. `signals` 의 숫자가 비율인지 금액인지 이 도구는 모른다. 받은 값을 그대로 적는다.
- 제안 비중 표는 프로젝트마다 자산 이름이 달라 대부분 서로 다른 줄에 놓인다. 같은 자산을 하나로 합쳐 주지 않는다.
- macro-regime-taa 로 내보낼 때 개별 종목을 유니버스 자산으로 묶는 것은 사용자가 적은 매핑을 그대로 따른다. 맞는 묶음인지 검사하지 않는다.
- rates-barbell 형식에는 보유 채권을 적는 자리가 없어 채권 보유분은 넘어가지 않는다.
- 외화 평가금액은 가져온 시점의 환율에 묶여 있다. CSV 는 사용자가 준 환율을 그대로 쓴다.
- `import-yaml` 은 수량과 가격을 채우지 못한다.
- 종목 이름은 입력에 있던 그대로 내보낸 YAML 에 들어간다.

투자 권유가 아니라 계산 결과다.
