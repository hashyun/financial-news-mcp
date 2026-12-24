# 금융 프로젝트 모음

위험을 숫자로 재고, 그 숫자를 자산배분 결정으로 연결하는 도구들. 전부 무료 공개 데이터로 돌아가고, 월 1회 실행해서 현재 신호와 비중을 보는 방식이다.

지금은 한 저장소에 모아 두고, 나중에 프로젝트별로 분리한다.

| 순서 | 프로젝트 | 하는 일 |
|---|---|---|
| 1 | [macro-regime-taa](projects/macro-regime-taa) | 성장·물가 국면 분류 → 주식·채권·현금 전술배분 신호, 조건부 헤지 신호 |
| 2 | [risk-attribution](projects/risk-attribution) | 포트폴리오 팩터 익스포저, VaR/ES와 사후검증, 종목별 위험 기여도 |
| 3 | [vol-target](projects/vol-target) | 변동성 예측(GARCH, HAR) → 변동성 타게팅, 리스크 버짓 비중 |
| 4 | [rates-barbell](projects/rates-barbell) | 채권 ETF 듀레이션·금리 시나리오 손익, 주식·채권 바벨 비중 |
| 5 | [tail-risk-allocation](projects/tail-risk-allocation) | 불확실성 국면별 꼬리위험(GPD) 추정 → 꼬리위험 예산 배분 |
| 묶음 | [portfolio-hub](projects/portfolio-hub) | 보유 내역을 한 번 가져와 5개 형식으로 내보내고, 5개 결과를 휴대폰용 월간 브리프 한 장으로 합침 |

실데이터로 처음 돌리는 순서는 [RUNBOOK.md](RUNBOOK.md), 공통 규칙은 [CONVENTIONS.md](CONVENTIONS.md), 이전 MCP 서버 코드는 [legacy/](legacy)에 있다.

## 실행

```bash
cd projects/<name>
pip install -e ".[dev]"
pytest
python -m <pkg> report --demo
```

## 한 번에 돌리기

```bash
cd projects/portfolio-hub
PYTHONPATH=src python -m portfolio_hub run-all --demo   # 5개 리포트 + out/brief_<기준일>.md, .html
```

증권사 API는 이 저장소에서 부르지 않는다. 보유 내역은 파일(nhops 스냅샷, CSV, YAML)로 받는다. 주문 기능은 없다.

## 주의

계산 결과를 보여주는 도구이고 투자 권유가 아니다. 실제 보유 종목과 금액은 `*.local.yaml`에만 두며 저장소에 올리지 않는다.
