# 공통 규칙 (projects/ 아래 모든 프로젝트)

각 프로젝트는 나중에 별도 저장소로 분리한다. 그래서 **서로 import 하지 않고**, 폴더 하나만 떼어도 그대로 돌아가야 한다.

## 폴더 구조

```
projects/<name>/
  pyproject.toml        # setuptools, 패키지명은 밑줄 표기
  README.md             # 한국어. 무엇을 하는지, 실행법, 출력 예시, 한계
  src/<pkg>/            # 코드
  tests/                # pytest, 네트워크 없이 통과해야 함
  examples/             # 예시 설정 (portfolio.example.yaml 등)
```

## 데이터

- 무료 공개 데이터만 쓴다: Yahoo(yfinance), FRED, 한국은행 ECOS, FinanceDataReader, Ken French 라이브러리.
- 로더는 `source="yahoo" | "csv" | "synthetic"` 형태로 바꿔 끼울 수 있게 한다. 외부 라이브러리는 함수 안에서 늦게 import 한다.
- `synthetic` 소스는 시드 고정 난수로 그럴듯한 시계열을 만든다. 테스트와 `--demo`는 이걸 쓴다.
- 내려받은 데이터는 `data/`에 캐시한다 (gitignore 됨).

## 출력

- 과거 성과표보다 **현재 시점(as-of) 신호와 비중**이 주 출력이다. 백테스트는 검증용 보조 자료.
- CLI: `python -m <pkg> report [--demo] [--config ...]` → 터미널 요약 + `out/` 아래 마크다운 리포트.
- 월 1회 돌려서 결과만 보는 사용 방식을 기준으로 한다.

## 개인 정보

- 실제 보유 종목·금액은 `*.local.yaml`에만 둔다 (gitignore 됨). 저장소에는 예시 파일만 올린다.
- 회사 데이터는 어떤 형태로도 넣지 않는다.

## 코드

- Python 3.10 이상. 기본 의존성은 numpy, pandas, scipy, statsmodels, pyyaml 정도로 가볍게.
- 타입 힌트, 짧은 docstring. 수식이 들어가는 함수는 출처(논문·책)를 주석에 남긴다.
- 리포트에는 "투자 권유가 아니라 계산 결과"라는 한 줄을 넣는다.

## 기계가 읽는 출력 (v2부터)

모든 프로젝트의 `report` 명령은 `--json <경로>` 옵션을 받아 아래 형식의 JSON을 쓴다. `projects/portfolio-hub`가 이것만 읽어서 한 장짜리 월간 브리프를 만든다 (서로 import 하지 않는다).

```json
{
  "schema": 1,
  "project": "risk-attribution",
  "as_of": "2026-11-30",
  "data_source": "synthetic",
  "headline": ["한 줄 요약 1", "한 줄 요약 2"],
  "signals": {"이름": "값 (숫자·문자열·중첩 객체 자유)"},
  "weights": {"자산 또는 종목": 0.25},
  "warnings": ["사용자가 알아야 할 한계·경고"],
  "report_path": "out/....md"
}
```

- `headline`은 3줄 이내, 휴대폰에서 읽는 사람 기준으로 쓴다.
- `weights`는 제안 비중이 있는 프로젝트만 채운다. 없으면 빈 객체.
- 계좌번호, 실제 금액 같은 개인 정보는 `--json` 출력에 넣지 않는다 (비중과 비율만).

## 보유 내역 입력

- 프로젝트마다 자기 `examples/portfolio.example.yaml` 형식을 유지한다 (기존 키를 바꾸거나 없애지 않는다. 추가만 가능).
- 증권사 API는 이 저장소에서 직접 부르지 않는다. 보유 내역은 `portfolio-hub`가 파일로 받아 각 프로젝트 형식의 `portfolio.local.yaml`로 내보낸다.
- 주문 기능은 이 저장소에 만들지 않는다.
