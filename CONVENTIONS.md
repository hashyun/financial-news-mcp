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
