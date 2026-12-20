# PROGRESS

## 1단계 완료 — 볼트 로더 & 메타데이터 파서

### 구현 파일
- `src/dtwin/config.py` : config.yaml → pydantic `Config` (볼트 경로 존재 검증, exclude_folders 두 자리 문자열로 정규화)
- `src/dtwin/models.py` : `Note`, `SkippedNote`, `LoadResult`
- `src/dtwin/vault.py`  : `load_vault`, 폴더 번호/위키링크/frontmatter 파싱
- `src/dtwin/cli.py`    : `python -m dtwin.cli stats [--show-skipped]`
- `tests/test_vault.py` : pytest

### 설계 결정
- **폴더 번호 규칙**: 폴더명 맨 앞 두 자리 숫자(`^\d{2}(?!\d)`). `top_folder` = 볼트 바로 아래 폴더 번호, `slot_folder` = 그 아래 폴더 번호. `domain` = `top_folder` (탐험 페널티의 "다른 폴더" 기준).
- **제외 규칙** (사유 기록): `rag_false` / `excluded_folder` / `empty_body` / `read_error`.
- **제외 폴더는 파일을 읽기 전에 걸러냄** (22, 41, 42 등 민감 영역의 내용을 메모리에 올리지 않음). 경로의 어느 단계에서든 번호가 일치하면 제외.
- `.`으로 시작하는 폴더/파일(.obsidian 등)과 `.md` 이외 파일은 무시 (전체 .md 수에도 포함하지 않음).
- frontmatter가 없거나 깨져도 크래시하지 않고 기본값으로 로드, `has_frontmatter=False` + `warnings`에 기록. 깨진 frontmatter 블록은 본문에서 제거.
- 위키링크: `[[A]]`, `[[A|별칭]]`, `[[A#헤딩]]`, `![[A]]` → `A`. 코드블록/인라인코드 안은 무시, 중복 제거(순서 유지).
- 코멘트: frontmatter `comment` 우선, 없으면 본문의 `코멘트:` (앞에 `-`, `*`, `>` 허용, "내가 느낀 한 줄 코멘트:"도 허용).
- 인코딩: UTF-8(BOM 허용) → 실패 시 CP949 → 최후에 replace. `content_hash`는 파일 원문 바이트의 sha256.
- `status`는 raw/draft/evergreen 검증 없이 원문 유지 (stats에서 오타 확인 가능).

### 실행
```
pip install -e .
pytest
python -m dtwin.cli stats --show-skipped
```

## 2단계 완료 — 청킹 · 임베딩 · 증분 인덱싱

### 구현 파일
- `src/dtwin/chunker.py`  : 헤딩 단위 분할 -> 짧은 섹션 병합 -> 긴 섹션 문단/문장 분할(overlap)
- `src/dtwin/embedder.py` : `OllamaEmbedder`(/api/embed, 배치·재시도), `HashEmbedder`(테스트용), `l2_normalize`
- `src/dtwin/index.py`    : `build_index`, `load_index` — `data/index/{vectors.npy, chunks.jsonl, manifest.json}`
- `src/dtwin/cli.py`      : `python -m dtwin.cli index [--full] [--fake]`
- `tests/test_chunker.py`, `tests/test_embedder.py`, `tests/test_index.py`

### 설계 결정
- 청킹은 **글자 수 기준**(max 1200 / min 150 / overlap 150, config.yaml에서 조정). 토크나이저 의존성 없음.
- 코드블록 안의 `#`은 헤딩으로 보지 않음. 150자 미만 섹션은 다음 섹션과 병합.
- 임베딩 입력(`embed_text`) = `제목 > 헤딩경로` + (`코멘트: ...`) + 본문. 저장되는 `text`는 순수 본문.
- 모든 벡터는 L2 정규화(float32). 검증: 인덱싱 결과의 `벡터 길이 min/max`가 1.000000.
- **증분**: manifest에 노트별 content_hash 저장 -> 새/변경 노트만 임베딩, 삭제 노트는 제거.
  임베딩 모델 또는 청킹 파라미터가 바뀌거나 인덱스가 손상되면 전체 재생성.
- 청크 레코드에 `top_folder`, `slot_folder`, `heading_path`, `chunk_id(note_path#idx)` 저장 (3~6단계에서 사용).
- `exclude_folders`에 `"90"`(Settings) 추가.

### 실행
```
ollama pull bge-m3
python -m dtwin.cli index          # 첫 실행: 전체 / 이후: 바뀐 노트만
python -m dtwin.cli index --fake   # Ollama 없이 드라이런
```

## 3단계 완료 — 기본 검색 + 베이스라인 RAG

### 구현 파일
- `src/dtwin/search.py` : `Searcher` — 코사인 top-k(정규화 벡터의 내적), 노트당 최대 개수 제한, 모델/차원 불일치 검사
- `src/dtwin/llm.py`    : `OllamaChat` (/api/chat, num_ctx·temperature 지정, 재시도)
- `src/dtwin/rag.py`    : 인용 강제 프롬프트, 자료 번호 [1..k], `verify_citations`, `answer_question`
- `src/dtwin/cli.py`    : `search "질문"`, `ask "질문" [--k] [--show-context]`
- `tests/test_search.py`, `tests/test_llm.py`, `tests/test_rag.py`

### 설계 결정
- 이 단계는 **항해 알고리즘과 비교할 베이스라인**이다. 항해 쪽도 같은 `Searcher`/`rag` 부품을 재사용한다.
- 검색 결과는 노트당 최대 2청크(`search_max_per_note`)로 제한해 한 노트가 독점하지 않게 함. `search_min_score`가 0이면 필터 없음.
- 프롬프트는 자료에 **번호**를 붙이고 문장마다 `[n]` 인용을 강제. 근거 불충분이면 정해진 문장(`NO_ANSWER`)만 출력.
- 사후 검증: 유효한 `[n]`이 없는 문장 뒤에 `⚠`를 붙이고 개수를 경고 (외부 지식 혼입 탐지). 현재는 표시만 하고 삭제하지 않음.
- 검색 결과가 0개면 LLM을 호출하지 않고 거절.
- Ollama 기본 컨텍스트(4096)는 청크 여러 개를 넣으면 잘리므로 `llm_num_ctx: 8192`로 지정.

### 실행
```
ollama pull qwen2.5:7b
python -m dtwin.cli search "PID 제어란"
python -m dtwin.cli ask "PID 제어의 장단점은?" --show-context
```

### 3단계 첫 실행 후 보정 (텍스트 정제)
- 관찰: 노트 본문의 `![[이미지]]`, `[[위키링크]]`, 외부 AI 답변을 붙여넣은 노트의 각주 `[1]` 등이 임베딩을 흐리고,
  특히 각주 `[n]`이 RAG 프롬프트의 자료 번호 `[n]`과 충돌할 수 있음.
- `chunker.clean_text` 추가: 이미지 임베드 제거, `[[노트|별칭]]`->별칭, `[[노트#헤딩]]`->노트, 각주 `[n]` 제거.
  코드블록/인라인코드 안은 보존, 마크다운 링크 `[1](url)`은 보존.
- `ChunkParams.clean_version`을 manifest에 기록 -> 규칙을 바꾸면 인덱스가 자동 전체 재생성.
- 관찰된 점수 분포: 노트에 없는 주제("PID 제어") top-6이 0.45~0.50으로 평탄. `search_min_score` 기준은 노트에 있는 주제의 점수와 비교해 정한다.

## 4단계 완료 — 구면 기하 모듈

### 구현 파일
- `src/dtwin/geometry.py` : 구면 연산 + 진단 (아래)
- `src/dtwin/search.py`   : `Searcher(center=True)` 옵션 (평균 벡터 제거 후 검색)
- `src/dtwin/cli.py`      : `geometry-report`, `search --center/--no-center`
- `config.yaml`           : `use_centering`
- `tests/test_geometry.py` (22개)

### 핵심 함수 (5~7단계에서 사용)
| 함수 | 의미 |
|---|---|
| `tangent_toward(p, g)` | 접선 t = normalize(g - (g.p)p). g가 p와 같거나 정반대면 None |
| `tangent_cosines(V, p, t)` | 후보 v를 접평면에 투영한 방향과 t의 코사인 = **나침반 값**. `(v.t)/sqrt(1-(v.p)^2)`로 N×D 투영 없이 계산 |
| `navigation_cosines(V, p, g)` | 위 둘을 합친 편의 함수 (퇴화 시 전부 0) |
| `exp_map(p, t, θ)` | 대원을 따라 θ만큼 이동 (θ=angle(p,g)이면 g에 도착 — 테스트로 검증) |
| `slerp(a, b, f)` | 구면 보간 (정반대는 ValueError) |
| `angle_gain(p_old, p_new, g)` | 이동 전후 목표까지 각도 감소량 = 8단계 기여도 원료 |
| `center_vectors(V, mean)` | 평균 제거 후 재정규화 |
| `pair_cosine_stats`, `nearest_neighbor_cosine`, `hubness_report` | 각도 분포 / hubness 진단 (같은 노트의 청크끼리는 제외) |

### 설계 결정
- 계산은 float64, 후보 벡터는 단위벡터 가정. p에서 약 0.06°(min_sin=1e-3) 이내이거나 정반대인 후보는 방향이 없어 0.
- centering은 **기본 꺼짐**. `geometry-report`의 원본/centering 비교(평균 각도, hubness 왜도)를 보고 `use_centering`을 정한다.
- 진단 통계는 '같은 노트 청크 이웃'을 제외 -> 노트 간 항해에 의미 있는 값.

### 실행
```
pytest
python -m dtwin.cli geometry-report
python -m dtwin.cli search "질문" --center
```

## 5단계 완료 — 2단계 깔때기 (Sieve)

### 구현 파일
- `src/dtwin/sieve.py` : 지표 추출, 1차 필터, 2차 채점, 캐시, `run_sieve`
- `src/dtwin/llm.py`   : `chat(messages, json_mode=False)`, `seed` 옵션 (Ollama `format: "json"`)
- `src/dtwin/search.py`: `Searcher.score_all(query)` (모든 청크 점수, centering 반영)
- `src/dtwin/cli.py`   : `sieve "질문" [--n] [--top] [--reasons] [--no-cache]`
- `config.yaml`        : `cache_dir`, `sieve_candidates`, `sieve_context_chars`, `sieve_retries`, `sieve_temperature`, `sieve_seed`
- `tests/test_sieve.py`

### 흐름
1. **지표 추출** (LLM 1회): 질문 -> `core_metric` 1개 + 세부 `metrics` 3~5개. 파싱 실패 시 교정 메시지로 재시도, 끝내 실패하면 기본 지표(관련성/구체성/활용 가능성).
2. **1차 필터**: `질문 + 핵심 지표` 문장을 임베딩 -> 노트별 점수 = 그 노트 청크 점수의 최댓값 -> 상위 N(50). 점수 높은 청크부터 1500자까지를 채점용 발췌로 사용.
3. **2차 채점** (노트당 LLM 1회): 모든 세부 지표를 한 번에 0~10으로 채점 + 한 줄 근거. 발췌에 근거 없으면 0점이라고 지시.
4. 종합 = 유효 지표 점수의 평균. 정렬 = (실패 여부, 종합↓, 1차 점수↓).

### 설계 결정
- 모든 호출 JSON 모드 + temperature 0 + seed 고정(재현성). 점수는 0~10으로 clamp, 문자열 숫자("7")도 허용, 지표명은 공백/대소문자 무시.
- 지표가 빠지면 이전 응답과 교정 요청을 붙여 최대 `sieve_retries`회 재시도. 일부만 성공하면 `incomplete`(캐시 안 함), 전혀 못 하면 `failed`.
- 캐시(`data/cache/sieve_cache.jsonl`)의 키 = 질문 + 모델 + 지표 목록 + 노트 경로 + 발췌 해시 + 프롬프트 버전. 완전한 결과만 저장하고, 중간에 끊긴 줄은 무시.
- 프롬프트를 바꾸면 `CRITERIA_VERSION`/`SCORE_VERSION`을 올려 캐시를 무효화한다.
- 6~7단계는 `SieveResult.scored`(노트별 지표 점수 + 종합 + 1차 점수)를 항해의 2차 점수로 사용한다.

### 실행
```
python -m dtwin.cli sieve "질문" --reasons
```

## 6단계 완료 — Version 2 항해 루프 (목적지 항해)

### 구현 파일
- `src/dtwin/navigation.py` : `navigate`(순수 알고리즘), `run_navigation`(풀 생성 + 항해), `build_note_space`, `NavParams`
- `src/dtwin/search.py`     : `Searcher.embed_query`, `space_vectors`
- `src/dtwin/cli.py`        : `navigate "질문" --goal "목표 조건" [--steps] [--no-sieve] [--alternatives]`
- `config.yaml`             : `nav_*` 항목
- `tests/test_navigation.py` (25개)

### 알고리즘
출발 p0 = 질문 벡터 q, 목표 g = 목표 조건 문장의 벡터. 후보 풀 = (질문+목표로 만든) 2단계 깔때기 상위 노트. 매 스텝:

    total(v) = w_dir*dir(v) + w_prog*prog(v) + w_sieve*sieve(v) + lam(t)*explore(v)

- `dir`   : 나침반. v를 p의 접평면에 투영한 방향과 목표 접선 t의 코사인 (`geometry.tangent_cosines`)
- `prog`  : 진전도. (angle(p,g) - angle(v,g)) / angle(p,g), [-1,1]로 clip
- `sieve` : 2차 채점 종합/10 (`--no-sieve`면 0)
- `explore`: 처음 가는 도메인 1.0, 이미 간 도메인인데 현재와 다르면 0.5, 현재와 같으면 0
- `lam(t)` : linear(마지막 스텝에서 정확히 0) / exp / none. 초반 탐험, 후반 탐욕적 수렴
- 선택: 기본은 argmax(동점이면 경로 사전순). `nav_sample_temperature>0`이면 softmax 샘플링(온도도 마지막 스텝에 0으로 감소, seed 고정)
- 이동: 기본은 선택한 노트로 점프. `nav_step_fraction<1`이면 slerp로 일부만 이동
- 홈 도메인 = 질문과 가장 가까운 후보 노트의 도메인 (처음부터 '다른 폴더'를 구분하기 위함)
- 중단: arrived(목표 15° 이내) / max_steps / pool_exhausted / stalled(수렴 단계에서 진전 없는 스텝 연속 patience회) / empty_pool
- 방문한 노트 재선택 금지. 후보 풀 밖의 노트는 선택 불가. 현재 위치에서 min_move_deg(3°) 이내의 노트는 방향이 불안정해 나침반 값 0.

### 로그 (8단계 기여도의 원료)
`StepLog`: 단계 유형(탐험/수렴), 노트, 도메인, dir/prog/sieve/explore/lam/total, 이동 전후 목표까지 각도, gain_deg, 탈락한 차선책 top-3.

### 실행
```
python -m dtwin.cli navigate "질문" --goal "원하는 답의 조건" --no-sieve --alternatives   # 빠른 모드
python -m dtwin.cli navigate "질문" --goal "원하는 답의 조건"                            # LLM 채점 포함
```

## 7단계 완료 — Version 1 항해 (대항해 시대, 목적지 없이 질문만)

### 구현 파일
- `src/dtwin/voyage.py` : `V1Params`, `explore_steps`, `synthesize_goal`, `voyage`(순수 알고리즘), `run_voyage`
- `src/dtwin/navigation.py` : `NavParams.revisit_bonus` 추가(기본 0.5, V1과 공유), `navigate()`에 선택 인자
  `start`/`visited_init`/`home_domain_init` 추가(기본값이면 기존 동작 완전 불변), `StepLog.rel`/`StepLog.div`,
  `NavResult.synthesized_goal` 필드 추가
- `src/dtwin/cli.py` : `python -m dtwin.cli voyage "질문" [--steps] [--no-sieve] [--no-cache] [--alternatives] [--explore-ratio]`
- `config.yaml` / `src/dtwin/config.py` : `nav_revisit_bonus`, `nav1_*` 7종
- `tests/test_voyage.py` (16개)

### 알고리즘
목적지 g 없이 질문 q만으로 출발한다. 전체 스텝 T(`nav_max_steps`) 중 탐험 스텝 수
`k = max(1, round(T * nav1_explore_ratio))`(T=1이면 k=1)를 떼어 두 단계로 나눈다.

**1) 탐험 (스텝 1..k, 위치는 q에 고정)**: 매 스텝 미방문 후보 v에 대해

    score(v) = w_rel*rel(v) + w_div*div(v) + w_dom*dom(v) + w_sieve*sieve(v)
    rel(v) = cos(v, q)                            질문과 얼마나 관련 있는가
    div(v) = 1 - max(cos(v, w) for w in chosen)    이미 고른 노트들과 얼마나 다른가 (첫 스텝은 1.0)
    dom(v) = 처음 가는 도메인 1.0 / 가본 도메인인데 현재와 다르면 revisit_bonus(0.5) / 같으면 0.0
    sieve(v) = 2차 채점 종합/10 (없으면 0)

- 제약: `angle(v, q) <= nav1_max_angle_deg`(기본 78°)인 후보만 대상. 하나도 없으면 그 스텝의
  미방문 후보 전체 중 q와 가장 가까운 상위 20%(최소 1개)로 완화한다.
- 선택: argmax(동점이면 경로 사전순). `nav_sample_temperature>0`이면 소프트맥스 샘플링(온도는
  탐험의 **마지막 스텝**에서 0으로 감소, seed 고정) — V2와 같은 담금질 감각이지만 전체 스텝이 아니라
  탐험 구간 안에서 어닐링한다.
- `dom` 규칙은 V2(`navigate`)의 explore 규칙과 동일하되(홈 도메인 = 질문과 가장 가까운 후보의 도메인),
  **독립적으로 재구현**했다(재사용 요청 시 "voyage.py에 독립 구현" 선택).

**2) 합성 목표**: 탐험에서 고른 노트 벡터들의 평균을 정규화한 `m`과 질문 `q`를 섞어

    g* = normalize(goal_mix*q + (1-goal_mix)*m)     (기본 goal_mix=0.5)

q와 m이 정반대라 괄호 안이 영벡터가 되면 `g* = m`으로 대체한다(0으로 나누는 것을 방지).

**3) 수렴 (남은 T-k 스텝)**: 마지막 탐험 지점에서 g*로 기존 `navigate()`를 재사용해 항해한다.
이를 위해 `navigate()`에 `start`(기본 None=q), `visited_init`(기본 None=빈 집합),
`home_domain_init`(기본 None=질문과 가장 가까운 후보의 도메인) 세 개의 선택 인자를 추가했다 —
모두 기본값이면 6단계 동작과 100% 동일함을 `tests/test_navigation.py` 전체 통과로 확인했다.
수렴 단계는 `lam0=0`(탐험 없음)으로 호출하고, 풀에서 탐험이 방문한 노트를 제거해 재방문을 막는다.

### 설계 결정 (질문-답변으로 확정)
- **탐험 dom 규칙은 navigation.py 함수 추출 없이 voyage.py에 독립 구현**한다(두 모듈이 완전히 분리).
- **max_angle_deg 완화 기준은 그 스텝의 '미방문 후보 전체'** 중 q와 가까운 상위 20%(풀 전체가 아님).
- **StepLog 호환성**: 탐험 스텝은 `dir_cos=rel`, `progress=div`로 기존 필드를 재사용해서 채우고,
  신규 `rel`/`div` 필드에도 같은 값을 중복 저장한다(CLI/기존 소비자 호환 + 명확한 신규 접근 경로).
- **synthesized_goal.nearest_notes**는 탐험에서 이미 방문한 노트를 제외한 나머지 풀에서 g*와
  가장 가까운 3개를 보여준다(이미 본 노트를 또 추천하지 않기 위해).
- **revisit_bonus**: 원래 `navigate()`에 `0.5`로 하드코딩되어 있던 값을 `NavParams.revisit_bonus`
  (기본 0.5, `nav_revisit_bonus`)로 승격해 V1 탐험과 V2가 공유한다. 6단계 동작/테스트는 기본값이
  같아 영향 없음.
- 수렴 단계에서 넘겨주는 `nav_params`는 `max_steps`만 `T-k`로, `lam0`만 `0.0`으로 바꾼 사본이다
  (나머지 가중치·arrive_angle_deg·patience 등은 V2 설정을 그대로 물려받는다).

### 파라미터 기본값 (`nav1_*`, V1Params)
| 이름 | 기본값 | 의미 |
|---|---|---|
| `nav1_explore_ratio` | 0.5 | 전체 스텝 중 탐험 비율 |
| `nav1_w_rel` | 1.0 | 탐험: 질문 관련성 가중치 |
| `nav1_w_div` | 1.0 | 탐험: 다양성 가중치 |
| `nav1_w_dom` | 0.5 | 탐험: 새 도메인 보너스 가중치 |
| `nav1_w_sieve` | 0.5 | 탐험: 2차 채점 가중치 |
| `nav1_max_angle_deg` | 78.0 | 탐험 후보 제약 각도 |
| `nav1_goal_mix` | 0.5 | 합성 목표에서 q의 비중 |
| `nav_revisit_bonus`(공유) | 0.5 | 가본 도메인(다른 곳)으로 재방문 시 보너스 |

### 로그 / 출력
탐험 스텝은 `StepLog.rel`/`div`(+ 호환용 `dir_cos`/`progress`)를, 수렴 스텝은 기존 `dir_cos`(나침반)/
`progress`(진전)를 그대로 쓴다. `NavResult.synthesized_goal`에 `angle_q_g_deg`(질문→g* 각도)와
`nearest_notes`(g*에 가까운 미방문 풀 노트 3개의 (제목, 코사인))를 담는다.

### 실행
```
python -m dtwin.cli voyage "내 전공 지식으로 만들 수 있는 새로운 프로젝트 아이디어는?" --no-sieve --alternatives
python -m dtwin.cli voyage "질문" --steps 8 --explore-ratio 0.4   # 채점 포함(느림), 탐험 비율 직접 지정
```

## 8단계 완료 — 출력 생성기 (항해 경로 + 나침반 기여도 + 핵심 키)

### 구현 파일
- `src/dtwin/contribution.py` : `compute_contribution` — 위치열 q→노트1→…→노트n 을 g_ref 기준으로 채점
- `src/dtwin/insight.py` : 핵심 키 생성(`generate_insight`) + 검증 3종(인용/수치/의미 지지) + 캐시
- `src/dtwin/report.py` : `render_report`(마크다운 조립), `slugify`/`report_filename`/`save_report`
- `src/dtwin/navigation.py` : `NavResult.q_vec`/`g_vec` 필드 추가(`navigate`가 채움, 기본 None이면 기존 동작 불변)
- `src/dtwin/voyage.py` : `voyage()`가 `result.q_vec=q`, `result.g_vec=g*`(합성 목표)를 채움
- `src/dtwin/cli.py` : `navigate`/`voyage`에 `--no-key`/`--strict`/`--no-strict`/`--save` 공통 옵션 추가,
  `_append_contribution_and_key` 헬퍼로 기존 표 출력 뒤에 기여도 표 + 핵심 키를 이어 붙임
- `config.yaml` / `src/dtwin/config.py` : `key_context_chars`, `key_max_checked`, `key_max_regens`,
  `key_strict`, `report_dir`
- `tests/test_contribution.py`(6개), `tests/test_insight.py`(11개), `tests/test_report.py`(7개)

### 1) 나침반 기여도 (`contribution.py`)
기준 목표 `g_ref`는 `navigate`면 목표 g, `voyage`면 탐험이 합성한 g*다. 이를 위해 `NavResult`에
직렬화와 무관한 선택 필드 `q_vec`/`g_vec`(`field(repr=False, compare=False)`)을 추가했고, `navigate()`와
`voyage()`가 끝에서 이 값을 채운다. `NavResult`는 어디서도 `asdict()`로 직렬화되지 않음을 확인해
안전하게 numpy 배열을 담았다.

위치열은 `q → 경로의 각 StepLog.note_path가 가리키는 NoteSpace 벡터` 순서로 구성한다 — **탐험/수렴 구분 없이**
전체 경로를 g_ref 기준으로 일괄 계산한다(탐험 단계도 "그 노트로 점프했다"고 가정, 질문 그대로의 위치열 정의를 따름).

    gain_i(도) = angle(이전 위치, g_ref) - angle(현재 위치, g_ref)     (양수 = 가까워짐)
    pct_i = 100 * max(gain_i, 0) / sum_j max(gain_j, 0)                (분모가 0이면 전부 0% + no_positive_gain 플래그)

`gain_i <= 0`인 스텝은 `label="우회"`로 표시하고 기여도는 0%. 추가로 `alignment = cos(노트, g_ref)`를
"정렬도" 열로 보여준다. 합계는 부동소수 오차를 제외하면 100.0%.

### 2) 핵심 키 생성 + 검증 (`insight.py`)
경로의 각 노트에서 `build_sources`로 발췌를 만든다(`sieve.stage1_candidates`와 같은 "점수 높은 청크부터
`key_context_chars`까지" 방식이지만, 전체 노트가 아니라 경로 노트로만 범위를 제한하고 쿼리는 문장이 아니라
질문 벡터 q를 그대로 쓴다). 자료 번호 `[1]..[n]`은 경로 순서. 시스템 프롬프트는 `rag.py`와 같은 가드레일
(자료만 사용, 문장마다 인용 강제, 방향/수치/인과관계를 자료 그대로, 근거 부족 시 `rag.NO_ANSWER`)에
"첫 문장 = 한 줄 요약", "노트 간 연결 설명"을 더했다. **V1(voyage)은 목표 조건 문장이 없으므로 프롬프트에서
통째로 생략**한다(질문만 전달).

검증은 문장 단위로 3종:
- **a) 인용 유무** — `rag.verify_citations`를 그대로 호출해 "인용 없음" 문장을 찾는다. 문장 분리도
  `rag._SENT_SPLIT_RE`/`_BULLET_RE`/`_normalize_cites`를 재사용해 `verify_citations`의 판정과 1:1로 맞춘다.
- **b) 수치 일치** — `[n]`을 제거한 뒤 "숫자+바로 뒤 단위/%"를 하나의 토큰으로 추출(예 "3.5V", "10%")해서
  인용된 자료 발췌의 숫자 토큰 집합에 전부 포함되는지 검사. 한글 조사가 토큰에 섞이지 않도록 단위는
  `[a-zA-Z]+`/`%`만 허용한다.
- **c) 의미 지지 판정** — 인용된 발췌와 문장만 LLM(JSON 모드, temperature 0)에 보여주고
  `{"verdict": "supported|partial|unsupported", "reason": ...}`를 받는다. 방향/조건이 반대면 unsupported로
  판정하라고 프롬프트에 명시. 인용이 있는 문장만, 최대 `key_max_checked`(기본 8)개까지만 판정한다.
  JSON 파싱 실패는 `sieve.py`와 같은 재시도 방식(교정 메시지 후 재호출), 끝내 실패하면 `"unchecked"`.
  결과는 `JsonCache`(`cache_dir/insight_cache.jsonl`)에 저장하고, 키에 `모델명·문장·인용 발췌 해시·
  INSIGHT_VERSION`을 넣어(프롬프트를 바꾸면 버전을 올려 캐시 무효화, `sieve.py`의 `CRITERIA_VERSION` 패턴과 동일)
  재호출을 막는다.

**재생성**: `unsupported` 또는 `numeric_mismatch`인 문장이 있으면(**인용 없음은 집계에서 제외**) 문제
문장 목록을 알려주고 최대 `key_max_regens`(기본 1)회까지 다시 쓰게 한다. 재생성 결과의 문제 문장 수가
"더 적을 때만" 채택하고, 그렇지 않으면 원래 답을 유지한다.

**strict 모드**(`key_strict`, 기본 false): 최종 출력에서 `unsupported`/`numeric_mismatch`/인용 없음 문장만
제거하고 제거된 개수를 요약에 표시한다. `partial`과 `unchecked`는 strict에서도 그대로 유지(표시만 생략,
비strict에서는 `⚠`(인용 없음) / `❌`(불일치·수치 불일치) / `?`(미검증)를 문장 끝에 붙인다).

### 3) 리포트 + CLI (`report.py`, `cli.py`)
`render_report`는 질문/목표/모드 → 경로 한 줄(`질문 → [탐험] A → [수렴] B → 목표`, V1은 끝이 `g*`) →
나침반 기여도 표 → 핵심 키 본문+검증 요약 → 출처 표 순으로 마크다운을 조립한다. V1이면 합성 목표
(질문과의 각도, 방문하지 않은 노트 중 g*에 가까운 3개)도 포함한다. 경로가 비어 있으면 기여도/핵심 키
섹션에 이유를 적고 넘어간다(에러 아님).

`navigate`/`voyage` 명령에 `--no-key`(핵심 키 생략), `--strict/--no-strict`(생략하면 config의
`key_strict`), `--save`(마크다운 저장)를 추가했다. 두 명령 모두 공통 헬퍼
`_append_contribution_and_key()`를 호출해 **기존 표 출력은 그대로 두고 그 뒤에** 기여도 표와 핵심 키를
이어서 출력한다(기존 명령의 기본 출력/동작 불변). 저장 파일명은
`YYYYMMDD-HHMM_<질문 앞 20자 slug>.md`이며, 한글은 그대로 두고 OS 금지 문자(`\/:*?"<>|`와 개행)만
밑줄로 치환한다.

### 설계 결정 (질문-답변으로 확정)
- 기여도는 탐험/수렴 구분 없이 **q→노트1→…→노트n 전체 경로**를 g_ref(V2=g, V1=g*) 기준으로 계산한다.
- V1의 핵심 키 프롬프트는 목표 조건 항목을 통째로 생략한다(질문만).
- `insight.py`에 `INSIGHT_VERSION` 캐시 버전 상수를 두어 `sieve.py`와 일관된 캐시 무효화 체계를 쓴다.
- 수치 토큰은 "숫자+바로 뒤 단위/%"를 하나로 보고 정확히 일치해야 한다("3.5V" 전체 일치, 조사는 제외).
- 재생성 채택 기준은 `unsupported + numeric_mismatch`만 합산(인용 없음은 제외)해 더 적을 때만 교체.
- strict 모드는 `unsupported`/`numeric_mismatch`/인용 없음만 제거하고 `partial`/`unchecked`는 유지한다.
- `NavResult.q_vec`/`g_vec`은 직렬화와 무관한 선택 필드로 추가했다(`asdict()`로 쓰이는 곳이 없음을 확인).

### 완료 조건 확인 (실제 Ollama로 라이브 실행)
```
python -m dtwin.cli navigate "LDO와 스위칭 레귤레이터는 언제 각각 쓰는 게 좋은가?" \
    --goal "효율, 발열, 노이즈, 비용을 비교한 선택 기준" --no-sieve --save
python -m dtwin.cli voyage "내 전공 지식으로 만들 수 있는 새로운 프로젝트 아이디어는?" --no-sieve --save
```
두 명령 모두 경로 → 스텝별 표 → 나침반 기여도(합 100%) → 핵심 키(인용/검증 요약) → 출처 →
`data/reports/`에 마크다운 저장까지 에러 없이 출력됨을 확인했다. CLI 자체의 `CliRunner` 자동화 테스트는
추가하지 않았다 — `navigate`/`voyage`가 실제 `config.yaml`의 인덱스·Ollama를 필요로 해 기존 테스트
관례(단위 함수 테스트, CLI는 직접 실행 검증)와 맞지 않다고 판단했고, 대신 `contribution`/`insight`/`report`
단위 테스트로 로직을 충분히 커버했다.

