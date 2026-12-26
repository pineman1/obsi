# PROGRESS

## 구조 변경 (연상 탐색으로 전환)

프로젝트 방향이 "질문→정답"(RAG/2단계 깔때기/구면 항해 Version 1·2)에서 "키워드 연상 탐색"(walk → compose → report)으로 바뀌었다. 재작성 1~5단계를 거쳐 옛 구조를 완전히 교체했다. **아래 "1단계 완료" ~ "웹 화면 (초기 버전)" 섹션은 `v0-rag-navigation` 태그에서 확인할 수 있는 옛 설계 기록이며, 참고용으로만 남겨 둔다(삭제하지 않음).**

### 새 파일 구조
```
src/dtwin/
  vault.py, models.py, chunker.py, embedder.py, index.py, geometry.py, llm.py   (변경 없음)
  cache.py          JsonCache, make_key (jsonl 캐시)
  jsonutil.py       extract_json, chat_json (LLM JSON 응답 파싱 + 재시도 공용 유틸)
  notespace.py      NoteSpace, build_note_space (노트 단위 벡터 공간)
  search.py         Searcher (+ rank_notes, embed_text 추가)
  config.py         Config (keywords_*, walk_*, compose_* 설정)
  keywords.py       Keyword, KeywordStore, extract_keywords, compute_idf (노트 키워드 추출)
  walk.py           WalkParams, run_walk, select_start_notes, select_branch_keywords, judge_round (분기 탐색)
  compose.py        generate_sentence, check_bridges, order_sentences, compose_all (문장 생성·정렬)
  report.py         ReportParams, render_report, save_report (마크다운 리포트)
  cli.py            stats, index, keywords, walk, search, geometry-report
  web/app.py, web/pipeline.py, web/static/index.html   (키워드 입력 기반 새 API/화면)
```

### 명령어
```
python -m dtwin.cli stats
python -m dtwin.cli index
python -m dtwin.cli keywords --limit 3
python -m dtwin.cli keywords --show "노트 제목 일부"
python -m dtwin.cli walk --in "PID,안정성" --out "새로운 제품 아이디어" --n0 2 --r 3 --depth 4 [--tree-only] [--no-order] [--save]
python -m dtwin.cli search "질문"
python -m dtwin.cli geometry-report
python -m dtwin.web --open
```

### 설정 요약 (config.yaml)
- 공용: `cache_dir`, `sieve_retries`, `sieve_temperature`, `sieve_seed`(LLM 호출 재시도/온도/시드 — 이름은 옛 sieve 시절 그대로 재사용), `report_dir`
- 키워드 추출: `keywords_context_chars`, `keywords_min`, `keywords_max`, `keywords_max_links`
- 탐색(walk): `walk_n0`, `walk_r`, `walk_depth`, `walk_start_pool`, `walk_candidates`, `walk_judge_weight`, `walk_link_bonus`, `walk_weights_early/mid/late`, `walk_merge_duplicate_leaves`, `walk_max_leaves`, `walk_seed`
- 문장·정렬(compose): `compose_sentence_max_chars`, `compose_bridge_min_cos`, `compose_workers`, `compose_order_retries`
- 옛 `nav_*`, `nav1_*`, `key_*`, `sieve_candidates`, `sieve_context_chars`는 더 이상 쓰이지 않아 제거했다. `Config(extra="ignore")`이므로 기존 config.yaml에 이 키들이 남아 있어도 에러 없이 무시된다.

### 호출 수 공식 (요약)
- **walk**: 레벨 0 판단 1회(캐시 안 함) + 라운드 t의 프런티어 노드 수 × r(라운드별 분기 키워드마다 후보 5개를 한 번에 판단). 총합 ≈ `1 + Σ (이전 라운드 노드 수) × r` (캐시 미스 기준).
- **compose**: 잎마다 문장 생성 1회 + 계층 정렬은 그룹(형제 집합)마다 1회(그룹 수는 대략 `n_leaves / r` 정도이며 트리를 타고 루트까지 올라가며 반복).

### 삭제된 파일
- `src/dtwin/sieve.py`, `navigation.py`, `voyage.py`, `rag.py`, `insight.py`, `contribution.py`
- `tests/test_sieve.py`, `test_navigation.py`, `test_voyage.py`, `test_rag.py`, `test_insight.py`, `test_contribution.py`
- (제거 전 호환용으로 남겨뒀던) `tests/test_cache.py`/`test_notespace.py`의 "옛 경로 재노출 확인" 테스트 2개

### 남은 파일 (src/dtwin)
`__init__.py, cache.py, chunker.py, cli.py, compose.py, config.py, embedder.py, geometry.py, index.py, jsonutil.py, keywords.py, llm.py, models.py, notespace.py, report.py, search.py, vault.py, walk.py, web/`

### 웹 API 변경
- `POST /api/estimate`: 예상 최종 문장 수·소요 시간 계산(한도 초과 시 422)
- `POST /api/jobs`: 새 `RunRequest`(input_keywords, output_keywords, n0, r, depth, use_judge) 기준
- `GET /api/jobs/{id}`: status에 `cancelled` 추가
- `POST /api/jobs/{id}/cancel`: 취소 플래그 설정(진행 중인 LLM 호출이 끝나는 대로 WalkCancelled/ComposeCancelled로 중단)
- `POST /api/jobs/{id}/save`: 새 report.py 형식으로 저장
- 화면: 입력/아웃풋 키워드 입력 + 옵션(n0/r/depth/LLM 판단 사용) → 예상치 실시간 표시 → 진행률 + 취소 → 요약/정렬된 문장(경로 칩, 약한 다리·폴백 배지, 그룹 구분선)/접이식 트리/경고/리포트 저장. 옛 항해/기여도/핵심 키 UI는 모두 제거.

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

## 웹 화면 (초기 버전)

- 실행: `python -m dtwin.web --open` (기본 127.0.0.1:8000, 이 컴퓨터에서만 접속). 옵션 `--port`, `--config`.
- 파일: `src/dtwin/web/{app.py, pipeline.py, __main__.py, static/index.html}`, `tests/test_web.py`. 기존 `cli.py`는 수정하지 않음.
- `pipeline.run_pipeline`은 cli의 navigate/voyage 명령과 같은 호출을 수행하고(7~8단계 모듈은 호출 시점에 import, 결과 필드는 getattr로 방어적으로 읽음) JSON을 반환. 핵심 키 생성만 실패하면 경로·기여도는 그대로 돌려주고 `insight_error`를 담는다.
- API: `GET /api/status`, `POST /api/jobs`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/save`, `GET /`. 작업은 단일 워커 스레드에서 순차 실행, 메모리에 최대 50개 보관.
- 화면: 질문/모드(🧭 목적지 항해·🌊 대항해)/목표 조건/옵션 입력 → 진행 표시 → 경로 카드(기여도 막대, 클릭 시 점수 구성·차선책·옵시디언 링크) → 각도 그래프 → 기여도 표 → 결론(문장별 검증 아이콘, 인용 번호 클릭 시 출처 강조) → 출처. 모든 텍스트는 textContent로만 삽입(XSS 방지), 외부 리소스 없음.
- 한계: 결과·작업은 서버 재시작 시 사라짐(리포트 저장 버튼으로 파일 보관), 최근 실행 목록·2D 지도·설정 비교는 아직 없음. 문장별 검증 상태는 insight 결과의 `sentences`가 있으면 그것을, 없으면 본문의 ❌ ⚠ ◐ ✅ ? 표시를 읽어 만든다.

## 재작성 1/5: 부품 분리

프로젝트 방향이 "질문→정답"(rag/sieve/navigation)에서 "키워드 연상 탐색"으로 바뀌면서, 새 코드(2~5단계)가 재사용할 부품만 먼저 새 파일로 옮겼다. 옛 모듈(sieve/navigation/voyage/rag/insight/contribution/report)은 아직 삭제하지 않고 그대로 동작한다(마지막 5/5에서 삭제 예정).

### 구현 파일
- `src/dtwin/cache.py` (신규): `JsonCache`, `make_key` — sieve.py에서 그대로 옮김. `sieve.py`는 `from .cache import JsonCache, make_key`로 재노출해 기존 `from dtwin.sieve import JsonCache` 경로도 계속 동작.
- `src/dtwin/jsonutil.py` (신규): `extract_json`(sieve.py에서 이동, sieve.py가 재노출) + 공용 `chat_json(llm, messages, parse, retry_message, max_retries=2) -> (결과, 마지막 raw, 호출 횟수)`. JSON 모드로 호출 → `parse(extract_json(raw))`가 None이 아니면 즉시 반환, 실패하면 `[... , {"assistant": raw}, {"user": retry_message}]`를 붙여 최대 `max_retries`회 재시도. 입력 `messages` 리스트는 변형하지 않는다(새 리스트 생성).
- `src/dtwin/notespace.py` (신규): `NoteSpace`, `build_note_space` — navigation.py에서 그대로 옮김. `navigation.py`는 `from .notespace import NoteSpace, build_note_space`로 재노출.
- `src/dtwin/search.py` (수정): 노트 단위 랭킹 추가.
  - `NoteHit` dataclass (note_path, title, top_folder, slot_folder, score, chunk_ids, excerpt)
  - `Searcher.rank_notes(vec, k, exclude=None, excerpt_chars=600)`: 입력 벡터는 이미 같은 공간(centering 반영)의 단위벡터. 노트 점수 = 그 노트 청크 점수의 최댓값, exclude 노트 경로 제외, 점수 내림차순(동점은 경로 사전순) 정렬, 발췌는 점수 높은 청크부터 excerpt_chars까지 이어붙임(sieve.stage1_candidates와 같은 로직을 search.py 안에 독립적으로 구현해 순환 import를 피함).
  - `Searcher.embed_text(text)`: `embed_query`와 동일하되 같은 문자열은 인스턴스 메모리(`_embed_cache`)에 캐시.

### 테스트 (신규)
- `tests/test_cache.py`, `tests/test_jsonutil.py`(성공/재시도 성공/끝내 실패/재시도 메시지가 대화에 붙는지/입력 메시지 불변), `tests/test_notespace.py`, `tests/test_search.py`에 rank_notes(정렬·exclude·k=0·발췌 길이 상한·동점 규칙)와 embed_text 캐시 테스트 추가.

### 설계 결정
- 옛 모듈은 새 부품을 `from .cache import ...` / `from .jsonutil import ...` / `from .notespace import ...` 형태로 다시 import해서 중복 정의를 없앴다. 공개 이름(클래스/함수 객체)은 동일하므로 `from dtwin.sieve import JsonCache`, `from dtwin.navigation import NoteSpace` 등 기존 import 경로는 변경 없이 계속 동작한다 (`is` 비교로 테스트에서 확인).
- `rank_notes`는 `sieve.stage1_candidates`의 발췌 로직을 그대로 가져오되 search.py 내부에 두어 `search → sieve` 방향의 기존 의존 관계를 뒤집지 않았다(sieve.py가 search.py의 Searcher를 사용하므로 역방향 import는 순환 참조가 된다).
- `chat_json`은 호출 횟수(`n_calls`)를 튜플 세 번째 값으로 반환해 테스트에서 재시도 횟수를 그대로 검증할 수 있게 했다.

### 실행
```
pytest
```

## 재작성 2/5: 노트 키워드 추출과 캐시

연상 탐색에서 노트와 노트를 잇는 "다리"는 노트의 **키워드**다. "제어", "모델"처럼 흔한 주제어가 아니라 노트 본문에 실제 근거가 있는 구체적인 개념·속성·관계(지연, 안정성, 발열, 병렬 처리 등)를 LLM으로 뽑는다.

### 구현 파일
- `src/dtwin/keywords.py` (신규)
  - `Keyword` dataclass: term, gloss, kind("개념"|"속성"|"링크"), idf(0~1), source("llm"|"link"|"fallback")
  - `extract_keywords(note, llm, cache, context_chars, min_n, max_n, max_links, max_retries) -> NoteKeywords`: `chunker.clean_text`로 정제한 본문 앞 `keywords_context_chars`자를 LLM(JSON 모드, temperature 0, seed 고정)에 보내 5~8개를 요청. term 공백 정규화 후 중복 제거, 길이 제한(12자), gloss 40자 컷, 최소 개수(`keywords_min`) 미달이면 `jsonutil.chat_json`의 재시도 메시지로 재시도. 노트의 위키링크 중 최대 `keywords_max_links`개를 kind="링크"로 보강(LLM 호출과 무관하게 항상 적용, 캐시된 결과에도 적용).
  - 폴백(`fallback_keywords`): LLM이 끝내 실패하면 헤딩 경로 + 위키링크로 키워드를 만들고 `source="fallback"`. 폴백은 캐시하지 않는다(다음 실행에서 다시 LLM을 시도).
  - 캐시 키 = (KEYWORDS_VERSION, llm.model_name, note.content_hash) → `cache_dir/keywords_cache.jsonl`. 완전한 LLM 결과만 저장(위키링크 보강 전 상태로 저장하고, 보강은 조회 시 다시 적용).
  - `compute_idf(all_keywords)`: 정규화한 term의 문서빈도 df로 `idf = log((N+1)/(df+1)) / log(N+1)`을 계산해 각 Keyword.idf를 제자리에서 채움. 모든 노트에 있는 키워드는 idf가 0에 가깝고, 드문 키워드는 1에 가까움.
  - `KeywordStore`: 볼트 전체 노트의 키워드를 보관. `ensure(notes, progress, cancel)`은 캐시에 없는(아직 메모리에 없는) 노트만 추출하고 progress 콜백 `(done, total)`과 cancel 콜백을 지원해 중단 후 재실행 시 이어서 처리. `get(note_path)`는 idf가 채워진 키워드 목록, `get_or_extract(note)`는 없으면 즉석 추출(지연 추출).
- `src/dtwin/config.py` (수정): `keywords_context_chars`(3000), `keywords_min`(3), `keywords_max`(8), `keywords_max_links`(3) 추가. 양수 검증 + `keywords_max >= keywords_min` 검증.
- `config.yaml` (수정): 위 4개 값 추가.
- `src/dtwin/cli.py` (수정): `keywords [--limit N] [--show "제목 일부"]` 명령 추가. `load_vault` 기준 노트를 모두(또는 `--limit`개만) 읽어 `KeywordStore.ensure`로 캐시를 채우고(rich 진행 막대) 노트 수/성공/폴백/평균 키워드 수/LLM 호출 수를 표로 출력. `--show`는 해당 노트의 키워드(term/gloss/kind/idf/source)를 표로 출력(지연 추출 가능). LLM 호출 수 집계를 위해 `OllamaChat`을 감싸는 `_CountingChat` 헬퍼를 추가.

### 테스트 (신규, 가짜 LLM만 사용·네트워크 금지)
- `tests/test_keywords.py`: 정상 파싱/캐시 적중(LLM 호출 0회)/중복·길이·최소개수 검증 후 재시도/JSON 실패→재시도 성공/끝내 실패→폴백(캐시 안 됨, 재호출됨)/위키링크 보강과 개수 제한·중복 스킵/노트 본문 변경(content_hash)→재추출/IDF(흔한 키워드가 더 낮음, 모든 노트 포함 시 0 근처, 빈 입력 무해)/KeywordStore의 진행 콜백·취소·이어하기·get·get_or_extract.

### 설계 결정
- 위키링크 보강은 "사용자가 직접 만든 연상"이므로 LLM 캐시 여부와 무관하게 매번 다시 적용한다(캐시에는 LLM 결과만 저장하고, 로드 시 `_augment_with_links`를 다시 호출).
- 폴백 키워드는 신뢰도가 낮으므로(제목/헤딩만으로 구성) 캐시하지 않아, Ollama가 나중에 복구되면 자동으로 다시 시도된다.
- `compute_idf`는 `KeywordStore` 내부에서 새 노트가 추가될 때마다 다시 계산하지 않고 `_idf_dirty` 플래그로 지연 계산해 큰 볼트에서도 O(노트 수)로 끝난다.
- CLI `keywords --show ""`처럼 빈 문자열을 주면 "필터 없음"으로 해석된다(파이썬 falsy 문자열 규칙과 동일하게 의도적으로 둠).

### 실행
```
pytest
python -m dtwin.cli keywords --limit 3
python -m dtwin.cli keywords --show "노트 제목 일부"
```

## 재작성 3/5: 키워드 연상 분기 탐색 (walk)

입력 키워드(1~5개)에서 출발해, 매 라운드 현재 노트의 키워드를 "다리" 삼아 r개씩 가지를 쳐서 깊이 n까지 확장하는 분기 트리를 만든다. 최종 잎(leaf) 수의 상한은 `N0 * r^n`(기본 2*3^4=162). 레벨 0 = 시작 노트 N0개, 레벨 1..n = 노트마다 r개 자식. 경로 길이 = n+1개 노트.

### 알고리즘
1. **단계별 가중치**: 라운드 t=1..n에 대해 u=(t-1)/(n-1)(n=1이면 u=1)로 앵커 [입력, 노트키워드, 아웃풋] early=[0.7,0.3,0.0](u=0) → mid=[0.45,0.45,0.10](u=0.5) → late=[0.10,0.30,0.60](u=1)를 구간별 선형 보간 후 합이 1이 되게 정규화(`round_weights`). 레벨 0(시작 노트 선택)은 입력 키워드만(가중치 [1,0,0], `select_start_notes`는 e_in만 사용).
2. **레벨 0**: `searcher.rank_notes(e_in, walk_start_pool)`로 후보 10개를 뽑고, LLM이 한 번의 호출로 "입력 키워드 부합도"를 0~10 채점(`select_start_notes`, 매번 항상 수행·캐시 없음). 최종 점수 = `judge_weight*LLM/10 + (1-judge_weight)*임베딩(후보 안 min-max)`. 점수 순으로 N0개를 고르되 같은 도메인(top/slot)이 겹치면 건너뛰고(1차), 부족하면 겹침 허용(2차).
3. **라운드 t(노트 X 확장)**:
   - `select_branch_keywords`: X의 키워드(`KeywordStore.get_or_extract`)에서 점수 = `idf + 0.5*cos(e_kw, g_t) + (kind=="링크"면 walk_link_bonus)`(g_t = normalize(w_in*e_in + w_out*e_out), 둘 다 0이면 생략) 순으로 탐욕적으로 r개를 고르되 이미 고른 키워드와 cos>0.85면 건너뜀(다양성). 키워드가 r개보다 적으면 경고와 함께 그만큼만 분기.
   - 분기 키워드 k마다 질의 `q = normalize(w_in*e_in + w_note*e_k + w_out*e_out)`로 `rank_notes(q, walk_candidates, exclude=경로의 노트+이번 확장에서 이미 뽑힌 형제)`.
   - `judge_round`: 현재 노트 발췌 + 분기 키워드 + 후보 5개(번호 매김) + 이번 라운드 초점을 말로 풀어 한 번의 호출로 `{"scores":{...},"bridge":"..."}`를 받는다(`jsonutil.chat_json`으로 재시도). 최종 점수 = `judge_weight*LLM/10 + (1-judge_weight)*임베딩(후보 안 min-max)`. 최고점 노트를 자식으로, 간선(분기 키워드/bridge 문장/judge_score/embed_score)을 저장.
   - JSON이 끝내 실패하면 임베딩 점수만으로 선택하고 `judge_failed=True`(캐시 안 함). 후보가 하나도 없으면 `DeadEnd`로 기록(leaf 취급 안 함).
4. **캐시**(`cache_dir/walk_cache.jsonl`): 키=(WALK_VERSION, 모델명, 현재 노트 content_hash, 분기 키워드, 후보 노트 경로·해시 목록, 라운드 가중치(소수 둘째 자리), 입력/아웃풋 키워드). 완전한 결과만 저장. **레벨 0 판단은 스펙상 매번 수행하므로 캐시하지 않는다.**

### 호출 수 공식
라운드 t에서 프런티어 노드 수를 `k`라 하면, 그 라운드의 LLM 호출 수는 최대 `k * r`(노드마다 분기 키워드 r개, 각각 후보 5개를 한 번의 호출로 판단). 레벨 0은 1회(항상 수행). 총 호출 수 ≈ `1 + Σ_{t=1}^{n} (이전 라운드 노드 수) * r` (캐시 미스 기준).

### 구현 파일
- `src/dtwin/walk.py` (신규): `WalkParams`(n0, r, depth, start_pool, candidates, judge_weight, link_bonus, weights_early/mid/late, merge_duplicate_leaves, max_leaves, seed — `n0*r^depth > max_leaves`면 생성 시 ValueError), `round_weights`, `Node`/`DeadEnd`/`WalkStats`/`WalkResult`(roots, nodes, leaves, dead_ends, stats, warnings, merged_leaves, `path_to`), `WalkCancelled`, `select_start_notes`, `select_branch_keywords`, `judge_round`, `run_walk`(progress(stage, done, total) 콜백 + `threading.Event` 취소 지원).
- `src/dtwin/config.py`/`config.yaml` (수정): `walk_n0`(2), `walk_r`(3), `walk_depth`(4), `walk_start_pool`(10), `walk_candidates`(5), `walk_judge_weight`(0.6), `walk_link_bonus`(0.15), `walk_weights_early/mid/late`, `walk_merge_duplicate_leaves`(false), `walk_max_leaves`(300), `walk_seed`(0) + 범위/앵커 길이/합 검증.
- `src/dtwin/cli.py` (수정): `walk --in "키워드1,키워드2" --out "..." [--n0 --r --depth] [--tree-only]` 추가. 트리를 들여쓰기로 출력(`└─(키워드)→ 노트 제목 [판단/임베딩 점수]`), 끝에 잎 개수·dead-end·LLM 호출/캐시 적중/폴백·소요 시간·경고. `--tree-only`는 이번 단계에서는 사실상 항상 참(문장 생성은 4/5에서 추가).

### 테스트 (신규, 가짜 LLM/HashEmbedder, 합성 볼트)
- `tests/test_walk.py`(22개): 라운드별 가중치 보간(앵커 값, 합=1, n=1/n=2 경계), 파라미터 검증(max_leaves 초과 ValueError), min-max/combine 유틸, 레벨 0 선택(개수·LLM 1회 호출·도메인 분산·LLM 없이도 동작), 분기 키워드 선택(idf 우선순위·다양성으로 유사 벡터 건너뜀·링크 보너스·키워드 부족 시 축소), 전체 트리(N0*r^n 정확한 크기, 경로 내 재방문 없음, 형제 자식 모두 다름, 키워드 부족 경고, 후보 소진 시 dead-end 기록), 캐시(두 번째 실행에서 라운드 판단 호출 0, 레벨0만 재호출, 같은 입력→같은 트리), judge_round가 임베딩 순위를 뒤집을 수 있음, JSON 실패 시 임베딩 폴백+judge_failed, 취소(WalkCancelled), merge_duplicate_leaves.

### 설계 결정
- 레벨 0은 스펙에 "LLM 판단(매번 항상 수행)"이라고 명시되어 캐시하지 않는다. 반면 라운드 판단은 캐시 키에 노트/키워드/후보/가중치/입출력 키워드를 모두 포함해 같은 조건이면 재호출하지 않는다.
- `_current_note_excerpt`는 인덱스에 있는 그 노트의 청크를 직접 모아 만들어, `rank_notes`를 "자기 자신 검색" 용도로 억지로 쓰지 않도록 했다(더 안정적이고 명확함).
- `select_branch_keywords`/`judge_round`는 각각 단위 테스트가 가능하도록 `run_walk`에서 분리된 순수 함수로 두었다.
- 가중치 보간은 0~0.5 구간은 early→mid, 0.5~1 구간은 mid→late로 선형 보간한 뒤 합이 1이 되도록 재정규화한다(모든 두 라운드 이상 설정에서 가중치 합은 항상 1).

### 실행
```
pytest
python -m dtwin.cli walk --in "PID,안정성" --out "새로운 제품 아이디어" --n0 1 --r 2 --depth 2 --tree-only
```

## 재작성 4/5: 잎마다 문장 생성, 다리 확인, 계층 정렬, 새 리포트

탐색(walk)이 끝난 각 잎(경로: 노트0 -키워드1→ 노트1 -...→ 노트n)마다 창의적인 문장 하나를 만들고, 전체 문장을 트리 구조를 따라 "말이 되는 순서"로 정렬한다. 정답 검증이 아니라 연상의 질을 보는 것이므로 사실 검증으로 문장을 버리지 않는다(라벨만 붙인다).

### 구현 파일
- `src/dtwin/compose.py` (신규)
  - `generate_sentence(leaf_path, input_keywords, output_keywords, llm, cache, searcher, notes_by_path, max_chars, max_retries) -> ComposedSentence`: 경로의 각 노트(제목+대표 발췌 300자)와 각 간선의 다리(키워드, bridge 문장)를 프롬프트에 넣어 한국어 1~2문장(최대 `compose_sentence_max_chars`)을 요청. `jsonutil.chat_json`으로 재시도, 끝내 실패하면 경로의 다리를 이은 기계적 문장(`_fallback_sentence`)으로 대체(`fallback=True`, 캐시 안 함). 캐시 키 = (COMPOSE_VERSION, 모델명, 경로 노트 해시들, 다리 키워드들, 입력/아웃풋 키워드) → `cache_dir/compose_cache.jsonl`.
  - `check_bridges(leaf_path, searcher, notes_by_path, min_cos)`: 각 간선의 다리 term이 부모 노트 본문에 포함되거나(정규화 부분 문자열) 자식 노트 최근접 청크와 e_kw의 코사인이 `compose_bridge_min_cos`(기본 0.35) 이상이면 "확인됨", 아니면 "약함" — **라벨만 붙이고 문장은 버리지 않는다**. `reflect_count`로 문장에 경로 키워드가 몇 개 등장하는지(경로 반영도) 계산.
  - `order_sentences(tree, sentences, llm, cache, max_retries) -> OrderGroup`: 트리를 따라 아래에서 위로 — (a) 같은 부모의 잎 문장들을 LLM이 "말이 되는 순서"로 정렬(`{"order":[...]}`), (b) 한 레벨 위에서는 형제 그룹들을 그룹 요약(정렬된 그룹의 첫 문장+마지막 문장)으로 비교해 정렬, (c) 루트까지 반복(루트 N0개도 정렬). `order`가 입력 번호의 완전한 순열이 아니면(누락/중복/범위 밖) 재시도 후 원래 순서를 유지하고 `ordering_fallback=True`로 표시 — **문장을 수정·삭제하지 않는다**. `flatten_order`로 최종 leaf_id 순서를 평탄화.
  - `compose_all(walk_result, searcher, notes_by_path, llm, sentence_cache, order_cache, input_keywords, output_keywords, ...)`: 문장 생성 → 다리 확인 → 정렬까지 한 번에 수행. `progress(stage, done, total)`/`threading.Event` 취소(`ComposeCancelled`) 지원. 기본은 순차 실행, `compose_workers>1`이면 `ThreadPoolExecutor`로 잎마다 문장 생성을 병렬화(LLM 호출 집계는 스레드 안전한 `_CountingChat`으로 수행 — Ollama 쪽에서 `OLLAMA_NUM_PARALLEL` 등을 늘려야 실제로 동시 처리된다).
- `src/dtwin/report.py` (재작성, 옛 파일 덮어씀): `ReportParams`(input_keywords, output_keywords, walk_params), `render_report(params, walk_result, composed) -> str`(마크다운: 입력/아웃풋 키워드, 설정(N0/r/depth/judge_weight), 정렬된 문장 목록(번호, 문장, 경로 한 줄 "A —(키워드)→ B —(키워드)→ C", 약한 다리/폴백 표시, 그룹 경계 구분선), 트리(들여쓰기), 통계+경고). `slugify`/`report_filename`/`save_report`는 입력 키워드 리스트 기반으로 `YYYYMMDD-HHMM_<입력 키워드 앞 20자>.md` 파일명을 만든다.
- `src/dtwin/config.py`/`config.yaml` (수정): `compose_sentence_max_chars`(140), `compose_bridge_min_cos`(0.35), `compose_workers`(1), `compose_order_retries`(2) + 검증.
- `src/dtwin/cli.py` (수정): `walk` 명령 확장 — 기본은 트리→문장 생성→정렬→출력까지 한 번에 수행. `--tree-only`(문장 생성 생략), `--no-order`(정렬 생략, 원래 순서 사용), `--save`(리포트 저장) 옵션 추가. 출력은 정렬된 문장을 번호와 함께 보여주고 각 문장 아래에 경로 한 줄, 끝에 탐색/문장·정렬 각각의 LLM 호출·캐시 적중·폴백 통계. 기존 navigate/voyage 명령의 `--save`는 report.py가 교체되면서 더 이상 지원하지 않음을 안내(두 명령은 5/5에서 제거 예정).

### 테스트 (신규, 가짜 LLM만 사용)
- `tests/test_compose.py`(19개): 문장 생성(정상/JSON 실패 후 재시도 성공/LLM 없음 폴백/JSON 끝내 실패 폴백/길이 제한/캐시 적중 0회 호출), 다리 확인(본문 포함→확인됨, 임계값 높여 약함 유도), 경로 반영도 계산, 계층 정렬(유효한 순열 적용 후 멀티셋 동일, 그룹 수와 호출 수 일치(r=2,n=2 트리에서 3회), 잘못된 순열→원래 순서 유지, LLM 없음, 캐시 적중 0회, 단일 그룹은 호출 없음), `compose_all` end-to-end(문장·다리·정렬 통합, 진행 콜백, 취소(ComposeCancelled), 병렬 workers=2와 순차 workers=1 결과 동일), 소규모 end-to-end(walk→compose→report).
- `tests/test_report.py` (전면 교체, 새 API): 리포트에 키워드/설정/문장/경로/트리/통계/경고가 모두 포함되는지, 폴백·약한 다리 라벨 표시, 잎이 없어도 렌더링됨, 파일명 규칙과 한글 slug.

### 설계 결정
- `generate_sentence`/`order_sentences`는 각각 순수 함수로 독립 테스트 가능하게 하고, `compose_all`이 이를 조합해 진행률·취소·통계를 관리한다(walk.py의 설계와 동일한 패턴).
- 레벨 0(walk) LLM 판단이 매번 수행되는 것과 달리, compose의 정렬 호출은 그룹별로 캐시한다(같은 문장 집합·모델이면 재호출 없음).
- 다리 확인은 "확인됨/약함" 라벨만 남기고 문장을 절대 삭제하지 않는다 — 이 프로젝트는 정답 검증이 아니라 연상의 질을 보는 것이기 때문.
- `order_sentences`는 트리의 `parent_id` 체인을 직접 타고 올라가며 그룹을 재구성하므로 N0/r/depth 조합과 무관하게 동작한다(단일 루트, 여러 루트, depth=1 등 모두 동일 로직).

### 실행
```
pytest
python -m dtwin.cli walk --in "PID,안정성" --out "새로운 제품 아이디어" --n0 1 --r 2 --depth 2 --save
```

