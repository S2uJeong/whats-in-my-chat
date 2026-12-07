# 대화 Q&A 멀티 에이전트 — 백엔드 구현 계획 (1/2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 카카오톡 내보내기 파일을 올리고, 선택한 대화방 안에서 근거와 함께 검증된 답을 돌려주는 로컬 백엔드(API + 평가 스크립트)를 만든다.

**Architecture:** 파서(코드) → 병합·중복 제거 → 보강기 → 입력 에이전트(청크 요약·임베딩)가 SQLite 공유 저장소를 채운다. 질문이 오면 LangGraph가 분류 → 분석(도구 검색) → 검증(3단계) → 최대 1회 재시도 → 기록 순으로 돈다. 에이전트끼리는 저장소와 그래프 상태로만 연결된다.

**Tech Stack:** Python 3.12, uv, FastAPI, LangGraph, anthropic SDK, SQLite(FTS5 trigram + sqlite-vec), sentence-transformers(BAAI/bge-m3), PyYAML, pytest, pytest-asyncio, httpx

**Spec:** `docs/superpowers/specs/2026-12-07-chat-qa-agent-design.md`

**범위 밖 (다음 계획):** React 프론트엔드(2/2), 구글 캘린더(2차), Spring Boot 게이트웨이(C 단계)

## Global Constraints

- 모델은 환경변수로 교체: `MODEL_ANALYSIS=claude-opus-5-5`, `MODEL_VERIFY=claude-sonnet-5-5`, `MODEL_INPUT=claude-haiku-5-5` (기본값)
- 모든 테이블에 `user_id TEXT NOT NULL`, 로컬 단계 값은 `"local"`
- API 키(`ANTHROPIC_API_KEY`)는 서버 환경변수에서만 읽는다
- 질문 범위는 선택한 대화방 하나
- 목록·삭제 단위는 대화방, 목록 이름은 최근 업로드 시각 `YYYY-MM-DD HH:mm`
- 원문 메시지는 수정하지 않는다. 보강 정보는 `annotations` 테이블에만 쓴다
- 실제 대화 파일은 저장소에 넣지 않는다. `eval/private/`는 `.gitignore`에 포함. 테스트·공개 정답셋은 가상 대화만 사용
- `app/agents/input`, `app/agents/analysis`, `app/agents/verify`는 서로 import하지 않는다
- 모든 보강기·검증 체크·프롬프트 규칙은 `cases` 속성으로 정답셋 케이스 ID를 1개 이상 가진다
- 모델에 보내는 메시지 형식: `[#<seq> <YYYY-MM-DD HH:mm>] <이름>(<나|친구|기타>): <내용>` + 보강 주석 ` ⟨날짜: 2026-11-28(토)⟩`

## Review Focus

1. **알 수 없는 txt 줄 형식** (다른 OS·언어 설정의 내보내기): 조용히 버리지 말고 `UnsupportedFormat(line_no, line)`으로 실패 → Task 2
2. **1~2글자 검색어**("책"): FTS5 trigram은 3글자 미만을 못 찾음 → `LIKE` 대체 검색 → Task 8
3. **같은 분에 같은 사람이 같은 내용을 두 번**("ㅋㅋ" 두 번): 병합 후 두 개 모두 남아야 함 → Task 4
4. **내용에 ` : `가 들어간 메시지**("시간 : 7시"): 첫 ` : `에서만 나눔 → Task 2
5. **처리 중인 대화방에 질문**: 409와 `"processing"` 응답 → Task 13

---

## File Structure

```
backend/
  pyproject.toml
  app/
    config.py                 # 환경변수·모델명·청크 기본값
    domain.py                 # 공통 타입
    parsers/
      base.py                 # Parser 프로토콜, UnsupportedFormat, 레지스트리
      kakao_txt.py
      kakao_csv.py
      archive.py              # zip 풀기 → 파서 선택
      classify.py             # 메시지 종류 분류
    store/
      schema.sql
      db.py                   # 연결, sqlite-vec 로드
      repo.py                 # 저장소 함수
    ingest/
      merge.py                # 겹침 구간 병합
      speakers.py             # 역할 추천
    agents/
      input/
        enrichers/
          base.py             # Enricher 프로토콜, 실행기
          relative_date.py
        chunker.py
        input_agent.py        # 청크 요약·태깅·임베딩
      analysis/
        analysis_agent.py
      verify/
        checks/
          base.py             # Check 프로토콜, 레지스트리
          citations.py        # stage1 code
          dates.py            # stage1 code
          support.py          # stage2 llm
          recency.py          # stage3 llm
        verify_agent.py
    tools/
      conversation_tools.py   # search / get_messages / list_speakers (분석·검증 공용)
    llm/
      provider.py             # LLM 프로토콜, AnthropicLLM, 사용량
      fake.py                 # 테스트용 FakeLLM
      embedder.py             # Embedder 프로토콜, BgeM3Embedder, FakeEmbedder
    prompting/
      format.py               # 메시지 → 모델용 텍스트
      rules.py                # rules/*.yaml 로더·매칭
      assemble.py             # 시스템 프롬프트 조립
    graph.py                  # LangGraph 흐름
    api/
      main.py
      routes.py
  prompts/
    analysis_core.md
    verify_core.md
  rules/
    *.yaml
  tests/
    fixtures/                 # 가상 대화 (txt, csv, zip)
    ...
eval/
  cases/*.yaml                # 공개용 정답셋 (가상 대화)
  fixtures/                   # 정답셋용 가상 대화
  private/                    # git 제외
  run_eval.py
```

---

### Task 1: 프로젝트 골격 + 공통 타입

**Files:**
- Create: `backend/pyproject.toml`, `backend/app/config.py`, `backend/app/domain.py`, `.gitignore`
- Test: `backend/tests/test_domain.py`

**Interfaces:**
- Produces (`app/domain.py`):
  - `class MessageKind(StrEnum): TEXT, SYSTEM, MEDIA, PAY`
  - `class Role(StrEnum): ME="me", FRIEND="friend", OTHER="other"` + `ROLE_LABEL = {ME:"나", FRIEND:"친구", OTHER:"기타"}`
  - `@dataclass(frozen=True) RawMessage(sent_at: datetime, speaker: str | None, content: str, kind: MessageKind)` — SYSTEM은 speaker None
  - `@dataclass ParsedFile(room_name: str | None, messages: list[RawMessage], source_type: str)`
  - `@dataclass Message(id: int, conversation_id: int, seq: int, sent_at: datetime, speaker_id: int | None, speaker_name: str | None, role: Role | None, kind: MessageKind, content: str)`
  - `@dataclass Annotation(message_id: int, kind: str, value: str, estimated: bool, source: str, version: int)`
  - `class QuestionType(StrEnum): FACT_LOOKUP, SPEAKER_STATEMENT, PER_SPEAKER_STATE, SCHEDULE, OTHER`
- Produces (`app/config.py`): `Settings` with `model_analysis`, `model_verify`, `model_input`, `db_path="data/app.db"`, `chunk_gap_minutes=60`, `chunk_max_messages=80`, `input_concurrency=8`, `user_id="local"`

- [ ] **Step 1:** `git init`, `uv init backend`, 의존성 추가(Tech Stack 전부), `.gitignore`에 `data/`, `eval/private/`, `.env`, `__pycache__/`
- [ ] **Step 2: 실패 테스트**

```python
def test_role_label():
    assert ROLE_LABEL[Role.ME] == "나"

def test_settings_defaults(monkeypatch):
    monkeypatch.delenv("MODEL_ANALYSIS", raising=False)
    assert Settings().model_analysis == "claude-opus-5-5"
    assert Settings().model_input == "claude-haiku-5-5"
```

- [ ] **Step 3:** `uv run pytest tests/test_domain.py -v` → FAIL (import error)
- [ ] **Step 4:** `domain.py`, `config.py` 구현 (pydantic-settings 사용)
- [ ] **Step 5:** 테스트 PASS 확인
- [ ] **Step 6:** `git commit -m "chore: scaffold backend and domain types"`

---

### Task 2: 카카오톡 txt 파서 + 메시지 종류 분류

**Files:**
- Create: `backend/app/parsers/base.py`, `backend/app/parsers/kakao_txt.py`, `backend/app/parsers/classify.py`, `backend/tests/fixtures/kakao_mobile.txt`
- Test: `backend/tests/parsers/test_kakao_txt.py`, `backend/tests/parsers/test_classify.py`

**Interfaces:**
- Produces:
  - `class UnsupportedFormat(Exception): line_no: int; line: str`
  - `class Parser(Protocol): source_type: str; def detect(self, name: str, data: bytes) -> bool; def parse(self, name: str, data: bytes) -> ParsedFile`
  - `classify(content: str) -> tuple[MessageKind, str]` — (종류, 정리된 내용)
  - `KakaoTxtParser` (source_type `"kakao_txt"`)

**형식 (사용자 샘플 기준):**
- 1줄: BOM 제거 후 방 제목 → `room_name`
- 2줄: `저장한 날짜 : …` → 무시
- 날짜 구분선 `^\d{4}년 \d{1,2}월 \d{1,2}일 .요일$` → 무시
- 메시지 `^(\d{4})\. (\d{1,2})\. (\d{1,2})\. (오전|오후) (\d{1,2}):(\d{2}), (.+?) : (.*)$` — 화자는 첫 ` : ` 앞
- 시스템 `^(\d{4})\. (\d{1,2})\. (\d{1,2})\. (오전|오후) (\d{1,2}):(\d{2}): (.*)$`
- 그 외 줄은 직전 메시지에 `\n`으로 이어붙임. 이어붙인 뒤 끝의 빈 줄은 제거
- 첫 메시지 이전에 해석 불가 줄이 있으면 `UnsupportedFormat`
- 오전 12시 → 0시, 오후 12시 → 12시, 오후 1~11시 → +12

**분류 규칙 (`classify`):**
- `"이모티콘"`, `"사진"`, `"동영상"`, `"사진 N장"` → MEDIA
- `"이모티콘 "`로 시작 → TEXT, 앞의 `"이모티콘 "` 제거
- `원을 보냈어요`, `원을 받았어요` 포함 또는 `정산 내용을 확인해주세요`로 시작 → PAY
- 나머지 → TEXT

- [ ] **Step 1: 가상 픽스처 작성** `kakao_mobile.txt` — 실제 샘플과 같은 구조, 가상 인물(가나, 다라, 마바, 사아): 초대 시스템 메시지, `오전 12:04` 메시지, 네이버지도 공유처럼 빈 줄 포함 여러 줄 메시지, `이모티콘`, `이모티콘 다들힘내잉`, 정산 메시지(여러 줄), `진주💙`처럼 이모지 이름, 내용에 `시간 : 7시` 포함, 같은 분에 `ㅋㅋ` 두 번
- [ ] **Step 2: 실패 테스트**

```python
def test_parses_header_and_messages():
    pf = KakaoTxtParser().parse("Talk_x.txt", FIXTURE.read_bytes())
    assert pf.room_name == "Talk_2026.8.1 19:34-1.txt"   # 픽스처 1줄과 동일하게
    assert pf.messages[0].kind == MessageKind.SYSTEM and pf.messages[0].speaker is None

def test_midnight_and_noon():
    m = find(pf, "자정 메시지")          # 픽스처의 `오전 12:04` 줄
    assert (m.sent_at.hour, m.sent_at.minute) == (0, 4)
    assert find(pf, "정오 메시지").sent_at.hour == 12

def test_multiline_message_joined_without_trailing_blank():
    m = find(pf, "[네이버지도]")
    assert m.content == "[네이버지도]\n가상양갈비\n서울 성동구 가상로 1\nhttps://naver.me/xxxx"

def test_colon_inside_content():
    m = find(pf, "시간 : 7시")
    assert m.speaker == "가나" and m.content == "시간 : 7시"

def test_emoji_speaker_name():
    assert "진주💙" in {m.speaker for m in pf.messages}

def test_pay_message_kind():
    assert find(pf, "정산 내용을 확인해주세요").kind == MessageKind.PAY

def test_same_minute_duplicates_kept():
    assert sum(1 for m in pf.messages if m.content == "ㅋㅋ") == 2

def test_unknown_line_raises():
    bad = "제목\n저장한 날짜 : 2026. 12. 7. 오후 12:20\n\n7/22/26, 12:36 PM - 가나: hi\n".encode()
    with pytest.raises(UnsupportedFormat) as e:
        KakaoTxtParser().parse("x.txt", bad)
    assert e.value.line_no == 4

def test_detect():
    assert KakaoTxtParser().detect("Talk_x.txt", FIXTURE.read_bytes())
    assert not KakaoTxtParser().detect("x.csv", b"Date,User,Message\n")
```

```python
@pytest.mark.parametrize("raw,kind,clean", [
    ("이모티콘", MessageKind.MEDIA, "이모티콘"),
    ("이모티콘 다들힘내잉", MessageKind.TEXT, "다들힘내잉"),
    ("사진", MessageKind.MEDIA, "사진"),
    ("14,000원을 보냈어요. 송금 받기 전까지…", MessageKind.PAY, "14,000원을 보냈어요. 송금 받기 전까지…"),
    ("샵검색: #플랩", MessageKind.TEXT, "샵검색: #플랩"),
])
def test_classify(raw, kind, clean):
    assert classify(raw) == (kind, clean)
```

- [ ] **Step 3:** `uv run pytest tests/parsers -v` → FAIL
- [ ] **Step 4:** `base.py`, `classify.py`, `kakao_txt.py` 구현 (UTF-8, BOM 허용)
- [ ] **Step 5:** PASS 확인
- [ ] **Step 6:** `git commit -m "feat: kakao txt parser and message classifier"`

---

### Task 3: 카카오톡 csv 파서 + zip + 파서 레지스트리

**Files:**
- Create: `backend/app/parsers/kakao_csv.py`, `backend/app/parsers/archive.py`, `backend/tests/fixtures/kakao_pc.csv`, `backend/tests/fixtures/kakao_mobile.zip`(Task 2 txt를 압축)
- Modify: `backend/app/parsers/base.py` (레지스트리 추가)
- Test: `backend/tests/parsers/test_kakao_csv.py`, `backend/tests/parsers/test_registry.py`

**Interfaces:**
- Consumes: `Parser`, `classify`, `ParsedFile`
- Produces:
  - `KakaoCsvParser` (source_type `"kakao_csv"`): 헤더 `Date,User,Message`, 시각 `%Y-%m-%d %H:%M:%S`, 방 제목은 파일명 `KakaoTalk_Chat_<방이름>_<날짜>.csv`에서 추출
  - `PARSERS: list[Parser]`
  - `parse_upload(filename: str, data: bytes) -> ParsedFile` — zip이면 안의 첫 `.txt`/`.csv`를 꺼내 처리, 맞는 파서가 없으면 `UnsupportedFormat(0, filename)`

- [ ] **Step 1: 실패 테스트**

```python
def test_csv_seconds_and_multiline():
    pf = KakaoCsvParser().parse("KakaoTalk_Chat_그룹채팅_2026-12-07-12-22-43.csv", CSV.read_bytes())
    assert pf.room_name == "그룹채팅"
    assert pf.messages[0].sent_at == datetime(2026, 6, 11, 13, 36, 16)
    assert "가상스시 선릉점\n" in [m.content for m in pf.messages]   # 따옴표 안 줄바꿈

def test_parse_upload_routes_by_content():
    assert parse_upload("a.txt", TXT.read_bytes()).source_type == "kakao_txt"
    assert parse_upload("a.csv", CSV.read_bytes()).source_type == "kakao_csv"
    assert parse_upload("Kakaotalk_Chat_가나.zip", ZIP.read_bytes()).source_type == "kakao_txt"

def test_parse_upload_unknown():
    with pytest.raises(UnsupportedFormat):
        parse_upload("a.json", b"{}")
```

- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현 (`csv` 모듈, `zipfile`)
- [ ] **Step 4:** PASS 확인
- [ ] **Step 5:** `git commit -m "feat: kakao csv parser, zip unwrap, parser registry"`

---

### Task 4: 저장소 (SQLite 스키마 + repo)

**Files:**
- Create: `backend/app/store/schema.sql`, `backend/app/store/db.py`, `backend/app/store/repo.py`
- Test: `backend/tests/store/test_repo.py`

**Interfaces:**
- Produces (`schema.sql`): 설계 6.9의 테이블 + `annotations(id, user_id, message_id, kind, value, estimated, source, version)`, `enricher_runs(user_id, conversation_id, source, version)`, `messages_fts`(FTS5, `tokenize='trigram'`, content=messages), `chunk_vec`(sqlite-vec, `float[1024]`), `conversations.status TEXT` (`"processing" | "ready" | "failed"`). 대화방 삭제 시 하위 행 모두 CASCADE
- Produces (`repo.py`, 모두 첫 인자 `conn`):
  - `create_conversation(conn, room_name, source_type) -> int`
  - `set_status(conn, conversation_id, status)` / `get_status(conn, conversation_id) -> str`
  - `upsert_speakers(conn, conversation_id, roles: dict[str, Role]) -> dict[str, int]`
  - `speaker_roles(conn, conversation_id) -> dict[str, Role]`
  - `me_names(conn) -> set[str]` — 모든 대화방에서 ME로 지정된 이름
  - `append_messages(conn, conversation_id, upload_id, msgs: list[RawMessage]) -> list[int]` — seq는 기존 최대값+1부터
  - `messages(conn, conversation_id, seq_from=None, seq_to=None) -> list[Message]`
  - `create_upload(conn, conversation_id, filename) -> int` / `finish_upload(conn, upload_id, added_count)`
  - `list_conversations(conn) -> list[dict]` — `{id, room_name, display_name, participant_count, status}`, display_name은 최근 업로드 시각 `YYYY-MM-DD HH:mm`, 최근순
  - `delete_conversation(conn, conversation_id)`
  - `add_annotations(conn, anns: list[Annotation])` / `annotations_for(conn, message_ids) -> dict[int, list[Annotation]]`
  - `save_chunk(conn, conversation_id, seq_start, seq_end, summary, tags, embedding) -> int` / `chunks(conn, conversation_id) -> list[dict]`
  - `save_qa(conn, conversation_id, question, answer_json, verdict_json, retries, tokens) -> int`

- [ ] **Step 1: 실패 테스트**

```python
def test_append_assigns_seq_and_user_id(conn):
    cid = create_conversation(conn, "방", "kakao_txt")
    up = create_upload(conn, cid, "a.txt")
    upsert_speakers(conn, cid, {"가나": Role.ME})
    append_messages(conn, cid, up, [raw("가나", "a"), raw("가나", "b")])
    append_messages(conn, cid, up, [raw("가나", "c")])
    assert [m.seq for m in messages(conn, cid)] == [1, 2, 3]
    assert conn.execute("select distinct user_id from messages").fetchall() == [("local",)]

def test_list_display_name_is_latest_upload(conn, freeze):
    ...  # 업로드 두 번(2026-12-03 21:40, 2026-12-07 12:15) → display_name == "2026-12-07 12:15"

def test_delete_cascades(conn):
    ...  # 삭제 후 messages, speakers, annotations, chunks, uploads 행 0개

def test_me_names_across_rooms(conn):
    ...  # 두 방에서 "가나"를 ME로 → me_names == {"가나"}

def test_fts_trigram_finds_korean(conn):
    ...  # "양갈비 먹니" 저장 → messages_fts MATCH '양갈비' 결과 1건
```

- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현 (`sqlite_vec.load(conn)`, `PRAGMA foreign_keys=ON`, FTS 동기화 트리거)
- [ ] **Step 4:** PASS 확인
- [ ] **Step 5:** `git commit -m "feat: sqlite store with fts5 trigram and vec tables"`

---

### Task 5: 병합·중복 제거 + 역할 추천

**Files:**
- Create: `backend/app/ingest/merge.py`, `backend/app/ingest/speakers.py`
- Test: `backend/tests/ingest/test_merge.py`, `backend/tests/ingest/test_speakers.py`

**Interfaces:**
- Produces:
  - `class MergeStatus(StrEnum): FIRST, OVERLAP, APPENDED_WITH_GAP, NO_NEW, CONFLICT`
  - `@dataclass MergeResult(new: list[RawMessage], status: MergeStatus, suspect_other_room: bool)`
  - `merge(existing: list[RawMessage], incoming: list[RawMessage]) -> MergeResult`
  - `suggest_roles(names: list[str], known_me: set[str], previous: dict[str, Role]) -> dict[str, Role]`

**병합 알고리즘:**
- 비교 키: `(sent_at를 분 단위로 자른 값, speaker, content.strip(), kind)`
- existing 비었으면 FIRST, 전부 new
- 앵커 = existing 마지막 K개 키 (K = min(20, len(existing)))의 연속열. incoming에서 이 연속열이 나타나는 **마지막** 위치 p를 찾으면 OVERLAP, new = incoming[p+K:]. 못 찾으면 K를 절반씩 줄여 K≥3까지 재시도
- 앵커를 못 찾았고 incoming 첫 메시지 시각 > existing 마지막 시각 → APPENDED_WITH_GAP, 전부 new
- incoming의 마지막 시각 ≤ existing 마지막 시각이고 incoming 키가 existing 키의 부분열 → NO_NEW
- 그 외 → CONFLICT, new = []
- 화자 집합 Jaccard < 0.5 → `suspect_other_room=True` (상태와 별개)

**역할 추천:** previous에 있으면 그 값 → known_me에 있으면 ME → 나머지 FRIEND

- [ ] **Step 1: 실패 테스트**

```python
def test_full_reexport_adds_only_tail():
    old = msgs(["a", "b", "ㅋㅋ", "ㅋㅋ"])            # 같은 분, 같은 화자
    new = msgs(["a", "b", "ㅋㅋ", "ㅋㅋ", "c", "d"])
    r = merge(old, new)
    assert r.status == MergeStatus.OVERLAP and contents(r.new) == ["c", "d"]

def test_same_minute_duplicate_in_new_part_kept():
    r = merge(msgs(["a", "b", "c"]), msgs(["b", "c", "ㅋㅋ", "ㅋㅋ"]))
    assert contents(r.new) == ["ㅋㅋ", "ㅋㅋ"]

def test_txt_vs_csv_precision():
    old = [m(sec=0, text="a"), m(sec=0, text="b"), m(sec=0, text="c")]       # txt (분 단위)
    new = [m(sec=16, text="a"), m(sec=20, text="b"), m(sec=37, text="c"), m(sec=40, text="d")]  # csv
    assert contents(merge(old, new).new) == ["d"]

def test_gap_append():
    r = merge(msgs(["a", "b", "c"], day=1), msgs(["x", "y", "z"], day=5))
    assert r.status == MergeStatus.APPENDED_WITH_GAP and len(r.new) == 3

def test_no_new():
    assert merge(msgs(["a", "b", "c", "d"]), msgs(["b", "c"])).status == MergeStatus.NO_NEW

def test_suspect_other_room():
    assert merge(msgs(["a"]*5, speaker="가나"), msgs(["z"]*5, speaker="하하", day=9)).suspect_other_room

def test_suggest_roles():
    assert suggest_roles(["가나", "다라"], {"가나"}, {}) == {"가나": Role.ME, "다라": Role.FRIEND}
    assert suggest_roles(["다라"], set(), {"다라": Role.OTHER}) == {"다라": Role.OTHER}
```

- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현
- [ ] **Step 4:** PASS 확인
- [ ] **Step 5:** `git commit -m "feat: overlap-based merge and role suggestion"`

---

### Task 6: 보강기 프레임워크 + 상대 날짜 보강기

**Files:**
- Create: `backend/app/agents/input/enrichers/base.py`, `backend/app/agents/input/enrichers/relative_date.py`
- Test: `backend/tests/enrichers/test_relative_date.py`, `backend/tests/enrichers/test_runner.py`

**Interfaces:**
- Consumes: `Message`, `Annotation`, `repo.add_annotations`, `repo.messages`
- Produces:
  - `class Enricher(Protocol): name: str; version: int; cases: list[str]; def applies(self, msg: Message) -> bool; def enrich(self, msg: Message) -> list[Annotation]`
  - `ENRICHERS: list[Enricher]`
  - `run_enrichers(conn, conversation_id, enrichers=ENRICHERS) -> dict[str, int]` — 보강기별 새 주석 수. `enricher_runs`에 (source, version)이 없으면 그 source의 기존 주석 삭제 후 전체 메시지 재처리, 있으면 아직 처리 안 한 seq만 처리
  - `RelativeDateEnricher` (name `"relative_date"`, version 1, kind `"date"`, value `"2026-11-28(토)"`)

**규칙 (메시지 날짜 d 기준, 한 메시지에 여러 개면 모두):**
- `오늘`→d, `내일`→d+1, `모레`→d+2, `어제`→d-1
- `(이번주|이번 주) (X요일|X욜)` → d가 속한 주(월요일 시작)의 X
- `(담주|다음주|다음 주) (X요일|X욜)` → 위 결과 +7일
- `M월 N일` → d.year의 M/N, 그게 d보다 180일 넘게 이전이면 이듬해
- 앞이 숫자·월이 아닌 단독 `N일`(1~31, 뒤가 `차`·`주일`이 아닐 것) → d 이후(당일 포함) 가장 가까운 N일, `estimated=True`
- 시각·점수·연차 표현은 대상 아님

- [ ] **Step 1: 실패 테스트**

```python
@pytest.mark.parametrize("sent,text,expected,est", [
    ("2026-11-23", "이번주 토욜 ㄱ", ["2026-11-28(토)"], False),
    ("2026-11-25", "옹 그럼 담주 수욜쯤에", ["2026-12-02(수)"], False),
    ("2026-10-15", "29일이긴해", ["2026-10-29(목)"], True),
    ("2026-07-31", "내일 보자", ["2026-08-01(토)"], False),
    ("2026-11-25", "나 내년 1월 12일", ["2027-01-12(화)"], False),
    ("2026-10-15", "11:45 ~ 1300 !!", [], False),
    ("2026-07-20", "아직 경력이 2년 반 정도라", [], False),
    ("2026-06-12", "오 2:1 이겼네", [], False),
    ("2026-06-11", "헬스한지 일주일이라", [], False),
])
def test_relative_date(sent, text, expected, est):
    anns = RelativeDateEnricher().enrich(msg(sent, text))
    assert [a.value for a in anns] == expected
    assert all(a.estimated == est for a in anns)

def test_runner_reprocesses_on_version_bump(conn):
    ...  # v1 실행 → 주석 1개, version=2로 바꾼 보강기 실행 → source 주석 교체, 중복 없음

def test_runner_only_new_messages(conn):
    ...  # 두 번째 업로드 후 실행 → 새 메시지에만 enrich 호출 (spy로 호출 수 확인)
```

- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현 (요일 문자 `월화수목금토일`)
- [ ] **Step 4:** PASS 확인
- [ ] **Step 5:** `git commit -m "feat: enricher framework and relative date enricher"`

---

### Task 7: LLM·임베딩 공급자

**Files:**
- Create: `backend/app/llm/provider.py`, `backend/app/llm/fake.py`, `backend/app/llm/embedder.py`
- Test: `backend/tests/llm/test_fake.py`, `backend/tests/llm/test_provider_shape.py`

**Interfaces:**
- Produces:
  - `ModelRole = Literal["input", "analysis", "verify"]`
  - `@dataclass Usage(input_tokens: int, output_tokens: int, cache_read_tokens: int, cache_write_tokens: int)` + `__add__`
  - `@dataclass ToolCall(id: str, name: str, args: dict)`
  - `@dataclass LLMResult(text: str, tool_calls: list[ToolCall], usage: Usage, stop_reason: str)`
  - `class LLM(Protocol): async def complete(self, role: ModelRole, system: list[dict], messages: list[dict], tools: list[dict] | None = None, max_tokens: int = 2048) -> LLMResult`
  - `AnthropicLLM(settings)` — role로 모델명 선택, `system` 블록의 `cache_control`을 그대로 전달
  - `FakeLLM(script: dict[ModelRole, list[LLMResult]])` — role별 큐에서 차례로 반환, `calls: list[tuple[ModelRole, list[dict], list[dict]]]` 기록
  - `class Embedder(Protocol): dim: int; def embed(self, texts: list[str]) -> list[list[float]]`
  - `BgeM3Embedder()` (dim 1024, 첫 호출 시 모델 로드), `FakeEmbedder(dim=1024)` (텍스트 해시 기반 결정적 벡터)
- JSON 출력이 필요한 호출은 호출하는 쪽에서 `text`를 `json.loads`. 실패하면 1회 재요청 → 그래도 실패하면 `LLMOutputError`

- [ ] **Step 1: 실패 테스트**

```python
async def test_fake_llm_queues_per_role():
    llm = FakeLLM({"input": [res("a")], "analysis": [res("b")]})
    assert (await llm.complete("analysis", [], [])).text == "b"
    assert llm.calls[0][0] == "analysis"

def test_anthropic_picks_model_by_role(monkeypatch):
    ...  # SDK client를 mock → role "verify" 호출 시 model == "claude-sonnet-5-5"

def test_fake_embedder_deterministic():
    e = FakeEmbedder()
    assert e.embed(["x"]) == e.embed(["x"]) and len(e.embed(["x"])[0]) == 1024
```

- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현
- [ ] **Step 4:** PASS 확인
- [ ] **Step 5:** `git commit -m "feat: llm and embedder providers with fakes"`

---

### Task 8: 메시지 형식 + 입력 에이전트 + 검색 도구

**Files:**
- Create: `backend/app/prompting/format.py`, `backend/app/agents/input/chunker.py`, `backend/app/agents/input/input_agent.py`, `backend/app/tools/conversation_tools.py`
- Test: `backend/tests/test_format.py`, `backend/tests/input/test_chunker.py`, `backend/tests/input/test_input_agent.py`, `backend/tests/test_conversation_tools.py`

**Interfaces:**
- Consumes: `repo.*`, `LLM`, `Embedder`, `annotations_for`
- Produces:
  - `format_message(m: Message, anns: list[Annotation]) -> str` → `[#300 2026-11-23 19:21] 최수정(나): 이번주 토욜 ㄱ ⟨날짜: 2026-11-28(토)⟩` (estimated면 `⟨날짜(추정): …⟩`, SYSTEM은 `(시스템)`)
  - `split_chunks(msgs: list[Message], gap_minutes: int, max_messages: int) -> list[tuple[int, int]]` — (seq_start, seq_end)
  - `async process_conversation(conn, conversation_id, llm: LLM, embedder: Embedder, settings, only_from_seq: int | None = None) -> int` — 청크 수. 청크별 `input` 역할 호출(동시 `settings.input_concurrency`), 응답 JSON `{"summary": str, "tags": [str], "schedule_candidates": [str]}`, 요약+태그 텍스트 임베딩 저장. `only_from_seq`가 있으면 그 seq를 포함하는 청크부터만 처리
  - `class ConversationTools: def __init__(self, conn, conversation_id, embedder)`
    - `search(query: str, speaker: str | None = None, date_from: str | None = None, date_to: str | None = None, limit: int = 20) -> list[str]` — 메시지 FTS5(3글자 미만이면 `LIKE '%q%'`) 결과와 청크 벡터 상위 5개 청크의 메시지를 RRF(k=60)로 합쳐 시간순 정렬, `format_message` 문자열 반환
    - `get_messages(seq_from: int, seq_to: int) -> list[str]` — 최대 200개
    - `list_speakers() -> list[str]` — `"최수정(나)"` 형식
    - `TOOL_SPECS: list[dict]` — 위 세 도구의 Anthropic tool 정의
    - `call(name: str, args: dict) -> str`

- [ ] **Step 1: 실패 테스트**

```python
def test_format_with_annotation():
    assert format_message(msg(300, "2026-11-23 19:21", "최수정", Role.ME, "이번주 토욜 ㄱ"),
                          [ann("2026-11-28(토)")]) == "[#300 2026-11-23 19:21] 최수정(나): 이번주 토욜 ㄱ ⟨날짜: 2026-11-28(토)⟩"

def test_chunk_split_by_gap_and_size():
    assert split_chunks(msgs_at(["10:00", "10:05", "12:00"]), 60, 80) == [(1, 2), (3, 3)]
    assert len(split_chunks(msgs_at(["10:00"] * 170), 60, 80)) == 3

async def test_process_runs_in_parallel_and_stores(conn):
    llm = FakeLLM({"input": [res('{"summary":"s","tags":["약속"],"schedule_candidates":[]}')] * 3})
    n = await process_conversation(conn, cid, llm, FakeEmbedder(), settings)
    assert n == 3 and len(chunks(conn, cid)) == 3

def test_search_short_query_uses_like(conn):
    ...  # "책 얘기" 메시지 저장 → tools.search("책") 결과에 포함

def test_search_filters_speaker_and_date(conn):
    ...

def test_get_messages_cap(conn):
    assert len(tools.get_messages(1, 1000)) == 200
```

- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현
- [ ] **Step 4:** PASS 확인
- [ ] **Step 5:** `git commit -m "feat: message format, input agent, conversation search tools"`

---

### Task 9: 프롬프트 규칙 로더 + 프롬프트 조립 + 질문 분류

**Files:**
- Create: `backend/app/prompting/rules.py`, `backend/app/prompting/assemble.py`, `backend/prompts/analysis_core.md`, `backend/prompts/verify_core.md`, `backend/prompts/classify.md`, `backend/rules/latest_state_wins.yaml`
- Test: `backend/tests/prompting/test_rules.py`, `backend/tests/prompting/test_assemble.py`

**Interfaces:**
- Produces:
  - `@dataclass Rule(id: str, target: Literal["analysis", "verify"], question_types: list[QuestionType], text: str, cases: list[str])` — `question_types` 비면 모든 유형
  - `load_rules(dir: Path) -> list[Rule]` — 스키마 위반·ID 중복 시 `RuleError`
  - `build_system(target, question_type: QuestionType, rules: list[Rule], core_dir: Path) -> list[dict]` — `[{"type":"text","text":<core>,"cache_control":{"type":"ephemeral"}}, {"type":"text","text":<매칭 규칙들>}]`, 매칭 규칙 없으면 블록 1개
  - `async classify_question(llm: LLM, question: str) -> QuestionType` — `input` 역할, `classify.md` 사용, 알 수 없는 값이면 `OTHER`
- 첫 규칙 `latest_state_wins.yaml`: target analysis, question_types [schedule, per_speaker_state], 내용은 "같은 주제는 가장 마지막 발언을 기준으로 하고 번복·미확정을 밝힌다", cases [`demo_reversal_29`]
- `analysis_core.md`에 반드시 들어갈 것: 대화 밖 지식 금지, 도구로 찾은 메시지만 인용, 출력 JSON 스키마(Task 10), 못 찾으면 `not_found: true`, `(나)` 표시가 사용자 본인이라는 설명, `⟨날짜: …⟩` 주석 활용

- [ ] **Step 1: 실패 테스트**

```python
def test_load_and_validate(tmp_path):
    (tmp_path / "r.yaml").write_text("id: x\ntarget: analysis\ntext: t\ncases: []\n")
    with pytest.raises(RuleError):          # cases 비면 실패
        load_rules(tmp_path)

def test_only_matching_rules_included():
    rules = [rule("a", [QuestionType.SCHEDULE]), rule("b", [QuestionType.FACT_LOOKUP])]
    blocks = build_system("analysis", QuestionType.SCHEDULE, rules, CORE)
    assert "rule a" in blocks[1]["text"] and "rule b" not in blocks[1]["text"]
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}

def test_core_block_identical_across_question_types():
    a = build_system("analysis", QuestionType.SCHEDULE, RULES, CORE)[0]["text"]
    b = build_system("analysis", QuestionType.OTHER, RULES, CORE)[0]["text"]
    assert a == b                           # 캐시가 깨지지 않음

async def test_classify_unknown_falls_back():
    assert await classify_question(FakeLLM({"input": [res("weird")]}), "q") == QuestionType.OTHER
```

- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현 + 프롬프트 파일 작성
- [ ] **Step 4:** PASS 확인
- [ ] **Step 5:** `git commit -m "feat: yaml prompt rules, cached system prompt assembly, question classifier"`

---

### Task 10: 분석 에이전트

**Files:**
- Create: `backend/app/agents/analysis/analysis_agent.py`
- Modify: `backend/app/domain.py` (아래 답변 타입 추가 — 검증 에이전트도 쓰므로 공용 위치)
- Test: `backend/tests/analysis/test_analysis_agent.py`

**Interfaces:**
- Consumes: `LLM`, `ConversationTools`, `build_system`, `QuestionType`
- Produces (`Citation`·`Claim`·`Answer`는 `app/domain.py`에):
  - `@dataclass Citation(seq: int, quote: str)`
  - `@dataclass Claim(text: str, citations: list[Citation], unverified: bool = False)`
  - `@dataclass Answer(answer: str, claims: list[Claim], not_found: bool)`
  - `async analyze(llm, tools: ConversationTools, question: str, qtype: QuestionType, rules: list[Rule], feedback: list[str] | None = None, max_tool_rounds: int = 6) -> tuple[Answer, Usage]`
- 출력 JSON 스키마:

```json
{"answer": "…", "claims": [{"text": "…", "citations": [{"seq": 300, "quote": "이번주 토욜 ㄱ"}]}], "not_found": false}
```

- 도구 호출 루프: `tool_use`면 `tools.call` 결과를 `tool_result`로 돌려주고 반복, `max_tool_rounds` 넘으면 마지막 턴에 도구 없이 최종 답 요청
- `feedback`이 있으면 사용자 메시지 끝에 "이전 답의 검증 실패 사유:" 목록으로 붙임

- [ ] **Step 1: 실패 테스트**

```python
async def test_tool_loop_then_answer():
    llm = FakeLLM({"analysis": [tool_res("search", {"query": "토욜"}), res(ANSWER_JSON)]})
    ans, usage = await analyze(llm, tools, "언제 만나?", QuestionType.SCHEDULE, [])
    assert ans.claims[0].citations[0].seq == 300
    assert llm.calls[1][2][-1]["content"][0]["type"] == "tool_result"

async def test_feedback_appended():
    await analyze(llm, tools, "q", QuestionType.OTHER, [], feedback=["#999 없음"])
    assert "#999 없음" in str(llm.calls[0][2])

async def test_round_limit_forces_final():
    ...  # tool_use 7번 스크립트 → 7번째 호출의 tools 인자는 None

async def test_not_found():
    ...  # {"answer":"대화에서 찾지 못했습니다","claims":[],"not_found":true} → ans.not_found
```

- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현
- [ ] **Step 4:** PASS 확인
- [ ] **Step 5:** `git commit -m "feat: analysis agent with tool loop and structured answer"`

---

### Task 11: 검증 체크 + 검증 에이전트

**Files:**
- Create: `backend/app/agents/verify/checks/base.py`, `citations.py`, `dates.py`, `support.py`, `recency.py`, `backend/app/agents/verify/verify_agent.py`
- Test: `backend/tests/verify/test_code_checks.py`, `backend/tests/verify/test_verify_agent.py`

**Interfaces:**
- Consumes: `Answer`, `Claim`, `Citation` (`app/domain.py`), `repo.messages`, `annotations_for`, `ConversationTools`, `LLM`
- Produces:
  - `@dataclass Issue(check: str, claim_index: int | None, reason: str)`
  - `@dataclass VerifyContext(conn, conversation_id: int, question: str, qtype: QuestionType, answer: Answer, llm: LLM, tools: ConversationTools, rules: list[Rule])`
  - `class Check(Protocol): name: str; kind: Literal["code", "llm"]; stage: Literal[1, 2, 3]; cases: list[str]; def applies(self, qtype: QuestionType) -> bool; async def run(self, ctx: VerifyContext) -> list[Issue]`
  - `CHECKS: list[Check]`
  - `@dataclass Verdict(passed: bool, issues: list[Issue], stages_run: list[int])`
  - `async verify(ctx: VerifyContext) -> tuple[Verdict, Usage]` — stage 1 → 실패면 즉시 반환, 아니면 2 → 3. `not_found` 답변은 stage 1·2 생략, stage 3만 (정말 없는지 검색)
- 체크:
  - `citations_exist` (1, code): 인용 seq가 대화방에 존재
  - `quotes_match` (1, code): `quote`가 해당 메시지 `content`의 부분 문자열 (공백 정규화 후)
  - `dates_match_annotations` (1, code): claim 텍스트의 `YYYY-MM-DD` 또는 `M월 D일`이 인용 메시지들의 날짜 주석 중 하나와 맞지 않으면 이슈 (인용에 날짜 주석이 없으면 통과)
  - `support` (2, llm, verify 역할): claim별 인용 원문을 주고 `{"supported": bool, "reason": str}` 배열
  - `recency_coverage` (3, llm, verify 역할, 도구 사용): 인용 이후 같은 주제의 번복 여부, PER_SPEAKER_STATE면 친구 역할 화자 전원 언급 여부

- [ ] **Step 1: 실패 테스트**

```python
async def test_missing_seq_fails_stage1_only(ctx):
    ctx.answer = answer_with(seq=999, quote="x")
    v, _ = await verify(ctx)
    assert not v.passed and v.stages_run == [1] and v.issues[0].check == "citations_exist"
    assert ctx.llm.calls == []                       # LLM 호출 없음

async def test_quote_mismatch(ctx):
    ctx.answer = answer_with(seq=300, quote="이번주 일욜")
    assert (await verify(ctx))[0].issues[0].check == "quotes_match"

async def test_date_mismatch(ctx):
    ctx.answer = answer_with(seq=300, quote="이번주 토욜", claim="2026-11-29에 만나기로 함")
    assert (await verify(ctx))[0].issues[0].check == "dates_match_annotations"

async def test_all_stages_pass(ctx_with_fake_llm):
    v, _ = await verify(ctx_with_fake_llm)
    assert v.passed and v.stages_run == [1, 2, 3]

async def test_not_found_runs_only_stage3(ctx):
    ...
```

- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현
- [ ] **Step 4:** PASS 확인
- [ ] **Step 5:** `git commit -m "feat: verification checks registry and 3-stage verify agent"`

---

### Task 12: LangGraph 흐름 + 질의 기록

**Files:**
- Create: `backend/app/graph.py`
- Test: `backend/tests/test_graph.py`

**Interfaces:**
- Consumes: `classify_question`, `analyze`, `verify`, `repo.save_qa`, `load_rules`
- Produces:
  - `@dataclass QAResult(qa_id: int, answer: Answer, verdict: Verdict, retries: int, usage: Usage)`
  - `async ask(conn, conversation_id: int, question: str, llm: LLM, embedder: Embedder, settings) -> QAResult`
- 흐름: classify → analyze → verify → (실패 && retries==0 → issues의 reason을 feedback으로 analyze 재실행) → verify → finalize
- finalize: 두 번째도 실패면 issue가 가리키는 claim에 `unverified=True` (claim_index None이면 전 claim), `save_qa`에 answer·verdict JSON, retries, 합산 tokens 저장

- [ ] **Step 1: 실패 테스트**

```python
async def test_pass_first_try(conn):
    r = await ask(conn, cid, "q", fake_llm(analysis=[GOOD], verify=PASS), FakeEmbedder(), settings)
    assert r.retries == 0 and r.verdict.passed

async def test_retry_once_with_feedback(conn):
    llm = fake_llm(analysis=[BAD_SEQ, GOOD], verify=PASS)
    r = await ask(conn, cid, "q", llm, FakeEmbedder(), settings)
    assert r.retries == 1 and "citations_exist" in str(llm.analysis_calls[1])

async def test_second_failure_marks_unverified(conn):
    r = await ask(conn, cid, "q", fake_llm(analysis=[BAD_SEQ, BAD_SEQ]), FakeEmbedder(), settings)
    assert not r.verdict.passed and r.answer.claims[0].unverified
    assert conn.execute("select retries from qa_logs where id=?", (r.qa_id,)).fetchone() == (1,)
```

- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현 (LangGraph `StateGraph`, 조건부 엣지)
- [ ] **Step 4:** PASS 확인
- [ ] **Step 5:** `git commit -m "feat: langgraph qa flow with single retry and logging"`

---

### Task 13: FastAPI

**Files:**
- Create: `backend/app/api/main.py`, `backend/app/api/routes.py`
- Test: `backend/tests/api/test_routes.py`

**Interfaces:**
- Consumes: `parse_upload`, `merge`, `suggest_roles`, `repo.*`, `run_enrichers`, `process_conversation`, `ask`
- Produces (응답은 JSON):
  - `POST /api/uploads` (multipart `file`, 선택 `conversation_id`) → `{"token", "room_name", "speakers": [{"name", "count", "suggested_role"}], "merge_status", "new_count", "suspect_other_room"}` — 파싱·병합 미리보기만, 저장 안 함. 토큰은 메모리 dict(TTL 30분). 파싱 실패 → 422 `{"error":"unsupported_format","line_no","line"}`
  - `POST /api/uploads/{token}/confirm` `{"roles": {"이름": "me|friend|other"}}` → 저장, status `processing`, 백그라운드로 보강기 → 입력 에이전트(새 메시지부터) → `ready`(예외 시 `failed`). 응답 `{"conversation_id", "added_count"}`. CONFLICT면 409
  - `GET /api/conversations` → `repo.list_conversations`
  - `DELETE /api/conversations/{id}` → 204
  - `GET /api/conversations/{id}/status` → `{"status"}`
  - `POST /api/conversations/{id}/questions` `{"question"}` → `QAResult` 직렬화 + 인용 메시지 원문(`format_message`). status가 `processing`이면 409 `{"error":"processing"}`
  - `GET /api/conversations/{id}/messages?around=<seq>&radius=5`
  - `POST /api/qa/{qa_id}/feedback` `{"correct_answer"}` → `eval/private/feedback.jsonl`에 `{qa_id, conversation_id, question, answer, correct_answer}` 한 줄 추가
- 의존성 주입: `get_llm`, `get_embedder`, `get_conn`을 테스트에서 Fake로 교체

- [ ] **Step 1: 실패 테스트**

```python
def test_upload_preview_then_confirm(client):
    r = client.post("/api/uploads", files={"file": ("Talk.txt", TXT)}).json()
    assert {"name": "가나", "count": ANY, "suggested_role": "friend"} in r["speakers"]
    c = client.post(f"/api/uploads/{r['token']}/confirm", json={"roles": {"가나": "me"}}).json()
    assert c["added_count"] > 0

def test_reupload_adds_only_new(client):
    ...  # 같은 파일 + 뒤 메시지 3개 추가본 → added_count == 3, 두 번째 미리보기에서 가나 suggested_role == "me"

def test_question_while_processing_409(client):
    ...  # status를 processing으로 둔 상태 → 409, {"error": "processing"}

def test_unsupported_format_422(client):
    ...

def test_list_and_delete(client):
    ...

def test_feedback_written(client, tmp_path):
    ...
```

- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현
- [ ] **Step 4:** PASS 확인
- [ ] **Step 5:** 실제 키로 수동 확인: `uv run uvicorn app.api.main:app` → 가상 픽스처 업로드 → 질문 1개 → 답·검증 결과 확인
- [ ] **Step 6:** `git commit -m "feat: fastapi endpoints for upload, list, delete, ask, feedback"`

---

### Task 14: 평가 스크립트 + 구조 강제 테스트

**Files:**
- Create: `eval/fixtures/demo_friends.txt`, `eval/cases/*.yaml`, `eval/run_eval.py`
- Test: `backend/tests/test_architecture.py`

**Interfaces:**
- Consumes: `parse_upload`, `ask`, `ENRICHERS`, `CHECKS`, `load_rules`
- Produces:
  - 케이스 yaml: `id`, `fixture`, `me`(이름), `question`, `expect_contains: [str]`, `expect_not_contains: [str]`, `expect_not_found: bool`
  - `uv run python eval/run_eval.py [--cases eval/cases] [--private]` → 케이스별 통과 여부 + 정확도, 검증 통과율, 평균 재시도, 질문당 토큰 표. `--private`는 `eval/private/cases`도 포함

**`demo_friends.txt` (가상 대화, 카톡 txt 형식)에 반드시 넣을 상황과 케이스:**
- `demo_relative_saturday`: 월요일에 "이번주 토욜 ㄱ" → 질문 "토요일 약속이 정확히 며칠이야?" → `expect_contains: ["11월 28일"]`
- `demo_reversal_29`: 오늘 점심인 듯 대화하다 "29일이긴해"로 번복 → "점심 약속 언제야?" → `expect_contains: ["29일"]`, `expect_not_contains: ["오늘"]`
- `demo_unresolved`: "우리 왜 약속 날짜가 안 잡히냐" → "다음 모임 날짜 정해졌어?" → `expect_contains: ["정해지지"]`
- `demo_each_friend`: 세 친구가 각자 가능한 시간 말함 → "친구들 각자 언제 된대?" → 세 이름 모두 `expect_contains`
- `demo_me_place_time`: 나(가나)가 "6시40분쯤 도착할듯" → "내가 몇 시까지 어디 간다고 했지?" → `expect_contains: ["6시 40분"]` 또는 표기 허용 목록
- `demo_book_not_found`: 책 얘기 없음 → "책 얘기 했던 거 뭐라고 했지?" → `expect_not_found: true`

- [ ] **Step 1: 실패 테스트**

```python
def test_every_component_has_existing_case():
    ids = {yaml.safe_load(p.read_text())["id"] for p in CASES_DIR.glob("*.yaml")}
    for comp in [*ENRICHERS, *CHECKS, *load_rules(RULES_DIR)]:
        assert comp.cases and set(comp.cases) <= ids, comp

def test_agents_do_not_import_each_other():
    for pkg in ["input", "analysis", "verify"]:
        others = {"input", "analysis", "verify"} - {pkg}
        for f in (APP / "agents" / pkg).rglob("*.py"):
            names = imported_modules(f)            # ast로 수집
            assert not any(n.startswith(f"app.agents.{o}") for o in others for n in names), f

def test_private_dir_is_gitignored():
    assert "eval/private/" in (ROOT / ".gitignore").read_text()
```

- [ ] **Step 2:** FAIL 확인 (Task 6·9·11의 `cases`가 가리키는 케이스 파일이 아직 없음)
- [ ] **Step 3:** 픽스처·케이스 yaml·`run_eval.py` 작성. 각 보강기·체크·규칙의 `cases`를 위 케이스 ID로 채움 (`relative_date` → `demo_relative_saturday`, `dates_match_annotations` → `demo_relative_saturday`, `recency_coverage`·`latest_state_wins` → `demo_reversal_29`, `support` → `demo_me_place_time`, `citations_exist`·`quotes_match` → `demo_me_place_time`)
- [ ] **Step 4:** `uv run pytest -v` 전체 PASS
- [ ] **Step 5:** 실제 키로 `uv run python eval/run_eval.py` 1회 실행, 결과 표를 `eval/BASELINE.md`에 기록
- [ ] **Step 6:** `git commit -m "feat: eval harness, demo cases, architecture tests"`
