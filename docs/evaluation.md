# 정확도 확인 가이드: 모델 구성별 비교

이 문서는 에이전트마다 어떤 모델을 쓸지 **숫자로 정하기 위한** 실험 방법이다.
같은 정답셋을 구성만 바꿔 돌리고 다음 네 가지를 비교한다.

- 정확도
- Claude 사용량
- 로컬 모델 사용량
- 응답 시간

## 1. 비교할 구성

| 구성 | 입력 (요약) | 분석 (핵심) | 검증 | 임베딩 | 확인하려는 것 |
|---|---|---|---|---|---|
| **E1 기준** | `claude-code:haiku` | `claude-code:opus` | `claude-code:sonnet` | `ollama:bge-m3` | 전부 Claude일 때의 정확도 상한 |
| **E2 하이브리드** | `ollama:qwen3:4b` | `claude-code:opus` | `ollama:qwen3:4b` | `ollama:bge-m3` | 분석만 Claude로 둬도 정확도가 유지되는가 |
| **E3 하이브리드+** | `ollama:qwen3:4b` | `claude-code:opus` | `claude-code:sonnet` | `ollama:bge-m3` | 검증만 Claude로 되돌리면 E2보다 나아지는가 |
| **E4 절약** | `ollama:qwen3:4b` | `claude-code:sonnet` | `claude-code:sonnet` | `ollama:bge-m3` | 분석을 Opus에서 Sonnet으로 내려도 되는가 |

- **`claude-code:`** 은 Claude Pro 로그인으로 `claude -p`를 호출한다. API 키 대신 구독 사용 한도에서 차감된다. Pro에서 Opus를 쓸 수 없으면 `opus` 자리에 `sonnet`을 쓴다.
- **`anthropic:`** 은 API 키(`ANTHROPIC_API_KEY`) 방식이다. 공개 데모에서는 이 방식을 써야 한다.
- 모델 이름에 공급자를 붙이지 않으면 `anthropic:`으로 본다. 예를 들어 `claude-opus-5-5`는 `anthropic:claude-opus-5-5`와 같다.
- **E2의 모델 순서:** 입력과 검증이 같은 로컬 모델이라 원래 정한 "분석 > 검증 > 입력" 순서가 깨진다. 8GB 메모리에서 로컬 모델 두 개를 번갈아 올리면 느려지기 때문에 일부러 하나로 맞췄다. E3이 이 순서를 지키는 대안이다.

## 2. 준비 (M1 · 8GB · macOS 14 기준)

### 2-1. Ollama (로컬 모델)

1. https://ollama.com/download 에서 Mac 앱을 받아 설치한다. brew로는 소스 빌드에 빠지므로 쓰지 않는다.
2. 메뉴 막대에 Ollama 아이콘이 보이면 서버가 떠 있는 것이다.
3. 모델을 받는다.

```bash
ollama pull qwen3:4b     # 약 2.5GB, 입력·검증용
ollama pull bge-m3       # 약 1.2GB, 임베딩용 (PyTorch 없이 돌아서 메모리를 아낌)
ollama run qwen3:4b "안녕"   # 동작 확인
```

**8GB 메모리 주의사항**
- **동시에 떠 있는 것:** qwen3:4b, bge-m3, 백엔드 서버가 함께 메모리에 올라간다. 실험할 때는 브라우저 탭과 다른 앱을 최대한 닫는다.
- **더 큰 모델은 쓰지 않는다:** 메모리를 넘으면 디스크 스왑이 생겨 몇 배로 느려진다. 7B 이상은 피한다.
- **컨텍스트 길이:** 기본값 `OLLAMA_NUM_CTX=8192`를 유지한다. 늘리면 메모리를 더 쓴다.

### 2-2. Claude Code (Pro 로그인)

```bash
claude --version          # 설치 확인 (없으면 https://code.claude.com 의 설치 안내)
claude                    # 처음 한 번: /login 으로 Pro 계정 로그인 후 종료
claude -p --model sonnet "한 단어로 답해: 안녕"   # 동작 확인
```

- 앱은 `claude -p`를 부를 때 `ANTHROPIC_API_KEY`를 자식 프로세스에서 지운다. 셸에 API 키가 설정돼 있어도 Pro 로그인으로 과금된다.
- 이 방식은 **본인이 로컬에서 쓰는 용도로만** 쓴다. 다른 사람이 쓰는 공개 데모는 API 키 방식으로 바꾼다.

## 3. 정답셋 만들기

### 공개 정답셋 (이미 있음)

`eval/cases/*.yaml`에 6개가 있다. 대화는 가상 대화 `eval/fixtures/demo_friends.txt`이다.

### 내 실제 대화로 만든 정답셋 (git 제외)

```
eval/private/fixtures/단톡방.txt        ← 카톡에서 내보낸 원본
eval/private/cases/p01_lunch.yaml
```

```yaml
id: p01_lunch
fixture: 단톡방.txt
me: 최수정                    # 파일 속 내 이름 그대로
question: 관운이랑 선릉 점심 약속 언제야?
expect_contains: [["10월 29일", "10-29", "29일"]]   # 안쪽 리스트는 "이 중 하나"
expect_not_contains: ["오늘"]
# 대화에 답이 없는 질문이면 위 두 줄 대신 → expect_not_found: true
```

**권장 분량은 20문항**이고, 유형을 고르게 섞는다.

| 유형 | 개수 | 예시 |
|---|---|---|
| 일정·시간·장소 | 6 | "내가 몇 시까지 어디 간다고 했지?" |
| 번복·정정 | 3 | 오늘인 줄 알았던 약속이 29일로 바뀐 경우 |
| 특정 사람의 발언 | 4 | "은빈이가 언제 영국 간대?" |
| 여러 사람 각자 | 3 | "친구들 각자 언제 된대?" |
| 대화에 없음 | 2 | 대화에 없는 주제를 묻는 질문 |
| 금액·숫자 | 2 | "정산 얼마 보냈지?" |

**채점 규칙 쓰는 요령**
- **`expect_contains`:** 정답이면 반드시 들어갈 핵심어만 쓴다. 날짜는 표기가 여러 가지라 `["11월 28일", "11-28"]`처럼 대안을 묶는다.
- **`expect_not_contains`:** 틀렸을 때만 나오는 말을 쓴다. 예를 들어 번복 전 날짜다.

## 4. 실행

프로젝트 루트에서 구성마다 한 번씩 실행한다. 결과는 `eval/results/`에 저장되고, 이 폴더는 git에서 제외된다.

```bash
cd ~/whats-in-my-chat

# E1 기준
MODEL_INPUT=claude-code:haiku MODEL_ANALYSIS=claude-code:opus MODEL_VERIFY=claude-code:sonnet EMBEDDER=ollama:bge-m3 \
  uv run --project backend python eval/run_eval.py --label E1 --out eval/results/E1.json --private

# E2 하이브리드
MODEL_INPUT=ollama:qwen3:4b MODEL_ANALYSIS=claude-code:opus MODEL_VERIFY=ollama:qwen3:4b EMBEDDER=ollama:bge-m3 \
  uv run --project backend python eval/run_eval.py --label E2 --out eval/results/E2.json --private

# E3 하이브리드+
MODEL_INPUT=ollama:qwen3:4b MODEL_ANALYSIS=claude-code:opus MODEL_VERIFY=claude-code:sonnet EMBEDDER=ollama:bge-m3 \
  uv run --project backend python eval/run_eval.py --label E3 --out eval/results/E3.json --private

# E4 절약
MODEL_INPUT=ollama:qwen3:4b MODEL_ANALYSIS=claude-code:sonnet MODEL_VERIFY=claude-code:sonnet EMBEDDER=ollama:bge-m3 \
  uv run --project backend python eval/run_eval.py --label E4 --out eval/results/E4.json --private
```

**실행 팁**
- **처음에는 작게:** `--only demo_relative_saturday`처럼 한두 문항으로 구성이 동작하는지 먼저 확인한다.
- **Pro 한도 관리:** 같은 구성을 하루에 여러 번 돌리지 말고, 구성마다 한 번씩만 돌린다. 한도에 걸리면 `claude -p 실패` 오류가 난다.
- **서버도 같은 설정으로 띄우기:** 같은 환경변수를 `backend/.env`에 적어 두면 `uvicorn`으로 띄운 서버도 그 구성으로 동작한다.

```
MODEL_INPUT=ollama:qwen3:4b
MODEL_ANALYSIS=claude-code:opus
MODEL_VERIFY=ollama:qwen3:4b
EMBEDDER=ollama:bge-m3
```

## 5. 결과 읽기

실행이 끝나면 마지막 줄에 요약이 나온다.

```
정확도 17/20  검증통과 85%  평균 재시도 0.30  평균 41.2s  질문당 토큰[claude-code=10870 ollama=4120]
```

| 지표 | 뜻 | 볼 점 |
|---|---|---|
| 정확도 | `expect_*` 규칙을 통과한 문항 비율 | 구성을 고르는 1순위 기준 |
| 검증통과 | 최종 답이 검증 3단계를 통과한 비율 | 정확도는 낮은데 검증통과가 높으면 검증자가 너무 무르다는 신호 |
| 평균 재시도 | 검증 실패로 분석을 다시 한 횟수 | 높으면 Claude 토큰이 그만큼 늘어난다. 로컬 검증자가 너무 깐깐하다는 신호일 수 있다 |
| 평균 시간 | 질문 하나에 걸린 시간 | 로컬 모델이 들어가면 늘어난다 |
| 질문당 토큰 | 공급자별 입력 + 출력 토큰 | **`claude-code` 값이 Pro 한도를 쓰는 양** |

업로드 처리 토큰(`upload_tokens_by_provider`)은 질문 토큰과 따로 JSON에 저장된다. 업로드는 대화마다 한 번만 든다.

## 6. 판정 기준 (예시)

1. **E2 채택 조건:** E1 대비 정확도 하락이 1문항 이내이고, Claude 토큰이 25% 이상 줄면 E2를 기본으로 쓴다.
2. **E3로 갈 때:** E2의 정확도가 2문항 넘게 떨어지면 E3를 본다. 원인이 대부분 검증에 있다는 뜻이다.
3. **E4로 갈 때:** E4가 E3와 정확도가 같으면 E4를 쓴다. Opus 한도를 아끼는 효과가 가장 크다.
4. **틀린 문항 분류:** 정확도와 상관없이 틀린 문항은 원인별로 나눠 적는다.
   - 검색 실패: 근거 메시지를 못 찾음
   - 해석 실패: 찾았지만 잘못 읽음
   - 검증 실패: 맞는 답을 틀렸다고 판정함

   원인에 따라 고칠 곳이 다르다. 검색 실패는 검색 도구, 해석 실패는 분석 프롬프트 규칙(`backend/rules/`), 반복되는 계산 오류는 보강기를 고친다.

## 7. 결과 기록표

| 구성 | 정확도 | 검증통과 | 재시도 | 시간(s) | Claude 토큰/질문 | 로컬 토큰/질문 | 메모 |
|---|---|---|---|---|---|---|---|
| E1 | | | | | | | |
| E2 | | | | | | | |
| E3 | | | | | | | |
| E4 | | | | | | | |

## 8. 주의

- **실제 대화는 공개하지 않는다:** `eval/private/`와 `eval/results/`는 `.gitignore`에 들어 있다. 실제 대화와 그 답은 커밋하지 않는다.
- **로컬 모델은 사진을 보지 못한다:** 로컬 모델이든 Claude든 `사진`, `이모티콘` 같은 자리표시만 본다.
- **토큰 수는 공급자마다 기준이 다르다:** 같은 문장이라도 모델마다 토크나이저가 달라서 Ollama와 Claude의 토큰 수를 1:1로 비교하면 안 된다. Claude 쪽 숫자만 한도 판단에 쓴다.
