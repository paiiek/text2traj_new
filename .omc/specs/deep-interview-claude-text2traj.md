---
title: claude_text2traj — Text → Spatial Audio Keyframe Trajectory
type: greenfield
status: PASSED
threshold: 0.20
final_ambiguity: 0.198
rounds: 7
---

# Deep Interview Spec: claude_text2traj

## Metadata
- Interview ID: claude-text2traj-2026-04-27
- Rounds: 7
- Final Ambiguity Score: 19.8%
- Type: greenfield (디렉토리 비어있음, 메모리상 v2/v3/v4와는 별개 라인)
- Generated: 2026-04-27
- Threshold: 20%
- Initial Context Summarized: no
- Status: PASSED

## Clarity Breakdown
| Dimension | Score | Weight | Weighted |
|-----------|-------|--------|----------|
| Goal Clarity | 0.88 | 0.40 | 0.352 |
| Constraint Clarity | 0.85 | 0.30 | 0.255 |
| Success Criteria | 0.65 | 0.30 | 0.195 |
| **Total Clarity** | | | **0.802** |
| **Ambiguity** | | | **0.198** |

## Goal
자연어 텍스트를 입력하면 공간오디오 keyframe trajectory(`[{t, az, el, dist, gain}, ...]`)를 산출하는 Python 라이브러리/CLI. LLM(Claude Sonnet 4.6 + tool_use)이 정적 단일 시점인지 시간 구간 trajectory인지를 자동 판단해 동일한 통합 keyframe-list 스키마로 응답한다.
- 단일 시점 → 키프레임 1개
- 시간 구간 암시 → 키프레임 N개

장기적으로는 동일 인터페이스 뒤에 distilled 로컬 모델을 교체 투입하기 위한 backend 추상화를 둔다.

## Constraints
- **언어/런타임:** Python 3 (`/home/seung/miniforge3/bin/python3`).
- **호출 표면 (v0):** Python 함수 + CLI 둘 다, 얇은 코어 1개 (`text_to_traj(text) -> List[Keyframe]`)를 CLI가 wrapping. CLI는 `python -m claude_text2traj 'text'` → JSON stdout.
- **Backend:** `BackendInterface` (추상). v0 구현체 = `ClaudeBackend(model="claude-sonnet-4-6", method="tool_use")`. Phase 2에서 `LocalBackend`(distilled) 추가 가능하도록 동일 시그니처 유지.
- **Structured output 방식:** Anthropic SDK tool_use. 도구 input_schema(JSON Schema)로 keyframe 배열을 강제 — 모델이 자유 텍스트 대신 도구 호출로 응답하도록.
- **Keyframe 스키마 (단위 고정):**
  - `t`: float, seconds, ≥0, 단조증가
  - `az`: float, **radians**, 오른쪽=+ (이전 vid2spatial 파이프라인 관습 유지). 범위 (-π, π]
  - `el`: float, **radians**, 위=+. 범위 [-π/2, π/2]
  - `dist`: float, **normalized [0, 1]** (LLM 친화). 0 = 매우 가까움, 1 = 매우 멀음. 미터 변환은 호출자 책임 (downstream 변환 레이어).
  - `gain`: float, **linear [0, 1] (default v0)** — dB 단위 옵션은 Phase 1.x에서 추가 가능
- **Prompt-engineering 예시:** soft few-shot은 허용, 학습 데이터셋은 v0에서 불필요.
- **Non-goals (v0):**
  - HRTF/FOA 렌더링 자체는 범위 외 (vid2spatial이 담당).
  - 실시간 스트리밍 응답은 v0 대상 아님 (단일 호출 batch).
  - 학습/distillation 자체는 별도 Phase — v0는 Claude 호출 라인만 완성.
  - 멀티 소스 동시 trajectory(여러 음원 동시 출력)는 v0 범위 외.

## Non-Goals
- 음원 분리, 음향 렌더링, 시각화는 다른 모듈.
- v0에서 미터 단위 dist/dB 단위 gain 강요하지 않음 (downstream 변환에서).
- 실시간/스트리밍 KPI 없음.

## Acceptance Criteria
- [ ] **Schema validity (필수, 자동):** 100케이스의 LLM 응답이 모두 JSON Schema 통과 (필드/타입/범위).
- [ ] **단조 시간:** keyframes의 `t`가 오름차순.
- [ ] **모드 자동 판단:** "정적" 프롬프트 ≥10개 → keyframe 1개 산출. "구간" 프롬프트 ≥10개 → keyframe ≥2개.
- [ ] **CLI 호출 정상:** `python -m claude_text2traj "..."` 종료코드 0 + stdout이 valid JSON.
- [ ] **함수 호출 정상:** `from claude_text2traj import text_to_traj; text_to_traj(text)` 반환이 `List[dict]`.
- [ ] **Backend 교체 가능:** `LocalBackend` 자리표시자(stub) 인스턴스로 같은 함수 호출 시 동일 시그니처로 동작 (구현 비어 있어도 인터페이스 일치).
- [ ] **LLM judge 평가 (다수 케이스):** 별도 LLM judge 프롬프트로 의미 일치성 0–10 점수, 30케이스 이상에서 평균 ≥7.0.
- [ ] **소규모 청각 검증:** 5–10케이스를 vid2spatial 렌더 파이프라인에 흘려서 binaural 청취 — 의도 일치 인지 확인 (passes/fails 정성 기록).
- [ ] **에러 처리:** API 실패·스키마 위반 시 명확한 예외(`ClaudeTextToTrajError`)와 재시도 1회.

## Assumptions Exposed & Resolved
| Assumption | Challenge | Resolution |
|------------|-----------|------------|
| "LLM이 항상 trajectory를 내야 한다" | Round 2: point vs trajectory 분기 필요? | LLM이 자동 판단, 통합 스키마 (1 vs N keyframes) |
| "v3처럼 학습 모델이 핵심" | Round 3: Claude API 직호출이 더 빠른 가치 | API 직호출 → 후속 distillation. 인터페이스 동일. |
| "정답 trajectory는 하나" | Round 4 (Contrarian): 동일 텍스트에 여러 정답 가능? | 정답 다수 허용. Schema 검증(객관) + LLM judge(다수) + 청각(소수)의 계층적 평가. |
| "az/el은 도(°) 관습 유지해야" | Round 5: LLM은 radian/normalized가 더 친화적 | radian + dist 0–1 normalized 채택. 메모리 관습은 downstream 변환에서 처리. |
| "FastAPI 같은 큰 표면이 필요" | Round 6 (Simplifier): MVP 가장 작은 표면? | 함수+CLI 양면 (코어 1개). 서버는 후순위. |

## Technical Context
- 프로젝트 루트: `/home/seung/mmhoa/claude_text2traj/`
- 상위 레포: MMHOA (paiiek/MMHOA), 별도 git init 검토 가능.
- 상위 메모리에 v2/v3/v4 역사 존재 — 본 프로젝트는 **별도 라인** (재시작이 아닌 신규 Claude 기반 라인).
- Anthropic SDK (`anthropic`) 사용. Claude model id: `claude-sonnet-4-6`.
- API key: 메모리 `api_keys.md` 참조 (환경변수 `ANTHROPIC_API_KEY`).
- 통합 잠재 대상: vid2spatial_v2, ICASSP 데모 backend (현재 `mmhoa/demo`).

## Ontology (Key Entities)
| Entity | Type | Fields | Relationships |
|--------|------|--------|---------------|
| TextInput | core | str | input → text_to_traj |
| Keyframe | core | t (sec), az (rad), el (rad), dist (0–1), gain (0–1) | KeyframeList contains many |
| KeyframeList | core | List[Keyframe] | output of text_to_traj |
| BackendInterface | core | abstract | implemented by ClaudeBackend, LocalBackend |
| ClaudeBackend | core | model=sonnet-4-6, method=tool_use | implements BackendInterface |
| LocalBackend | supporting (Phase 2) | distilled model | implements BackendInterface |
| text_to_traj | core | function | uses BackendInterface |
| CLI | supporting | `python -m claude_text2traj` | wraps text_to_traj |
| SchemaValidator | supporting | JSON Schema | validates KeyframeList |
| LLMJudge | supporting | prompt + scorer | evaluates KeyframeList semantics |
| AuditoryProbe | supporting | binaural render | small-N validation only |

## Ontology Convergence
| Round | Entity Count | New | Changed | Stable | Stability Ratio |
|-------|-------------|-----|---------|--------|----------------|
| 1 | 4 | 4 | - | - | N/A |
| 2 | 4 | 0 | 2 | 2 | 100% (PointOutput+KeyframeTrajectory → Keyframe 통합) |
| 3 | 5 | 1 | 0 | 4 | 80% |
| 4 | 8 | 3 | 0 | 5 | 71% (eval 인프라 추가) |
| 5 | 8 | 0 | 1 | 7 | 88% (Keyframe 단위 확정) |
| 6 | 10 | 2 | 0 | 8 | 91% (entry-point 추가) |
| 7 | 11 | 1 | 0 | 10 | 92% (ClaudeBackend 구체) |

## Implementation Sketch (참고용)
```
claude_text2traj/
  __init__.py          # exposes text_to_traj
  __main__.py          # CLI: argv → JSON stdout
  core.py              # text_to_traj(text, backend=None) -> List[Keyframe]
  schema.py            # JSON Schema for Keyframe + tool input_schema
  backends/
    __init__.py        # BackendInterface
    claude.py          # ClaudeBackend (Sonnet 4.6 + tool_use)
    local.py           # LocalBackend stub (Phase 2)
  validate.py          # schema + range validator
  errors.py            # ClaudeTextToTrajError
tests/
  test_schema.py
  test_claude_backend.py  (cassette/recorded)
  test_cli.py
  fixtures/
    static_prompts.json    # ≥10 정적 케이스
    trajectory_prompts.json # ≥10 구간 케이스
eval/
  judge_prompt.md
  run_judge.py
.omc/specs/deep-interview-claude-text2traj.md  (this file)
README.md
pyproject.toml
```

## Interview Transcript

### Round 1
- **Q:** 이 `claude_text2traj` 프로젝트의 핵심 목적은?
- **A:** 텍스트 입력 → 공간오디오 파라미터(az,el,dist,gain). 단일 포인트 또는 구간이 암시되면 keyframe trajectory.
- **Ambiguity:** 74% (Goal 0.50, Constraints 0.10, Criteria 0.10)

### Round 2
- **Q:** Point vs Trajectory 결정 기준과 출력 스키마?
- **A:** LLM이 자동 판단 → 하나의 통합 스키마(1 vs N keyframes).
- **Ambiguity:** 64% (Goal 0.75)

### Round 3
- **Q:** 구현 접근(Claude 직호출 / 학습 / 둘 다)?
- **A:** Claude API 직호출 + 후속 distillation (둘 다, 인터페이스 동일).
- **Ambiguity:** 55% (Constraints 0.40)

### Round 4 (Contrarian)
- **Q:** "잘 동작했다"를 어떻게 판단할 계획? 정답이 하나일까 다수일까?
- **A:** 조합: 스키마·범위 검증(필수) + LLM judge(다수) + 청각(소규모).
- **Ambiguity:** 38.5% (Criteria 0.65)

### Round 5
- **Q:** keyframe 스키마 단위(메모리 관습 vs 정규화)?
- **A:** az/el radian + dist normalized [0,1] (LLM 임베딩 친화).
- **Ambiguity:** 31.2% (Goal 0.82)

### Round 6 (Simplifier)
- **Q:** v0 호출 표면(MVP) 형태?
- **A:** Python 함수 + CLI (코어 동일).
- **Ambiguity:** 24.9% (Constraints 0.72)

### Round 7
- **Q:** Claude 모델과 structured output 방식?
- **A:** Sonnet 4.6 + tool_use.
- **Ambiguity:** 19.8% ✅ (Constraints 0.85)
