# Phase 5c §1 — LocalBackend AC Pass (RALPLAN-DR)

> **Status**: PLAN — drafted 2026-05-01. Read-only planning; no code changes.
> **Predecessor**: Phase 5b §6 (training run, in-flight at draft time).
> **Successor**: Phase 5c §2 (LocalBackend default-backend cutover) gated on AC MET.

## Context

학습이 RTX 2080 Ti 위에서 실행 중이며 `train/adapters/run1/step100/` 체크포인트가 이미 10:36에 저장되었다. 본 계획은 학습 종료 직후의 **AC pass** 단계만 다룬다. 코드 작성은 하지 않는다 — `eval/run_phase5c.py`는 Phase 5c §0에서 SHIPPED 되었으므로 *실행과 의사결정* 만 남았다.

**현재 자산 (5월 1일 10:39 기준)**:
- 학습 PID 224487, GPU 70% util / 7962 MiB used, 시작 10:22 (17분 경과)
- 체크포인트: `train/adapters/run1/step100/` (8.7 MB safetensors, 10:36)
- 학습 데이터: `eval/train_data.jsonl` 690 records (metaphor 468 / long 73 / kr_en 80 / poetic 37 / edge 32)
- AC runner: `eval/run_phase5c.py` (line 133 `main`)
- 동결 reference: `eval/results_phase5a.json` (frozen claude on same 31 OOD)
- 테스트: 283 passed (last commit `87918a3`)

## Principles (선언적, 변경 금지)

1. **읽기 전용 / 무결한 reference** — `eval/results_phase5a.json`는 절대 재생성하지 않는다. AC는 항상 *동일한* 동결 비교 대상에 대해 측정된다.
2. **오프라인 우선** — Step 1~2는 API 키 없이 끝낸다. `--llm-judge`는 az MAE가 통과한 뒤에만 옵션으로 가동한다 (예산 지출 최소화).
3. **상태는 디스크에 남긴다** — 모든 의사결정 산출물은 `eval/results_phase5c.json` + `.summary.md` + git commit으로 보존하여 세션 단절에 무관하다.
4. **결정론 우선, 샘플링 차선** — 1차는 greedy(`--do-sample` 미지정), 2차는 `--do-sample --temperature 0.3`. 둘의 결과를 모두 기록해 비교 가능하게 한다.
5. **AC를 변경하지 않는다** — 임계값을 사후에 흔들지 않는다. T_MAE = 0.30 rad는 Phase 5b ADR에서 합의되었고, MISSED 시에도 합리화는 후속 phase에서 한다.

## Decision Drivers

- **D1 — 빠른 신호**: 학습이 끝나자마자 30~40분 안에 PASS/FAIL 신호를 얻어야 다음 단계(MISSED 시 §1 재학습 / MET 시 §2 cutover) 분기 가능.
- **D2 — 비용 영(zero) 또는 최소**: az MAE는 무료, llm-judge는 31 calls × ~$0.005 ≈ $0.16. az MAE PASS 후에만 judge를 켠다.
- **D3 — 재현성**: 모든 실행 커맨드, 환경, seed가 결과 JSON에 박혀 있어야 한다. 세션이 끊겨도 git log + `eval/results_phase5c.json`만으로 재개 가능.

## Options Considered

| | Option | Verdict |
|---|---|---|
| **A** | **Greedy → 샘플링 → (선택) llm-judge — 순차** | ✓ 가장 보수적, 비교 데이터 두 set 확보 |
| B | 샘플링만 1회 (`--do-sample --temperature 0.3`) | ✗ greedy baseline이 없으면 "샘플링 노이즈인지 모델 한계인지" 판별 불가 |
| C | 처음부터 llm-judge 포함 동시 실행 | ✗ az MAE가 즉시 FAIL이면 judge 비용은 sunk; 신호 비용 효율 낮음 |
| D | step100 (중간 체크포인트)로 먼저 측정 | ◯ `final_epoch3`가 손상돼 있을 때만 fallback (Risk R3 mitigation) |

**ADR — Option A 채택**.
- Drivers: D1 (greedy ~6~10분이라 빠름), D2 (judge는 PASS 시에만 가산 비용), D3 (두 디코딩 모드 모두 JSON에 박힘).
- Alternatives invalidated: B는 결정론 baseline 부재로 회귀 분석 불가, C는 D2 위반.
- Consequences: 두 번 실행하므로 wall ≈ 12~20분. 첫 결과가 SUCCESS여도 두 번째 실행은 *항상* 한다 (D3 — sampling vs greedy 비교가 다음 phase 결정 입력).
- Follow-ups: Option D는 Step 3 (MISSED 분기)에서 자동 활성화되는 fallback.

## Task Flow

```
[학습 종료 감지]
        ↓
[Step 1 — 어댑터 무결성 검증 (≤2분, offline)]
        ↓
[Step 2 — Greedy AC 실행 (≤10분, offline)]
        ↓
        ├── AC MET (mean ≤ 0.30, kr_en ≤ 0.60) ──→ [Step 3a — 샘플링 재측정 + llm-judge (선택)]
        │                                                       ↓
        │                                              [Step 4 — 커밋 + roadmap 업데이트]
        │
        └── AC MISSED ──→ [Step 3b — 원인 분류 (per-call 분석 + step100 fallback)]
                                              ↓
                                   [Step 4 — MISSED 보고서 + 후속 plan stub]
```

## Detailed TODOs

### TODO-1 — 학습 종료 감지 + 어댑터 무결성 검증 (offline, ≤2분)

**상태 게이트**: PID 224487이 죽었거나 `train/adapters/run1/final_epoch3/adapter_model.safetensors`가 존재할 때 진행.

명령:
```bash
# 학습 프로세스 존재 여부
ps -p 224487 -o pid= 2>/dev/null || echo "TRAINING_DONE"

# 어댑터 디렉토리 + 핵심 파일
ls -la /home/seung/mmhoa/claude_text2traj/train/adapters/run1/final_epoch3/
test -s /home/seung/mmhoa/claude_text2traj/train/adapters/run1/final_epoch3/adapter_config.json
test -s /home/seung/mmhoa/claude_text2traj/train/adapters/run1/final_epoch3/adapter_model.safetensors
```

**Acceptance**:
- `final_epoch3/adapter_config.json` 존재 + non-empty.
- `final_epoch3/adapter_model.safetensors` 존재 + size ≥ 8 MB (step100는 8.7 MB이므로 final도 같은 차수).
- 학습 stdout (실행 PID의 터미널)에서 `[distill] final adapter saved → ...` 메시지 확인.
- 실패 시: `step100/`로 fallback (Option D 활성화) — 다만 fallback 사용은 결과 JSON의 `adapter_path`에 기록되어 자동 추적됨.

### TODO-2 — Greedy AC 실행 (offline, ~6~10분)

명령 (greedy = `--do-sample` 생략):
```bash
cd /home/seung/mmhoa/claude_text2traj
/home/seung/miniforge3/bin/python3 -m eval.run_phase5c \
    --adapter-path train/adapters/run1/final_epoch3 \
    --base-model Qwen/Qwen2.5-1.5B-Instruct \
    --max-new-tokens 512 \
    --ac-threshold 0.30 \
    2>&1 | tee /tmp/phase5c-s1-greedy.log
```

**산출물**:
- `eval/results_phase5c.json` — `ac_status`, `az_mae`, `results[*]` per-call.
- `eval/results_phase5c.summary.md` — 사람이 읽을 표.
- `/tmp/phase5c-s1-greedy.log` — 콘솔 로그 백업.

**즉시 의사결정 입력**: `summary_data.ac_status` ∈ {`MET`, `MISSED`, `DEFERRED`}.
- `DEFERRED`는 어댑터 미지정 시에만 발생 → 본 단계에선 발생 불가, 발생 시 TODO-1 재검사.

**Acceptance**:
- Exit code = 0.
- `n_skipped == 0` (모든 31 OOD가 generate 성공).
- `mean_mae`이 numeric (NaN 아님).
- JSON에 `ac_status`, `kr_en_mean_mae` 둘 다 존재.

### TODO-3a — AC MET 분기: 샘플링 재측정 + (선택) llm-judge

**조건**: TODO-2 결과가 `ac_status == "MET"`.

샘플링 실행 (결과 파일 충돌 방지를 위해 별도 path로 redirect):
```bash
# results 파일을 backup
cp eval/results_phase5c.json eval/results_phase5c.greedy.json
cp eval/results_phase5c.summary.md eval/results_phase5c.greedy.summary.md

/home/seung/miniforge3/bin/python3 -m eval.run_phase5c \
    --adapter-path train/adapters/run1/final_epoch3 \
    --do-sample --temperature 0.3 --top-p 0.9 \
    --ac-threshold 0.30 \
    2>&1 | tee /tmp/phase5c-s1-sample.log

mv eval/results_phase5c.json eval/results_phase5c.sample.json
mv eval/results_phase5c.summary.md eval/results_phase5c.sample.summary.md
```

**llm-judge 옵션 (Risk R-budget 통과 후만)**:
- 사전 조건: `ANTHROPIC_API_KEY` 환경변수 + 사용자 명시적 승인 (auto mode이지만 비용 발생 작업).
- greedy 결과 위에 한 번만:
  ```bash
  /home/seung/miniforge3/bin/python3 -m eval.run_phase5c \
      --adapter-path train/adapters/run1/final_epoch3 \
      --llm-judge \
      --ac-threshold 0.30
  ```
- 비용 추정: 31 calls × Claude Sonnet ≈ $0.10~$0.20.

**Acceptance**:
- 두 결과 (`greedy`, `sample`) 모두 `ac_status == "MET"`이면 강한 AC pass.
- 한쪽만 MET이면 약한 AC — Phase 5c §2 cutover 전에 디코딩 정책을 결정해야 함 (open question).
- 둘 다 MET 이고 시간 여유 있으면 llm-judge.

### TODO-3b — AC MISSED 분기: 원인 분류

**조건**: TODO-2 결과가 `ac_status == "MISSED"`.

분석 명령 (오프라인, JSON만 분석):
```bash
/home/seung/miniforge3/bin/python3 - <<'PY'
import json, math
r = json.loads(open("eval/results_phase5c.json").read())
m = r["az_mae"]
print(f"mean={m['mean_mae']} median={m['median_mae']} p95={m['p95_mae']} kr_en={m['kr_en_mean_mae']}")
# Per-call worst offenders
items = sorted(
    [x for x in r["results"] if x.get("az_mae") is not None and not math.isnan(x.get("az_mae", float("nan")))],
    key=lambda x: x["az_mae"], reverse=True
)
print("\nTop 8 worst:")
for x in items[:8]:
    print(f"  {x['id']:18s} cat={x['category']:10s} mae={x['az_mae']:.3f} status={x['status']}")
print("\nErrors:")
for x in r["results"]:
    if x.get("status") == "error":
        print(f"  {x['id']}: {x.get('error')}")
PY
```

**의사결정 트리** (이 plan은 의사결정만 정의; 실제 후속 plan은 §1 종료 시 별도 작성):

| 시나리오 | 신호 | 후속 액션 (별도 plan) |
|---|---|---|
| S-A: kr_en만 큼 (mean PASS, kr_en FAIL) | `mean ≤ 0.30 ∧ kr_en > 0.60` | Phase 5b §6.1 — kr_en oversample re-train |
| S-B: long-prompt 카테고리만 큼 | per-call worst가 `cat="long"` 6개 이상 | max_new_tokens 1024 + max_length 768 재학습 |
| S-C: 광범위 fail (mean ≫ 0.30) | `mean > 0.45` | step100 fallback 측정 → 학습 자체 의심 (loss curve 점검) |
| S-D: 다수 SchemaValidationError | `n_skipped ≥ 5` 또는 `status="error" ≥ 5` | 데이터 prompt template 점검; samp.temperature ↓ |
| S-E: 경계 미스 (mean ≈ 0.32~0.35) | `0.30 < mean ≤ 0.40` | 샘플링 재측정 + epoch 4 추가 |

**Step 1c — step100 fallback** (S-C 발생 시만):
```bash
/home/seung/miniforge3/bin/python3 -m eval.run_phase5c \
    --adapter-path train/adapters/run1/step100 \
    --ac-threshold 0.30 \
    2>&1 | tee /tmp/phase5c-s1-step100.log
mv eval/results_phase5c.json eval/results_phase5c.step100.json
```

**Acceptance**:
- 분석 stdout이 worst-8 list 출력.
- 시나리오 라벨이 결정됨 (S-A~S-E 중 하나).
- 후속 plan stub이 `.omc/plans/phase5c-s1-missed-{label}.md`로 생성됨 (planner 호출).

### TODO-4 — 결과 커밋 + roadmap 업데이트

**MET 분기**:
```bash
cd /home/seung/mmhoa/claude_text2traj
git add eval/results_phase5c.json eval/results_phase5c.summary.md \
        eval/results_phase5c.greedy.json eval/results_phase5c.greedy.summary.md \
        eval/results_phase5c.sample.json eval/results_phase5c.sample.summary.md \
        .omc/plans/phase5c-s1-ac-pass.md
# Roadmap 항목 추가는 별도 Edit로
git commit -m "feat(eval): Phase 5c §1 AC pass MET — mean_mae=<X> rad, kr_en=<Y>"
```

**MISSED 분기**:
```bash
git add eval/results_phase5c.json eval/results_phase5c.summary.md \
        .omc/plans/phase5c-s1-ac-pass.md \
        .omc/plans/phase5c-s1-missed-<label>.md
git commit -m "data(eval): Phase 5c §1 AC pass MISSED — <reason>; follow-up plan attached"
```

**Roadmap 업데이트** (`/.omc/plans/claude-text2traj-v1-roadmap.md` Changelog 섹션에 한 줄 추가):
- MET: `2026-05-01 — Phase 5c §1 AC pass MET — mean_mae=<X> rad (≤0.30), kr_en=<Y> rad (≤0.60), greedy+sample both PASS. LocalBackend ready for §2 default-backend cutover.`
- MISSED: `2026-05-01 — Phase 5c §1 AC pass MISSED — mean_mae=<X> rad (>0.30); cause=<S-label>; follow-up: phase5c-s1-missed-<label>.md.`

**Acceptance**:
- `git log -1 --oneline`이 새 커밋을 보임.
- Roadmap Changelog의 마지막 항목이 본 측정.
- 새 커밋에 `eval/results_phase5c.json`이 포함.

### TODO-5 — 세션-단절 재개 보장 (병렬 작업, 모든 단계와 동시)

**상태 anchor 4종**:
1. **Git** — 단계마다 커밋 (TODO-4가 게이트). 어떤 단계까지 진행됐는지 `git log` 한 줄로 알 수 있어야 함.
2. **JSON ground truth** — `eval/results_phase5c.json`. 존재 여부 + `ac_status` 키만 봐도 단계 구분.
3. **Plan 자체** — 본 파일 `.omc/plans/phase5c-s1-ac-pass.md`이 있고, Changelog 라인이 빈 상태면 "TODO-2 미완료".
4. **`/tmp/phase5c-s1-*.log`** — 콘솔 로그 백업 (휘발성, ramdisk; 단지 진행 중 중단 디버그용).

**재개 알고리즘** (세션 시작 시 OMC `cwm:planwithme` 또는 본인이 자가 점검):
```
1. ps -p 224487 → still running?
   - YES: 학습 중. 30분 대기 후 재확인.
   - NO: TODO-1로 진입.

2. test -s eval/results_phase5c.json?
   - NO: TODO-2 미완 → TODO-1부터.
   - YES: jq -r '.ac_status' eval/results_phase5c.json
     - "MET" → TODO-3a 진행 (greedy 끝남, sample/judge 단계).
     - "MISSED" → TODO-3b 진행 (분류).
     - "DEFERRED" → adapter_path 미지정 — TODO-1 재실행.

3. 마지막 git log가 "Phase 5c §1" 포함?
   - YES, MET → §2 cutover plan 작성.
   - YES, MISSED → 후속 plan 확인.
   - NO → TODO-4 미완 → TODO-4부터.
```

**Acceptance**:
- 세션 단절 후 재시작했을 때, 위 3-단계 알고리즘이 결정론적으로 어느 TODO에 있는지 식별.
- 본 plan이 `.omc/plans/`에 commit되어 있어 새 세션이 즉시 읽을 수 있음.

## Risks & Mitigations

| | Risk | Likelihood | Mitigation |
|---|---|---|---|
| R1 | 학습이 OOM 또는 NaN으로 죽어 `final_epoch3`가 없음 | LOW | step100 fallback (Option D); ps + ls 둘 다 점검 |
| R2 | LocalBackend 첫 호출이 모델 다운로드를 트리거하여 5~10분 추가 | MEDIUM | Qwen 1.5B는 이미 캐시될 가능성; 미캐시여도 *완료까지* 30분 이내 |
| R3 | safetensors가 손상 (학습 도중 SIGKILL) | LOW | `transformers.AutoModel.from_pretrained` 로드 자체가 실패 → exit code ≠ 0; step100로 즉시 폴백 |
| R4 | 31 OOD 중 일부 prompt에서 `do_sample=False` greedy가 무한 반복 | MEDIUM | `--max-new-tokens 512` 상한이 자르므로 deadlock 없음. 단 출력이 잘려 SchemaValidationError → `status="error"`로 기록 |
| R5 | kr_en 슬라이스가 80건 학습 데이터에도 불구하고 sub-AC fail | HIGH (5b ADR R7) | S-A 시나리오 → kr_en oversample (epoch 5, kr_en만 3x weight) |
| R6 | 학습 진행 중 GPU 점유로 inference가 OOM | MEDIUM | 학습 종료 *후* 실행 (TODO-1 게이트가 PID 확인) |
| R7 | `eval/results_phase5a.json` (frozen ref)가 schema가 깨져 `ref_by_id`가 비어 결과가 NaN | LOW | TODO-2 acceptance (`n_skipped == 0`)가 자동 catch |
| R8 | LLM-judge 호출이 rate-limit 또는 키 만료 | MEDIUM | judge는 *선택*. 실패해도 az MAE만으로 AC 판정 |
| R9 | sample 디코딩 결과가 greedy와 크게 달라 PASS/FAIL 모순 | MEDIUM | 두 결과 모두 보존 → §2 cutover 전에 정책 결정 (open question) |
| R10 | 세션이 TODO-2 도중 끊김 — runner는 멱등하지 않음 | LOW | `eval/results_phase5c.json`이 부분 작성된 상태가 아님 (write at end). 단, 안전상 단계 끝나면 즉시 commit |

## Test Criteria

**Phase 5c §1 PASS 조건 (모두 충족 시 §1 종료)**:
1. `eval/results_phase5c.json` 존재 + `ac_status == "MET"` (greedy at minimum).
2. `mean_mae ≤ 0.30 rad`.
3. `kr_en_mean_mae` is null (n=0) 또는 `≤ 0.60 rad`.
4. `n_skipped == 0`, generate `status="ok"` for all 31 OOD.
5. `pytest -m 'not live' -q` 그대로 283 passed (regression 없음).
6. Greedy + sample 두 set 모두 commit.

**Phase 5c §1 MISSED 시 종료 기준 (다음 phase로 위임)**:
1. `eval/results_phase5c.json` 존재 + `ac_status == "MISSED"`.
2. 시나리오 라벨 (S-A~S-E) 분류 완료.
3. 후속 plan stub `.omc/plans/phase5c-s1-missed-<label>.md` 생성.
4. Roadmap Changelog에 MISSED 항목 추가.

**테스트 회귀 점검** (TODO-2 직후, optional but recommended):
```bash
/home/seung/miniforge3/bin/python3 -m pytest -m 'not live' -q 2>&1 | tail -3
# 기대: 283 passed
```

## ADR — Phase 5c §1 결정 기록

- **Decision**: Greedy 우선 → 샘플링 보강 → 선택적 llm-judge의 3-stage pass.
- **Drivers**: D1 (빠른 분기 신호), D2 (비용 영 또는 최소), D3 (재현성).
- **Alternatives considered**:
  - 샘플링 단독 (B) → 결정론 baseline 부재로 재현성/회귀 분석 불가, invalidate.
  - 동시 llm-judge (C) → AC MISSED 시 sunk cost, invalidate.
  - step100 우선 (D) → fallback 전용으로 강등, R3 mitigation으로 보존.
- **Why chosen**: 3-stage는 `(greedy result, sample result)` 두 시그널을 항상 확보하므로 §2 cutover 정책 결정 시 충분한 입력. 비용은 az MAE 만큼은 무료, judge는 AC PASS 후에만 가산.
- **Consequences**:
  - Wall ≈ 12~20분 (greedy + sample), judge 추가 시 +3~5분.
  - 결과 파일 4종 (`results_phase5c{,.greedy,.sample,.step100}.json`) — gitignore 검토 필요.
  - sample vs greedy 결과 분기 시 §2 디코딩 정책 open question으로 남음.
- **Follow-ups**:
  - §2 LocalBackend default-backend cutover plan (MET 시).
  - kr_en oversample retrain plan (S-A 시).
  - 샘플링 vs greedy 정책 결정 (cutover 전).

## Open Questions

본 플랜의 미해결 항목 — 측정 결과 확정 후 답이 나옴:
1. AC MET이지만 sample/greedy 결과가 다를 때 LocalBackend 기본 디코딩은 무엇인가? (TODO-3a 산출물에 의존)
2. llm-judge를 §1 게이트로 넣을지 §2로 미룰지? (예산 승인 미확정 — Phase 5b ADR open question 1과 동일)
3. `eval/results_phase5c*.json`을 commit할 것인가 gitignore할 것인가? (현재 `results_phase5a*.json`은 commit, `results_phase5a_llm.json`은 gitignore — 정책 일관성 확인 필요)

위 항목들은 `.omc/plans/open-questions.md`로 함께 append 예정.
