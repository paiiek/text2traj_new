# claude_text2traj v2 — 냉정한 진척 평가서 (2026-05-09)

**작성**: 본 세션 (run10 SFT 진행 중 시점, GPU1 step ~300/585).
**스코프**: v2 plan §4 AC 4종 기준으로 "지금 얼마나 왔는지" + 예상 종착점.
**톤**: 평가자 모드 — 좋은 소식과 나쁜 소식 모두 라벨링.

---

## 0. 한 줄 결론

> **궁극 목표 대비 ≈ 35–40 % 진척.** 인프라(Phase 0/0.5/1/2/3/4a)와 진단(Phase 4 §1–§5)은 거의 모두 끝났지만, **gating AC-1(모델 품질)은 아직도 열리지 않았고, 데이터 사이드 lever는 사실상 소진 단계**다. AC-2/3/4(API, UI, 회귀)는 코드는 있으나 AC-1 gate에 막혀 release/closure가 한 발자국도 못 나갔다.

---

## 1. 사용자가 원래 원했던 것 (v2 plan §4)

| AC | 정의 | 측정 | 상태 |
|---|---|---|:---:|
| **AC-1a** | rule_pass ≥ 0.80 (n=31 OOD, greedy) | `eval/run_phase6.py` | ❌ FAIL (best=0.774) |
| **AC-1b** | llm_judge.lower_95_ci ≥ 6.5 | `eval/llm_judge.py` | ❌ FAIL (best=5.472) |
| **AC-1c** | kr_en_pass ≥ 4/6 | rule judge | △ MARGINAL (best=5/6 lenient, 3/6 strict) |
| **AC-1' (재정의)** | rule_pass ≥ 24/28 ∧ Wilson lo ≥ 0.65 (n=28 진짜 held-out) | r10에서 도입 | ❌ FAIL (전 어댑터 16/28=0.571) |
| **AC-2** | warm first-request ≤ 30 s, 400 on validation | `tests/test_api.py` + curl | ◐ 코드 있음, smoke 미실행 |
| **AC-3** | UI 접근 가능 | `static/index.html` | ❌ 파일 없음 |
| **AC-4** | `pytest -m 'not live'` 그린 | CI | ✅ 288/0 (회귀 없음) |

---

## 2. 객관 메트릭 — 7개 SFT 어댑터 누적 결과

| run | data | 31-prompt rule_pass | LLM lci | kr_en | R1' (n=28) | Wilson lo | AC-1 | AC-1' |
|---|---|---:|---:|:---:|---:|---:|:---:|:---:|
| run5 (v1 baseline) | 795 | 0.724 | — | — | — | — | ❌ | — |
| run6 (Phase 3.5 lenient) | 1488 | **0.774** | **5.472** | 5/6 | 16/28 = 0.571 | 0.391 | ❌ | ❌ |
| run7-A (v4 strict) | 1008 | 0.742 | 4.484 | 3/6 | 16/28 = 0.571 | 0.391 | ❌ | ❌ |
| run7-D (v5 +manual) | 1098 | 0.742 | 4.413 | 3/6 | 16/28 = 0.571 | 0.391 | ❌ | ❌ |
| run9 (v6 +multi_kf) | 1250 | TBD | — | 3/4(R1') | **20/28 = 0.700** | 0.480 | ? | ❌ |
| **run10 (v7 cap=0+no carve)** | 1561 | TBD | — | TBD | **TBD ← 지금 학습 중** | TBD | ? | ? |

**가장 중요한 발견 (r10)**:
- run9가 R1' 0.700으로 **+15 pp** 점프 (역대 최고)
- 하지만 7-prompt prompt-level recovery gate는 여전히 2/7 FAIL (≥3 필요)
- 5개 영구 fail 중 3개(meta-05/06/kren-01)는 `kf_count=1` 단일 키프레임 collapse가 모든 어댑터에서 동일

---

## 3. Phase별 완료 현황 (체크박스)

| Phase | 타이틀 | 상태 | 근거 |
|---|---|:---:|---|
| **0** | v1 closure + GPU probe | ✅ DONE | `docs/v2_phase0_gpu_probe.md` (7B OOM 확인) |
| **0.5** | mid-train tripwire | ✅ DONE | run6 mid-check passed |
| **1** | 데이터 합성 v3 | ◐ PARTIAL | 1488 records (목표 3000+ 미달, 사용자 승인 진행) |
| **2** | run6 SFT (3B + v3) | ✅ DONE | `train/adapters/run6/final_epoch3` |
| **3** | AC-1 측정 | ✅ DONE | `eval/results_phase6_run6.json` rule=0.645 (MISS) |
| **3.5** | decoding/repair sweep | ✅ DONE | rule=0.645→0.774 (still MISS, off by 6.5pp) |
| **4 §1** | 데이터 위생 (오염 발견) | ✅ DONE | 25/31 OOD가 학습 시드와 중복 발견 |
| **4 §4** | run7-A/D | ✅ DONE | 둘 다 AC-1 MISS |
| **4 §5 step1** | judge audit + R1' draft | ✅ DONE | judge 0 defects, R1' n=28 정의 |
| **4 §5 step4** | R1' eval (E3) | ✅ DONE | **AC-1' MISS, 17pp 오염 갭 확인** |
| **4 §5 r11 Step1** | run9 (v6 multi-kf) | ✅ DONE | 7-gate 2/7 FAIL |
| **4 §5 r11 Step2** | run10 (v7 cap=0) | 🔄 RUNNING | step ~300/585 (51%), ETA ~10분 |
| **4a** | FastAPI scaffold | ◐ CODE ONLY | `claude_text2traj/api/server.py` 존재, 4b smoke 미실행 |
| **4b** | demo authorization | ❌ BLOCKED | AC-1 PASS 게이트로 차단 |
| **5** | Web UI demo | ❌ NOT STARTED | `api/static/` 디렉토리 없음 |
| **6** | regression sweep + 종결 | ❌ NOT STARTED | closure doc 없음 |

**완료율 (가중치 미적용)**: 11/16 phase 완료 = 68%.
**가중치 적용 (AC-1이 핵심)**: gating AC가 미달이므로 **실질 진척 ≈ 35–40 %**.

---

## 4. 정량적 격차 분석

### 4.1 AC-1 (rule_pass ≥ 0.80, 31-prompt 원래 정의)

- **현재 best**: 0.774 (run6 lenient n=1536)
- **격차**: **6 pp**
- **나쁜 소식**: 이 메트릭은 데이터 오염으로 부풀려진 점수임이 확인됨. 25/31 prompt가 학습 시드 풀에 존재.
- **즉**: 0.80에 도달해도 의미 없음. AC-1을 R1' (truly held-out)로 재정의하는 게 사실상 합의됨.

### 4.2 AC-1' (rule_pass ≥ 24/28 = 0.857, 진짜 held-out)

- **현재 best**: 20/28 = 0.700 (run9)
- **격차**: **4 prompt 더 통과해야 함** (20→24)
- **블로커**: 5개 영구 fail (poet-04, poet-05, meta-05, meta-06, kren-01)
- **데이터 lever 결과**:
  - run6→run7-A→run7-D: 0% 변화 (16/28 동일)
  - run7-D→run9 (+multi_kf 152): **+4 prompt 회복** (10/20→14/20 on R1exp)
  - run9→run10 (+v7 joint lever): **TBD, 본 세션에서 결판**
- **Wilson lo 격차**: 0.480 → 0.65 = **+17 pp** (n=28에서는 통계적으로 큰 격차)

### 4.3 AC-2 (HTTP API ≤30s)

- **상태**: 코드 존재 (`api/server.py`), `tests/test_api.py` 있음 (stub backend)
- **미실행**: 실제 run* 어댑터로 warm latency 측정 (Phase 4b transcript 없음)
- **차단 사유**: 디자인상 demo authorization은 AC-1 PASS 후

### 4.4 AC-3 (Web UI)

- **상태**: 미시작. `claude_text2traj/api/static/` 디렉토리 없음
- **예상 작업량**: 4h (plan §6 Phase 5)

### 4.5 AC-4 (회귀)

- **상태**: ✅ 통과 유지 (288 passed / 1 skipped 모든 closure에서)
- **격차**: 없음

---

## 5. 자원 사용 현황

| 항목 | 사용 | 예산 | 잔여 |
|---|---:|---:|---:|
| API 비용 (합성) | ~$15 (추정) | $20 | $5 |
| GPU-시간 (SFT) | run5+6+7A+7D+9+10 = ~30 GPU-h (run10 진행 중) | (캐주얼 cap 없음) | n/a |
| 진단/실험 wall time | ~1주 | (oprig est ≤ 2주) | ~1주 |
| 코드 LOC 변화 | 5,000+ (eval/, train/, api/) | — | — |

---

## 6. 위험 평가 (냉정)

### 🔴 CRITICAL

1. **데이터 lever의 falsification이 임박**.
   - r10 closure에서 critic이 "data-side levers exhausted"를 *premature*로 거절했음. 본 세션의 run10이 그 falsification 실험.
   - run10이 7-gate 2/7 이하면 → 데이터 사이드는 진짜 끝남 → AC-1' 도달은 데이터로 불가능 입증
   - run10이 3/7+면 → 한 번 더 살아남지만 여전히 0.857 게이트는 멀음 (현재 0.700 → 최소 +0.157 필요)
2. **단일 키프레임 collapse는 prior**.
   - meta-05/06/kren-01에서 4개 어댑터 연속 `kf_count=1` 출력
   - 이는 SFT capacity로 학습된 *prior*임. 추가 데이터로 흔들림 없음
   - 해결 경로: (a) DPO/RLHF로 preference 신호 주입, (b) backbone 교체 (3B → ?), (c) decoding 인터벤션 (constrained decoding)

### 🟡 MODERATE

3. **R1' self-evaluation bias**.
   - R1 expansion 20개를 본인이 직접 작성 → 평가자가 작성자
   - r11 Step 5 (third-party blind n=10) 미실행. 도입 시 ceiling이 더 떨어질 수 있음
4. **API 비용은 끝났을 수도**.
   - r6에서 "edge synth fail-rate 76%"가 API credit exhaustion임이 확인됨
   - 추가 합성이 필요하면 충전 필요

### 🟢 LOW

5. **회귀 안전**: 288 tests 모두 그린 유지 — 개발 안전망 견고
6. **인프라 견고**: dedup_train_data.py(6×), run7_launch_single.sh(5×), eval pipeline 모두 재현 가능

---

## 7. 종착점 시나리오 (확률 추정)

| 시나리오 | 확률 | 달성 시점 | v2 closure 가능? |
|---|---:|---|:---:|
| **A**: run10이 7-gate 통과 (≥3) AND R1' ≥ 0.80 | < 5 % | 본 세션 | ✅ AC-1' 가능 |
| **B**: run10이 7-gate 통과 but R1' < 0.80 | ~ 15 % | 본 세션 | ❌ 데이터 추가 iter (+1 GPU-day) |
| **C**: run10 7-gate FAIL, R1' < 0.75 (가장 가능성 높음) | **~ 65 %** | 본 세션 | ❌ DPO/backbone change ADR 필요 |
| **D**: run10 SFT 자체 실패 (OOM/divergence) | ~ 5 % | 본 세션 | 재시도 |
| **E**: AC-1을 0.80→0.65로 완화 + ship demo (사용자 결정) | ~ 10 % | 1일 | ✅ relaxed AC로 v2 종결 |

**기댓값**: 가장 가능성 높은 시나리오는 C — **데이터 사이드 종결 + 새로운 ADR(DPO 또는 backbone)을 v2.1 또는 v3로 분리하고, 현재 어댑터(run9 또는 run10)로 demo 단계(Phase 4b/5/6)를 진행**해서 "AC-1 미달이지만 진단/인프라 closure"라는 형태의 **partial v2 closure**가 가장 현실적.

---

## 8. 권장 다음 액션 (Top 3)

### 🥇 1순위 (본 세션 내)
- run10 종료 대기 → R1' eval → 7-gate 산출 (자동 진행 중)
- closure doc §1.2/§1.3/§2/§3/§3.1/§4 채움 + r12 final 엔트리

### 🥈 2순위 (run10 결과 받은 직후)
- **결정 안건**: run10 결과에 따라 다음 중 사용자 선택 필요:
  - **Option α**: run9(현재 best) 어댑터로 Phase 4b/5/6 진행해서 v2 partial closure (AC-1 MISS 인정 + demo + 회귀 + 폐막 doc)
  - **Option β**: v3 backbone ADR 작성 (Phi-3-mini, Llama-3.2-3B, multi-GPU 7B 재탐색)
  - **Option γ**: DPO 인프라 ADR 작성 (alt-output 생성 + pair construction + DPO training)
- **추천**: Option α + Option β를 병렬 트랙으로. Option γ는 v2.1로 유보 (인프라 부재가 가장 큼).

### 🥉 3순위 (장기, 1주+)
- third-party blind R1 n=10 evaluation (r11 Step 5) — self-eval bias 봉쇄

---

## 9. 사용자 입장에서 본 ROI

| 투입 | 가치 |
|---|---|
| 4-주 작업, 6 어댑터 학습, 30+ GPU-h, $15 API | 데이터 오염 발견 (만약 발견 안 했으면 0.774→ship → 사용자 데모에서 30 % 실패 노출) |
| 5,000+ LOC | 견고한 평가 파이프라인, R1' (진짜 held-out 28), 합성/dedup 도구 |
| 4번의 RALPLAN consensus loop | 잘못된 옵션 3개 (97 prefs 환상, 7B 재진입, "data exhausted" premature) 사전 차단 |

**브루털한 사실**: 원래 v2의 "demo + AC-1 PASS" 목표는 **3B+SFT only**로는 도달 불가능에 가까움이 강하게 시사됨. 그러나 *"왜 안 되는지"는 정확히 알게 됐다* — 이게 본 4주 작업의 진짜 산출물.

---

## 10. 메모리 업데이트 권장

- ✅ AC-1을 R1' (n=28)로 재정의 — 이미 r10 closure에 기록됨
- ✅ 데이터 오염은 향후 v3에서 절대 반복 금지 — `MEMORY.md`에 추가 권장
- ◐ 3B SFT 천장 = ~0.70 R1' — 재학습 시도 시 회상

---

**작성자 메타**: 본 보고서는 v2 plan §1–§12, closure docs (run7-D / r1prime / run9 / run10 prep), 그리고 본 세션 메트릭 스냅샷을 종합. 모든 수치는 인용된 evidence file에서 직접 retrieved.
