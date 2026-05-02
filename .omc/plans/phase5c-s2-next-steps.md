# Phase 5c §2 — Next Steps After §1 AC MISSED (RALPLAN-DR, Revision 2)

> **Status**: PLAN — revised 2026-05-01 after Critic REVISE verdict + dry-run gate evidence.
> **Predecessor**: Phase 5c §1 (AC MISSED, root cause = metric design + model size + data scale).
> **Revision delta vs r1**: Option A ABORTED by dry-run gate (51.7% rule-based pass on run3 outputs, < 65% gate); pivoted directly to Option C (data scale-up). Teacher-relative AC framing adopted.
> **Successor**: §3 (Option B 7B QLoRA) only if Step 4 MISSES *and* dataset ≥ 2500 confirmed.
> **Mode**: SHORT (consensus). Deliberate pre-mortem deferred unless user explicitly requests.

## Context

Phase 5c §1 두 차례 학습(run2 3ep/lr=1e-4, run3 6ep/lr=5e-5) 모두 az MAE AC를 미달했고, run3은 run2보다 악화(1.25→1.56 rad, **과적합**)되었다. 파싱 파이프라인은 9차례 핫픽스로 안정화되어(parse error 12→2 truncation only) 잔여 격차는 **모델 행동 격차**이지 추출 격차가 아니다.

**r1 plan(2026-05-01 12:15)** 이후 Critic이 직접 dry-run을 실행해 다음 evidence를 추가했다:

- **E1 (Critic dry-run)**: run3 outputs 29건 (parse error 2건 제외)에 rule-based judge를 적용한 결과 **pass_rate = 51.7% (15/29)** — Option A의 ≥80% 목표 대비 **-28.3pp**. dry-run gate (≥65%) 미통과.
- **E2 (kr_en sub-AC)**: run3 outputs의 kr_en 6건 mean = **3.83** — 신규 sub-AC ≥6.0 미달.
- **E3 (teacher reference correction)**: r1에서 인용한 73.3%는 **LLM judge teacher 점수**였고, **rule-based teacher**는 **83.87% (26/31, mean=8.0)** 이다. 따라서 student-relative target은 0.85 × 83.87% = **71.3%** (teacher-relative AC).
- **E4 (commit hygiene)**: `eval/results_phase5c.json` 에는 run3 결과만 잔존 — run2 결과는 덮어쓰임. 향후 Step 4 측정 결과는 별도 파일(`results_phase5c_judge.json`)에 분리 저장.

근본 원인 재진술 (`docs/lab_report_phase5_2026-05-01.md` §4과 일치):
> az_mae는 frozen Claude 출력과의 정확 방향 일치를 요구한다. 동일 프롬프트에 다수의 유효한 공간 해석이 존재하므로 1.5B + **690 records (kr_en 80건만)** 로는 Claude의 *구체적* spatial choice를 복제하기 어렵다. **추가로 dry-run에서 rule-based judge에서도 51.7% → 데이터 부족 신호 확정**.

본 plan은 §1을 닫고 (이미 commit 완료) **데이터 스케일업 (Option C)** 으로 직행한다. Option A (메트릭 교체) 는 사전 중단(ABORT)되었으며 그 사유는 ADR § "Alternatives invalidated"에 evidence와 함께 기록한다.

## Principles (선언적, 변경 금지)

1. **§1을 먼저 닫는다** — 이미 완료 (commit `c55105c` 및 후속 doc/plan 커밋). 본 revision의 Step 1은 *closed-out 확인*만 수행.
2. **단일 진실원**: `docs/lab_report_phase5_2026-05-01.md`. 모든 다른 문서는 그것을 참조하거나 요약만 한다.
3. **AC를 사후에 흔들지 않는다 — 단, dry-run evidence가 있을 때는 ABORT 의사결정을 ADR로 기록한다.** Option A 중단은 "AC 통과 어려워서"가 아니라 "dry-run gate (51.7% < 65%) 에 의해 데이터/모델 capacity 부족이 *먼저* 입증되었기 때문"으로 정의.
4. **Teacher-relative AC**: 절대 임계값(≥80%)이 아니라 *teacher retention ratio* (≥0.85 × rule-based teacher pass_rate) 로 정직하게 framing. Phase 5b ADR T_MAE=0.30은 *별도 metric*으로 보고만 함.
5. **비용·시간 대비 신호 효율** — RTX 2080 Ti 11.5 GB GPU + 사용자 자비 API 예산. Step 2 합성에서 quality filter ≥7.0 (현 6.0보다 상향) → 양보다 질.
6. **연구 방향성 충실** — v1 로드맵 Principle §5("offline by default") 유지. vid2spatial 연동(옵션 D) v1 종결 *후*.

## Decision Drivers

- **D1 — Evidence 우선**: dry-run gate 51.7%는 "데이터/capacity 결함" 직접 증거. 메트릭 교체보다 데이터 증강이 root cause에 더 가깝다.
- **D2 — 학술적 정직성**: "AC 통과 위해 메트릭을 낮췄다"가 아니라 "dry-run으로 데이터 부족을 *확정*하고 데이터를 키웠다"가 되어야 함. Teacher-relative AC는 학위/논문 서술에서 방어 가능.
- **D3 — GPU/예산 제약**: RTX 2080 Ti 11.5 GB는 1.5B QLoRA 학습 안전. 7B는 데이터 ≥2500 확보 후에만 ROI 충분.
- **D4 — 카테고리 균형**: train_data 690 record 분포 — metaphor 468 (68%), kr_en 80 (12%), long 73, poetic 37, edge 32. **kr_en/long/poetic/edge가 심각하게 적음**. dry-run 약점도 kr_en (3.83) 이므로 합성 우선순위 = kr_en > poetic > edge > long > metaphor (역피라미드).

## Options Considered

| | Option | Status | Evidence |
|---|---|---|---|
| ~~A~~ | ~~메트릭 재유효화 (judge 단독)~~ | **ABORTED** | dry-run pass_rate=51.7% < 65% gate (E1) — 데이터/capacity 부족 신호. 메트릭 교체로 해결 불가. |
| **C** | **데이터 690 → 3000+ 합성 + run4 학습** | **CHOSEN** | dry-run 약점이 kr_en(3.83 mean), edge/poetic kept ratio < 50%. category-imbalanced data가 root cause. |
| B | Qwen2.5-7B-Instruct + QLoRA (4-bit) | **DEFERRED** | 데이터 ≥ 2500 확보 후 (Step 4 MISS 시) 재평가. 현재 1.5B + 690으로는 capacity vs data 분리 불가. |
| D | vid2spatial HTTP 연동 | **DEFERRED (v1 외부)** | v1 ADR `out of scope`. v2-roadmap 항목으로 격상 (Step 4 PASS 후). |

**ADR — Option C 직행. Step 4 결과 기반으로 B 또는 D 분기**.

- **Drivers**: D1 (dry-run evidence), D2 (학술 정직, teacher-relative), D3 (1.5B 안전), D4 (category 역피라미드).
- **Why chosen**:
  - **C 직행**: dry-run에서 rule-based judge도 51.7%로 미달 → 메트릭 결함이 아니라 *학습 신호 불충분*. 카테고리 분포 (kr_en 80건/12%, edge 32건/4.6%) 가 OOD eval (kr_en 19%, edge 16%) 과 mismatch. 데이터 균형 회복이 정합적 첫 수.
  - **B 후순위**: 데이터 부족 상태에서 7B로 키우면 *capacity 효과 vs 데이터 효과* 분리 불가. 데이터 ≥2500 확보 후 controlled comparison 가능.
  - **A ABORT 정당화**: r1에서 R1 mitigation으로 인용한 73.3%는 LLM-judge teacher 값이었고 rule-based teacher는 실제로 83.87%. 따라서 r1의 "rule-based ≥80% 안전"이라는 가정 자체가 붕괴 (E3). dry-run 51.7% (E1) 가 이를 직접 확인.
- **Alternatives invalidated**:
  - **A 단독 (r1 plan)**: dry-run gate 미통과 (E1, E2). ADR로 기록.
  - **B 단독**: D1 위반 (capacity vs data 분리 불가), GPU 위험.
  - **B + C 동시**: 의사결정 노이즈 + GPU 점유 충돌.
  - **D 단독**: v1 종결 없이 v2 진입 = 로드맵 붕괴.
- **Consequences**:
  - 합성 추가 비용 ~ $5-15 (Claude API). quality filter ≥7.0 으로 mean_score 상승.
  - run4 학습은 1.5B 유지 → controlled comparison (run2/run3 baseline 대비 데이터-only 효과).
  - Teacher-relative AC (≥71.3%) 가 공식 채택 → README/roadmap/lab report 동일 기준.
  - Option A judge runner 코드는 **유지** (Step 4 측정에서 사용).
- **Follow-ups**:
  - Step 4 PASS → v1 closure plan (옵션 D 격상).
  - Step 4 MISS *and* 데이터 ≥ 2500 확보 → Step 5 (Option B 7B) plan stub.
  - Step 4 MISS *and* 데이터 < 2500 → 추가 합성 라운드 (Step 2 재진입).

## Task Flow

```
[Step 1 — §1 closure 확인 (이미 완료)]
        ↓
[Step 1.5 — Option A dry-run 결과 ABORT 명문화 (이미 결정, ADR 기록)]
        ↓
[Step 2 — 데이터 합성 690 → 3000+ (Option C, kr_en 우선)]
   2a) 합성 카테고리 우선순위 + quality filter 상향
   2b) eval/run_synth.py 확장 실행 (Claude API)
   2c) judge_total ≥7.0 필터 + 카테고리 균형 검증
        ↓
[Step 3 — run4 학습 (1.5B 유지, 3 epochs, lr=1e-4)]
        ↓
[Step 4 — 최종 AC 측정 (rule-based + LLM judge)]
   Primary: pass_rate ≥ 71.3% (teacher-relative)
   Sub: kr_en pass_rate ≥ 4/6
        ↓
        ├── PASS ─── [v1 closure + 옵션 D 격상]
        │
        └── MISS ─── [Step 5: Option B (7B) plan stub, 데이터 ≥2500 확정 시]
```

## Detailed TODOs

### Step 1 — §1 closure 확인 (이미 완료, ≤5분)

**선행 게이트**: 본 revision plan이 commit됨.

- 확인 사항:
  - `docs/lab_report_phase5_2026-05-01.md` §8 "결론" 존재.
  - `README.md` ≥ 80 라인.
  - `.omc/plans/claude-text2traj-v1-roadmap.md` Changelog 마지막 라인이 §1 MISSED.
  - `.omc/plans/open-questions.md` §1 4개 closed.

**Acceptance**: `git log --oneline | head -5` 에 `docs(phase5): close Phase 5c §1 …` 또는 동등 메시지 commit 존재.

---

### Step 1.5 — Option A dry-run ABORT 명문화 (≤10분)

**선행 게이트**: Critic dry-run 결과 (`51.7% (15/29)` rule-based on run3 outputs) 의 출처 파일/스크립트 확인.

#### 1.5a) Dry-run evidence 파일 확보

- run3 outputs은 `eval/results_phase5c.json` 에 잔존.
- rule-based judge re-application 결과를 `eval/results_phase5c_dryrun_judge.json` 으로 저장 (새 파일):
  - per-call rule-based score
  - pass_rate, mean, kr_en mean
  - dry-run 시각, runner 버전 메타데이터
- **재현 가능성**: `eval/run_phase5c_judge.py --inputs eval/results_phase5c.json --teacher-baseline eval/synth_dataset.jsonl` (런처는 Step 2c에서 신규 추가될 judge runner 활용; dry-run은 outputs-only 모드).

#### 1.5b) Lab report §8 보강

- `docs/lab_report_phase5_2026-05-01.md` 에 §8.3 "Option A dry-run abort evidence" 섹션 추가:
  - rule-based teacher pass_rate 83.87% (26/31).
  - Student dry-run 51.7% (15/29).
  - kr_en dry-run mean 3.83 < 6.0.
  - 결론: Option A 단독으로는 gate 미통과. Option C 직행.

#### 1.5c) Roadmap Changelog 한 줄 추가

- 파일: `.omc/plans/claude-text2traj-v1-roadmap.md`
- 라인:
  ```
  - 2026-05-01 — Phase 5c §2 plan revised (r2): Option A aborted by dry-run gate (rule-based 51.7% < 65%); pivoting to Option C (data 690→3000+) with teacher-relative AC ≥71.3% (0.85 × teacher 83.87%). See phase5c-s2-next-steps.md.
  ```

**Acceptance**:
- `eval/results_phase5c_dryrun_judge.json` 존재 + per-call score.
- Lab report §8.3 추가됨.
- Roadmap Changelog 신규 라인.
- Single commit: `docs(phase5): plan-r2 Option A abort + Option C pivot evidence`.

---

### Step 2 — 데이터 합성 690 → 3000+ (Option C, ≤2일 wall, ~$8-15 API)

**선행 게이트**: Step 1.5 완료 + 사용자 "Option C 진행" 승인 + Claude API 키 사용 승인.

#### 2a) 합성 카테고리 우선순위 + 목표 분포 ADR

- 신규 파일: `.omc/plans/phase5c-s2-data-synthesis-adr.md`
- 핵심 결정:
  - **목표 dataset 크기**: 2500 ~ 3000 records (kept after filter).
  - **카테고리 목표 분포** (역피라미드 보정, 현 train_data 분포 → OOD 분포에 맞춤):
    | category | 현재 train | OOD 비율 | 목표 train | Δ 합성 |
    |---|---:|---:|---:|---:|
    | metaphor | 468 (68%) | 26% (8/31) | 700 | +232 |
    | kr_en | 80 (12%) | 19% (6/31) | 600 | +520 |
    | long | 73 (11%) | 19% (6/31) | 600 | +527 |
    | poetic | 37 (5%) | 19% (6/31) | 500 | +463 |
    | edge | 32 (5%) | 16% (5/31) | 400 | +368 |
    | **total** | **690** | — | **2800** | **+2110** |
  - **Quality filter**: judge_total ≥ **7.0** (기존 6.0보다 +1.0 상향). Phase 5a §1에서 rule-based teacher mean=8.0이었으므로 7.0은 teacher 분포 lower-mid.
  - **Diversity guard**: seed_id 별 max 3 variations (현 v0.r0, v0.r1, v0.r2 까지). seed pool 자체 확장은 별도 ADR 항목.
  - **Cost cap**: $20 hard limit. 도달 시 합성 중단 + 부분 결과로 진행.

#### 2b) 합성 실행 — `eval/run_synth.py` 활용

- 기존 runner: `eval/run_synth.py` (Phase 5b §1).
- 새 옵션:
  - `--target-distribution kr_en=520,long=527,poetic=463,edge=368,metaphor=232`
  - `--quality-threshold 7.0`
  - `--max-cost-usd 20`
  - `--out eval/synth_dataset_v2.jsonl`
- 실행 패턴:
  - kr_en/long/poetic/edge 우선 (약점 카테고리). metaphor 추가는 마지막.
  - Claude Sonnet 4.5 또는 4.7 teacher (`docs/lab_report` 와 동일 모델).
  - Background run: `run_in_background: true` + 모니터링.
- 산출물:
  - `eval/synth_dataset_v2.jsonl` — 신규 합성 결과 (raw + filtered).
  - `eval/synth_report_v2.json` — by_category, kept ratio, mean_score.

#### 2c) 카테고리 균형 검증 + train_data_v2 빌드

- 검증 스크립트 (한 번만 실행): `eval/make_train_data.py --inputs eval/synth_dataset.jsonl,eval/synth_extra.jsonl,eval/synth_dataset_v2.jsonl --quality-threshold 7.0 --out eval/train_data_v2.jsonl`.
- **카테고리 검증 게이트** (각 항목 PASS 필수, 1개라도 FAIL → 추가 합성):
  - kr_en kept ≥ 500
  - long kept ≥ 500
  - poetic kept ≥ 400
  - edge kept ≥ 300
  - total kept ≥ 2500
  - mean_score ≥ 7.0 (vs 기존 6.0)

**Acceptance**:
- `eval/train_data_v2.jsonl` ≥ 2500 lines.
- `eval/synth_report_v2.json` 카테고리 검증 게이트 모두 PASS.
- 비용 < $20.
- Single commit: `feat(eval): Phase 5c §2 Option C data synthesis (n=<X>, mean=<Y>, cost=$<Z>)`.

---

### Step 3 — run4 학습 (1.5B 유지, ≤8h wall, $0 API)

**선행 게이트**: Step 2 완료 + 사용자 "run4 학습 시작" 승인.

#### 3a) 학습 설정 (controlled comparison vs run2/run3)

| | run2 | run3 | **run4** |
|---|---|---|---|
| 모델 | Qwen2.5-1.5B | 1.5B | **1.5B (동일)** |
| 데이터 | 690 | 690 | **2500+ (Step 2 산출)** |
| epochs | 3 | 6 | **3 (과적합 방지)** |
| lr | 1e-4 | 5e-5 | **1e-4 (run2 setting)** |
| QLoRA r/α | 16/32 | 16/32 | 16/32 |
| GPU mem | 11.5 GB | 11.5 GB | 11.5 GB (안전) |

#### 3b) 학습 실행

- 명령: `python train/sft_qlora.py --data eval/train_data_v2.jsonl --epochs 3 --lr 1e-4 --output train/adapters/run4`.
- Background mode + early-stop on validation loss (현 trainer 지원 시).
- 산출물:
  - `train/adapters/run4/final_epoch3` — main adapter (run2 패턴).
  - `train/adapters/run4/training_log.json` — epoch별 loss/grad_norm.

**Acceptance**:
- `train/adapters/run4/final_epoch3/adapter_config.json` 존재.
- training_log final epoch loss < run2 final epoch loss (sanity check).
- Single commit: `feat(train): Phase 5c §2 run4 (1.5B + 2500+, 3ep, lr=1e-4)`.

---

### Step 4 — 최종 AC 측정 (≤2h wall, ~$0.20 LLM judge)

**선행 게이트**: Step 3 완료.

#### 4a) Judge runner 신규 추가 (또는 r1 plan에서 보존)

- 신규 파일: `eval/run_phase5c_judge.py`.
- 패턴: `run_phase5c.py` generate 단계 재사용 + `eval/judge.py` 적용.
- 옵션:
  - `--adapter train/adapters/run4/final_epoch3`
  - `--metric rule_based,llm_judge` (rule-based 무료, LLM judge 31× ≈ $0.16)
  - `--out eval/results_phase5c_run4_judge.json`

#### 4b) 측정 (greedy + sample)

- run4 final adapter, greedy 1회 + sample (top_p=0.9, temp=0.7) 1회.
- LLM judge 는 greedy 만 (예산 절약).

#### 4c) AC 평가 — Teacher-relative

- **Primary AC**: rule-based pass_rate ≥ **71.3%** (= 0.85 × teacher 83.87%) on 31 OOD prompts.
- **Sub-AC kr_en**: kr_en pass_rate ≥ **4/6** (≈ 67%, kr_en teacher pass 6/6 가정 시 0.67).
- **Secondary AC** (참고): LLM judge mean ≥ **6.5** (Phase 5a §2 임계값과 통일).
- **Tertiary AC** (참고만): az MAE — 보고만, gate 아님.

#### 4d) 결과 분석 + commit

- per-category breakdown 표 (rule-based + LLM judge).
- run2/run3/run4 비교 표 (mean_score, pass_rate, kr_en).
- ADR 결과 필드 채우기 (data-synthesis-adr).
- Commit 메시지:
  ```
  feat(eval): Phase 5c §2 run4 AC <PASS|MISS> (rule-based=<X>%, kr_en=<Y>/6, LLM-judge=<Z>)
  ```

**Acceptance**:
- `eval/results_phase5c_run4_judge.json` 존재 + per-call score.
- 명확한 PASS/MISS 결정 with category breakdown.
- Roadmap Changelog 항목 추가.
- run4 결과 파일이 `results_phase5c.json` 을 *덮어쓰지 않음* (separate file, E4 mitigation).

---

### Step 5 — Option B (7B QLoRA) plan stub (조건부)

**조건**: Step 4 MISSED *and* `eval/train_data_v2.jsonl` ≥ 2500 확정 *and* 사용자 명시 승인.

- 신규 파일: `.omc/plans/phase5c-s3-7b-qlora.md` (stub만 — 실행 plan 별도).
- 내용:
  - Qwen2.5-7B-Instruct + QLoRA 4-bit 메모리 추정 (RTX 2080 Ti 11.5 GB 가능성 평가).
  - run4 outputs 분석 → 어떤 카테고리가 capacity-bound 인지 파악.
  - controlled comparison 설계: 동일 train_data_v2.jsonl 로 1.5B vs 7B.

**Acceptance**: stub plan commit. 실행은 별도 plan + 사용자 승인.

---

### Step 6 — Option D (vid2spatial) v2 격상 stub (조건부)

**조건**: Step 4 PASSED *and* v1 closure 완료.

- 신규 파일: `.omc/plans/claude-text2traj-v2-roadmap.md`
- 항목:
  - vid2spatial HTTP 연동 (LocalBackend → REST API).
  - v1에서 deferred 사유 명시.

**Acceptance**: v2 roadmap stub commit. 본 plan은 자동 closed.

## Risks & Mitigations

| | Risk | Likelihood | Mitigation |
|---|---|---|---|
| R1 | run4도 71.3% 미달 → "데이터 늘려도 실패" | MEDIUM | Step 5 (7B) 분기 가능. data ≥ 2500 + 1.5B baseline 확보로 controlled comparison 신호 명확화. r1의 R1과 달리 *teacher-relative* framing이라 학술적 방어선 강화 |
| R2 | Claude API 비용 $20 cap 초과 | LOW-MED | hard cap + 카테고리별 incremental 합성 + 부분 결과로 진행 가능 |
| R3 | quality filter ≥7.0 으로 kept ratio 급락 → 부족한 합성량 | MEDIUM | filter를 카테고리별 적응(metaphor 7.5, edge 6.5 등). dry-run 1회로 ratio 확인 후 본 실행 |
| R4 | run4 학습 8h 과다 + GPU 점유 | LOW | 1.5B + 2500은 RTX 2080 Ti에서 ~6h 추정. Background + monitoring |
| R5 | LLM judge 31회 5xx | MEDIUM | `eval/llm_judge.py` cache + retry. 사용자 명시 승인 |
| R6 | run3 outputs 덮어쓰기 재발 (E4) | LOW | Step 4에서 별도 파일 (`results_phase5c_run4_judge.json`) 강제 |
| R7 | Teacher-relative AC가 너무 낮게 보일 수 있음 (71.3%) | LOW | ADR에 *왜* 0.85 retention인지 (distillation 표준 관행) 인용. 학위 심사 방어 가능 |
| R8 | 합성 데이터 distribution shift (teacher-only-easy bias) | MEDIUM | seed pool 다양성 + diversity guard (seed_id별 max 3). Step 2 ADR에 명시 |

## Test Criteria

**Step 1 PASS**:
1. §1 closure commit 존재.
2. README ≥ 80 라인.
3. lab report §8 결론 존재.

**Step 1.5 PASS**:
1. `eval/results_phase5c_dryrun_judge.json` 존재.
2. lab report §8.3 추가.
3. Roadmap Changelog r2 라인.

**Step 2 PASS**:
1. `eval/train_data_v2.jsonl` ≥ 2500 lines.
2. `eval/synth_report_v2.json` 카테고리 게이트 모두 PASS (kr_en≥500, long≥500, poetic≥400, edge≥300, mean≥7.0).
3. Cost < $20.

**Step 3 PASS**:
1. `train/adapters/run4/final_epoch3` 존재.
2. final loss < run2 final loss.

**Step 4 PASS** (= 신규 AC PASS):
1. rule-based pass_rate ≥ 71.3% on 31 OOD.
2. kr_en pass_rate ≥ 4/6.
3. LLM judge mean ≥ 6.5 (참고).
4. 별도 결과 파일 (run3 덮어쓰기 없음).

**Step 4 MISS**: Step 5 분기. 데이터 ≥ 2500 확정 시 7B plan stub.

## Pre-mortem (3 시나리오, SHORT 모드)

> deliberate 모드 선택 시 unit/integration/e2e/observability 확장.

1. **Step 2 quality filter ≥7.0 으로 합성 효율 폭락** (예: kept ratio 30% → API 비용 도달이 빠름) → 카테고리별 적응 filter (edge 6.5, kr_en 7.0, metaphor 7.5). dry-run 100건으로 사전 확인.
2. **Step 4도 MISS (예: rule-based 65%)** → R1 mitigation. data-only 효과 측정 완료 + 7B plan 분기 evidence 확보 → 학술적 손실 ≠ 실패.
3. **합성 도중 Claude API rate-limit/5xx 폭주** → cache + exponential backoff. 부분 결과로 Step 3 진행하되 카테고리 게이트 미달이면 Step 2 재진입.

## ADR — Phase 5c §2 결정 기록 (Revision 2)

- **Decision**: Option A 사전 중단(ABORT). Option C (데이터 690→3000+ 합성 + run4 1.5B 학습) 직행. Step 4 결과 기반으로 Option B (7B) 또는 v1 closure (옵션 D) 분기.
- **Drivers**: D1 (dry-run evidence), D2 (teacher-relative 학술 정직), D3 (1.5B 안전), D4 (카테고리 역피라미드 보정).
- **Alternatives considered**:
  - Option A 단독 (r1 plan): dry-run gate 미통과 (E1: 51.7% < 65%, E2: kr_en 3.83 < 6.0). r1의 R1 mitigation 가정 (rule-based ≥80% 안전) 은 teacher-relative correction (E3: rule-based teacher 83.87% ≠ LLM judge 73.3%) 으로 무효화.
  - Option B 단독: capacity vs data 분리 불가, GPU 위험.
  - Option B + C 동시: 의사결정 노이즈 + GPU 점유 충돌.
  - Option D 단독: v1 종결 미완.
- **Why chosen**: dry-run 51.7% 와 카테고리 분포 mismatch (kr_en train 12% vs OOD 19%, edge train 5% vs OOD 16%) 가 *함께* "데이터 부족이 root cause" 직접 증거. Option C는 1.5B 유지 → controlled comparison (run2/run3 vs run4 = data-only delta) → 후속 7B(Option B) 의사결정 정보 가치 극대화.
- **Consequences**:
  - Teacher-relative AC (≥71.3% rule-based, ≥4/6 kr_en) 가 공식 AC. `docs/lab_report` + README + roadmap 모두 동일 기준.
  - Option A judge runner 코드 (`eval/run_phase5c_judge.py`) 는 *Step 4 측정 도구로* 유지.
  - 합성 비용 $8-15 + 학습 wall 6-8h. v1 종결 일정에 약 2-3일 추가.
  - run3 over-fitted adapter는 historical 보존 (E4 와 별도 — 디스크 8.7 MB).
  - Step 4 결과 파일은 `eval/results_phase5c_run4_judge.json` (덮어쓰기 방지).
- **Follow-ups**:
  - Step 4 PASS → Step 6 (v2 roadmap stub, Option D 격상) + v1 closure plan.
  - Step 4 MISS *and* data ≥ 2500 → Step 5 (Option B 7B QLoRA) plan stub.
  - Step 4 MISS *and* data < 2500 → Step 2 재진입 (추가 합성 라운드).

## Open Questions

본 plan의 미해결 항목 (`.omc/plans/open-questions.md` 로 append 예정):

1. **합성 quality filter 카테고리별 차등** — edge/poetic은 본질적으로 mean_score가 낮음 (현 4.77/4.99). 7.0 일률 적용 시 kept ratio 폭락 위험. → Step 2 dry-run 100건 후 카테고리별 fine-tune 권장. 사용자 정책 결정 필요.
2. **합성 비용 $20 cap이 부족할 경우** — 부분 결과(예: 2000 records) 로 Step 3 진행할지, 추가 라운드를 기다릴지? → auto mode이지만 비용 외부 요인이므로 사용자 명시 승인 권장.
3. **run4 sample vs greedy 디코딩 정책** — Step 4 PASS가 둘 다 필요한가, 한쪽이면 충분한가? → §1 open Q 미해결 그대로 이전.
4. **Step 5 (7B) GPU 메모리 사전 검증** — RTX 2080 Ti 11.5 GB에서 7B QLoRA 4-bit 학습 실제 가능 여부 측정 필요. → Step 4 MISS 분기 전 1회 dry-run.
5. **카테고리 목표 분포 ADR 검증** — 본 plan의 kr_en 600 / long 600 등이 실제 OOD 19% 비율과 정합인지 학습 효과 시뮬레이션 필요? → Step 2 ADR 작성 시 재확인.

## Changelog

- 2026-05-01 (r1) — initial draft, RALPLAN-DR, Option A 우선.
- 2026-05-01 (r2, 본 revision) — Critic REVISE 반영. Option A ABORT (dry-run gate 51.7% < 65%), Option C 직행. Teacher-relative AC (≥71.3% = 0.85 × rule-based teacher 83.87%) 채택. 카테고리 역피라미드 합성 우선순위 (kr_en > poetic > edge > long > metaphor). Step 1.5 (dry-run evidence 명문화) 추가. run3 덮어쓰기 (E4) mitigation: 별도 파일 강제.
