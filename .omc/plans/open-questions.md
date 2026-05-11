# Open Questions

> Cross-plan tracker for unresolved decisions. Append-only.

## Phase 5c §1 — AC Pass — 2026-05-01
- [ ] AC MET이지만 sample/greedy 결과가 다를 때 LocalBackend 기본 디코딩은 무엇인가? — Phase 5c §2 cutover 정책 결정 입력
- [ ] llm-judge를 §1 게이트로 포함할 것인가, §2로 미룰 것인가? — API 예산 승인 미확정 (Phase 5b ADR Open Q1과 동일)
- [ ] `eval/results_phase5c*.json` 4종 파일을 commit할 것인가 gitignore할 것인가? — `results_phase5a.json`은 commit, `results_phase5a_llm.json`은 gitignore — 정책 일관성 확인 필요
- [ ] AC MISSED → kr_en oversample 시 학습 epoch 추가량은? — 시나리오 S-A 발동 시에만 답해야 함

## Phase 5c §2 — Next Steps After §1 MISSED — 2026-05-01
- [ ] 옵션 A 신규 judge AC MET 시, sample/greedy 둘 다 PASS 필수인가, 한쪽이면 충분한가? — Step 2 결과 후 답
- [ ] LLM judge $0.16 호출에 대한 사용자 명시 승인 필요? — auto mode이지만 외부 API 비용 발생, 별도 확인 권장
- [ ] run3 over-fitted adapter 보존(8.7 MB) vs 삭제? — over-fitting 사례 연구용으로 보존 권장이나 사용자 결정 필요
- [ ] 옵션 B (Qwen 7B QLoRA)는 RTX 2080 Ti 11.5 GB에서 실제로 학습 가능한가? — Step 3b 발동 전 GPU 메모리 측정 선행 필요

## Phase 5c §2 — Plan Revision r2 (Option C 직행) — 2026-05-01
- [ ] 합성 quality filter ≥7.0 카테고리별 차등 (edge/poetic은 mean_score 낮음 ~4.8/5.0) — Step 2 dry-run 100건 후 카테고리별 fine-tune 권장. 일률 7.0 vs 차등 정책 결정 필요
- [ ] 합성 비용 $20 cap 도달 시 부분 결과(2000 records)로 Step 3 진행 vs 추가 라운드 대기 — 사용자 명시 승인 권장 (auto mode이지만 외부 API 비용)
- [ ] run4 sample vs greedy 디코딩 — Step 4 AC가 둘 다 PASS 필요한가, 한쪽이면 충분한가? (§1 open Q 이전)
- [ ] Step 5 (7B QLoRA) RTX 2080 Ti 11.5 GB 사전 메모리 검증 — Step 4 MISS 분기 전 1회 dry-run 필요
- [ ] 카테고리 목표 분포 (kr_en 600 / long 600 / poetic 500 / edge 400 / metaphor 700) 가 OOD 19/19/19/16/26% 비율과 정합인지 학습 효과 시뮬레이션 필요 — Step 2 ADR 작성 시 재확인

## v2 — RALPLAN-DR plan (Option A: data scale + run6 + FastAPI + UI) — 2026-05-02
- [ ] Q1 — Per-category quality filter values (flat 7.0 vs edge/poetic 6.5) — decide via Phase 1 100-record dry-run kept-ratio. *Why it matters*: starvation in low-mean categories re-creates v1 imbalance.
- [ ] Q2 — Synthesis $20 cap behaviour on overrun (ship ≥2500 partial vs pause for top-up) — auto-mode default vs research-budget hygiene.
- [ ] Q3 — Decoding policy for AC-1 verdict (greedy-only PASS vs greedy + sample both required) — determines whether sample variance is a v2 gate or v2.x concern.
- [ ] Q4 — API auth / host binding (confirm 127.0.0.1 only, no token, no CORS) — even unintentional LAN exposure of LLM endpoint is a footgun.
- [ ] Q5 — UI rendering depth (JSON-only vs add SVG polar sketch in Phase 5) — adds ~2 h; demo credibility benefit non-zero but not gating.

## v2 Phase 4 §5 r11 Step 2 — run10 closure (E1 falsification, AC-1' MISS) — 2026-05-10
- [ ] kr_en aggregate held at 3/4 across run9→run10 despite +22 records on `ood-kren-01` lateral seed (no_carveout half of joint policy) — is the failing kr_en case (kren-01) **never** recoverable by data alone, or do we need targeted multi-kf seeds for kren-01 specifically? AC-Plan-7 structural trigger; resolve before Step 3 if model-side track also fails on kren-01.
- [ ] Two non-gate prompts regressed (poet-03 10→3, meta-04 6→2) — was this purely from v6→v7 corpus expansion noise (+311 records) or from the cap=0 expansion specifically biasing the metaphor/poetic distribution? Bisect knob attribution requires Option B (10a/10b split, ~10h) — re-enter only if Step 3 model-side track also fails to recover poet-03/meta-04.
- [ ] Step-50 train/loss = 3.2254 (off [1.30, 2.50] band, +0.72 above ceiling) — is the heuristic band itself stale (run6/7/9 sample is small), or does v7's larger corpus inherently shift the early-step loss curve? If band is stale, drop the diagnostic in future closures; if real signal, add a §1.2 sub-check on every SFT closure.
- [ ] LoRA capacity hypothesis (r=8 → r=32) is the named Step 3 first experiment per closure §3.1 (c) — pre-decide whether falsification on this single knob is enough to surface v3 backbone ADR, or whether we should also try lr schedule / longer warmup before backbone change.

## v2.1 C8 — Decoding Sweep on run9 — 2026-05-11
- [ ] Should the orchestrator parallelize across both idle GPUs (0 + 1) to cut wall ~36 min → ~18 min? — Adds ~50 LOC + shared-disk-write contention surface; default is sequential GPU0 per ADR R5. Architect/Critic decision.
- [ ] If C8 PASSes, should `claude_text2traj/api/server.py` LocalBackend default be auto-updated to winning (T,P,R) in the same commit? — Plan recommends NO; separate follow-up ralplan to preserve warm 3.48 s SLO validation surface.
- [ ] If T=0.0/R=1.0 parity smoke fails (pass_rate ≠ 0.700 ± rounding) post-patch, do we abort the sweep or investigate-then-continue? — Plan default: abort and surface diff (drift in parity cell invalidates interpretation). User confirmation desired.
- [ ] Promote dist_std / gain_std variance from "reported" to a verdict gate alongside multi_track_ratio? — Plan default: report-only. Critic should challenge if dist/gain variance is the more sensitive signal at n=20.
- [ ] Should the 24-cell sweep grid be expanded to include `num_beams ∈ {1, 4}` as a separate axis? — Plan default: NO (beam search tests a different hypothesis; separate ralplan C8.1 if C8 PARTIALs).

## v2.1 C9 — Diversity-Weighted SFT — 2026-05-11
- [ ] What is the empirical |S| (selection-set size) on v6? — Determines actual v9 corpus size and 4× math validity. Resolved cheaply in Phase 1 audit before any GPU spend.
- [ ] Does `eval/run_r1prime_run9.sh` pass decoding flags through to `eval/run_phase6.py`, or must the executor invoke `eval/run_phase6.py` directly? — Affects Phase 6 command syntax; check during executor handoff. Not a blocker.
- [ ] If train-val gap > 0.7 mid-training, abort early or run to completion for the loss-curve diagnostic? — Plan default: run to completion (3 epochs); cheap signal, complete diagnostic more valuable than saving ~2 GPU-h. Critic to challenge.
- [ ] Should C9.1 (multi-track-axis-only ablation, opens only on C9 PASS) eval at both C8-winning + greedy or just greedy? — Defer to C9.1 ralplan when/if it opens.
- [ ] n=100 fixture composition (R1'' = 80 new held-out prompts) — what is the elicitation source (LLM-generated + human-filtered, or fresh human-authored)? — Defer to C9.0 ralplan when/if it opens (pre-registered on C9 PASS).
- [ ] On C9 PARTIAL with memorization signature (train-val gap > 0.7 + R1' multi-track outputs that repeat upsampled labels verbatim), open C9.2 (Option B augmented upsample) or jump straight to C10 (procedural synthesizer)? — Plan recommends C9.2 first (cheaper, still single-data-axis); Critic should challenge if C10 is the better information bet.
- [ ] Promote `dist_std` / `gain_std` / `el_std` of model outputs from "reported" to verdict gate alongside `multi_track_ratio`? — Plan default: report-only. Multi-track is the cleanest single attractor at n=20; dist/gain/el are diagnostic axes. Critic to challenge if multi-axis verdict is statistically more powerful.
- [ ] Should the upsample factor be re-derived after Phase 1 audit reveals empirical |S| (e.g., if |S| ≫ or ≪ expected)? — Plan default: hold at 4× per ADR §3 row C9 spec; document any deviation in closure §2.
- [ ] Validation-set composition: 10% of v6 (125 records, random subset before upsample) vs 10% of v9 (post-upsample, ~300 records) — what is the right held-out for memorization diagnostic? — Plan default: 10% of v6 pre-upsample (so val never overlaps the upsampled cohort); Critic to confirm.
