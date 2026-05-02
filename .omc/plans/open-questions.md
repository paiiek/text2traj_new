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
