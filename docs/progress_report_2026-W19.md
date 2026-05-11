# Claude-Text2Traj — Progress Report (Week 19, 2026-05-11)

**작성자**: paiiek
**기간 커버**: 2026-04 ~ 2026-05-11 (약 6주)
**대상 독자**: 시스템을 처음 보는 동료 / 외부 협업자 / 매니저

---

## 1. 한 문단 요약

이 프로젝트는 **텍스트 한 줄("a car passes from left to right")을 입력받아 3D 공간 오디오용 궤적(trajectory) JSON을 자동 생성**하는 시스템입니다. 현재 비싼 Claude API 호출에 의존하는 부분을 **로컬에서 돌아가는 작은 언어모델(Qwen2.5-3B + LoRA 어댑터)**로 대체하는 게 목표입니다. 6주간 데이터 파이프라인·훈련 인프라·평가 방법론·웹 데모(UI)·6개 어댑터 학습을 완료했고, 직접적인 공간 표현은 잘 처리하지만(70%) 추상적·은유적 표현은 구조적으로 못 풉니다(30%). 이번 주 심층 진단으로 **원인은 모델이 작아서가 아니라 학습 신호가 "안전한 기본값"으로 수렴하는 mode collapse임을 확인**, 다음 단계(decoding sweep → 다양성 가중 SFT → 절차적 합성기)가 명확해졌습니다.

---

## 2. 우리가 풀려는 문제

### 2.1 입력과 출력
- **입력 (텍스트)**: 자연어 한 문장. 예: "비가 오른쪽에서 내린다", "차가 왼쪽에서 오른쪽으로 지나간다", "외로움이 안방을 채운다"
- **출력 (JSON)**: 시간에 따라 변하는 음원 위치·움직임. 한 음원 = 한 트랙(track), 한 트랙은 여러 keyframe(시점)으로 구성:

```json
{
  "sources": [
    {
      "label": "Car",
      "keyframes": [
        {"t": 0.0,  "az": -3.14, "el": 0.0, "dist": 0.5, "gain": 0.8},
        {"t": 10.0, "az":  3.14, "el": 0.0, "dist": 0.5, "gain": 0.8}
      ]
    }
  ]
}
```

각 keyframe의 5개 파라미터:
| 필드 | 의미 | 단위·범위 |
|---|---|---|
| `t` | 시간 | 초 (0~25 학습 분포) |
| `az` | 방위각 (좌-우) | radian (−π ~ +π) |
| `el` | 고도각 (위-아래) | radian (−π/2 ~ +π/2) |
| `dist` | 거리 | 0(가까움) ~ 1(멀음) |
| `gain` | 음량 | 0(무음) ~ 1(최대) |

### 2.2 왜 어려운가
공간 표현(좌·우·위·아래·앞·뒤)은 직접적이지만, **은유**("외로움이 방을 채운다")나 **의성·시적 표현**, **다중 음원**("차와 개가 양쪽에서") 같은 케이스는 모델이 텍스트 의미를 공간 좌표로 풀어내야 합니다. 또 일관된 시간 흐름(전체 길이, 변화 속도)을 유지해야 합니다.

### 2.3 왜 로컬 모델로 갈아끼우려는가
- **비용**: Claude API 호출 1회당 수 센트, 대량 생성 시 부담
- **지연**: 네트워크 RTT + API 큐잉 (수 초 ~ 수십 초)
- **오프라인 가능성**: 인터넷 없는 데모·임베디드 환경
- **재현성·디버깅**: 모델 버전이 고정되어 실험 재현 가능

---

## 3. 6주 동안 만든 것

### 3.1 데이터 파이프라인
- Claude API로 7414개 keyframe(1250 records) 합성 (`eval/train_data_v6.jsonl`)
- 데이터 v1 → v3 → v4 → v5 → v6 으로 점진 정제 (오염 제거, multi-keyframe 보강 등)
- 각 단계 audit JSON 보존 (재현 가능)

### 3.2 학습 인프라
- QLoRA 4-bit 학습기 (`train/distill.py`) — Qwen2.5-3B-Instruct 베이스
- 단일 GPU 런처 7개 (`train/run*_launch*.sh`) — 사전 GPU 메모리 체크, W&B 통합
- LoRA 하이퍼파라미터 모두 CLI flag (lora_r, lora_alpha, target_modules)

### 3.3 평가 방법론
- **R1' held-out fixture** (n=20) — 학습 데이터와 절대 겹치지 않는 OOD 평가셋
- Phase 6 evaluator (`eval/run_phase6.py`) — rule-based judge + LLM judge + 한영 혼용 prompt 분석
- 7-prompt 회귀 게이트 — 어려운 7개 prompt 중 몇 개 풀었는지 binary metric
- kf_count parser (`eval/parse_kf_count.py`) — single-keyframe 붕괴 패턴 진단
- Wilson 신뢰구간 (Lower Bound) 사용 — 작은 샘플(n=20)에서 통계적 confidence 보장

### 3.4 학습된 7개 어댑터
| run | 학습 데이터 | LoRA 설정 | R1' 점수 (n=20) |
|---|---|---|---|
| run5 | 795 records (v1) | r=16 q,v | (baseline) |
| run6 | 1488 (v3) | r=16 q,v | 11/20 = 0.550 |
| run7-A | 1008 (v4) | r=16 q,v | 11/20 = 0.550 |
| run7-D | 1098 (v5) | r=16 q,v | 10/20 = 0.500 |
| **run9** ⭐ | **1250 (v6)** | **r=16 q,v** | **14/20 = 0.700 (best)** |
| run10 | 1561 (v7) | r=16 q,v | 12/20 = 0.600 |
| run11 | 1250 (v6) | r=32 all-linear | 11/20 = 0.550 |

### 3.5 데모 시스템
- **FastAPI 서버** (`claude_text2traj/api/server.py`) — `/health`, `/generate` 엔드포인트
- **다크테마 웹 UI** (`static/index.html`, 222줄) — 텍스트 입력 → 결과 trajectory 시각화
- **응답 속도**: 콜드 스타트 10초, 이후 요청은 3.48초 (warm latency)
- 환경 변수 `T2T_ADAPTER_PATH`로 어댑터 교체 가능

### 3.6 회귀 테스트
- `pytest -m 'not live'` 288개 통과 / 1개 skip — 모든 commit 전 통과 보장

---

## 4. 현재 성능 — 솔직하게

### 4.1 잘 되는 것 (run9 어댑터 기준)
| Prompt 종류 | 통과율 | 예시 |
|---|---|---|
| 직접적인 공간 언어 | ✅ ~100% | "a car passes left", "rain on the right" |
| 다중 음원 명시 | ✅ 75% | "a dog on the left, a car on the right" |
| 짧은 한영 혼용 | ⚠ 75% (3/4) | "자동차 passes 왼쪽으로" |
| Edge case (정상 분포) | ✅ 75% | 단순한 위치 prompt |

### 4.2 안 되는 것 (run9 어댑터 기준)
| Prompt 종류 | 실패 양상 | 근본 원인 |
|---|---|---|
| 시적/추상 표현 | ❌ rule_score 2~3/10 | 모델이 "1트랙·정지점·기본값" 으로 붕괴 |
| 강한 메타포 (감정·상태) | ❌ 50% 이상 실패 | 위와 같음, run11에서 더 심해짐 |
| 한영 혼용 (kren-01) | ❌ 6개 어댑터 모두 실패 | 위와 같음 + 토큰화 이슈 가능성 |
| 멀티소스 분리 | ❌ 항상 1트랙으로 통합 | 학습 데이터 25%만 멀티트랙, 모델은 0% |
| 거리·음량 표현 | ❌ 항상 dist=0.5, gain=0.8 | 학습 데이터에는 다양했으나 모델이 무시 |

### 4.3 핵심 진단 (이번 주 발견)

**Mode Collapse**: 학습 데이터의 7414개 keyframe 분포를 보면 dist는 632가지 unique 값(std 0.30), gain도 630가지(std 0.30), 멀티트랙은 24.8%로 다양한데, 모델은 거의 항상 5개 default 값으로만 출력합니다:

| 파라미터 | 학습 데이터 | 모델 출력 |
|---|---|---|
| dist=0.5 | 4.3% | ~95%+ |
| gain=0.8 | 5.5% | ~95%+ |
| 1 트랙 | 75.2% | 100% |
| el=0 | 22% | 우세 |
| 1 keyframe | 10.1% | 40% |

**왜 이런 일이?**: 토큰 단위 cross-entropy loss는 "항상 같은 값을 출력하는 것"에 페널티를 주지 않습니다. 모델이 "안전한 기본값"으로 수렴해도 손실이 거의 줄지 않으므로, 옵티마이저가 그 attractor에서 벗어날 압력이 없습니다.

**이번 주 run11 실험 결론**: LoRA 용량을 6.4배 키워(r=16→32, q,v→all-linear) 봐도 같은 default attractor에 더 강하게 수렴할 뿐, 오히려 run9가 풀던 prompt 3개(meta-01, meta-03, meta-04)를 새로 깨뜨림. **즉 "모델이 작아서 못한다"가 아니라 "학습 신호가 잘못 설계되어 있다"**가 정확한 진단입니다.

---

## 5. 다음에 뭐 할지 (이미 우선순위 합의됨)

진단이 mode collapse로 좁혀졌으므로, **DPO나 더 큰 모델 같은 비싼 카드를 꺼내기 전에 cheap·orthogonal 가설부터 검증**합니다:

| 단계 | 실험 | 비용 | PASS 기준 | 만약 FAIL | 
|---|---|---|---|---|
| **C8** ⭐ | Decoding 파라미터 sweep (temperature, top-p, repetition_penalty 24가지 조합) on run9 | 0 GPU-h, 1일 | 한 config가 multi-track ≥15% AND aggregate ≥0.75 | C9 | 
| **C9** ⭐ | 다양성 가중 SFT — 멀티트랙·dist/gain 변동 예시를 4× 업샘플 → ~3000 records, run9와 동일 LoRA | 6 GPU-h, 0.5일 | aggregate ≥0.75 AND multi-track ≥15% | C10 |
| **C10** ⭐ | 절차적 3D 신 합성기 — 명시적 멀티소스·full-3D 모션·시간 변화 dist/gain/el로 3000+ records 생성 | 1주 dev + 6 GPU-h | aggregate ≥0.80 AND single-kf 깨짐 | C3 (DPO) || C4 (백본) |
| C11 | Schema 제약 디코딩 — `t≤25`, `dist,gain ∈ [0,1]` 강제 | 1일 | OOD-`t` 0/20 | (보조) |
| C3 | DPO (preference signal) | 2주 + 12 GPU-h | mode collapse 풀림 | C4/C5 |
| C4/C5 | 백본 교체 (Llama-3.2-3B / Phi-3-mini) | 1주 each | single-kf 발생률 30%↓ | C6 |
| C6 | 7B promotion (multi-GPU offload) | 2주 | aggregate ≥0.80 | (재정렬) |

**가장 합리적인 다음 1주**: C8 (1일) → 결과 확인 → C9 (0.5일) → 결과 확인 → C10 ralplan 작성. 총 GPU 6시간, dev 1.5일이면 mode-collapse 가설을 깔끔히 falsify 또는 confirm 할 수 있습니다.

전체 후보·근거·예산 표는 `docs/v2.1_capacity_track_adr.md` §3 참조.

---

## 6. 위험·불확실성

| 위험 | 확률 | 완화 |
|---|---|---|
| C8(decoding) 만으로 80% 도달 — 모든 학습 노력이 over-engineering이었음 | LOW–MED | 그래도 좋은 소식. ralplan 비용 0이라 즉시 검증. |
| C9(diversity SFT)도 collapse — 데이터 균형이 원인이 아님 | MED | C10 절차적 합성기로 진행. 1주 cost. |
| C10도 FAIL — Qwen2.5-3B 베이스 자체가 한계 | MED | 백본 교체(C4/C5) 또는 DPO로 진행. |
| 7B 도전 시 GPU 메모리 부족 (Phase 0 probe에서 10.71 GiB OOM 확인) | HIGH | multi-GPU offload 인프라 작업 별도 1주. |
| 자가 평가 편향 — R1' fixture를 같은 팀이 만들어서 외부 시각이 없음 | MED | C7(blind audit) 별도 progress, 모든 단계와 병행 가능. |
| Mode collapse 진단이 부분적으로만 맞고 다른 메커니즘이 더 큼 | LOW | C8/C9 결과로 검증됨. C8 PASS면 가설 강화, FAIL이면 C9로 다음 가설. |

---

## 7. 자원·일정

- **하드웨어**: dual RTX 2080 Ti (각 11.5 GB), 현재 idle. 7B는 multi-GPU offload 필요.
- **API**: Claude API 사용 중 (학습 데이터 합성용). v2 6주간 ~$15 소비.
- **일정**:
  - W19 (이번 주, 5/11–5/17): C8 ralplan 작성 + 실행 (decoding sweep)
  - W20 (5/18–5/24): C9 ralplan + 실행 (diversity SFT)
  - W21 (5/25–5/31): C10 dev (절차적 합성기), 합성 → 학습
  - W22 (6/1–6/7): C10 결과 분석, 다음 단계 ralplan (DPO or 백본)

---

## 8. 의사결정 필요 사항

1. **위 우선순위(C8 → C9 → C10) 동의 여부** — 또는 DPO/백본을 더 빨리 가야 하는 비즈니스 이유가 있는지.
2. **데모 시연 일정 잡혔는지** — 잡혔다면 run9를 freeze하고 위 작업은 v2.1로 분리.
3. **외부 blind audit (C7) 우선 여부** — 자가평가 편향 우려 있으면 W19에 병렬 진행 권장.
4. **데이터 다양성 부족이 학습 단계에서 발견된 이유 회고** — 다음 프로젝트에서 같은 함정 안 빠지게 lesson 정리 필요.

---

## 9. 부록 — 더 깊이 보고 싶은 분께

| 주제 | 문서 |
|---|---|
| v2 종결 (전체 결과 요약) | `docs/v2_closure.md` |
| Mode collapse 진단 (이번 주 핵심) | `docs/v2_mode_collapse_diagnostic.md` |
| v2.1 ADR (다음 단계 결정 기록) | `docs/v2.1_capacity_track_adr.md` |
| run11 closure (capacity 가설 falsified) | git commit `0afe0fa`, `97c6ed6` |
| 학습 데이터 v6 | `eval/train_data_v6.jsonl` (1250 records) |
| 평가 fixture (R1') | `tests/fixtures/ood_prompts_r1_expansion.json` (20 prompts) |
| 평가 결과 (best run9) | `eval/results_phase6_run9_r1exp.{json,summary.md}` |
| Tree-2 plan (직전 sprint 계획) | `.omc/plans/v2-tree2-DA-parallel-plan.md` |
| W&B 학습 trace (run11) | https://wandb.ai/paik402/claude-text2traj/runs/y4vojbhc |

---

## 10. 한 줄로 끝내면

**텍스트→3D 오디오 trajectory 변환의 70%는 동작하고, 나머지 30%는 모델 크기 문제가 아니라 학습 신호 설계의 mode-collapse가 원인임을 이번 주 정확히 짚었고, 다음 1주 안에 cheap·orthogonal 실험(C8 decoding + C9 diversity SFT)으로 가설을 검증할 수 있습니다.**
