"""v2 Phase 4 §5 Step 1 — multi-keyframe trajectory seed pack.

Mirrors `eval/manual_seeds.py` pattern but targets the failure mode left
unaddressed by `manual_seeds.py`: single-keyframe collapse on multi-kf
trajectory specs (R1exp dominant fail: poet-05, meta-05, meta-06, kren-01;
v4-strict regressions: poet-04, meta-01, meta-03).

Inputs:
  eval/multi_kf_seed_prompts.json — hand-authored prompts (en + kr_en) with
    expected_mode=trajectory, direction in {lateral, approaching, receding}.

Output:
  eval/multi_kf_seeds_records.jsonl — judge-passing labels in the same
    training-record schema as manual_seeds_records.jsonl.

Each record passes rule_based_judge with:
  structural_validity == 2.0  AND  count_in_band == 2.0
(matches dedup_train_data.py strict gate that produced train_data_v4 → v5.)
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
from dataclasses import dataclass

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_PROMPTS = REPO_ROOT / "eval" / "multi_kf_seed_prompts.json"
DEFAULT_OUT = REPO_ROOT / "eval" / "multi_kf_seeds_records.jsonl"

_AZ_SAFE = math.pi - 0.1   # judge enforces |az| ≤ π; stay clear of wrap
_EL_SAFE = math.pi / 2 - 0.05


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


# ---------------------------------------------------------------------------
# direction-specific generators
# ---------------------------------------------------------------------------

def gen_lateral(rng: random.Random, mn: int, mx: int) -> list[dict]:
    """Horizontal pass-by: monotonic az sweep + bell-shaped dist/gain.

    Targets:
      direction_coherence (2.0): max(az_span, 2*el_span) > 0.5
      dynamic_range       (2.0): az_span > 0.3
      envelope_coherence  (2.0): 0.05 ≤ gain_span ≤ 0.5 AND max_jump < 0.7
    """
    n_kf = rng.randint(mn, mx)
    duration = rng.uniform(6.0, 16.0)
    az_span = rng.uniform(1.0, 2.5)
    # Center the sweep so |az| stays well under π even after jitter.
    az_start = rng.uniform(-_AZ_SAFE + az_span * 0.1, _AZ_SAFE - az_span * 1.1)
    el_base = rng.uniform(-0.05, 0.35)
    el_drift = rng.uniform(-0.08, 0.15)
    gain_base = rng.uniform(0.35, 0.5)
    gain_peak = rng.uniform(0.1, 0.28)
    dist_base = rng.uniform(0.4, 0.65)
    dist_dip = rng.uniform(0.06, 0.18)

    keyframes = []
    last_az = None
    for k in range(n_kf):
        frac = k / max(1, n_kf - 1)
        t = round(frac * duration, 2)
        az = az_start + frac * az_span + rng.uniform(-0.04, 0.04)
        az = _clip(az, -_AZ_SAFE, _AZ_SAFE)
        # Defensive: keep consecutive |Δaz| safely below π.
        if last_az is not None and abs(az - last_az) > math.pi - 0.2:
            az = last_az + math.copysign(math.pi - 0.3, az - last_az)
            az = _clip(az, -_AZ_SAFE, _AZ_SAFE)
        last_az = az
        el = el_base + el_drift * math.sin(frac * math.pi) + rng.uniform(-0.025, 0.025)
        el = _clip(el, -_EL_SAFE, _EL_SAFE)
        dist = dist_base - dist_dip * math.sin(frac * math.pi) + rng.uniform(-0.015, 0.015)
        dist = _clip(dist, 0.05, 0.95)
        gain = gain_base + gain_peak * math.sin(frac * math.pi) + rng.uniform(-0.015, 0.015)
        gain = _clip(gain, 0.08, 0.92)
        keyframes.append({
            "t": t,
            "az": round(az, 4),
            "el": round(el, 4),
            "dist": round(dist, 3),
            "gain": round(gain, 3),
        })
    return [{"label": "lateral source", "keyframes": keyframes}]


def gen_approaching(rng: random.Random, mn: int, mx: int) -> list[dict]:
    """Source closing in: dist↓ from far to near, gain↑ from quiet to loud.

    Targets:
      direction_coherence (2.0): dist_min < dist[0]-0.1 AND gain_max > gain[0]+0.05
      dynamic_range       (2.0): dist_span > 0.15
      envelope_coherence  (2.0): every Δgain ≥ -0.02 (mostly monotonic up)
    """
    n_kf = rng.randint(mn, mx)
    duration = rng.uniform(5.0, 13.0)
    dist_start = rng.uniform(0.72, 0.92)
    dist_end = rng.uniform(0.08, 0.28)  # ensures dist_min < dist_start - 0.1
    gain_start = rng.uniform(0.2, 0.38)
    gain_end = rng.uniform(0.7, 0.92)   # ensures gain_max > gain_start + 0.05
    az_base = rng.uniform(-1.8, 1.8)
    az_drift = rng.uniform(-0.45, 0.45)
    el_start = rng.uniform(-0.15, 0.4)
    el_end = el_start + rng.uniform(-0.2, 0.2)

    keyframes = []
    last_az = None
    last_gain = gain_start
    for k in range(n_kf):
        frac = k / max(1, n_kf - 1)
        t = round(frac * duration, 2)
        dist = dist_start + frac * (dist_end - dist_start) + rng.uniform(-0.015, 0.015)
        dist = _clip(dist, 0.05, 0.95)
        # Monotonic-up gain with bounded jitter (Δgain ≥ -0.02 guaranteed).
        gain_target = gain_start + frac * (gain_end - gain_start)
        gain = gain_target + rng.uniform(-0.01, 0.01)
        # Enforce monotonic non-decrease w/ small slack so envelope passes.
        if k > 0 and gain - last_gain < -0.02:
            gain = last_gain - 0.015
        gain = _clip(gain, 0.05, 0.95)
        last_gain = gain
        az = az_base + az_drift * frac + rng.uniform(-0.025, 0.025)
        az = _clip(az, -_AZ_SAFE, _AZ_SAFE)
        if last_az is not None and abs(az - last_az) > math.pi - 0.2:
            az = last_az + math.copysign(math.pi - 0.3, az - last_az)
            az = _clip(az, -_AZ_SAFE, _AZ_SAFE)
        last_az = az
        el = el_start + frac * (el_end - el_start) + rng.uniform(-0.025, 0.025)
        el = _clip(el, -_EL_SAFE, _EL_SAFE)
        keyframes.append({
            "t": t,
            "az": round(az, 4),
            "el": round(el, 4),
            "dist": round(dist, 3),
            "gain": round(gain, 3),
        })
    return [{"label": "approaching source", "keyframes": keyframes}]


def gen_receding(rng: random.Random, mn: int, mx: int) -> list[dict]:
    """Source moving away: dist↑ near→far, gain↓ loud→quiet.

    Targets:
      direction_coherence (2.0): dist_max > dist[0]+0.1 AND gain_min < gain[0]-0.05
      dynamic_range       (2.0): dist_span > 0.15
      envelope_coherence  (2.0): every Δgain ≤ +0.02 (mostly monotonic down)
    """
    n_kf = rng.randint(mn, mx)
    duration = rng.uniform(5.0, 13.0)
    dist_start = rng.uniform(0.1, 0.3)
    dist_end = rng.uniform(0.72, 0.92)   # dist_max > dist_start + 0.1
    gain_start = rng.uniform(0.7, 0.92)
    gain_end = rng.uniform(0.2, 0.38)    # gain_min < gain_start - 0.05
    az_base = rng.uniform(-1.8, 1.8)
    az_drift = rng.uniform(-0.45, 0.45)
    el_start = rng.uniform(-0.15, 0.4)
    el_end = el_start + rng.uniform(-0.2, 0.25)

    keyframes = []
    last_az = None
    last_gain = gain_start
    for k in range(n_kf):
        frac = k / max(1, n_kf - 1)
        t = round(frac * duration, 2)
        dist = dist_start + frac * (dist_end - dist_start) + rng.uniform(-0.015, 0.015)
        dist = _clip(dist, 0.05, 0.95)
        gain_target = gain_start + frac * (gain_end - gain_start)
        gain = gain_target + rng.uniform(-0.01, 0.01)
        # Enforce monotonic non-increase w/ small slack.
        if k > 0 and gain - last_gain > 0.02:
            gain = last_gain + 0.015
        gain = _clip(gain, 0.05, 0.95)
        last_gain = gain
        az = az_base + az_drift * frac + rng.uniform(-0.025, 0.025)
        az = _clip(az, -_AZ_SAFE, _AZ_SAFE)
        if last_az is not None and abs(az - last_az) > math.pi - 0.2:
            az = last_az + math.copysign(math.pi - 0.3, az - last_az)
            az = _clip(az, -_AZ_SAFE, _AZ_SAFE)
        last_az = az
        el = el_start + frac * (el_end - el_start) + rng.uniform(-0.025, 0.025)
        el = _clip(el, -_EL_SAFE, _EL_SAFE)
        keyframes.append({
            "t": t,
            "az": round(az, 4),
            "el": round(el, 4),
            "dist": round(dist, 3),
            "gain": round(gain, 3),
        })
    return [{"label": "receding source", "keyframes": keyframes}]


GENERATORS = {
    "lateral": gen_lateral,
    "approaching": gen_approaching,
    "receding": gen_receding,
}


@dataclass
class GenStats:
    target: int
    kept: int = 0
    attempts: int = 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="multi-keyframe trajectory seed pack")
    ap.add_argument("--prompts", type=pathlib.Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--per-prompt",
        type=int,
        default=4,
        help="Target judge-passing records per prompt (default 4).",
    )
    ap.add_argument(
        "--max-attempts-mult",
        type=int,
        default=4,
        help="Max attempts per prompt = per-prompt × this multiplier.",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(REPO_ROOT))
    from eval.judge import rule_based_judge

    prompts = json.loads(args.prompts.read_text())
    rng = random.Random(args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("")

    stats: dict[str, GenStats] = {}
    n_kept_total = 0
    n_attempts_total = 0
    by_direction: dict[str, dict[str, int]] = {
        d: {"kept": 0, "attempts": 0} for d in GENERATORS
    }

    with args.out.open("a") as f:
        for prompt in prompts:
            direction = prompt["direction"]
            generator = GENERATORS.get(direction)
            if generator is None:
                print(f"  skip {prompt['id']}: unknown direction {direction}",
                      file=sys.stderr)
                continue
            mn = int(prompt["min_keyframes"])
            mx = int(prompt["max_keyframes"])
            stat = GenStats(target=args.per_prompt)
            max_attempts = args.per_prompt * args.max_attempts_mult
            while stat.kept < args.per_prompt and stat.attempts < max_attempts:
                stat.attempts += 1
                n_attempts_total += 1
                by_direction[direction]["attempts"] += 1
                sources = generator(rng, mn, mx)
                # Strict gate (matches dedup_train_data.py).
                judge = rule_based_judge(prompt, sources)
                if judge.structural_validity < 2.0 or judge.count_in_band < 2.0:
                    continue
                rec = {
                    "messages": [
                        {"role": "user", "content": prompt["text"]},
                        {
                            "role": "assistant",
                            "content": json.dumps(sources, ensure_ascii=False),
                        },
                    ],
                    "_provenance": {
                        "id": f"{prompt['id']}.mkf.{stat.kept:02d}",
                        "seed_id": prompt["id"],
                        "category": prompt.get("category", "trajectory"),
                        "direction": direction,
                        "prompt_version": 2,
                        "judge_total": round(judge.total, 3),
                        "source": "multi_kf_seed_pack.py",
                    },
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stat.kept += 1
                n_kept_total += 1
                by_direction[direction]["kept"] += 1
            stats[prompt["id"]] = stat
            yield_rate = stat.kept / stat.attempts if stat.attempts else 0.0
            print(
                f"  {prompt['id']:18s} dir={direction:12s} "
                f"kept {stat.kept}/{args.per_prompt}  "
                f"(attempts {stat.attempts}, yield {yield_rate:.2f})",
                file=sys.stderr,
            )

    print(file=sys.stderr)
    print(f"Total: {n_kept_total} kept / {n_attempts_total} attempted", file=sys.stderr)
    for d, b in by_direction.items():
        rate = b["kept"] / b["attempts"] if b["attempts"] else 0.0
        print(f"  {d:12s}: {b['kept']:4d} kept / {b['attempts']:4d} attempts (yield {rate:.2f})",
              file=sys.stderr)
    print(f"Out: {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
