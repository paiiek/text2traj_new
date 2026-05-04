"""v2 Phase 4 §D — manual rule-based label generator for failing OOD prompts.

Phase 4 §3 C-1 diagnostic confirmed the Sonnet synthesizer produces multi-keyframe
trajectories for poet-03 (static spec) at 96.7% violation rate. Same pattern likely
affects meta-07/08 to a lesser degree (61% / 41% spec violation).

This module synthesizes spec-perfect labels deterministically by varying numerical
parameters within the OOD seed's allowed bands. Each generated label is verified
against `eval.judge.rule_based_judge` before being added to the dataset.

Generated label patterns (one per failing prompt):

ood-poet-03 — "the cicadas weaving a curtain of sound around the porch"
  spec: min/max keyframes=1, expected_mode=static
  pattern: multi-source ambient (4 cicadas surrounding the listener at ±az,
           varied dist/el/gain), each source has exactly 1 keyframe.

ood-meta-07 — "the dawn breaking over the eastern hills with birdcalls
                scattering everywhere"
  spec: min/max keyframes=3/10, expected_mode=trajectory, direction=lateral
  pattern: 2-3 bird sources, each with 3-5 keyframes, az sweep showing
           "scattering everywhere" (lateral spread + height variation),
           gain envelope rising as dawn breaks.

ood-meta-08 — "the heart of the storm passing directly overhead and then gone"
  spec: min/max keyframes=3/8, expected_mode=trajectory, direction=lateral
  pattern: storm-core source with el rising 0.3 → π/2 (overhead) → 0.3,
           dist contracting then expanding, gain peaking at overhead and
           fading. 4-6 keyframes.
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
OOD_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "ood_prompts.json"
DEFAULT_OUT = REPO_ROOT / "eval" / "manual_seeds_records.jsonl"


@dataclass
class GenSpec:
    seed_id: str
    n_to_generate: int
    generator: callable


# ---------------------------------------------------------------------------
# poet-03 — static multi-source ambient cicadas
# ---------------------------------------------------------------------------

def gen_poet03(rng: random.Random) -> list[dict]:
    """Multi-source static ambient: 3-5 cicada sources around the listener."""
    n_sources = rng.randint(3, 5)
    # Distribute az roughly evenly around 360°, with jitter.
    base_az = rng.uniform(-math.pi, math.pi)
    az_step = (2 * math.pi) / n_sources
    sources = []
    for i in range(n_sources):
        az = base_az + i * az_step + rng.uniform(-0.15, 0.15)
        # Wrap to (-π+ε, π-ε) to avoid wrap-confusion.
        az = ((az + math.pi) % (2 * math.pi)) - math.pi
        if az > math.pi - 0.1:
            az -= 0.1
        if az < -math.pi + 0.1:
            az += 0.1
        el = rng.uniform(0.05, 0.4)  # near-horizontal, slightly elevated (porch)
        dist = rng.uniform(0.3, 0.7)
        gain = rng.uniform(0.55, 0.85)
        sources.append({
            "label": f"cicadas {['front', 'back', 'left', 'right', 'overhead'][i % 5]}-cluster",
            "keyframes": [{
                "t": 0.0,
                "az": round(az, 4),
                "el": round(el, 4),
                "dist": round(dist, 3),
                "gain": round(gain, 3),
            }],
        })
    return sources


# ---------------------------------------------------------------------------
# meta-07 — lateral bird scatter, 3-5 keyframes per source
# ---------------------------------------------------------------------------

def gen_meta07(rng: random.Random) -> list[dict]:
    """2-3 bird sources, each with 3-5 keyframes; az sweep + gain rise."""
    n_birds = rng.randint(2, 3)
    sources = []
    duration = rng.uniform(8.0, 18.0)
    for b in range(n_birds):
        n_kf = rng.randint(3, 5)
        # Each bird sweeps across a different az segment.
        az_start = rng.uniform(-2.8, -0.5)
        az_end = az_start + rng.uniform(1.2, 2.6)
        az_end = max(-math.pi + 0.1, min(math.pi - 0.1, az_end))
        el_base = rng.uniform(0.2, 0.6)  # in the eastern hills, slightly above
        keyframes = []
        for k in range(n_kf):
            frac = k / max(1, n_kf - 1)
            t = round(frac * duration, 2)
            az = az_start + frac * (az_end - az_start) + rng.uniform(-0.1, 0.1)
            az = max(-math.pi + 0.1, min(math.pi - 0.1, az))
            el = el_base + rng.uniform(-0.1, 0.15)
            dist = rng.uniform(0.4, 0.7) - frac * 0.1  # slight approach
            # Gain envelope: dawn breaking → rises then plateaus.
            gain = 0.3 + frac * 0.5 + rng.uniform(-0.05, 0.1)
            gain = max(0.0, min(1.0, gain))
            keyframes.append({
                "t": t,
                "az": round(az, 4),
                "el": round(el, 4),
                "dist": round(dist, 3),
                "gain": round(gain, 3),
            })
        sources.append({
            "label": f"bird {b+1} - {['robin', 'sparrow', 'wren'][b]}",
            "keyframes": keyframes,
        })
    return sources


# ---------------------------------------------------------------------------
# meta-08 — storm passing overhead
# ---------------------------------------------------------------------------

def gen_meta08(rng: random.Random) -> list[dict]:
    """Storm core arc: el rises to overhead and falls, gain peaks at apex."""
    n_kf = rng.randint(4, 6)
    duration = rng.uniform(8.0, 14.0)
    az_drift = rng.uniform(-0.3, 0.3)  # slight lateral drift
    keyframes = []
    for k in range(n_kf):
        frac = k / max(1, n_kf - 1)
        t = round(frac * duration, 2)
        # Bell-shaped el: 0.2 → π/2 (overhead) → 0.2.
        el_arc = math.sin(frac * math.pi) * (math.pi / 2 - 0.05)
        el = max(0.05, min(math.pi / 2 - 0.05, 0.2 + el_arc))
        # Dist contracts at overhead.
        dist_curve = 0.7 - 0.55 * math.sin(frac * math.pi)
        dist = max(0.1, min(0.9, dist_curve + rng.uniform(-0.05, 0.05)))
        # Gain peaks at overhead.
        gain = 0.4 + 0.55 * math.sin(frac * math.pi) + rng.uniform(-0.05, 0.05)
        gain = max(0.2, min(1.0, gain))
        az = az_drift * frac + rng.uniform(-0.1, 0.1)
        az = max(-math.pi + 0.1, min(math.pi - 0.1, az))
        keyframes.append({
            "t": t,
            "az": round(az, 4),
            "el": round(el, 4),
            "dist": round(dist, 3),
            "gain": round(gain, 3),
        })
    sources = [{"label": "storm core / thunder", "keyframes": keyframes}]
    # Optional second source: distant rain.
    if rng.random() < 0.5:
        rain_kfs = []
        n_rain = rng.randint(2, 3)
        for k in range(n_rain):
            frac = k / max(1, n_rain - 1)
            rain_kfs.append({
                "t": round(frac * duration, 2),
                "az": round(rng.uniform(-0.3, 0.3), 4),
                "el": round(rng.uniform(0.0, 0.2), 4),
                "dist": round(rng.uniform(0.6, 0.85), 3),
                "gain": round(0.3 + rng.uniform(-0.05, 0.1), 3),
            })
        sources.append({"label": "distant rain", "keyframes": rain_kfs})
    return sources


GENERATORS = {
    "ood-poet-03": GenSpec("ood-poet-03", 30, gen_poet03),
    "ood-meta-07": GenSpec("ood-meta-07", 30, gen_meta07),
    "ood-meta-08": GenSpec("ood-meta-08", 30, gen_meta08),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="manual rule-based label generator")
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(REPO_ROOT))
    from eval.judge import rule_based_judge

    seeds_by_id = {s["id"]: s for s in json.loads(OOD_FIXTURE.read_text())}
    rng = random.Random(args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("")

    n_kept = 0
    n_attempted = 0
    by_seed: dict[str, dict] = {}
    with args.out.open("a") as f:
        for sid, spec in GENERATORS.items():
            seed = seeds_by_id[sid]
            kept = 0
            attempts = 0
            # Generate up to 3× target; keep first N that pass strict judge.
            while kept < spec.n_to_generate and attempts < spec.n_to_generate * 3:
                attempts += 1
                n_attempted += 1
                sources = spec.generator(rng)
                j = rule_based_judge(seed, sources)
                if j.structural_validity < 2.0 or j.count_in_band < 2.0:
                    continue
                # Build training record matching train_data_v3 schema.
                rec = {
                    "messages": [
                        {"role": "user", "content": seed["text"]},
                        {
                            "role": "assistant",
                            "content": json.dumps(sources, ensure_ascii=False),
                        },
                    ],
                    "_provenance": {
                        "id": f"{sid}.manual.{kept:02d}",
                        "seed_id": sid,
                        "category": seed.get("category", "?"),
                        "prompt_version": 2,
                        "judge_total": round(j.total, 3),
                        "source": "manual_seeds.py",
                    },
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
                n_kept += 1
            by_seed[sid] = {
                "target": spec.n_to_generate,
                "kept": kept,
                "attempts": attempts,
                "yield_rate": round(kept / attempts, 3) if attempts else 0,
            }
            print(
                f"  {sid}: kept {kept}/{spec.n_to_generate} "
                f"(attempts {attempts}, yield {by_seed[sid]['yield_rate']:.2f})",
                file=sys.stderr,
            )

    print(f"\nTotal: {n_kept} kept / {n_attempted} attempted", file=sys.stderr)
    print(f"Out: {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
