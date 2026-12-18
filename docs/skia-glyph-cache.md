# Skia glyph cache investigation

Cod campaign `kinescript-skia` · 2026-12-18 · based on [GPU determinism](gpu-determinism.md) at 9bc893a, renderer v2.5.2.

## Live plan

1. Installed skia-python 144.1 exposes no writable GrContextOptions fields. The Windows OpenGL backend does allow bounded texture readback.
2. Matched the full glyph rectangle byte for byte after translation. Output changed at sizes 256 and 260. Reversing abc to cba gave the same placement and changed-pixel counts. The [trace function](../bench/glyph_atlas.py) separately compares all pixels for repeated offsets and aborts on any difference.
3. Both GL resets and both preload strategies failed. No new candidate qualified for timing.
4. Hold frame reuse. Three fresh GPU processes produced identical JSON, including a rerun after adding stricter checks. All 84 related tests passed (six new).
5. After review, added checks for a current OpenGL 4.5+ context, invalid procedure addresses and unstable first draws.

Require byte-identical RGBA and I420 on repeated, shuffled and chunked scenes before promotion. Reject any first-draw change. Use serialized GPU work, paired cold and warm timings and a 5% overhead limit as in the previous campaign.

## What moved

On Windows with RTX 5060 Ti driver 610.88, the probe reads the bound 2048×2048 R8 texture after drawing Kinescript Sans Bold “288”. Each placement trial starts with a full resource reset, draws an optional prefix, clears the surface and draws the target. It searches the top rows for a unique horizontal match of the baseline rectangle, including zero bytes. The table gives horizontal offset in texels / changed RGBA pixels against a fresh draw.

| Size | a | ab | abc | cba | xyz |
|---|---:|---:|---:|---:|---:|
| 120 | 63 / 0 | 128 / 0 | 187 / 0 | 187 / 0 | 200 / 0 |
| 256 | 92 / 0 | 188 / 9 | 275 / 10 | 275 / 10 | 290 / 10 |
| 260 | 92 / 2 | 188 / 6 | 275 / 6 | 275 / 6 | 290 / 6 |

This implicates placement-dependent rendering. It leaves texture filtering and antialiasing calculations as separate suspects. Skia's [atlas coordinate code](https://github.com/google/skia/blob/2708a1b1540e59b8e3407405b0c991a5c7b69523/src/gpu/ganesh/effects/GrAtlasedShaderHelpers.h) and [distance-field shader](https://github.com/google/skia/blob/2708a1b1540e59b8e3407405b0c991a5c7b69523/src/gpu/ganesh/effects/GrDistanceFieldGeoProc.cpp) show where to instrument next. The probe observes a bound texture and cannot identify a specific shader instruction.

Across 13 sampled sizes, we found differences at 164, 180, 256, 260, 320, 322 and 323. Sizes 160–163, 324 and 325 matched for all three prefixes. A match on this fixture cannot establish a safe size cutoff.

## Remedy screen

The screen runs 36 trials per mode. It combines sizes 120, 256 and 260 with targets 288, 822 and 175 and four histories (none, abc, 8 and 01234567). The JSON lists only failures for this screen. A single changed pixel disqualifies a remedy. First draws are the nine cases without preceding text, apart from the preload itself.

| Intervention | Failed / 36 | First draws changed / 9 | Verdict |
|---|---:|---:|---|
| Default | 15 | 0 | Drift reproduced |
| Reset GL texture bindings | 15 | 0 | Reject |
| Reset Skia's GL state tracking | 15 | 0 | Reject |
| Preload 0123456789 | 20 | 5 | Reject |
| Preload 288 | 16 | 4 | Reject |
| Free all GPU resources | 0 | 0 | Positive control, previously over budget |

The resets of GL state reproduced the same failures and pixel counts as default. Preloading can alter the first frame before any animation. Skipping a draw could still change later frames. Keep reuse disabled. No renderer changes, new speed claims or full-scene timing runs.

## Reproduce

Run `python -m bench.glyph_atlas` from the repository root on the tested Windows GL setup. The [recorded JSON](skia-glyph-cache.json) lists trace rows as size, prefix, offset and changed pixels. Boundary rows give size then counts after abc, 8 and 01234567. Failure rows give size, target, history and changed pixels. A completed diagnostic reports failed remedies as data.

## Next test

Use a separate Skia build to log sampled distance and antialiasing width independently while forcing the same glyph to different offsets. Check the unmodified build against released pixels first. A custom wheel adds maintenance cost and requires a separate decision before distribution.
