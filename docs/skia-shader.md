# Experimental Skia shader campaign

Cod campaign `kinescript-shader` · 2026-12-18 · isolated from production v2.5.2. [Prior atlas measurements](skia-glyph-cache.md).

1. Build skia-python v144.1 with its pinned Skia revision 2708a1b1540e59b8e3407405b0c991a5c7b69523. All 1,860 native targets compiled using the upstream Windows flags. The CPython 3.14 extension linked with an MSVC LNK4098 runtime-library warning. Local investigation only. Released 36-case RGBA baseline captured in a separate process.
2. The baseline matched the released wheel byte for byte on all 36 cases, including 15 discrepancies against isolated draws.
3. The unmodified shader in the instrumented module matched all 36 release frames. At size 256 the width-only and residual sampling changes accounted for 7 and 3 pixels, at size 260 for 5 and 1. No overlapping or unexplained pixels in either case.
4. The partial reset matched 36 isolated references and all four scenes, including the promo. Reject for production. The partial reset lost all ten promo timing pairs. Frame reuse remains on hold.
5. 95 related tests passed. Review covers the diagnostic branch only. Binaries remain outside the repository.

## What changed the pixels

On Windows with an RTX 5060 Ti (610.88), rendering “abc” before “288” moves the same target glyph data 275 texels across a 2048-wide texture. The shader uses one coordinate for sampling and another for computing antialiasing width. We changed just the horizontal coordinate used for width in the vertex shader.

| Size | Released drift | Width only | Sampling path with width coordinates restored | Overlap | Unexplained |
|---|---:|---:|---:|---:|---:|
| 256 | 10 | 7 | 3 | 0 | 0 |
| 260 | 6 | 5 | 1 | 0 | 0 |

Each row counts changed pixels against the isolated release frame. Mode p adds 275 to width coordinates on an isolated draw. Mode s subtracts 275 on a displaced draw. Their signed channel differences summed exactly to the observed drift. This separates the two effects on these fixtures. It does not identify the precise GPU rounding operation.

- At size 256 a constant width of 0.411328125 (w) left the same three signed pixel differences across histories and changed eight first-draw pixels. Reject.
- Using the vertical derivative (y) reproduced the residual history differences at both sizes but changed eight and four first-draw pixels respectively. Reject.
- Subtracting the offset before UV interpolation and adding it back before lookup (u) left 31 and 12 differences on displaced draws versus isolated release. Combining that with width restoration (b) left 24 and seven. Reject. These offsets apply only to this measured placement.

## Narrower native reset

Mode r flushes and submits, resets the small-path atlas when present and frees the atlas and strike caches. It skips the drawing-manager cleanup and general resource purge. The test calls it before every frame, including the existing I420 synchronization in [gpu_windows](../bench/gpu_windows.py). This remains a diagnostic modification of a shared Skia API. The effects on memory pressure and long-running clients are untested.

All 32 scene checks matched released isolated-frame SHA-256 hashes. Four scenes (84 frames each at sizes 120, 260 and animated 259 → 260, plus the 1,038-frame promo) ran in RGBA and I420. Each used a sequential run, repeat, seed-17 shuffle and two fresh half-scene processes. These checks cover 10,320 candidate frames across runs.

## Does it meet the speed goal?

No. Five pairs per scene and mode alternated execution order, starting with the installed release. The [raw pairs](skia-shader-times.json) list release then experimental milliseconds regardless of order. Each renders the I420 stream without encoding. Cold includes startup. Warm follows one discarded render. The comparison covers the complete build and reset strategy, including synchronization.

| Scene | Mode | Release median ms | Partial reset median ms |
|---|---|---:|---:|
| Promo | Warm | 1840.74 | 3233.32 |
| Promo | Cold | 2582.78 | 3696.57 |
| Size 260 | Warm | 57.89 | 76.85 |
| Size 260 | Cold | 624.34 | 636.29 |

Promo median time increased 76% warm and 43% cold. The size 260 counter (`large-*` in the JSON) lost four of five warm pairs with a 33% median increase. Only its cold median stayed inside 5% (+1.9%). The counter estimates were noisy. The promo already ruled out promotion, so we stopped after five pairs per condition.

## Verification limits

The shader captures verified a unique 275-texel horizontal translation of the whole target rectangle at both sizes. The partial reset did not give a unique matching rectangle in a separate readback check. Its result covers output equality only. No claim about its resulting texture layout. All 360 output frames matched between initial and metadata-tagged runs. Captures include local module paths and remain private.

## Reproduction

Use the [previous fixtures](gpu-determinism.md#reproduction) and skia-python v144.1’s Windows build script. Build the baseline before applying [the experimental patch](../bench/skia-m144-probe.patch) with `git apply --unidiff-zero` in the disposable pinned Skia submodule. Rebuild skia.lib and relink a separate Python module. Keep both outside the project environment.

From the repository root, run `python -m bench.shader_pixels scratch/sh-MODE.npz` once per fresh process. Replace MODE with release (installed wheel), base (unmodified build), ctrl (instrumented build, no change), p, s, u, b, w, y or r. Select the module directory through PYTHONPATH and set SKIA_TEST_MODE to the matching single letter for each intervention. Leave it unset for the controls. Append `--reset` only for r. Check the printed module paths. Run `python -m bench.shader_pixels --report scratch` to verify baseline and control equality and compute the two rows above. The report command covers p and s and their controls. The other variants were compared separately. No experimental binary is distributed.
