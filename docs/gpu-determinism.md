# GPU frame determinism

Cod campaign `kinescript-gpu` · 2026-12-18 · v2.5.2 (`fe7c17f`) · `perf/gpu-determinism`

**Goal** — Drawing a frame on the same GPU should produce identical bytes regardless of earlier draws. The [prior campaign](performance-campaign.md) found drift on large text. Resetting GPU resources on every frame worked but was too slow.

**Verdict: reject the selective reset.** It fixes the promo but misses animated sizes and slows down GPU rendering. Keep frame reuse on hold. The tool in `bench/gpu_windows.py` compares proposed reset windows with isolated renders. No production code changed.

## Live plan

1. **Reproduce v2.5.2 order drift.** Confirmed on RTX 5060 Ti, driver 610.88, Skia 144.1. Using default sequential frames 720–887 as the reference, all 168 repeat frames matched. Shuffle changed 151 RGBA and 148 I420 frames. Two chunks changed 84 in each. Isolation eliminated every mismatch in both formats.
2. **Isolate glyph and GPU state.** Reproduced with direct drawString, no Kinescript animation, shaped blobs or encoder. On a cleared 900×420 surface, draw white Kinescript Sans Bold “288” at (100.3, 310.25) on black after “01234567”, “8”, “abc”, or a space. Against a reset control, size 260 changed 4, 4, 6 and 0 pixels respectively. Size 256 changed up to 49 by up to two levels. Sizes 60, 120, 150, 160, 161 and 340 matched on this probe. Evidence points to shared GPU glyph state. No universal threshold inferred.
3. **Compare targeted remedies.** Only freeGpuResources matched all five intervention sizes (120, 180, 256, 260 and 320) across four glyph histories. Flush, purge unlocked resources, purge by age and zero cache limit all retained drift. Device-independent fonts changed 1,880 pixels at size 120 and still drifted at 260. CPU rasterization changed 4,983 pixels at 260. Resetting only while literal text or counter sizes above 160 were active matched all 168 promo frames sequentially and shuffled. Full-promo timing screen showed a likely slowdown. Keep this as a test candidate only.
4. **Verify full-frame and visual fidelity.** The window matched the full promo and size 260. Size 120 was inconclusive. The reset stayed inactive and the default already matched. Animated size bypassed the filter and failed. Reject for production. See table below.
5. **Benchmark cost and reuse eligibility.** Reject default resets. Reuse remains blocked by animated-size drift and overhead.
6. **Regression suite and Yep review.** 21 focused tests passed. Full suite (`python -m pytest -q -rs tests`) finished with 1,726 passed and one skip in 198.96 s. The permissions test was skipped because Windows allowed writes to the folder. Yep’s review led to stricter diagnostic checks and a corrected size 120 verdict.

## Decision rules

- One GPU workload at a time. Compare repeated, seeded shuffled and two-chunk renders in fresh processes. Require zero RGBA and I420 mismatches. Use the isolated v2.5.2 draw as the pixel reference, including for unchanged frames. A stable image can still be wrong.
- Start with frames 720–887 and a minimal scene. For promotion require the full 1,038-frame promo, independent text controls, diagnostics, boxed visual inspection and regression tests. Preserve frame purity, CPU fallback and the released font.
- Alternate parent and candidate for at least five pairs each cold and warm. Extend noisy results to 15. Report median paired ratios, tail times and variation. Aim for at most 5% overhead on affected and control scenes. Hold any material regression or unresolved drift.
- Evaluate reuse separately after correctness passes. Record negative results. Yep reviews the findings and any proposed diff before publication.

## Evidence

Fresh GPU processes compared with isolated sequential frames. Each pair below counts mismatching RGBA / I420 frames. Repeat used a second sequential candidate run. Checks passed and boxed contact sheets were inspected on the released renderer. The candidate is measured through the raw buffers.

| Scene | Frames | Default | Window | Repeat | Shuffle | Two chunks |
|---|---:|---|---|---|---|---|
| Promo | 1,038 | 156 / 154 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Size 260 | 84 | 80 / 73 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Size 120 | 84 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Size 259 → 260 | 84 | 79 / 72 | 79 / 72 | 79 / 72 | 21 / 14 | 37 / 30 |

Reset spans use literal text and counter sizes above 160. The promo triggers from 24.3 s through just before 29.6 s. A size keyframe, expression or transform can invalidate that assumption. Step 4 compares both default and window renders against an isolated sequential reference for each entire scene. Repeating the isolated reference gave zero differences in all four scenes. The audit exits 0 for the promo and size 260, 3 for the inconclusive size 120 control, 1 for the animated size mismatch, and 4 if the reference itself changes.

## Paired timings

Milliseconds to load and draw the entire I420 stream without encoding. Cold includes interpreter startup. Warm follows one discarded render. Windows, Balanced power plan. Median and maximum are shown as default → window. Ratio is the median of paired default/window times. [Raw timings](gpu-determinism-evidence.json).

| Scene | Mode | Pairs | Median ms | Max ms | Default/window (<1 means slower with reset) |
|---|---|---:|---:|---:|---:|
| 260 | cold | 5 | 754.00 → 910.51 | 885.34 → 1295.30 | 0.8028× |
| 260 | warm | 5 | 56.00 → 184.54 | 60.05 → 246.26 | 0.2618× |
| 120 | cold | 15 | 733.99 → 718.12 | 916.25 → 1004.00 | 0.9907× |
| 120 | warm | 15 | 57.24 → 52.51 | 73.96 → 75.97 | 1.0072× |
| Promo | cold | 5 | 3258.11 → 3769.05 | 3430.05 → 4029.43 | 0.8571× |
| Promo | warm | 5 | 2288.96 → 2960.65 | 2407.97 → 3057.58 | 0.7490× |

The reset exceeded the 5% budget on promo and the always-active counter. No reliable timing change on the small control after extension. Nearest-rank p95 is the maximum for both sample sizes. Raw pairs always list base (default) then window regardless of execution order. Compare within a scene because clocks and temperatures varied. See the [timing protocol](performance-campaign.md#acceptance-tests).

## Next experiment

Test the same direct-draw fixture with a Skia build that exposes glyph atlas and distance-field settings. Check for first-draw pixel changes before timing. A stable replacement that changes the released glyph edges still fails the quality gate.

## Reproduction

Run from the repository root using the project environment. Save the fixture as `counter.json`. Repeat with size 120 and with `"size": [[0,259],[1,260]]` for the two controls.

```json
{
  "canvas": {"w":900,"h":420,"fps":30,"bg":"#0a0c10"},
  "layers": [{"id":"counter","type":"counter","format":"{:.0f}",
    "value":[[0,0],[1.4,288,"outQuart"]],"x":450,"y":210,"size":260,
    "weight":700,"fill":"#ff633f","dur":2.8}]
}
```

For the direct probe, use the loaded counter's Skia font at weight 700, subpixel enabled and anti-alias edging. Clear the GPU surface black before every drawString. Read RGBA back after each draw. Compare the target after a reset with the same target after a reset, the warm-up string and the candidate intervention. Test sizes 120, 180, 256, 260 and 320. The extra boundary sizes in step 2 only tested history.

```sh
python -m bench.frame_order marketing/promo.json --first 720 --end 888
python -m bench.frame_order marketing/promo.json --first 720 --end 888 --isolate
python -m bench.gpu_windows marketing/promo.json
python -m bench.gpu_windows counter.json
python -m bench.paired bench.gpu_windows:base bench.gpu_windows:window -o promo-times.json -- marketing/promo.json
python -m bench.paired bench.gpu_windows:base bench.gpu_windows:window -o counter-times.json -- counter.json
```
