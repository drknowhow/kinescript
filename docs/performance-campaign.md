# Kinescript speed and quality

Cod campaign `kinescript-speed` · 19 experiments complete · Baseline `27905ad` · 2026-12-17

**19/19 decisions recorded.** [Warm validation](#release-checks) improved 5.96× on counters and 3.78× on promo against `27905ad`. A partially covered label previously blamed the foreground cover for low contrast. [The attribution fix](#earlier-validation-trial) is part of 03. Retain the still-image freshness fix. Export and incremental-edit targets remain unmet. Default large-glyph GPU drift still limits frame reuse.

## Decision rules

- Aim for 2–3× faster high-quality exports, 5–20× faster local edits, 3–10× faster complex checks and warm previews under 100 ms. These are campaign targets.
- For each change, compare identical inputs and settings on one machine. Separate cold and warm runs. Alternate baseline and candidate, report median of at least five pairs and track tail latency, memory and file size where relevant. Run one GPU benchmark at a time.
- Keep a change if its benefit exceeds run variation and justifies its complexity. Record partial progress separately from a target hit. Reject regressions. Hold inconclusive results. Correctness fixes must remove a demonstrated failure.
- Require identical diagnostics and raw frames for equivalent paths, including shuffled frame order. Check color, alpha, timing, audio sync and decoded quality for exports. Keep alternate codecs experimental until quality is verified.
- Cod owns decisions. Small swarms investigate and test independently. Update this file and the board after each experiment. Yep reviews the plan and final diff with evidence. Resolve findings before any GitHub push.

## Acceptance tests

1. **Reproducibility first.** Require exact RGBA and I420 on repeated, reordered and chunked draws on the same backend. Unexplained production drift blocks adoption of 01, 05, multi-worker changes in 06 and frame reuse in 12–13. Other experiments can proceed. Check-only changes require identical diagnostics against the parent with normal and isolated GPU draws. Rendering changes also require repeatable isolated pixels on each affected scene and a same-order production comparison with no unexplained new differences.
2. **Timing.** Compare each change with its parent and the combined release with `27905ad`. Use promo and edit for high exports, promo tagline for local edits, counters for checks and 480 px promo and hello previews for latency. Require warm p95 below 100 ms over 100 requests per scene. Reserve fog, charts and transitions for step 16.
3. **Controls.** Cold means a fresh process with OS, driver and bytecode caches left intact. Warm means one discarded pass in the same process. Disable profiling. Archive commands, raw pairs, versions, power settings, clocks and temperatures. Measure baseline noise as median absolute deviation. Require median paired savings above twice that noise and a positive lower 95% bootstrap confidence bound. Treat savings below 5% as inconclusive. For noisy results, extend once to 15 total pairs per workload and mode, then hold if still inconclusive. Report median paired speedups.
4. **Export.** Compare decoded SSIM against the same source. Mean, fifth percentile and worst frame must each match or beat the reference encode. Sweep hardware constant-quality settings against x264 CRF 16 medium at no larger size. Inspect glyphs, gradients and motion. Match frame counts, presentation timestamps, color range, matrix, chroma siting and tags. Allow at most 1 ms additional audio offset. Compare raw RGBA and decoded ProRes 4444 alpha exactly.
5. **Cache safety.** Compare against clean renders after replacing assets or fonts with identical names, sizes and timestamps, changing camera, masks, blends, cues, dimensions, fps, color or engine version. Verify content keys, explicit RAM and disk limits, eviction and fallback.
6. **Release.** Run the full suite, combined benchmarks and fidelity tests. Check CPU and non-NVIDIA fallbacks, document unavailable hardware and restrict claims to tested systems. Keep experimental paths opt-in with fallback. Submit the final diff, raw evidence and commands to Yep before pushing.

## Work queue

IDs match the original review. Each row names the experiment and its comparison.

| ID | Test | Decision |
|---|---|---|
| 17 | Hash repeated and shuffled promo frames before encoding | Keep isolated control. Hold frame reuse. |
| 18 | Repeat cold and warm promo, edit and stress benchmarks | Keep, six calibration checks passed |
| 19 | Inject pixel, alpha and timing differences to test detection | Keep, 22 tests passed |
| 03 | Compare readbacks, warnings and time on counters and promo | Keep. Both warm checks hit target. |
| 01 | Edit one tagline and compare reused spans with full export | Hold. 156 default mismatches. |
| 02 | Compare x264 and hardware encode at matched decoded quality and size | Reject. 0/12 passed after correcting YUV scores. |
| 04 | Measure active-layer indexing on 2,000 layers and short scenes | Hold. Dense fallback needs investigation. |
| 05 | Reuse static backgrounds and test masks, blends and camera changes | Hold. Eligible clips matched, controls drifted. |
| 06 | Sweep worker counts on cold and warm 2D, footage and 3D jobs | Hold. Worker rankings changed. |
| 07 | Compare GPU media handoff with current I420 path on two clips | Hold. No reliable CUDA export gain. |
| 08 | Batch glyphs and compare split text at subpixel boundaries | Hold. Small gains limited to long strings. |
| 09 | Pipeline readback and compare transparent motion blur | Hold. Exact alpha, no speed gain. |
| 10 | Time mesh uploads and GPU stalls on model and import scenes | Reject mesh cache rewrite. |
| 11 | Measure bounded CPU blur against full effects on split text | Keep existing CPU bounds. |
| 12 | Repeat check and look in one session, then replace an asset | Keep still-image freshness fix. Hold session expansion. |
| 13 | Compare scene patches with full reload after cue and font edits | Reject parse-only shortcut. |
| 14 | Compare edit previews with full checks for missed defects | Keep full checks. Warm draw p95 3.41 ms hello, 3.84 ms promo. |
| 15 | Validate stage profiles against wall time and measure overhead | Keep profiling opt-in. Overhead inconclusive. |
| 16 | Compare automatic choices with manual winners on unseen scenes | Hold automatic retuning. |

## Initial measurements

Windows, RTX 5060 Ti, Python 3.14.4. Exploratory measurements only.

- Promo high-quality export took 4.92 s and edit took 4.13 s (three-run medians). Two edit workers took 5.51 s. Keep one as the baseline.
- Checking 100 counters took 2.43 s with 200 full-frame reads totaling 1.66 GB. Promo took 1.01 s with 72 reads.
- Two unchanged promo passes differed on 157 of 1,038 I420 frames, 731–887. Samples 800 and 887 differed by one level. This 157-frame repeat comparison is separate from the 156 mismatches after the tagline edit. Large glyphs reproduce the drift. Diagnostic isolation removes it, production still exhibits it.

## Review

Yep conditionally approved the initial plan on 2026-12-17. The criteria above incorporate the review. Yep reviewed the revised criteria and accepted the isolated promo reference for non-reuse experiments. The restrictions above reflect that review. Yep reviewed the supplied implementation and test diffs in sections and approved the final report for the feature branch. This was static review. Cod ran the tests. The release retains the validation and still-image changes, with benchmark tools and regression tests.

### Release checks

- **Provenance.** Combined run against `27905ad`, engine `227cad4`. The launch script carried an outdated `5c43732` label. The run started at 10:40 EST after `227cad4` at 10:36. No engine edits followed. `git diff --exit-code 227cad4 -- kinescript` passed, including at extension time. The later `82d1211` commit changed only the scoring tool and tests.
- **Coverage.** The matching diagnostic hashes cover counters and promo only. They do not establish the contrast fix, which has a separate regression test and the 40-scene comparison against `cf1284c`.
- **Validation.** Counters reached 3.13× cold and 5.96× warm in five pairs per mode. Promo reached 3.78× warm after extending to 15 pairs per mode.
- **Variation.** The planned extension applied to noisy results only. Promo warm runs shifted from 2.28× in pairs 1–5 to 3.97× in pairs 6–15. Cold promo measured 1.45× with a 1.5–82.6 s baseline range. Its median saving of 845 ms fell short of the 3,780 ms threshold, twice the 1,890 ms baseline MAD, even with a positive lower confidence bound. Intervals use a percentile bootstrap of median savings in milliseconds. With five samples, p95 is the largest observation. Treat these results as machine-specific.
- **Exports.** High quality, 15 alternating pairs per mode against `27905ad`. Each speedup is the median of baseline time divided by candidate time within each pair. Edit 1.03× cold, 1.07× warm. Promo 1.03× cold, 1.00× warm. All four savings intervals cross zero. No demonstrated speedup. Render reports showed audio and the expected frame counts (312 edit, 1,038 promo). Promo file sizes varied. These counts do not establish decoded equivalence. No encoder or worker policy change.
- Synchronized isolated promo audit passed all 1,038 frames on both RGBA and I420 across repeat, shuffle and chunks. This is a diagnostic control only.
- The post-review suite at `82d1211` passed 1,705 tests in 195.69 s. One permissions test skipped because this Windows setup still allowed writes. The new fidelity checks at `82d1211` passed 22 focused tests. Compare decoded planar YUV samples with color tags checked separately. Implicit RGB conversion and hidden WebM alpha are unsupported. The 12 encoder comparisons were rerun after this correction.

- Review fixes at `e120bea` and `227cad4` preserve the MediaError fallback on unreadable images and report text readback failures as render diagnostics. The two unreadable asset tests and the readback test failed before the fixes and passed afterward. Yep cleared the image handling and diagnostic wait in static review. Yep also reviewed the corrected encoder data. See [combined timing evidence](performance-evidence.json) for all release pairs.

- Yep flagged the I420 stream's queued readback. The isolated diagnostic now waits for outstanding work before freeing resources. Production GPU behavior is unchanged. Repeated, shuffled and two-chunk hashes match across 180 frames each of flipbook, vector and confetti in both formats.
- Run `python -m pytest -q --ignore=scratch` from the repository root. Untracked scratch copies otherwise collide with test discovery. All tracked tests live under tests/.
- Hardware coverage is limited to this Windows CPU and NVIDIA GPU. Non-NVIDIA GPU behavior remains unverified.

### First experiments

- **17 — Keep an isolated reference.** GPU drift reproduced on static “288” and the promo counter at size 260. Hiding only the large counter eliminated the drift. Sharing typefaces passed eight same-order comparisons but failed four of five probes after shuffling or splitting. Outlines changed edge values by up to 167 levels. Reject both changes.
- **17 — Production reuse on hold.** Fresh processes rendered frames 720–887 in order, shuffled and in two chunks. The shuffled run differed on 151 RGBA and 148 I420 frames. Both split runs differed on 84. Resetting GPU resources per frame eliminated all differences across all 1,038 frames in both formats. This control took 1.63 s versus 0.92 s in an exploratory section run. Use it for comparisons only. Default rendering remains unchanged.
- **19 — Keep.** All 22 fidelity tests passed after review, including a one-byte change under transparency, high-depth ProRes alpha, SSIM regressions, timestamps, color tags and audio start offsets. Stream offsets cannot detect misplaced sounds inside the track.

Reproduce from the repository root with the project Python.

```sh
python -m bench.frame_order marketing/promo.json --first 720 --end 888
python -m bench.frame_order marketing/promo.json --isolate
python -m pytest -q tests/test_frame_order.py tests/test_paired.py tests/test_fidelity.py
```

### Timing calibration

**18 — Keep.** Five alternating pairs in each mode on identical code. All six comparisons gave no decision after adding a 5% floor. Without it, the warm counter check produced a false slowdown. Timings on this machine include occasional long stalls. [Raw paired timings and commands](performance-evidence.json) include initial GPU clocks and temperature.

| Workload | Cold median ± MAD | Warm median ± MAD |
|---|---|---|
| Counter check | 2,899 ± 66 ms | 2,298 ± 16 ms |
| Edit, high quality | 5,548 ± 202 ms | 4,499 ± 369 ms |
| Promo, high quality | 7,261 ± 638 ms | 4,940 ± 227 ms |

### Readback candidate

**03 — Keep.** Read only the text rectangle, skip unused reads and reuse the complete layout at consecutive identical timestamps. Checked every top-level example, the promo and the 100-counter scene against `cf1284c`. All 40 diagnostic records matched in normal GPU mode and with resources cleared before each draw. Five new CPU tests and seven targeted GPU tests passed. All four comparisons passed the timing criteria. Warm runs reached the 3–10× goal and cold runs improved but fell short. Each median speedup uses five paired ratios.

| Check | Baseline median | Candidate median | Paired speedup |
|---|---|---|---|
| 100 counters, warm | 3,057 ms | 374 ms | 7.13× |
| Promo, warm | 839 ms | 214 ms | 3.92× |
| 100 counters, cold | 2,943 ms | 1,026 ms | 2.95× |
| Promo, cold | 1,555 ms | 1,022 ms | 1.57× |

### Tagline edit

**01 — Hold.** Changed “diff” to “edit” and replaced a conservative 69-frame I420 span, 45–113 inclusive, of 1,038. One frame inside the span did not change. The default path disagreed with 156 frames of the new full render, starting at 731. The isolated control matched every frame and only 68 source frames changed. One isolated update took 0.447 s versus 9.087 s to redraw and compare all frames. These exploratory times exclude encoding. Raw frame storage was 3,228,595,200 bytes. No reuse enabled.

### Encoder screen

**02 — Keep x264.** None of 12 scene and quality combinations using H.264 NVENC P7 passed both file size and decoded SSIM criteria. With corrected YUV scoring, all six footage settings lost on worst-frame SSIM. Only Q20 on promo met the mean, fifth percentile and worst-frame SSIM targets. It needed 5.61 MB versus 2.72 MB. All smaller-than-reference files lost quality on all three metrics. The screen used identical uncompressed frames, left chroma siting and no audio. On edit, the worst score at frame 250 rose as Q increased. The cause is unresolved. An initial center-sited trial was discarded. No speed claim or codec change.

### Sparse timelines

**04 — Hold.** Split sparse timelines into at most 128 time intervals. Keep the original draw order, exact visibility checks and a limit of eight references per layer on average, up to 65,536 references total. Dense, tracked, masked, 3D and motion-blurred scenes bypass indexing.

- The 2,000-layer sparse fixture held 4,000 references. All 120 GPU frames matched the parent in RGBA and I420, including shuffled and split access and isolated GPU draws. The original stress fixture and a 16-layer control used the full scan and matched in both formats. The boxed contact sheet and ten focused tests passed.
- At 480 px wide the warm sparse preview improved from 341 ms to 254 ms for the entire sequence, 1.34× paired. Cold timings remained inconclusive after 15 pairs. The short control recorded no conclusive change. Dense warm medians after 15 pairs were 3.65 s original and 4.32 s prototype. The apparent loss failed the noise threshold but the confidence interval favored the original. Withdrew the prototype pending investigation.
- Reproduce the dense fixture with `bench.stress.layers_2000()`. The short control takes its first 16 layers. For sparse, set each zero-based layer i to start at `(i % 119) / 30` for `1 / 30` second with y at `60 + 24 * (i // 50)`, removing its enter motion. Time all frames with `bench.workloads` operation `preview`.

### Composites and workers

- **05 · Hold.** Snapshot two settled layers and draw the rest over them. Explainer frames 66–179 had 113 hits. The opaque and transparent held-layer fixtures without blur each had 14 hits on frames 15–29. Exact RGBA and I420 across normal, shuffled and two-chunk draws in both GPU modes. Zero-hit controls still drifted on default GPU draws (camera 180/180, promo frames 720–887 up to 158/168). Isolation removed drift. No speed claim.
- **06 · Hold.** High-quality MP4 screen, seconds cold/warm per worker count. Promo 1 worker 16.938/6.675 and 4 workers 6.675/8.328. Both 6.675 readings were confirmed in the log. Edit 1 worker 18.34/14.72 and 2 workers 7.20/12.65. Model 1 worker 18.90/13.19 and 6 workers 5.93/16.28. All 12 frame counts passed. Single passes show unstable rankings. Order drift blocks changing defaults.

### Media and alpha

In the evidence JSON, decode07 and alpha09 pairs are baseline then candidate milliseconds. Decode pairs 6–15 are the extension with separate starting clocks.

- **07 · Hold.** In the VideoSource FFmpeg pump on edit, insert `-hwaccel cuda -hwaccel_output_format cuda` before input, prepend `hwdownload,format=nv12,` to the filter chain. Also screen d3d11va/d3d11. Both matched all 312 rendered I420 frames across two clips. One-worker high export versus software decode over 15 CUDA pairs per mode gave 1.005× cold and 1.033× warm. Both savings intervals span zero. These paths download to host memory. Direct texture handoff needs a different interface from the FFmpeg pipe and remains untested.

- **09 · Hold.** Double-buffer async readback after straightening RGBA for motion blur. Held transparent fixture (six samples, 36 frames) and blur-alpha (126 frames) matched raw bytes in normal and shuffled order on both default and isolated GPU runs. Decoded ProRes alpha and probe metadata matched. Fifteen alternating in-process MOV pairs each, including encoder startup. Median paired speedups 0.975× and 1.001×. Neither justifies more complexity.

### CPU text screens

- **08 · Hold.** The renderer already batches homogeneous glyphs. An in-memory shortcut skipping extra per-unit work matched 552 CPU comparisons including 63 subpixel boundary cases, fractional scales, animated offsets and fallback. Median ms baseline → trial for 32 characters 0.402 → 0.421, 256 characters 2.045 → 1.882, 256 animated 2.087 → 1.869 and rotated fallback 3.491 → 3.581. Exploratory long-string gain only. No GPU or end-to-end claim.
- **11 · Keep current bounds.** Compare CPU renders to a renderer with `_blur_bounds = lambda *args: None`. Ten alternating warm pairs per scene. Bounded won 20/20. Median paired speedup 3.15× on 320×180 transparent stroked italic split text (frames 0, 7, 19, 38) and 1.55× on sweep at 0.25 scale (15, 45, 75, 105). Eight exact RGBA comparisons, 41 bounded operations, three regression cases passed in `tests/test_rendering.py::test_blurred_letters_match_their_unbounded_layer`. Existing benefit only.

### 3D costs

- **10 · Reject mesh cache rewrite.** Warm frame 0, then time 100 evenly spaced GPU RGBA draws. Model median/p95 6.85/40.16 ms, import 7.25/12.60 ms. Wrapping gl3d._buffers with perf_counter_ns measured just 2.55/1392 ms and 1.03/798 ms respectively, four and one allocations, no vertex rewrites. Under 0.2% host time. Readback includes GPU waits. Device-side attribution needs GPU timers.

### Agent edit loop

- **12 — Hold expansion.** On CPU, replacing a 48×32 BMP while retaining path, length and timestamp left the previous red preview in a warm process. A fresh process and cache clearing both produced the new blue image. All check diagnostics matched. Fixed still-image and SVG lookups across new renderers using source bytes. Each process cache holds up to 64 keys of at most 1 MiB each, excluding decoded data and paths. Larger files skip that cache. Each renderer holds up to 64 stills and 64 bitmaps, assuming files stay fixed during rendering. No change to video, model, audio or font versioning. All 20 freshness tests and a CPU check/contact-sheet red → blue → red sequence passed. All 13 replacement cases failed on the old implementation, including a BMP padded over 1 MiB. The old package received a test-only 1 MiB size constant for fixture generation. Flipbook check clean, boxed sheet inspected. Parent and candidate hashes matched for all 180 frames each of flipbook, vector and confetti in RGBA and I420, normal and isolated GPU.
- **13 — Keep full reload.** Over 15 paired CPU batches, patching a parsed specification and rebuilding the scene won only 7 times for each edit. Median patch versus reload was 23.19 versus 22.39 ms for a cue change, 24.94 versus 22.58 ms for a font change. Sampled properties, timing and diagnostics matched. No pixel equivalence claim.

- **14 · Reject preview-only validation.** Warm a GPU renderer at width 480 on frame 0. Time 100 evenly spaced frame calls including readback. Hello median/p95 0.66/3.41 ms and promo 1.21/3.84 ms, below 100 ms for drawing alone. Excludes loading, transport and PNG encoding. On a 160×90 CPU scene at 30 fps with text “Test” size 20, change x from 60 to 5 only after 1 s. Frames 0 and 15 matched the original while frame 45 differed. Full check caught text-offscreen at 1–2 s.

### Stage timing and automatic selection

- **15 · Keep profiling opt-in.** Time setup, next I420 frame, FFmpeg pipe write and close on single-process standard exports after one warmup. Five alternating pairs per scene. Median stage milliseconds 6/325/164/79 on hello and 8/2047/225/67 on edit. Per-run totals within 0.034% of elapsed time. Bootstrap 95% intervals for median paired savings (timer-off wall time minus timer-on wall time) included zero (−27 to +666 ms and −536 to +735 ms). This measures host waits with overlapping stages. No default instrumentation or overhead claim.
- **16 · Hold automatic retuning.** One high-quality screen each, default then one then two workers. Seconds for fog 3.89/2.84/2.01 (default six), charts 0.94/0.82/0.76 (one), transitions 3.14/2.38/3.74 (one). The default ran first. Even identical one-worker settings gave different times on charts and transitions, so run order and noise confound this comparison. Frame counts matched across all nine exports. Output sizes varied by worker count. Two workers did not win consistently, and 17 still blocks promotion. No new selector.

### Earlier validation trial

**Correctness prerequisite.** A partially covered label could name a foreground cover as the background responsible for low contrast. Reproduced on `27905ad`, corrected separately in `cf1284c`. The optimization comparison in 03 uses that corrected parent.

- **03 — Partial.** In-memory trial before review on the original validation path, superseded by the measured comparison against `cf1284c` above. Move the overlap check before full readback and skip unused draws for unobstructed boxed or unfilled text. One warm-up then five alternating pairs, excluding scene load. All diagnostic objects matched. Promo reads fell 72 → 27 and counters 200 → 100. Below the 3× goal. Median paired speedups were 1.98× and 1.58× respectively. Retest after calibration before adoption.

| Check | Baseline seconds | Trial seconds | Ratio of medians |
|---|---|---|---|
| Promo | .8625, .9194, .9335, .9466, .9270 | .4363, .4633, .4555, .4792, .4535 | 2.04× |
| Counters | 2.9240, 2.7762, 2.8851, 2.5664, 2.4056 | 1.7234, 1.7092, 1.8218, 1.7656, 1.7142 | 1.61× |
