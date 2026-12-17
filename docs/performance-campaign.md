# Kinescript speed and quality

Cod campaign `kinescript-speed` · Active · Baseline `27905ad` · 2026-12-17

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
| 19 | Inject pixel, alpha and timing differences to test detection | Keep, 18 tests passed |
| 03 | Compare readbacks, warnings and time on counters and promo | Keep. Both warm checks hit target. |
| 01 | Edit one tagline and compare reused spans with full export | Hold. 156 default mismatches. |
| 02 | Compare x264 and hardware encode at matched decoded quality and size | Reject tested NVENC settings |
| 04 | Measure active-layer indexing on 2,000 layers and short scenes | Testing sparse timelines |
| 05 | Reuse static backgrounds and test masks, blends and camera changes | Pending |
| 06 | Sweep worker counts on cold and warm 2D, footage and 3D jobs | Pending |
| 07 | Compare GPU media handoff with current I420 path on two clips | Pending |
| 08 | Batch glyphs and compare split text at subpixel boundaries | Pending |
| 09 | Pipeline readback and compare transparent motion blur | Pending |
| 10 | Time mesh uploads and GPU stalls on model and import scenes | Pending |
| 11 | Measure bounded CPU blur against full effects on split text | Pending |
| 12 | Repeat check and look in one session, then replace an asset | Pending |
| 13 | Compare scene patches with full reload after cue and font edits | Pending |
| 14 | Compare edit previews with full checks for missed defects | Pending |
| 15 | Validate stage profiles against wall time and measure overhead | Pending |
| 16 | Compare automatic choices with manual winners on unseen scenes | Pending |

## Evidence

Windows, RTX 5060 Ti, Python 3.14.4. Exploratory measurements only.

- Promo high-quality export took 4.92 s and edit took 4.13 s (three-run medians). Two edit workers took 5.51 s. Keep one as the baseline.
- Checking 100 counters took 2.43 s with 200 full-frame reads totaling 1.66 GB. Promo took 1.01 s with 72 reads.
- Two unchanged promo passes differed on 157 of 1,038 I420 frames, 731–887. Samples 800 and 887 differed by one level. Hold reuse claims until isolated.

## Review

Yep conditionally approved the initial plan on 2026-12-17. The criteria above incorporate the review. Yep reviewed the revised criteria and accepted the isolated promo reference for non-reuse experiments. The restrictions above reflect that review. Final diff review and GitHub publication remain open.

### First experiments

- **17 — Keep an isolated reference.** GPU drift reproduced on static “288” and the promo counter at size 260. Hiding only the large counter eliminated the drift. Sharing typefaces passed eight same-order comparisons but failed four of five probes after shuffling or splitting. Outlines changed edge values by up to 167 levels. Reject both changes.
- **17 — Production reuse on hold.** Fresh processes rendered frames 720–887 in order, shuffled and in two chunks. The shuffled run differed on 151 RGBA and 148 I420 frames. Both split runs differed on 84. Resetting GPU resources per frame eliminated all differences across all 1,038 frames in both formats. This control took 1.63 s versus 0.92 s in an exploratory section run. Use it for comparisons only. Default rendering remains unchanged.
- **19 — Keep.** All 18 fidelity tests passed, including a one-byte change under transparency, high-depth ProRes alpha, SSIM regressions, timestamps, color tags and audio start offsets. Stream offsets cannot detect misplaced sounds inside the track.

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

**01 — Hold.** Changed “diff” to “edit” and replaced I420 frames 45–113 of 1,038. The default path disagreed with 156 frames of the new full render, starting at 731. The isolated control matched every frame and only 68 source frames changed. One isolated update took 0.447 s versus 9.087 s to redraw and compare all frames. These exploratory times exclude encoding. Raw frame storage was 3,228,595,200 bytes. No reuse enabled.

### Encoder screen

**02 — Keep x264.** None of 12 H.264 NVENC P7 settings passed both file size and decoded SSIM criteria. The smallest tested quality pass on footage took 70.7 MB versus 36.1 MB for x264, and the promo took 5.61 MB versus 2.72 MB. All smaller-than-reference files lost quality on all three metrics. The screen used identical uncompressed frames, left chroma siting and no audio. An initial center-sited trial was discarded. No speed claim or codec change.

### Earlier validation trial

**Correctness prerequisite.** A partially covered label could name a foreground cover as the background responsible for low contrast. Reproduced on `27905ad`, corrected separately in `cf1284c`. Compare optimization diagnostics against that corrected parent.

- **03 — Partial.** In-memory trial before review. Move the overlap check before full readback and skip unused draws for unobstructed boxed or unfilled text. One warm-up then five alternating pairs, excluding scene load. All diagnostic objects matched. Promo reads fell 72 → 27 and counters 200 → 100. Below the 3× goal. Median paired speedups were 1.98× and 1.58× respectively. Retest after calibration before adoption.

| Check | Baseline seconds | Trial seconds | Ratio of medians |
|---|---|---|---|
| Promo | .8625, .9194, .9335, .9466, .9270 | .4363, .4633, .4555, .4792, .4535 | 2.03× |
| Counters | 2.9240, 2.7762, 2.8851, 2.5664, 2.4056 | 1.7234, 1.7092, 1.8218, 1.7656, 1.7142 | 1.61× |
