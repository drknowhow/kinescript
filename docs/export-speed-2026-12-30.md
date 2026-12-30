# Faster exports, 2026-12-30

Old is `c4871df`, whose engine is that of 2.5.2, plus the draw-on fix. Windows 11, Core Ultra 7 265 (20 threads),
RTX 5060 Ti, ffmpeg 8.1.2. Other programs loaded the PC throughout, so runs alternate old and new, and the ratios
are worth more than the seconds. Seconds are medians; the range is the paired ratios. The `-q high` rows here still use
x264's `medium` preset on both sides.

## Results

| Render | Old | New | Paired ratio | CPU s | Peak committed MB |
|---|---|---|---|---|---|
| promo, `kine render` | 5.00 s | 3.75 s | 1.25x (0.75-2.26), 9 pairs | 27.2 to 17.6 | 6269 to 1893 |
| promo, `-q high` | 11.07 s | 7.09 s | 1.41x (1.01-3.74), 7 | 38.8 to 31.6 | 7226 to 2183 |
| promo at 60 fps, 2076 frames | 10.99 s | 6.02 s | 1.85x (1.17-2.14), 5 | 43.2 to 38.5 | 6180 to 3750 |
| edit | 3.56 s | 4.37 s | 1.02x (0.58-1.38), 7 | 13.9 to 14.8 | 2054 to 2041 |
| edit, `-q high` | 5.50 s | 4.23 s | 1.16x (1.06-1.33), 5 | 39.9 to 40.2 | 2352 to 2370 |
| charts | 1.43 s | 1.35 s | 1.05x (0.99-1.15), 7 | 2.8 to 3.1 | 1844 to 1813 |
| hello | 1.34 s | 1.31 s | 1.00x (0.99-1.10), 7 | 3.8 to 3.8 | 2010 to 2017 |
| promo, warm process | 2.05 s | 1.98 s | 1.03x (0.87-1.18), 11 | | |
| edit, warm process | 1.66 s | 1.51 s | 1.10x (0.92-1.14), 9 | | |
| charts, warm process | 0.67 s | 0.55 s | 1.24x (0.80-1.76), 11 | | |

The 60 fps row ran with two processes set by hand; `ONCE` picks two there since. Decoded video is identical, old
against new with one process, on hello, charts, edit, model and promo.

## What changed

- Frames go to the encoder from a thread (`output._Feed`), so drawing no longer waits for the pipe (0.7 ms or more of
  the 2.8 ms a promo frame took).
- `kine render` stays in one process up to 2,000 frames of 2D without footage. `kine mcp` keeps its warm processes.
- The loaded scene is drawn as it is, not loaded again (0.17 s of repeated ffprobe on edit).
- ffmpeg's version is asked for once, in a thread (40 ms). Finished workers are ended, not waited for (about 0.2 s).
- Decoders write into a 1 MB pipe (reading a 1080p frame: 1.95 to 1.08 ms in isolation, on Windows). Linux gets the same
  size where its limit allows; the gain there is not measured.
- Every ffmpeg and ffprobe has its own empty stdin. They inherited it: under `kine mcp` a footage render ate bytes of
  the requests waiting there. Old: 1 of 40 pings lost, in each of 2 tries. New: 0 of 120.

## `-q high`: x264 `faster` in place of `medium`

x264 at CRF 16, 936 frames of edit, promo, hello, kinetic and confetti:

| Preset | MB | CPU s | Mean VMAF against medium |
|---|---|---|---|
| medium (before) | 36.7 | 50.7 | |
| fast | 37.4 | 38.9 | 0.00 to -0.07 |
| faster (now) | 35.5 | 29.7 | -0.01 to -0.18 |

With `faster`, whole renders ran 1.69x as fast as the old code on promo (1.32-2.97) and 1.88x on edit (1.43-2.22).
The first percentile of VMAF fell by up to 1.4 points (promo). That misses the rule in
[performance-campaign.md](performance-campaign.md) that no score may drop; the maintainer accepted it for the speed.

## Tried and dropped

- Several x264 encoders at once: no faster than one (300 frames of promo and edit, 126 of hello).
- The calling process drawing a share of the frames beside its workers: no gain over one process cold, slower warm.
- ffmpeg at above-normal priority: 1.1x to 1.2x on a busy PC, taken from the user's other programs.
- Asking Windows not to throttle ffmpeg: no clear gain.
- A larger pipe into the encoder: no change (0.9 ms a frame at any size).
