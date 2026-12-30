# Changelog

## 2.5.3 (2026-12-30)

- Faster exports, with the same frames ([measurements](docs/export-speed-2026-12-30.md)). Frames go to ffmpeg from a
  thread, so drawing no longer waits for the encoder to take them, and `kine render` draws up to 2,000 frames of 2D
  without footage in one process. Against 2.5.2 on a busy PC, the launch video at standard quality rendered 1.25× as
  fast (median) with 70% less memory. Short scenes and renders in a warm process gained little.
- `-q high` encodes with x264's `faster` preset instead of `medium`, still at CRF 16. Over five scenes the files were
  3% smaller and the encoder used 41% less CPU. Mean VMAF fell by at most 0.2 points, and the first percentile by up to
  1.4 on the launch video. With both changes that video rendered 1.69× as fast at `-q high`.
- `kine mcp`: a render with footage could swallow part of a request that arrived meanwhile, which then failed as a
  parse error. ffmpeg and ffprobe no longer read the server's input.
- `draw` shows every part of a path of several parts while it draws on. Only the last part showed until the end.

## 2.5.2 (2026-12-17)

- `kine check` reads only the text regions it needs and reuses layout information at the same
  timestamp. In [paired benchmarks](docs/performance-campaign.md), warm checks ran 5.96× faster
  on 100 counters and 3.78× faster on the promo. These gains apply to validation. Export timings
  showed no reliable improvement.
- Contrast warnings now identify the layer behind partially covered text. Failed pixel reads
  return a render diagnostic.
- New renders pick up replacement images and SVGs even when their path, file size and modification
  time stay the same.

- Kinescript Sans is the default font. Text with no `font` and no theme font, the `"sans"` alias, the components'
  body and display faces and the built-in brand now draw in Kinescript Sans instead of Space Grotesk. It has
  Regular (400) and Bold (700): weight 600, the text default, and 800 draw Bold; 500 draws Regular. A character it
  lacks (Latin Extended-A such as `ş` or `ł`, `©`, `°`, Greek) is drawn in a system font that has it, as before for
  any face. Space Grotesk is still bundled: `"theme": {"font": "Space Grotesk", "fontDisplay": "Space Grotesk"}` or
  `"font": "Space Grotesk"` on a layer gives the old look. Videos already rendered do not change; a scene with no
  font that is rendered again does.
- A layer turned exactly edge on (`rotateY` or `rotateX` at 90 degrees) counts as facing the camera. Its area there
  is zero, and the sign of what rounding left decided before, so `kine check` could warn `mirrored-text` on text
  of one width and not another.
- Render receipts. `kine render` writes `OUT.receipt.json` beside each video or sound file: the Kinescript, ffmpeg
  and skia-python that made it, the render's settings, and a SHA-256 of the output, the scene and every file the
  scene reads (footage, images, sounds and their word times and mouth tracks, fonts, models with the `.mtl`, `.bin`
  and textures they name, an avatar's folder, the brand's folder). It carries no time stamp, so an unchanged render
  on the CPU writes the same receipt and one kept beside the scene diffs cleanly. `kine receipt OUT` reports whether
  the file, the scene and each input still match, and names files the scene reads now that it did not then; it
  exits 1 when anything differs. `--no-receipt` (and `"receipt": false` on `kine_render`, `receipt=False` on
  `kinescript.render`) writes none. A PNG sequence gets none.
- `"kinescript"` at the top of a scene names the versions it needs: `"2.6"` (that or newer), `">=2.6,<3"`,
  `"~=2.6"`. A Kinescript outside them stops with `kinescript-version` as the first error, before the unknown keys a
  newer scene gives an older version, with the `pip install` command as its fix. Versions compare as numbers, so
  2.10 is after 2.9; a number instead of text (`2.10`, read as 2.1) is a `bad-kinescript` error.
- kinescript-kokoro 0.2.0 runs on Python 3.13, with no PyTorch. Where the `kokoro` package is not installed
  (it needs Python 3.12 or older), it runs the same model, Kokoro-82M v1.0, on onnxruntime: kokoro-onnx's export,
  downloaded on first use, with misaki still turning text into phonemes, so `[word](/phonemes/)` links, stress and
  number flags work as before. `KOKORO_ENGINE=torch` or `onnx` picks one. On the ten lines of a 2¼-minute
  explainer, every word's start and end matched the torch engine's to the sample, and the install was about 840 MB
  against 1.7 GB. The export's STFT differs from PyTorch's (the voice about 3 dB louder below 1 kHz and 2 dB
  quieter above it); the plugin replaces three of its weight tensors at load time, after which the two engines
  differ no more than two torch runs do. On 3.13, install with `pip install --ignore-requires-python
  kinescript-kokoro`: misaki declares Python below 3.13 but runs on it.
- The project site's hero is a 32-second reel set to music, `marketing/reel.json`, written by
  `marketing/build_reel.py`: a lit 3D can, a cutaway, kinetic type, charts, three talking presenters, one scene
  in two brand palettes, trimmed and captioned footage, and the scene file that made it, each named by a caption
  with the key that does it. The narrated tour, `marketing/hero.json`, moves to a "How it works" section below.

## 2.5.1 (2026-11-12)

- `kine docs` leaves depth, the camera and model layers to a topic of their own, `kine docs 3d` (`kine_docs`
  topic `3d`), and keeps a short entry in their place that says what they are and where to read about them. An
  agent writing a 2D scene read 85,406 characters, about 21,000 tokens, of which 23,500 were 3D; the reference is
  now 62,628. `kine docs all` prints everything, as before. The `kine_docs` MCP tool and `kine docs --help` list
  every topic: both left out `explainers`. A line of the 3D text printed a line break where it meant to show
  `"\n"`.
- `kine check` reports a camera key that is not a number as a `bad-value` error on the camera, as it does for a
  layer's keys. `"z": [[0, 0], [6, -400], "linear"]`, with the ease after the list instead of inside the last key,
  made check stop with an internal TypeError.

## 2.5.0 (2026-11-12)

- Text split into letters, words or lines draws the units that are only moved, faded or recoloured as runs of
  placed glyphs: one call for each stretch of units that share a colour and an opacity. Every unit was drawn on
  its own, with the canvas saved, shifted and put back round it. A unit that is turned, scaled, blurred, wiped,
  glitched, stroked or laid on a path is drawn in its turn as before, and so is one that moves under a gradient.
  A scene of 40 lines split into 3,248 letters drew a settled frame in 13.9 to 14.1 ms and draws it in 7.8 to 7.9
  (RTX 5060 Ti, three alternating runs of 60 consecutive frames). The frames in which its letters enter are no
  faster, about 155 ms each: every entering letter is blurred in a layer of its own. On the GPU 434 of 444 frames
  of the stress scene and 35 examples are the same to the last pixel; the other ten are frames of
  `examples/3d.json`, text under a camera, where 2 to 207 pixels differ by one level. On the CPU all 62 frames
  compared are the same.
- A process that drew a frame on the GPU, ran `kine doctor` (`cli.main(["doctor"])`) and drew another crashed on
  the second with an access violation. Doctor asks whether models can draw on OpenGL, which sets that up, and
  Skia was not told that its bindings had been replaced. It is told now, wherever that is set up. The `kine`
  command runs doctor in a process of its own, so this showed when `tests/test_cli.py` ran alone on a GPU.
- A model's copies (`repeat`) that move are placed by OpenGL: one copy's mesh is drawn once for each, from a matrix,
  an offset and a colour of its own. They were merged into one mesh on the CPU and sent to the GPU again every frame.
  A frame of 400 rings that turn drew in 21.1 to 21.7 ms and draws in 1.1 (RTX 5060 Ti, three alternating runs of 60
  consecutive frames); `examples/cubes.json` after its build, 2.3 to 2.4 and now 1.3; a 70 s tour of 24 models, 28.2
  to 28.4 and now 14.3 to 14.6. OpenGL places a point in 32 bits where the merge used 64, so a pixel on a copy's
  outline can fall the other way: over eight frames of `cubes.json` two pixels of one frame differ, on the rings 34
  to 58 pixels of a frame's 921,600 (at most four of them by more than 8 levels of 255), and over twelve frames of
  the tour none to three. Copies are merged, and draw exactly as before, when they hold still, while the model is
  drawn in part (`draw`, a `build`), with `transparency`, a `ground` shadow, a point light or a camera `aperture`,
  in a stage that casts shadows, and for `kine check` and `--boxes`.
- A model's ground shadow is kept between frames. Its outline on the floor is worked out again only when the model's
  points, where the layer is placed or the light it is cast along change, and its blurred picture is drawn again
  only then, or when fog leaves it less dark. Skia blurred the outline on the CPU for every model on every frame. A
  frame of `examples/fog.json`, whose 14 pillars stand still while the camera moves, drew in 30.3 to 30.8 ms and
  draws in 8.7 to 9.2 (RTX 5060 Ti, three alternating runs of 60 and 90 consecutive frames). The frames are the
  same to the last pixel: all 180 of `fog.json`, `import.json`, `stage.json`, `lights.json`, `edges.json` and
  `reflections.json` on the GPU, and a sample of 30 to 45 of the first three on the CPU. A model that moves or
  turns draws its shadow each frame, as before.
- A stage's models that follow one another are merged on OpenGL as each is drawn, and the stage is handed what they
  come to as one child. Each model was handed to Skia and merged into the stage on its own. A model joins the run
  before it when it is solid wherever it draws and nothing of its layer comes between it and the stage: it has no
  `transparency`, `ground` shadow, opacity below 1, blur or other effect. A model that is only washed (`wash`, as
  a tour washes what it is not showing) joins too: the wash is mixed in as the model is merged, where a layer the
  size of the frame was opened for each. A frame of a 70 s tour of 24 models drew in 14.5 to 15.0 ms and draws in
  7.9 to 8.4 (RTX 5060 Ti, three alternating runs of 60 consecutive frames); a membrane scene of ten models, 5.7 to
  5.8 and now 3.3 to 3.5; `examples/shapes.json`, 5.2 and now 3.5 to 3.8; `product.json`, 6.1 to 6.3 and now 4.9
  to 5.1; `textures.json`, 3.5 to 4.0 and now 2.8 to 3.0. A stage whose models each need a merge of their own
  (`examples/stage.json`: a ground shadow) takes the time it took. The frames are the same to the last pixel on
  the GPU: 40 of the tour, 20 of the membrane scene and 8 of each of 35 examples.

## 2.4.0 (2026-11-11)

- `kine check` and `kine look --boxes` draw models on OpenGL wherever a render does; they drew every model with
  Skia. The boxes, the triangle count and the warnings come from the same triangles as before and are unchanged,
  and check now measures contrast on the pixels a render makes. On a 14 s scene of ten models `kine check` took
  36 to 53 s and takes 5.3 to 5.7 (RTX 5060 Ti, alternating runs on a busy machine); on a 70 s tour of 24 models
  sampled every 2 s, 183 s and now 22; `kine look --boxes` of that tour, 33 to 52 s and now 9 to 14. `--wire` still
  draws with Skia.
- A stage's shadow map is drawn on OpenGL wherever its models can be: what casts goes through a depth buffer along
  the key light, from the buffers the models were drawn from. Skia drew it from every caster's triangles, sorted
  and handed over a point at a time, which cost more than drawing the models. The shadows are the same: on
  `shadows.json`, `character.json`, `focus.json` and `product.json` no pixel of five sampled frames differs. A frame
  of `character.json` drew in 13 to 16 ms and draws in 3.2 to 3.8 (RTX 5060 Ti, six alternating runs); `shadows.json`
  8.2 to 11.5 and now 3.5 to 3.9; `focus.json` 9.6 to 17.9 and now 4.6 to 5.0; `product.json`, whose three textured
  models drew with Skia until the next change, 100 to 110 and now 77 to 82. A whole render of `character.json` (6 s)
  took 2.4 to 2.7 s and takes 2.1. With `KINE_3D=skia`, `--wire` and on the CPU backend the map is drawn as before.
- Textured models draw on OpenGL: a layer's `texture` (an image, a video or a group), a model file's base colour and
  emission textures, their tint, repeat, offset and tiling. Skia drew them from triangles cut small enough to spread
  the image evenly, in three passes. OpenGL reads the image at each pixel, from a copy with mipmaps that is made once
  for a file and once a frame for a video or a group. A frame of `product.json` drew in 75 to 76 ms and draws in 5.6
  to 6.2 (RTX 5060 Ti, three alternating runs); `textures.json` 15.7 to 16.0 and now 3.4 to 3.7; `screens.json` 5.8
  and now 2.8 to 3.1. A textured plane that faces the camera is within 3 levels of 255 of Skia's at every pixel.
  Turned in perspective, the image sits up to a pixel from where Skia put it, which shows along its sharp edges: over
  five frames of each example the mean difference is 0.03 levels on `product.json`, 0.3 on `textures.json` and 0.2 to
  0.3 on `screens.json`. `kine check` counts triangles and warns `texture-swim` as before, from the triangles Skia
  would cut. A textured model of more than 32 materials or 16 images draws with Skia.
- Models with `transparency` draw on OpenGL when they have no edge lines. The see-through triangles are drawn after
  the solid ones, far to near, over what is there; the solid ones go through the depth buffer as before. Frames match
  Skia's to within one level of 255 on a see-through torus, a box with a ball in it, planes, model files, toon bands,
  glow, an environment and fog. A frame of `glass.json`, one of whose two models has edge lines, drew in 7.2 to 7.9
  ms and draws in 4.6 to 5.0 (RTX 5060 Ti, three alternating runs); a high-detail see-through torus and sphere,
  30.0 to 30.8 and now 5.0 to 5.7. A see-through model with `edges` still draws with Skia: OpenGL finds lines on the
  nearest surface, and the lines of what shows through would be lost. A textured model draws solid whatever its
  `transparency`, as before, and now on OpenGL.

## 2.3.0 (2026-11-11)

- Model layers draw on OpenGL on the GPU backend when moderngl is installed (`pip install "kinescript[gl]"`). A model's
  mesh goes to the GPU once, and each frame draws it through a depth buffer, shaded by the same formula as before;
  edge lines are found from each pixel's depth and normal. A cel-shaded scene of 76,632 drawn triangles went from
  155-193 ms a frame to 5-9 ms (RTX 5060 Ti), and a 14 s clip rendered at 88.6 fps instead of 20.8. Parts of one
  model that cut through each other now meet at a clean edge instead of a stepped one.
- A model with a texture (or a model file's emission texture), transparency, explode or `"edges": "all"` still draws
  with Skia, as do `kine check`, `--wire` and the CPU backend. `KINE_3D=skia` keeps every model on Skia; `KINE_3D=gl`
  makes it an error when OpenGL cannot run.
- `kine doctor` reports `"models": "opengl"` or `"skia"`, with a note when a GPU is there but moderngl is not.
- A model's `"cut": {"from", "at", "cap"}` takes off one side (front, back, left, right, top or bottom) up to `at`
  (0 to 1, animatable) and closes the opening with a flat face. A hollow stays open, and a part inside another shows
  its own colour on the cut while the outer face takes `cap`. The cut is mesh geometry, so OpenGL and Skia draw it
  alike, as do copies.
- `repeat` takes `"spread"`: seeded places in a disc, on a ring or in a box (any layer), and for a model in a ball
  or on its shell, kept `gap` px apart and out of the balls in `avoid`. The same seed gives the same places on every
  run, and each copy's own `x`, `y` and `z` move it about its place.
- A tube can run in depth: through `"points"` (`smooth`, `closed`), along a seeded random `"walk"`, or as `"rays"`
  out from its middle, which `draw` grows together. Rings are carried along the line without twisting, so a tube
  along `d` is the same mesh as before.
- `"pin": {"layer": "cell", "at": [x, y, z]}` places a top-level layer each frame where that point on another layer
  is on screen, through that layer's keys, its parents' and the camera. `use: "callout"` takes it, for labels that
  follow a turning model. `kine check` warns `pin-offscreen` when the point leaves the canvas.
- `use: "tour"` makes a guided explainer from a list of stops. Each stop flies the camera to its focus (a layer, or
  a point on one that it follows as the layer turns), zooms and swings round it, and holds while its `say` line
  plays. A stop can also show a `title`/`body` card and a `note` pinned to the focus. `kine voice` speaks the lines,
  and each stop lasts as long as its line. `dim` washes out the models a stop does not focus or `keep`.
  `kine docs explainers` documents it, with a complete scene.
- A camera `target` key may be `{"layer", "at"}`, a point in that layer's own space.
- `wash` (0 to 1, animates) mixes any layer toward the canvas background and keeps it opaque, so what sits at the
  back of a shot recedes without the layers behind it showing through.

## 2.2.0 (2026-11-08)

- Effect parts: a part with `"effect": true` (and `src`) is hidden until an expression or gesture names it, such as
  sparkles, a sweat drop or motion lines. An expression shows it while it lasts; a gesture shows it over its `dur`, or
  by its own opacity keys. Each showing is its own copy, so frames stay a pure function of their number.
- `kine avatar from-images`: `fx-NAME.svg` (or `.png`, `.webp`) becomes an effect part, and `source.json`
  `expressions`, `gestures` and `effects` (pivots) add to what the pictures make, part by part.
- `kine avatar from-images`: an expression whose patch is cut off above the mouth no longer feathers into the eyes it
  changed; each side's feather stops at what changed.
- Example: `examples/avatars/rin`, an anime presenter from fifteen generated pictures and four SVG effects, with a
  voiced demo and pose sheet on the Avatars page.
- Examples: `examples/avatars/cue`, a robot with a waveform mouth, an antenna that pings and five eye drawings, and
  `examples/avatars/slate`, a clapperboard whose clapper is its jaw and whose board reads CUT on cue. Both are SVG
  parts drawn by `brand/make_mascots.py` and coloured by palette roles; a two-character demo is on the Avatars page.
- `kine look FOLDER`: a part named `label` or `cell` no longer breaks the pose sheet (duplicate layer id).

## 2.1.0 (2026-11-08)

- `kine avatar from-images FOLDER` builds an avatar from generated pictures: a base picture, a blink and mouth
  shapes A to H, each made from the base with an image model. The base's background is keyed out, each variant is
  lined up with it, and the region it changed becomes a feathered patch over the base. The report names a picture
  that changed more than its mouth or eyes (`avatar-source-drift`); `--init` writes `PROMPTS.md`, what to generate.
  `look-left.png` (right, up, down) and `expr-NAME.png` become eye drawings a gaze picks and expressions; a green or
  blue background is chroma keyed with its spill removed; `source.json` takes `height` and `"format": "webp"`; a
  picture of another shape is named (`avatar-source-size`).
- An expression can pick one of a part's drawings (`{"eyes": {"state": "happy"}}`), shown while it lasts. Eyes with
  `left`, `right`, `up` or `down` drawings and no `look` show the one a gaze points to.
- `examples/avatars/maya`: a realistic presenter made with `from-images`, and a demo of her on the Avatars page.

## 2.0.0 (2026-11-07)

Avatars: characters that talk, drawn or 3D, whose mouths follow the voice.

- An avatar is a folder with an `avatar.json`. A drawn one is SVG, PNG or WebP parts on pivots, each drawn at the
  avatar's full size, with eyes that blink and look aside and a mouth of nine shapes (X, A to H; B, E to H fall back
  when missing). `colors` maps SVG piece ids to colours or palette roles. `kine avatar check FOLDER` reports a
  folder's problems and lists what it has; `kine look FOLDER` draws every pose on one sheet with pivots marked.
- A scene draws one with `{"use": "avatar", "avatar": "FOLDER"}`, centred on x and y and `h` (or `w`) pixels tall.
  `say` makes it talk: a line of text (spoken by `kine voice` as the sound `<id>-say`), a sound's id (recorded speech
  too), or a list of them. Other layers cue from its words, such as `"at": "host-say:render"`.
- Mouth tracks: `kine voice` writes a `.mouth.json` beside each voice's words file, with shapes from the backend's
  phonemes where it gives them (Kokoro does) and otherwise from each word's spelling, closing on pauses. With no word
  times the mouth follows loudness. `kine probe scene.json --mouth vo1` prints a track.
- `expressions`, `gaze` and `gestures` are lists on the layer, each at a cue or time. An expression comes on over
  0.2 s and adds to the parts' offsets; gaze moves the eyes to camera, a side, a point or a layer (`"#chart"`); a
  gesture plays its keys.
- Idle life: blinks (sometimes double), small glances and breathing, timed from the layer's id and `seed` so every
  render of a frame is the same, and kept clear of a line's start and a gesture's peak. `"idle": false` stops them.
- `"avatar": "kine:host"` is the built-in starter: a plain friendly figure whose shirt, hair, brows and outline are
  palette roles, with all nine mouths, the expressions smile, happy, think, surprise and sad, the gestures nod, shake,
  tilt, wave, point and shrug, and Kokoro's af_heart voice. `kine avatar new FOLDER` copies it to redraw.
- Brands can name avatars, with a voice and idle settings for each (`"avatar": "brand:host"`), and the brand wizard
  has an Avatars tab.
- 3D avatars: `"model": {"src": "face.glb"}` in place of parts. Mouth shapes, blink and expressions are morph target
  weights by name, gestures are the model's clips, and a gaze turns the model (`look` sets how far).
- Model layers take `morphs` (morph target weights by name, keyframed) and `clips` (the file's clips played once over
  its animation, from a cue, faded in and out). `kine check` names a morph or clip the file lacks.
- `kine check` reports `mouth-approximate`, `mouth-unknown-words`, `mouth-stale`, `avatar-missing-shape`,
  `avatar-gaze-target` and `avatar-gesture-overlap`.
- `kine docs avatars` and `kine docs brands` print those references on their own, and the MCP `kine_docs` tool takes
  a `topic`; the main reference points to both.
- `examples/avatar3d.json` and a generated 3D head (`examples/make_media.py`). `bench/stress.py` has `avatars-4`,
  `avatars-4-quiet` and `avatars-4-still`: on the development machine the drawn avatars render at 1.17x the frame
  time of still pictures of them, and talking costs 1.05x the same avatars at rest. The 3D heads cost what their
  triangles cost to draw, moving or not.
- The site has an Avatars page, the README an Avatars section, and the agent skill a section on avatars.

## 1.9.0 (2026-11-07)

Brands: define a brand once and every video made with it follows it. The plan and its ten steps are in
`docs/PLAN-1.9-BRAND.md`.

- A brand is a folder, `brand.json` plus its `logos/`, `fonts/` and `audio/`. It holds palettes, fonts, text styles,
  chart colours, logos with placements and a minimum size, a logo bug, motion defaults, component styles, an intro and
  outro, sound defaults and a colour grade. A scene uses one with `"brand": "brand"` and optionally `"variant":
  "light"`. The theme resolves as built-in defaults, then the brand, then the scene's `theme`; a part the brand lists in
  `lock` cannot be changed by a scene (`brand-locked`). Scenes without a brand render as before.
- The palette's roles fill the existing theme names, so `$accent`, `$text` and `$surface` work as before, with dotted
  names for the rest (`$charts.series`, `$motion.enter`). Text and counter layers take `"textStyle": "heading"`. The
  built-ins (titleCard, lowerThird, callout, the charts and others) draw in the brand's colours, fonts and styles, and
  brand font files are found by family name. `canvas.bg` defaults to the brand's `$bg`.
- New built-ins: `logo` and `bug` place the brand's logos, using its light or dark version to suit the background.
  `sting` and `endCard` draw the intro and outro.
- `"intro": true` and `"outro": true` on a scene render the brand's intro and outro as their own segments, joined
  before and after the video without moving the scene's times or sound. Either can be a scene file in the brand
  folder, and either can play a sound (a sonic logo).
- Sound defaults by role: a voice takes the brand's speaker, backend and rate unless it names its own, so `kine voice`
  reports `voice-stale` after the brand's speaker changes. Sounds take their role's gain and fades, the brand's mix
  sits under the scene's, and `"music": true` plays the brand's music bed under the whole video.
- A brand's `grade` is every video's default grade; a scene's grade keys go over it unless the brand locks `grade`.
- `kine check` knows the brand: palette roles that are missing, text and chart colours under the contrast they need,
  missing brand files and paths that lead out of the brand folder, logos drawn under their minimum size or with
  another layer inside their clear space. `kine check --brand-strict` also reports colours and fonts that are not the
  brand's.
- The brand library, `~/.kinescript/brands` (`KINE_BRANDS` moves it): `kine brand list|show|init|use|set|replace|
  add-file|remove-file|check|preview|import`. `use` copies a brand into the project's `brand/` and records what it
  copied, so a finished video keeps its brand until you run `use` again, and it refuses to replace a copy edited in
  the project without `--force`. Writes are checked, atomic and refused on a stale `--rev`. Uploaded files are
  checked by content and size.
- `kine brand import BRAND LOGO` proposes dark and light palettes and chart colours from a logo's colours, each
  adjusted until it passes the contrast checks; `--apply` writes them.
- `kine brand wizard` opens a page on `127.0.0.1` for a brand's colours and contrast, type, logos and placements,
  intro and outro, sound, a gallery of the built-ins drawn in the brand, and its raw JSON. It writes through the same
  code as `kine brand` and the new `kine_brand` MCP tool, which can do everything the page does.
- The site has a Brands section with the same scene rendered in a brand's light and dark palettes, and the README a Brands section. The
  agent skill in `skills/making-kinescript-videos` has a section on brands.

## 1.8.0 (2026-11-06)

- `canvas.poster`: the time a rendered video opens on, in seconds or as a cue (`"title.in+0.5"`, a marker, a word).
  Players, feeds and pages show a video's first frame before it plays, and a scene that fades in from its
  background showed an empty one there. With `poster` set, frame 0 of an .mp4, .mov, .webm or .gif is the frame at
  that time, and every other frame stays where it was; the render's result says which frame (`"poster"`).
  `kine render --no-poster` keeps frame 0, and a PNG sequence or a render `--from` after 0 s always does. A top-level
  `poster`, and `thumbnail` or `posterFrame` in canvas, are read as `canvas.poster`.
- `kine still --at poster` (and `kine_still` with `"at": "poster"`) draws the poster frame, for a page's
  `<video poster>`.
- `kine check` warns `blank-first-frame` when frame 0 shows only the background and no poster is set, and
  `blank-poster` when the poster frame shows only the background.

## 1.7.1 (2026-11-02)

- The README and the PyPI page now describe the editor (`kine edit`) and `kine_feedback`, and the project site has an
  Editor section with screenshots of it. `marketing/build_editor_shots.py` takes the screenshots in headless Chrome.
  No code changes.

## 1.7.0 (2026-11-02)

- Kinescript needs skia-python 144.1 or later, and `pyproject.toml` now says so (it said 87). Earlier releases,
  87.9, 138.0 and 144.0.post1 among them, bind `skia.M44` without `Rows`, so any scene using depth (z, rotateX,
  rotateY or a camera) stopped with "a bug in Kinescript" at `space.py:79`. With an older skia-python installed,
  importing Kinescript now fails at once and names the version to install.
- `kine edit scene.json` opens a browser editor for reviewing a scene. Click a layer on the frame to select it, or
  drag it to move it (`x` and `y` are written to the scene file in one save). A right sidebar shows the selection's
  values and a note field, and the frame outlines what it applies to with a tag; text, shapes, captions, groups and
  layers drawn onto a screen or card face can all be picked. Under the clip, one lane per layer shows its in and out
  time, lit while it is on screen, with an eye that hides it in the preview only (the scene file is not changed;
  `/frame` and `/hit` take `hide=id,id`). Layers, sounds and notes are colour-coded by kind, with filter chips to
  hide a kind. Ctrl+wheel zooms the strip, Shift+wheel or a sideways swipe moves it, and holding Ctrl over a lane
  outlines its component on the frame. It serves on 127.0.0.1 only and draws frames on the CPU.
- `kine edit` also comments on sound and captions. Each sound has its own lane, a voice shows its words and a
  captions layer its cues; click a word, cue or sound to comment on it, play it alone (or one word of a voice), or
  change a voice's `text`, `speaker`, `at` or `volume` (the note reminds the agent to run `kine_voice`). `Draw` (or
  `D`) draws on the frame, `+ scene` leaves a note on the whole scene, and note marks sit on the strip. Animated
  values are not edited here, and scenes with comments are not rewritten.
- `kine_feedback` (MCP): review notes kept in `<scene>.feedback.json` beside the scene. Each has a time, an optional
  point, layer id, sound, word or drawn strokes, and a status; `list`, `get`, `reply` and `resolve` work on them, and
  `still` returns the frame at the note's time with its point ringed and its strokes drawn. A note is `stale` once the
  scene file has changed.
- With `KINE_BACKEND=cpu` set, rendering no longer uses a GL context that already exists, because that context belongs
  to the thread that made it.

## 1.6.1 (2026-11-01)

- Chart components `barChart`, `lineChart` and `pieChart`, each taking `data` as numbers, `[label, number]` pairs or
  `{"label": ..., "value": ...}` objects. A bar chart's bars grow from a baseline in turn, each value counting up
  above its bar and each label under the baseline; `highlight` colours bars by number (from 1) or label. A line
  chart draws its line on through the points, and a dot and the value pop on at each point as the line reaches it;
  it takes values below 0 and keeps its axis at 0. A pie chart's slices sweep round from twelve o'clock as one eased
  sweep, each labelled outside with its share; `inner` leaves a hole for a doughnut. Their parts are ordinary layers
  with the chart's id in front (`sales-bar1`, `sales-value1`). `kine docs` shows a `barChart` recipe in place of
  the three layers it gave for one bar, and wraps the built-in components' parameters at 108 characters.
  `examples/charts.json` plays all three.
- Sequence transitions `iris`, `push`, `whip`, `luma` and `glitch`. `iris` opens the next clip in a circle from the
  middle. `push` moves both clips left by the sequence's width, side by side; `whip` does too, faster and blurred
  across inside each clip. `glitch` breaks the outgoing clip up over the first half and brings the next one in
  broken up until it settles. `luma` shows the next clip where a map is dark first and where it is light last: `map`
  is a gradient as a fill takes or an image file, stretched over the clip (a left-to-right gradient if none), and
  `soft` (0 to 1, 0.2 if none) is how far the edge spreads. `"push"` used to be read as `"slide"`.
- `luma` is also an enter and exit motion, with `map` and `soft`; on a split text it wipes the whole text.
- `"fade": false` on an enter or exit keeps the layer opaque while it moves, so
  `{"name": "left", "dist": 1920, "fade": false}` slides it in solid, and a whip's blur stays inside its box.
- `kine check` checks a transition's or motion's `map` (a gradient as a fill's, or a file that exists and decodes)
  and `soft`, and warns of either on something that is not a luma wipe. `examples/transitions.json` plays the six.
- `emphasis`: motions in the middle of a layer's life, each cycle starting and ending at rest. `"emphasis": "pulse"`
  plays one cycle as the layer starts; `[{"name": "shake", "at": 1.4, "repeat": 2}, {"name": "float", "loop": true}]`
  plays two shakes 1.4 s in and floats until the layer ends. The ten are `pulse`, `heartbeat`, `shake`, `wiggle`,
  `wobble`, `float`, `bob`, `flash`, `tada` and `spin`, with `dist`, `amount` and `deg` as for enter and exit. They
  combine with each other and with enter and exit, and with `stagger` on a split text each unit plays in turn, as a
  wave. `kine check` names an unknown one with the closest, a dur, at or repeat it cannot use, and one that starts
  after its layer ends (`late-emphasis`). A group that holds still is drawn from a picture once its layers'
  emphases end. `examples/emphasis.json` plays all ten.
- `kine check` read text turned near 90 degrees as tiny (`tiny-text`): it took the text's scale from the matrix's
  diagonal, which a turn empties, rather than from its determinant.
- `examples/motions.json` lays its cards out from their middles, as was meant, instead of from their top left
  corners, which pushed the grid to the right.
- Twelve enter and exit motions. `land` drops in from above and bounces, each bounce a quarter as high (`bounces`
  [3], `dist` [160]); `squash` does too, long as it falls and flat as it lands, with its bottom edge on the ground
  (`amount` [0.35] is how far it flattens). `elastic` grows in with a springy overshoot, `swing` hangs from its top
  edge and swings down to rest (`deg` [60]), and `stretch` opens sideways from its middle. `iris` opens a circle from
  the middle, `clock` sweeps round from twelve o'clock, `blinds` opens in strips (`count` [6]) and `rise-mask` rises
  from behind its own bottom edge. `scramble` settles text from random letters and digits, left to right, and
  `glitch` splits the colours and jumps slices of the layer sideways, both picked by `seed`. `whip` slides in fast
  from the right, blurred along the way (`dist` [400], below 0 from the left; `amount` [48] px of blur). As exits they
  play backwards. With `split`, each unit wipes, rises, scrambles, glitches or swings in its own box, so `"split":
  "lines"` with `rise-mask` brings each line up from behind its own edge; a wipe on split text used to show every
  unit whole from the first frame. land, squash, swing, elastic and scramble take longer than 0.5 s unless given a
  `dur` (1, 1, 1.2, 0.9 and 0.8 s), since bounces and swings need the time to settle. `bounce` stays `pop`.
  `examples/motions.json` brings on all twelve.
- The svg layer: `{"type": "svg", "src": "logo.svg"}` turns an svg file into a group of path layers, one for each
  path, rect, circle, ellipse, line, polyline and polygon, with the file's transforms, fill, fill-rule, stroke (width,
  caps, joins and dashes), opacity and linear and radial gradients, so each piece draws on, enters, moves and morphs as
  a path layer does. A piece is named `<id>-<its id in the file>`, and a `<g>` with an id or an opacity becomes a
  group of its pieces. `parts` gives keys to a piece or group by its id in the file and `"*"` to every shape:
  `"parts": {"star": {"enter": "pop"}, "*": {"stroke": "#f2f0e8"}}`. `kine check` names an id the file lacks
  (`unknown-part`, with the closest one) and what the layer leaves out (`svg-unsupported`: text, `<style>` sheets,
  `<image>`, clip paths, masks, filters, patterns, markers and animation). w and h take the viewBox by its
  preserveAspectRatio, and `slice` clips to them. Colours are read as SVG reads them (CSS names, hex, `rgb()`,
  `hsl()`, `currentColor`), so `red` is `#ff0000`, and styles inherit as in a browser. Shapes gain `fillRule`:
  `evenodd` leaves holes where a path's outlines overlap. A group whose layers all hold still is drawn once into a picture
  and played back, to the same bytes: `svg-500`, a new stress scene of 500 pieces, draws in 1.5 ms a frame on the
  GPU against 6.9 ms piece by piece. Path data takes arc flags run into the numbers after them (`a1 1 0 011 1`),
  as drawing programs save them. `examples/svg.json` brings an emblem on piece by piece.
- SVG files: an image layer with an `.svg` src draws it as vectors, sharp at any size. Its own size is its width and
  height (in px, pt, mm, cm or in), the viewBox's shape for a missing one and the viewBox's size for both, as a
  browser sizes an svg in an `<img>`; what lies outside it is cut off. A faded svg fades as one drawing. Sheets, image
  sequences (a folder of `.svg` frames too), sequence clips, model textures and particle sprites take `.svg`; a
  texture or a sprite gets it as pixels, drawn at a whole multiple of its size that takes the longer side to at least
  512 px (at most 4096). skia's svg reader leaves out text, `<style>` sheets, `<symbol>`, `<image>`, markers,
  `<switch>`, `feDropShadow` and an svg's own animation: `kine check` names them (`svg-unsupported`) with a fix for
  each, and `kine probe logo.svg` gives the size and the same list. SVG 2's plain `href` (on a `<use>`, or a
  gradient taking another's stops) is read as `xlink:href`, which is all the reader follows. A file that is not an
  svg is an error at load. `examples/vector.json` grows an emblem from its own 120 px to 600 and plays a spinner
  from an svg sheet.
- Per-unit paint: `unitFill` colours each unit of a split text and `unitBlur` blurs it, beside `unitX`, `unitY`,
  `unitRotate`, `unitScale` and `unitOpacity`. Unit expressions now see `n`, how many units there are, as well as
  `i`, and the new helper `sweep(i, n, p, soft)` is 1 for the units a sweep has passed and 0 for the rest, eased over
  `soft` units at its front, so `"unitFill": "=mix('#f2f0e8', '#ff633f', sweep(i, n, p, 3))"` runs a highlight
  across a line. `unitFill` colours a unit's plain letters, over a gradient fill too; emphasised words keep theirs.
  Loading and `kine check` try each unit expression on the first unit and the last, with `n` counted from the text.
  `examples/sweep.json` runs a highlight, a rainbow and a focus pull across three lines.
- Text on a path: `textPath` lays a text's or a counter's letters along SVG path data in the layer's space, or along
  `"#id"` of a path, line, arrow or polygon in the same group where that layer draws it, each letter turned to the
  path where its middle is: `{"d": "#arc", "offset": [[0, 0], [3, 1]], "align": "center"}`. `offset` is how far
  along, a share of the path's length, and animates; `align` says which part of the text stands there. Later lines
  stand below the first. An open path leaves out the letters past its ends, which `kine check` warns as
  `text-off-path`, and a closed one takes them round again. Split units, their enters and the unit keys still apply,
  moving each unit along and across the path, and a typing caret follows the last letter. `kine check` reads
  `text-overlap` from the letters where they stand, so a label inside a ring of text is not an overlap. Letters draw
  through `TextBlob.MakeFromRSXform`, one blob for each colour. `examples/textpath.json` arches a title over a curve,
  turns a ring of text round a counter and types a line along a wave.
- Image sequences: an `image` layer plays `frames`, numbered files named by a pattern (`"run/run_%03d.png"` or
  `"run/run_####.png"`), a glob, a folder or a list, or the cells of a `sheet` (`{"src": "walk.png", "cols": 8,
  "rows": 2, "count": 14}`), at `fps` (12 unless given). `loop` starts again after the last frame (the default),
  holds it (`false`) or plays back to the first (`"pingpong"`). The frame comes from the layer's own time, so any
  frame renders alone, and a motion-blur sub-frame shows its frame's drawing. A number missing from the files shows
  the frame before it, and `kine check` warns `missing-frames`; a sheet that its columns and rows do not divide warns
  `sheet-grid`. Cells draw strictly inside their own rectangle, so a neighbour's edge never shows. `pixelated` scales
  any image with hard pixel edges. `examples/flipbook.json` walks a pixel-art sprite sheet up to a flame drawn as
  twelve files.
- A `particles` layer: an emitter with `rate` (particles a second; keyframes taper it) and `burst` (how many leave at
  once, or `[[time, count], ...]`), or one of the presets `confetti`, `sparks`, `snow`, `dust` and `bubbles`. Each
  particle draws its own `life`, `speed`, `angle`, `size`, `spin`, `drag` and `flip` from a number or `[min, max]`,
  falls by `gravity`, sways by `turbulence`, can turn along its path (`align`), and changes over its life by
  `sizeOverLife`, `opacityOverLife` and `fillOverLife`. It is a circle, square, rect, triangle, star, ring, soft dot or
  streak, a character (`text`) or an image (`src`), tinted by `fill`, a colour or a list taken in turn. `emitter`
  spreads births over a point, line, rect, circle or ring, and `prewarm` starts it full. A particle's birth, start and
  path come from its number and the seed in closed form, so any frame renders alone, and particles stay where they
  were born while x, y or along move the layer. They draw from one sprite in one drawAtlas call: the new
  `particles-5k` stress scene keeps 5,000 alive and renders at 131 to 159 fps on the GPU (7.6 ms a frame drawn and
  read back) and draws a frame in 104 ms on the CPU, where `kine check` warns `particle-cost` past 0.25 s a frame.
  `examples/confetti.json` bursts confetti over a counter.
- `repeat` works on 2D layers: shapes, text, counters, images, video, shaders and groups take `{"count": 60,
  "rotate": "=i * 6", "x": "=cos(i * 0.1047) * 300", "fill": "=hsl(i * 6)"}`, up to 10,000 copies. A copy is the
  layer moved by its own x, y, rotate and scale in the layer's space, in its own fill, stroke and opacity; the
  layer's keys, enter, exit, effects and mask act on all its copies as one picture, and its box in `kine check` and
  `kine look --boxes` holds every copy. A shape's path and paints are made once and drawn for every copy in one
  loop. Other layers are recorded once a frame and replayed for each copy, or drawn copy by copy when the copies
  change their colours. The new `repeat-10k` stress scene, one circle's 10,000 copies each moved by two
  expressions, renders at 39 to 41 fps on the GPU and draws a frame in 83 ms on the CPU. `z`, `rotateX` and `rotateY`
  stay a model's.
- Copies' expressions take a finite float as it is, without the checks a value of another kind goes through: two
  expressions over 10,000 copies take 5.4 ms a frame, from 7.5. A model's copies come out the same.

## 1.6.0 (2026-11-01)

- The 1.6 stress report is in `docs/stress-test-1.6/`: the Phase 0 and 2D stress scenes and the three new examples,
  on the development machine's GPU and CPU. `bench/stress.py` gains `logo`, `kinetic` and `explainer`, which read
  the examples. On the GPU the seven 2D scenes render 120 frames at 1080p in 0.77 to 1.60 s, and the examples their
  180 frames in 0.55 to 0.61 s; on the CPU they take 0.93 to 26.1 s and 1.99 to 3.91 s. `vs-1.5.1.txt` times GPU
  frames against 1.5.1 in alternating runs: six of the seven Phase 0 scenes draw 6% to 37% faster, and `text-wrap`
  1% slower. On the CPU `text-split` does not finish in 900 s: a frame takes up to 179 s while its letters blur in,
  each in a layer from the frame's top left corner to the letter, which 1.6 keeps so its pixels stay the same and
  `slow-effects` now reports.
- `slow-effects` counts the letters of a split text that blur as they enter, which on the CPU each blur a layer
  reaching from the frame's top left corner to the letter. `text-split` takes up to 179 s a CPU frame while its
  letters blur in, and `kine check` did not warn; its estimates for three frames are now 1.04, 28.6 and 165 s
  against a measured 1.05, 36.0 and 179 s.
- Examples of the 2D features: `logo.json` (draw on, morphing, a mask and a glow), `kinetic.json` (stagger orders,
  `combine`, a mask, marching dashes and a looping group) and `explainer.json` (`rough` with `boil`, a dashed route
  ridden with `along`, a lens mask and a glow).
- `kine check`'s contrast rule reads a text with an alpha or luma mask only inside its mask's box, and skips it
  while the two do not meet. It read the whole box, so a word sliding out from behind a shape through a mask was
  reported at 1.0:1 against the shape it was hidden by.
- Smooth keyframes: `"x": {"keys": [[0, 200], [1, 700], [2, 960]], "smooth": true}` passes through each key without
  stopping, on a monotone cubic through the keys (Fritsch-Butland), so no value overshoots its neighbours. It is at
  rest only at the first and last key, at a turn, and around a `hold` key; other eases on the keys are ignored. It
  takes numbers only, and `kine check` says so for a colour.
- `position` takes keyframes of points, `[[0, [200, 540]], [2, [960, 300]]]`, a keys object of them (smooth too) and
  a tween of points, each read as x and y (and z). A two-item list of keyframes such as `[[0, 10], [1, 20]]` was read
  as x `[0, 10]` and y `[1, 20]`; it is an error now.
- `kine check` warns `stop-and-go` where an inner key brings a layer's move to rest between two moves the same way,
  which the default inOutCubic does at every key, and suggests smooth keys or a linear ease.
- `along` moves a layer along a path: `"along": {"d": "M0 0 C300 -200 600 200 900 0", "p": [[0, 0], [2, 1]],
  "orient": true}`. `p` is the share of the path's length, a key like any other (0 to 1 over the layer by default);
  a closed path goes round again past 1. `orient` turns the layer with the path. `d` is path data moved by x and y,
  or `"#id"` of a path, line, arrow or polygon in the same group, ridden where that layer is drawn, so a dot can ride
  a route that draws on. `kine check` names a route that is missing, in another group or not a path. The
  `along-100` stress scene (100 riders, 60 of them on path layers) draws a 1080p frame in 5.6 ms on the GPU,
  0.7 ms more than with the riders standing still.
- A group's enter with a stagger enters its children in turn, as split text enters its units, and the group itself
  does not move: `"enter": {"name": "rise", "stagger": 0.08}`. Before, a group ignored its stagger and entered as one
  picture. `order` sets who goes first, for groups and split text: `start` (the default, as before), `end`, `center`
  (from the middle out), `edges` (from both ends in) or `random`, with a whole-number `seed` picking the shuffle.
  `kine check` warns when `order` has no stagger to order.
- A group runs its children on a clock of its own: `speed` (2 runs them twice as fast), `loop` (seconds after which
  they start again, so a looping icon is one group with `"loop": 1.2`) and `timeRemap` (keyframes or an expression
  giving their time at the group's time; a number freezes them). The group's own keys, enter and exit keep the
  scene's time, and so do sounds. `time` stays an alias of `at`, so the remap is named as in After Effects.
- Gradients: `"angle": 90` gives a linear gradient by its direction, corner to corner as CSS draws one (0 runs up,
  90 to the right), and `"sweep": [0.5, 0.5]` goes round its middle from the top, clockwise, turned by `angle`, as
  CSS's conic-gradient does. A gradient animates into another of the same kind with as many stops, by keyframes or a
  tween, its points, angle, stop positions and colours (mixed in OKLab) moving together; `kine check` says when the
  kinds or stop counts differ. A text layer took a gradient fill without complaint but drew it in the paper colour;
  it draws the gradient now, across the whole block of text, and emphasised words keep their colour.
- Strokes: `dash` (`[on, off, ...]` px, as SVG's stroke-dasharray) marks out the stroke of a shape, image or
  video, and `dashOffset` slides the pattern back along it; animate it for marching dashes. A dashed stroke still
  draws on, with its dashes where they lie on the whole path, and an arrow's head stays whole. `corner` (px) rounds
  every corner of a path, line or polygon, and `draw` and riders on it follow the rounded line. `radius` takes four
  values, `[top-left, top-right, bottom-right, bottom-left]`, on a rect, group, image or video, and they animate.
  `strokeDasharray` and `strokeDashoffset` are read as `dash` and `dashOffset`, and `corner` on a rect as `radius`;
  `kine check` warns about a dash with no stroke and a corner on a smooth line. The `strokes-300` stress scene
  (100 marching dashed paths that draw on, 100 stars whose corners round as it plays, 100 tabs whose four radii
  animate) draws a 1080p frame in 6.2 ms on the GPU, 3.2 ms more than the same layers without those keys.
- `rough` wobbles a shape's outline as if drawn by hand: `"rough": {"amount": 3, "seed": 1, "boil": 8}` moves
  points `length` px apart (12 by default) up to `amount` px, the same way for the same seed, and `boil` draws it
  anew that many times a second for a hand-drawn flicker. `true` takes the defaults and a number is the amount.
  Fill, stroke and `draw` follow the wobbled line, and an arrow's head is wobbled where the smooth line puts it.
  The seed for each boil comes from the layer's time, so a frame is still a function of its time alone. The
  `rough-200` stress scene (100 outlined cards boiling 8 times a second, 100 rough lines drawing on) draws a 1080p
  frame in 4.1 ms on the GPU, 1.6 ms more than without `rough`.
- `combine` on a group (`union`, `subtract`, `intersect` or `xor`) merges its shapes and text into one shape drawn
  with the group's own fill, stroke, `draw`, `dash` and `rough`, so a word cut out of a badge is a group of a rect
  and a text with `"combine": "subtract"`, and a stroke runs round the merged outline only. A filled child gives
  its fill's outline and a line or arrow its stroke's; nested groups give their children's. A frame merges again
  only from the first child that changed. `kine check` warns about children it leaves out (images, videos,
  shaders, models, captions), a combine with too few children, and a stroke on a group without `combine`. The
  `combine-60` stress scene (60 badges with a word cut out, 30 with a hole moving through them as well) draws a
  1080p frame in 5.9 ms on the GPU, 4.0 ms more than the same layers drawn as themselves.
- A path's `d` takes keyframes and morphs through them, any path into any other:
  `"d": [[0, "M0 0 L100 0 L50 90 Z"], [1, "M50 0 A50 50 0 1 1 49.9 0 Z"]]`. Each piece of one key pairs with
  the piece of its size in the next, both resampled by length to the same number of points, and starts where its
  points move least; a piece with no partner grows from, or shrinks into, the middle of the nearest one. Each key
  is drawn as written on its own time, and a pair is matched once, so a frame between keys is one interpolation.
  An ease that overshoots carries the shape on past the key. `kine check` notes (`morph-contours`) keys drawn in
  different numbers of pieces. The `morph-200` stress scene (200 paths morphing triangle, circle, star and back)
  draws a 1080p frame in 2.2 ms on the GPU, 1.0 ms more than the same paths standing still; matching its 600
  pairs takes 0.7 s once.
- Blend modes `hardLight`, `colorDodge`, `colorBurn`, `exclusion`, `hue`, `saturation` and `luminosity`, as
  CSS's mix-blend-mode draws them; `luminosity` lays a layer's light and shade over the colours below it.
- `mask` on any layer shows it through another layer beside it in the same group: `"mask": "lens"`, or
  `{"layer": "lens", "mode": "alpha", "feather": 12}` with mode `alpha` (shown where the mask is opaque), `luma`
  (where it is bright), `alphaInvert` or `lumaInvert`. The mask layer draws only as a mask, on its own clock and by
  its own x and y, so it can move over a layer that holds still; `feather` blurs its edge. Video inside a word is a
  video layer masked by a text layer. The layer and its mask are recorded first and cut in a layer only as large as
  both. `kine check` reports `mask-unknown`, `bad-mask` (the layer itself, one in another group or inside the layer,
  layers masking one another in a ring) and warns `mask-misses` where a mask never overlaps its layer. The
  `masks-50` stress scene (25 gradient cards seen through words, 25 through a feathered lens moving over them) draws
  a 1080p frame in 5.4 ms on the GPU, against 2.0 ms for the same layers unmasked, and in 0.46 s on the CPU against
  0.06 s; the 25 feathers' blurs are 0.30 s of that.
- Layer effects: `glow` (a blurred copy behind the layer, in its own colours or the glow's: `{"color": "#ff633f",
  "size": 24, "amount": 1}`, or `"glow": 24`), `outline` (a round line outside the layer's edge: `{"width": 4,
  "color": "#000000"}`), `innerShadow` (`{"x": 0, "y": 4, "blur": 12, "color": "#00000080"}`) and `displace`
  (`{"amount": 8, "scale": 60, "speed": 1, "seed": 0}`: noise waves `scale` px across move the layer's pixels by up
  to `amount` px and slide `speed` waves a second). Their sizes animate. A layer with effects is drawn offscreen in a
  layer only as large as what it draws; in one the size of the frame the CPU took 16.5 s a `glow-text` frame.
  `displace` samples the layer between pixels, so bent edges stay smooth. On a model, `glow` and `outline` keep their
  meanings (its material's glow, its edges); put the model in a group to glow or outline it. The `glow-text` stress
  scene (a 220 px title with glow and outline over 12 lines with one effect each) draws a 1080p frame in 8.0 ms on
  the GPU, against 4.8 ms without the effects, and in 0.31 s on the CPU, against 0.01 s; the title's glow alone adds
  0.6 ms on the GPU.
- `kine check` warns `slow-effects` where it draws on the CPU and a frame's offscreen effects (blur, shadow, glow,
  outline, inner shadow, masks and their feathers, displace) would take more than 0.25 s. Skia's CPU blur takes
  0.44 s for a 1080p layer, and a layer's `blur` or `shadow` blurs one the size of the frame. The estimate counts the
  pixels each effect blurs; on `glow-text`, `masks-50` and layers with blur or shadow it came within 2% below to 35%
  above the measured time.
- `kine look --trails` draws each moving layer's path over the frames, a dot where its anchor is on each frame, so
  the dots' spacing shows its speed and where it eases, overshoots or stops; each tile rings the dot for its own
  frame. It draws the 24 layers that travel furthest, and a dot every few frames past 600 frames. `kine look --onion
  3` draws the three frames before each one over it, fainter the older they are, so only what moves shows
  twice. `kine probe --at` gives each visible layer's `pos`, its anchor on the frame. The trails draw every frame
  at a quarter of the thumbnails' scale: 5 to 6 ms a frame on the GPU and 4 to 8 ms on the CPU for the `glow-text`
  and `masks-50` stress scenes.
- `kine probe scene.json --curve title.x` gives a key's value at every frame, read as the renderer reads it through
  eases, expressions and group clocks, and how fast it changes a second: signed for a number, and a distance for a
  colour (in 0-255 channels) or for `position` (x and y as a point). It also lists the spans where the value holds
  still for 2 frames or more, and the fastest frame. `kine_probe` takes `curve` the same way.
- `kine check` warns `strobe` where a layer moves more than 40 px a frame at 1080p for five frames running in a
  scene without motion blur, where the eye sees separate copies instead of one moving thing.
- 2D frames cost less Python: keyframes find their segment by bisection, expressions compile once to a function,
  layers keep their constant placement values and solid fills reuse one paint per colour. Draw time per frame on the
  development machine's GPU fell from 15.8 to 12.5 ms for 2,000 layers, 7.3 to 5.4 ms for 600 layers of four
  expressions each and 9.1 to 5.8 ms for 300 layers of 121 keyframes. Frames are byte-identical to 1.5.1 (`bench/same.py`).

## 1.5.1 (2026-11-01)

- Compressed model files are read. Meshopt-compressed buffer views (`EXT_meshopt_compression` and
  `KHR_meshopt_compression`, as `gltfpack -c` writes them) are decoded in numpy, with their octahedral,
  quaternion, exponential and colour filters; a 99,264-triangle file of 418 KB loads in 130 ms, against 75 ms for
  the same mesh uncompressed at 2.4 MB. Draco-compressed meshes (`KHR_draco_mesh_compression`) are read with
  `pip install "kinescript[draco]"` (DracoPy); without it `kine check` names the extra. `KHR_texture_transform` on
  a base colour or emissive texture moves its texture coordinates, which gltfpack uses for the ones it quantizes.
- 3D text is shaped as a text layer is: Arabic letters join, marks sit on their letters and right-to-left runs
  read right to left. A line that needs none of this is built as before. `letterSpacing` still draws each
  character on its own, unshaped, and colour emoji have no outline, so 3D text leaves them out; `unshaped-3d-text`
  now warns about those two only.
- New model shapes. A cube takes `r` (or `radius`) and rounds its edges and corners. `capsule` is a cylinder with
  round ends (`r`, and `h` end to end). `lathe` turns a `profile`, `[[r, y], ...]` points or path data, round the
  vertical axis: vases, cups, bottles. `tube` runs a round tube of radius `r` along SVG path data `d`, with round
  ends, and its `draw` grows it along its length. `"shape": "tube"` without `d` is read as a cylinder, as before.
  `kine check` names a lathe without a profile, a profile point left of the axis and path data that does not
  parse. `examples/shapes.json` shows the four on a floor; its 180 frames render in 11.0 s on the development
  machine's GPU, and the growing tube's mesh is rebuilt in 1.7 ms a frame.
- `repeat` on a model layer draws copies of it, merged into one mesh that sorts as one model:
  `{"count", "x", "y", "z", "rotateX", "rotateY", "rotate", "scale", "fill"}`, each a number (fill: a colour), a list
  taken in turn, or an expression of `i` (the copy, from 0), `n` and the layer's times. Keys that read no time are
  worked out once. A copy's fill recolours what the layer's fill would, each colour a material of its own up to 64;
  past that a copy takes the nearest kept colour and `kine check` warns `repeat-colours`. Edges and crease angles are
  worked out for one copy and repeated. `examples/cubes.json` waves 144 cubes (15,552 triangles) at 23.3 ms a frame
  at 1080p on the GPU and 151 ms on the CPU, 0.73 ms of it placing and colouring the copies.
- Expressions take `hsl(hue, sat, light)` and `mix(a, b, p)`, which give colours: `"fill": "=hsl(i * 30)"`.
- Parts animate. A part's keys take keyframes and expressions like a layer's, with `i` its number from 0 in an
  expression: its place, turn, scale, size and material. The parts merge into one mesh again only on frames where a
  part moves or changes size, and the mesh is kept while their values hold; parts whose keys are plain values merge
  once, as before. `kine check` evaluates part expressions at every frame, and names the part when one fails.
- glTF animation. A model layer's `animation` plays a clip of its file on the layer's clock: its name, its number
  from 0, `true` for the first, or `{"name", "speed", "loop", "start"}`. Node translation, rotation and scale
  channels (LINEAR, STEP and CUBICSPLINE keys, rotations along the sphere), morph target weights and skins
  (`JOINTS_0`, `WEIGHTS_0` and inverse bind matrices, blended in numpy) move the mesh, which is cut for the depth
  sort the same way at every pose. Posing `examples/media/arm.glb` (1,314 vertices) takes 0.36 ms.
- Skins and morph target weights apply to a model file at rest too: a skinned mesh stands as its joints place it,
  without its own node's transform, as glTF says, and a mesh with default `weights` takes them. Files without
  either are drawn as before.
- glTF sparse accessors are read, as exporters often store morph targets; a file with one used to be refused.
- `kine probe` on a model file lists its animations with their durations, skins with their joint counts, morph
  targets, textures and texture coordinate sets.
- `kine check` reports `unknown-animation`, naming the clips the file has, and warns `skin-influences` when
  vertices take more than four joints (`JOINTS_1`); they follow the first four.
- `examples/make_media.py` writes `arm.glb`, a tube skinned to three joints with a looping `wave` clip and an
  eased `curl`, and `figure.glb`, a figure of 8,352 triangles on 11 joints with a `walk` and a `wave` loop.
- `examples/character.json`: two figures walk across a floor in a stage with shadows, one near and one far, while
  a third waves. 180 frames render in 6.2 s on the development machine's GPU.
- `bench/stress.py` has `skinned`, six snakes from a 24-joint glTF of 23,040 triangles and twelve `arm.glb`, each
  on its own clip and start, and `repeat-1000`, 1,000 moving cubes in one layer with `repeat`. On the development
  machine's GPU they render 120 frames at 1080p in 3.89 s and 6.60 s, on the CPU in 12.1 s and 27.3 s; the results
  are in `docs/stress-test-1.5/`.

## 1.5.0 (2026-11-01)

- Depth of field in a stage blurs by the render's scale: a `--scale 0.5` draft, or `kine look`'s small frames,
  used to blur twice or four times as much of the picture as the full frame. Full-size frames are unchanged.
- `examples/product.json`: a glTF can turning on a table under a studio light and environment, its shadow on the
  table and two more cans out of focus behind it. `examples/make_media.py` writes the can, `can.glb`, with its label
  as a texture inside the file.
- A textured model of several materials draws each pass in one draw call. It used to make one call for each run of
  a material in the depth sort, converting every vertex of the model each time; where the materials take turns,
  as on a glTF can whose label and steel alternate down its side, that was 15,000 calls and 48 s a frame on the
  GPU, now 0.13 s. A shader picks each material's picture by an offset added to its texture coordinates.
  `examples/textures.json` draws a GPU frame in 22.5 ms instead of 50.9; its pixels move by at most one level.
- `bench/stress.py` has two more 3D scenes: `textured-100k`, an .obj globe of 102,400 triangles with its map, and
  `dof-stage`, a stage of 10 models and 3 cards with floor shadows and focus pulls. On the development machine's
  GPU they render 120 frames at 1080p in 3.15 s and 2.66 s; their results, with `models-30` and `stage-16` on both
  backends, are in `docs/stress-test-1.5/`.
- `kine look --wire` draws every model's drawn triangles over the frames, after any cutting for textures, and
  `kine look --depth` dims the frames and shows each stage's depth image on them, nearer brighter over the range
  that frame holds; the JSON's `notes` say when no stage drew. The MCP `kine_look` tool takes `wire` and `depth`.
- Models take `transparency` (0 to 1, animating), on the layer or a part: the surface is see-through, its far
  side and whatever is behind showing. Its faces turned away from the camera are drawn too, lit from inside, and
  the sorted triangles blend far to near; a plane drawn back to back shows once. glTF materials with
  `alphaMode` `BLEND` are see-through by their base colour's alpha, and `.mtl` materials by `d` or `Tr`; both used
  to be drawn solid. A model with a texture still draws solid, and `kine check` warns (`ignored-key`) when it is
  given `transparency`. The layer's `opacity` still fades a model as a whole, as it does every layer.
  `examples/glass.json` renders in 1.5 s on the GPU against 1.4 s without its transparency, and in 11.9 s on the
  CPU against 9.4 s. Solid models draw the same bytes: `bench/same.py` finds no difference against main on
  fourteen 3D examples and `hello.json`, on either backend.
- Models take `edges`: lines along creases and the outline (`true`: 2 px, theme `ink`, creases past 30 degrees),
  along every edge as a wireframe (`"all"`), or `{"width", "color", "angle"}`, each of which animates. Corners at
  the same place count as one point, so a cube's faces meet in creases and a plane drawn back to back has only its
  border. Each line is a quad drawn in the depth sort after every face at its ends, so it is hidden where something
  in the model is in front of it, and in a stage it hides per pixel. `examples/edges.json` renders in 1.8 s on the
  GPU against 1.7 s without its edges, and in 5.6 s on the CPU against 4.9 s. Models without edges draw the same
  bytes: `bench/same.py` finds no difference against main on thirteen 3D examples and `hello.json`, on either
  backend.
- Model files give off light: glTF `emissiveFactor` (times `KHR_materials_emissive_strength`) and
  `emissiveTexture`, and `.mtl` `Ke` and `map_Ke`, are added to a material's colour however it is lit. Both used to
  be ignored. An emissive texture is one more pass of the sorted triangles, added before the fog;
  `"texture": false` on the layer gives the texture's mean colour instead. Models whose files give off no light
  draw the same bytes: `bench/same.py` finds no difference against main on thirteen 3D examples and `hello.json`,
  on either backend.
- `texture` takes a video file, which plays on the model's clock with `loop`, `trim` and `speed` as on a video
  layer, and `"#groupId"`, a group of layers drawn on the model at each frame's time, such as an app on a phone's
  screen. The group is drawn only there, its box (its `w` and `h`, else the canvas) filling the image, and its
  layers as in a scene without a camera. `kine check` reports a texture that names no layer (`unknown-texture`),
  one that names a layer that is not a group or a group the model is in (`bad-texture`), and a video's bad
  `trim`. Each material's picture is now a small runtime shader: skia-python's `Shaders.Blend` took 99 ms a call
  with a 1080p video frame on the GPU. Image textures draw the same bytes as before. `examples/screens.json`
  renders in 9.6 s on the GPU against 4.1 s without its textures, and in 42.3 s on the CPU against
  21.4 s.
- Models take `texture`: an image file, or `{"src", "repeat", "offset"}`, on the layer or on one part. Every shape
  has texture coordinates. The image goes once on each cube face and on a plane, upright from in front, and round a
  sphere, cylinder or cone with its middle facing the camera, flat on their ends. It goes once round a torus and its
  tube, and across the front and back of text and path shapes. The fill shows through clear pixels, and
  `"texture": false` on a part draws its fill. A glTF file's base colour texture is drawn with its `TEXCOORD_n`,
  and an `.obj` file's `map_Kd` with its `vt`; both used to give the texture's mean colour, which
  `"texture": false` on the layer gives again. Skia spreads an image evenly across each triangle on screen, so
  textured triangles are cut until perspective puts the image within 1 px of its place. `kine check` warns
  (`texture-swim`) where nine rounds of cutting are not enough, right in front of the camera, and (`no-uvs`) when a
  model file without texture coordinates is given a texture. A textured model draws its picture, the light on a
  white surface, and its highlights, rim and reflection with the same sorted triangles, and combines them per
  pixel. `examples/textures.json` renders in 13.2 s on the GPU against 6.5 s without its textures, and in
  83.7 s on the CPU against 38.4 s. Models without textures draw the same bytes: `bench/same.py` finds no
  difference against main on eleven 3D examples and `hello.json`, on either backend.
- `camera` takes `aperture` and `focus` for depth of field. `aperture` is px of blur per 1000 px from the focus
  plane, and the blur grows as a lens's does: in proportion near the plane, never past `aperture` times the focus
  distance over 1000 however far behind it, faster toward the camera, and at most 48 px. `focus` is a z (px toward
  the camera from the target, or from z 0) or a layer id, the depth of that layer's middle; keyframes between them
  pull focus. A flat layer or a model outside a stage blurs whole through the layer blur. A stage blurs each pixel
  by its own depth: it mixes the sharp frame with four copies blurred by 1/8, 1/4, 1/2 and all of the most any of
  its pixels blurs. A copy holds only what is at least half as blurred as it, so a sharp cube does not glow onto the
  blurred floor in front of it, and the blur of what is nearer than the focus plane spreads over what is behind it.
  `kine check` warns when the focus plane is nearer or farther than every layer (`focus-on-nothing`), and when a
  stage blurs per pixel on the CPU (`slow-depth-of-field`). A 1080p frame of `examples/focus.json` takes 21 ms on
  the GPU with or without `aperture`, and 3.1 s on the CPU against 0.58 s. Scenes without `aperture` draw the same
  bytes: `bench/same.py` finds no difference against main on ten 3D examples and `hello.json`, on either backend.
- `camera` takes `target`: a point `[x, y, z]` or a layer id that the camera looks at and orbits in place of the
  canvas centre, framed as z 0 is. A layer id makes the camera follow the layer through its groups, by its keys and
  not its enter and exit motions, so a layer that rises in still rises on screen. Keyframes between points and ids
  pan from one to the next. `shake` (px, or `{"amount", "speed", "seed"}`) turns the camera on its own spot by
  smooth noise of the scene time, up to about `amount` px with a little roll; `amount` animates. `kine check` warns
  (`camera-inside-model`) when the camera is inside a model: two of three rays from it cross the model's surface an
  odd number of times, so a camera through a ring's hole is outside it. `kine docs` has recipes for orbit, crane,
  push-in, dolly zoom and handheld moves. `examples/camera.json` renders in 1.72 s on the GPU against 1.69 s without
  `target` and `shake`, and in 5.5 s on the CPU against 5.6 s. Scenes without them draw the same bytes:
  `bench/same.py` finds no difference against main on nine 3D examples and `hello.json`, on either backend.
- `"shadows": true` (or `{"opacity", "soft"}`) on a stage: its models cast shadows from the scene's key light onto
  every child, so a ring shades a card, a cube the floor and a wall behind it. The stage draws a 1024-texel map of
  how near the light each model triangle turned away from it is, seen along the light; each frame pixel finds its
  place from its depth and is darkened where the map holds something nearer, softened over 9 taps. A surface
  turned from the light, found from its neighbours' depths, takes no shadow: it has no key light to lose, and tested
  against itself an edge-on face shaded itself in stripes. Flat layers receive shadows but do not cast them. On the
  CPU the test runs once a frame pixel and only as far as each pixel needs: at 2x over every pixel it took 2 s a
  1080p frame. `examples/shadows.json` renders in 6.3 s on the GPU with or without shadows (22 ms a frame against
  15), and in 34.9 s on the CPU against 23.7 s.
- `ground` takes `"from": "light"`: the footprint is cast along the model's key light onto the floor, so it moves as
  the light does. The default, `"above"`, is straight down as before.
- `fog` at the top level fades far layers into a colour: `true`, or `{"color", "near", "far", "amount"}` with `near`
  and `far` in px from the camera, all of which animate. By default the colour is the canvas background and the fog
  starts at z 0, so a layer at z 0 is clear. A model is fogged at each vertex, any other layer by the depth of its
  middle, and a stage at each pixel from its depth image. A fill or picture drawn in one call carries the fog in its
  paint, as it does opacity: an offscreen layer for one fogged card cost 84 ms of a 230 ms CPU frame at 1080p.
  `kine check` warns (`fog-hides`) when a layer lies wholly past `far`. `examples/fog.json` renders in 2.8 s on the
  GPU with or without `fog`, and in 11.7 s on the CPU against 11.4 s. `examples/stage.json` with fog renders in
  25.4 s on the CPU against 22.7 s, and its GPU frames take 18 to 20 ms either way. Scenes without `fog` draw the
  same bytes: `bench/same.py` finds no difference against main on either backend.
- `env`, for the scene or one model, is what shiny and metal models reflect: `studio`, `sunset`, `night`, `chrome`,
  or `top`, `horizon` and `bottom` colours with an `amount`, all of which animate. The environment is fixed in the
  world, so tilting the camera moves a chrome ball's horizon. Metal reflects it tinted by its fill; other materials
  by their shine and a Fresnel term, so gloss shows at grazing angles and a matte model reflects nothing. On the
  GPU the reflection is per pixel, on the CPU per vertex, as the rest of the shading. `examples/reflections.json`
  renders in 2.1 s on the GPU against 2.05 s without `env`, and in 9.8 s on the CPU either way. Models without `env`
  draw the same bytes: `bench/same.py` finds no difference against main on either backend.
- Lights animate. Every amount of `light` (`key`, `fill`, `ambient`, `rim`), its colour and two new angles,
  `azimuth` (degrees round from the front) and `elevation` (degrees up), take keyframes, tweens and expressions,
  so a key light sweeping across a model is one key. `"follow": "world"` keeps a light in the scene, so orbiting
  the camera changes the shading as on a turntable; the default, `"camera"`, is the light as before.
- `lights`, for the scene or one model, adds up to three lights: directional (`from`, `azimuth`, `elevation`,
  `follow`) or point (`x`, `y`, `z`, at half strength `range` px away), with `color` and `intensity`. A point light
  lights a whole model from where the model's centre is. `examples/lights.json` renders in 1.95 s on the GPU,
  against 1.84 s with one fixed light and no glow; on the CPU in 9.3 s either way.
- Material `glow` (0 to 1): a model shows at least its fill times glow, however it is lit.
- `kine check` warns (`light-behind`) when the key light is behind a model as the camera sees it, so its front
  shows only ambient and rim light.
- Models without `lights` or `glow` draw the same bytes as before: `bench/same.py` finds no difference against the
  stages commit (#57) on either backend.
- A group with `"sort": "pixel"` is a stage: each child draws on its own with an image of its depth, and at each pixel
  the nearer child shows. A ring passes through a card, a model through a panel, and a ground shadow lies on a floor
  that is another child. A model's depth comes from its triangles; any other child, a group included, lies flat in
  its own plane. Within one model triangles still sort in painter's order, and stages do not nest. On the GPU the
  depth is kept in 24 bits of an RGBA8 image, since its float targets are F16 (about 1.5 px of depth at z 0); the CPU
  keeps float32. A stage holds four frame-sized images at the models' 2x supersampling, 33 MB each at 1080p, in each
  render process. `examples/stage.json`, four children, renders in 2.0 s on the GPU against 1.8 s with its group set
  to `"order"`, and in 22.7 s on the CPU against 6.6. `kine check` warns (`stage-cost`) about a stage with more than
  16 children, since each is drawn and merged on its own.
- Groups with `"order"` or `"depth"` draw as before. `bench/same.py` renders sampled frames of five examples at the
  working tree and at a git revision, on either backend, and compares the bytes: against 1.4.0 none differ.

## 1.4.0 (2026-10-31)

- `.mp4` and `.gif` exports on the GPU read a frame back while the next one draws. Each frame waited in a blocking
  `readPixels` while the GPU finished drawing it and copied it out, the copy alone 1.6 ms of the 2.8 ms a simple
  1080p frame took; the readback is now queued with Skia's async readback and collected after the next frame is
  drawn. With one render process the long-120s stress scene renders at 425 fps instead of 351 (2.4 ms a frame
  instead of 2.9) and `examples/hello.json` at 186 instead of 161; on its default 4 workers long-120s renders at
  454 fps instead of 431, where x264 sets the pace. In `bench/stages.py` a frame of hello takes 2.0 ms instead of
  2.8 and one of the promo 2.3 instead of 3.0. The frames are the same bytes, and so are the files.
- Footage waits less for ffmpeg. A clip's decoder takes about 0.12 s to give its first frame, and each clip waited
  for its own as it first drew: the nine clips on the video-grid stress scene's first frame waited 1 s, one after
  another, and the 60 cuts of sequence-60 6.5 s of an 11 s render. The clips a frame shows now open together before
  any is waited on, and a render drawing forward opens each clip up to 1 s before it comes on, where it will first
  read. ffmpeg also starts and is reaped in the decoder's reader thread, which took 6 and 9 ms off the frames that
  opened and closed a clip, and a clip makes an image (on the GPU, an upload) only of the frame it shows, not of each
  frame it reads past. On the GPU, sequence-60 renders at 123 fps instead of 65 and video-grid at 164 instead of 87;
  `examples/edit.json` in `bench/stages.py` draws in 6.8 ms at the median and 11.3 at p95, from 8.6 and 15.9. Frames
  are the same. sequence-60 peaks at 173 MB instead of 159: the decoders opened ahead hold a frame each.
- A frame number given as a numpy integer, as `bench/stages.py` gives them, shows a clip's right frame again. Its
  source time went into ffmpeg's filter as `np.float64(...)`, which ffmpeg cannot read, so a clip opened mid-way
  showed its last frame, found by decoding the file to its end on every frame: the edit stage in `bench/stages.py`
  drew a frame in 385 ms at the median and 574 at p95, and now in 8.6 and 15.9.
- Motion blur draws the layers that hold still once a frame instead of once a sub-frame. Of the 5.7 ms a blurred
  `examples/hello.json` frame took on the GPU, 3.1 went on drawing its 8 sub-frames and 0.25 on averaging them, so
  the background and the bottom layers that do not move while the shutter is open (by their props, enter, exit and
  children; footage too, since a sub-frame shows its frame's picture) are now drawn into one image that each
  sub-frame starts from, and a frame where nothing moves is drawn once. The bytes are the same. The blur workload in
  `bench/stages.py` grabs a frame in 3.8 ms at the median, from 5.5 (on the CPU, 0.97 s from 1.48); the blur-alpha
  stress scene (16 samples) in 7.2, from 10.2; `examples/edit.json` with 8 samples in 6.9, from 8.9. Frames where
  the bottom layer moves cost what they did, so put still layers first.
- Split text draws its letters without a save and restore for each, and on the CPU blurs a letter without blurring
  the whole canvas. Every frame, each unit of a `split` text looked up its shaping and width again and drew inside
  its own save and restore, moved or not, and a unit blurring in drew into a layer the size of the canvas, which the
  CPU blurred in 370 ms at 1080p. Units and their shaping are now kept with the layout, only a moved unit saves, and
  on the CPU the blur layer ends a font size plus 3 sigma past the unit's right and bottom edges; it starts where the canvas-sized
  one did, so glyphs land on the same subpixels. On the GPU any bounds change the blur by up to 9 levels, so the
  layer stays canvas-sized there. The pixels are the same on both. The text-split stress scene draws a frame in 76
  ms on the GPU, from 87 (median frame 17-20 ms, from 31-39), and a frame of letters blurring in takes 1.0 s on the
  CPU, from 11.9; text-wrap draws in 5.9 ms on the GPU, from 14.5, and in 15.6 on the CPU, from 25.5.
- Model layers draw in two thirds of the time, with the same pixels. Of the 2.5 ms a model took each frame,
  1.5 ms went on making two `skia.Point`s per vertex, handing them and the indices to Skia, and freeing them;
  Skia now makes the points while reading back a path numpy writes, indices go as a uint16 memoryview, and a
  primitive's mesh and the GPU's shading paint are kept while they hold. The models-30 stress scene drew a frame
  in 79 ms on the GPU and now in 52 (224 and 186 on the CPU), and rendered at 36 fps on 4 workers and now at 50;
  `examples/model.json` in `bench/stages.py` draws in 7.8 ms at the median and 31.5 at p95, from 10.7 and 41.6.
- PNG sequences, PNG stills and `kine look` sheets are written by Kinescript instead of Skia's PNG encoder, which
  took 337 ms on a 1080p frame: rows take the Sub filter and deflate at zlib level 5 in bands that every core
  compresses at once, while the next frame draws. One second of `examples/hello.json` as PNG frames renders in
  0.49 s instead of 11.7 s, a 3840x2160 still in 0.11 s instead of 1.59 s, a 7680x4320 one in 0.31 s instead of
  4.76 s, and a sheet in 0.11 s instead of 0.32 s. Files are within a few percent of their old size (1080p frames
  4% larger, 4K 6% smaller), still 8-bit RGBA, and decode to the same pixels; the one exception is a transparent
  frame with motion blur, whose colours are now the ones its `.mov` and `.webm` get, a level apart in a few pixels.
- `kine check` places clips without decoding them. Its samples need where layers are, not what they show, yet each
  one decoded the clips on screen, nearly always in a new ffmpeg: the 60-cut stress scene started 169 ffmpeg
  processes and took 17.5 s on the GPU, and `examples/edit.json` took 6.9 s. Only the contrast and covered-text
  checks, which read pixels, decode now: 2.8 s with 36 processes (most of them the sound check's), and 1.2 s. The
  results are the same. `kine probe --at` no longer decodes either.
- A fading shape or picture draws faster: a rect, circle, ellipse, path or polygon with a fill and no stroke, or an
  image or video without a stroke, whose only effect is its opacity now carries that opacity in its paint instead
  of drawing into an offscreen layer of its own. The `expressions` stress scene (600 fading circles) draws a frame
  in a median 8.2 ms instead of 26.3 on the GPU and in about 15 ms instead of 45 s on the CPU; `layers-2000` in
  21.0 ms instead of 24.2 on the GPU and 24-46 ms instead of 35 s on the CPU. Pixels move by at most 3 levels.
  Strokes, text, groups, shaders and models keep the offscreen layer: a stroke over a fill, or a hairline's joints,
  would darken where the two draws overlap.
- An output that can't be written (a read-only file, one another program holds, or a folder this account can't
  write in) is an error before the first frame. A 30 s 1080p render to a read-only `.mp4` drew every frame and
  failed after 2.4 s with `[Errno 13] Permission denied`; it now stops at once and says why.
- A video's sound keeps pace with its picture at any `speed`. ffmpeg's `atempo` takes 0.5 to 2, so at `"speed": 4`
  the picture showed the file's fourth second while the sound played its second, and at 0.25 the sound ran out
  halfway and the rest was silent. The tempo is now made of steps within that range. `kine check` also measured
  such a sound over the wrong stretch of the file.
- A video's sound stops at its trim end unless `loop` is true. `"trim": [1, 2], "dur": 3` played the file's
  second second and then read on to the end of the file; it is now silent after 1 s. An `audio` entry whose `dur`
  runs past its trimmed file is silent after it in the same way.
- A sequence `fade` crossfades its clips' sound: the clip before fades out over the transition while the next
  fades in. The outgoing clip played at full level to its last frame and stopped. An `enter` or `exit` still fades
  a video's sound over its dur; the new video keys `fadeIn` and `fadeOut` set the sound's fades instead (0 for
  none).
- A sequence transition must be shorter than both clips it joins. A 1 s fade between two 1 s clips (or a 100 s
  one) passed `kine check` and then stopped the render with ffmpeg's `Delay must be non negative number`; both
  now report `bad-transition`, naming the clips and their lengths. A sound with a negative `at`, or a video that
  starts before 0 s, plays from the part still going at 0 s; it stopped the render with the same ffmpeg error.
- Sequence `transition` and `clips` are checked. An unknown `type` (`"spin"`), a `type` that is not a string, a
  `dur` that is not a number above 0, `clips` missing or empty (that was 5 s of nothing), a clip without `src`
  (it became a one-frame layer) and an image clip without `dur` (a 0.04 s flash) are errors. A transition without
  `dur` lasts 0.5 s, as the docs said; it was a hard cut. `cut` with a `dur` warns and ignores it; it overlapped
  the clips by that much. `dissolve` and `crossfade` read as `fade` and `none` as `cut`, with a note. A clip whose
  `src` is an image is an image layer that holds for its `dur`.
- `kine check` reports a sound it cannot play. A `src` with no sound in it (a video without a sound track, an
  image) is a `no-audio` error that says which; check was clean and the render stopped on ffmpeg's `Stream
  specifier ':a' ... matches no streams`. A video layer whose `src` is only sound is a `no-picture` error; it drew
  nothing. A `src` that is a folder is a `media-folder` error; it was a PermissionError partway through a render.
- `kine check` warns about a sound nobody will hear (`audio-unheard`): `volume` 0, a `gain` that keeps its loudest
  moment under -60 dBFS (`"gain": -90`), or a sound that starts after the scene ends or ends before it starts. A mix that
  ffmpeg cannot make is an `audio-mix` error in check, since the render would stop on it; any other failure while
  measuring the sound is an `audio-unmeasured` note instead of a crash.
- A video's `volume` must be a number from 0: keyframes took `kine check` itself down with a `TypeError`, `-1`
  flipped the sound's phase and `null` muted it. `null` for an audio `volume`, `fadeIn` or `fadeOut`, an audio
  `trim` with a `null` start, and a `src` that is not one string (a list of files, a number) are errors too.
- Caption files: a UTF-16 or Windows-1252 `.srt` loads (both stopped with `'utf-8' codec can't decode byte`; the
  encoding it used is a note), `&amp;` reads as `&`, `{\an8}` override tags are dropped, and a file with old Mac
  line ends (`\r`) or a `->` arrow is read. Cues that overlap show together, the earlier one on top, without a
  blink where one ends; the later cue used to wait until the earlier one ended. A cue with a bad time, no end time
  or an end before its start is a `bad-captions` error naming the file and line (they were Python errors or were
  dropped), and a file with no cues is a `captions-empty` warning; nothing was drawn, with no word. Inline `cues`
  are checked the same way.
- A bad ease is a check error that names the layer and field and says which forms work. `"ease": 5` and
  `["outCubic"]` stopped loading with `AttributeError` or `unhashable type`, `spring(0, 0, 0)` divided by zero and
  `bezier(1, 2)` or `steps()` recursed until Python gave up. spring takes numbers above 0, bezier four numbers with
  x1 and x2 from 0 to 1, steps a whole number from 1.
- Motion options are checked: `"enter": {"name": "rise", "dist": "far"}` (also `amount`, `from`, `deg`, a list as
  `ease`) stopped the render with `can't multiply sequence`; it is now `enter: dist is 'far'; it takes a number:
  px moved`. `null` for a motion option, a tween's `dur` or `delay`, `anchor`, an `fx` value, or a layer's number
  or colour key means its default (a null tween `dur` used to stop the load).
- Wrong types that crashed while drawing or were silently ignored are errors on their layer: `fx` that is not an
  object of numbers (`5`, `"warm"`, NaN), `shadow` or `box` that is not true or an object, `box.pad` `[]` or
  `"big"`, `font` that is not text, and `anchor`, `blend`, `split` or `align` that is a number, list or object.
- `text` given as a number is read as its digits (`42` shows "42", with a note); a list or object is an error
  instead of its Python repr on screen, and text with half of a surrogate pair (`"a\ud800b"`) is an error instead
  of a crash in Skia.
- Times are checked: `at`, `dur` or `until` of `true`, NaN, Infinity, `10**400`, a list or an object are errors
  (true was read as 1, NaN hid the layer, 10**400 crashed), times past 1,000,000 s are refused, and a huge time
  prints as `1e+308`, not 300 digits. `canvas.duration` of `"0"` or `"a.out-5"`, and an `"auto"` duration that
  would end at or before 0, are errors (they gave scenes of 0 or -4 s).
- `dur` and `until` on one layer warn that `until` is ignored. A layer whose time lies wholly outside the scene or
  its group (`"at": -1, "dur": 0.5`, or `"at": 5` in a 2 s scene) warns that it is never shown.
- A layer or audio id `start` or `prev` is an error: a cue reads those words first, so `"at": "start.out"` never
  meant the layer. A marker with the same name as a layer warns that a bare `"at": "m"` reads the marker.
- Markers take clocks (`"drop": "0:01.5"`, `"45f"`); a marker that is not a time is an error naming it, and
  `"drop.out"` on a marker says a marker has no `.out` (it said `unknown reference 'drop'. Did you mean 'drop'?`).
- Cues can name ids that start with a digit or use letters beyond ASCII (`"1st.out"`, `"título.in"`); a cue on an
  id with a space or dot says that id cannot be cued instead of `cannot read the time`.
- Numbers in text may have exponents and leading dots: `"x": "1e3"`, `".5"` and times like `"1e1"` were "not a
  number". Keyframe times take `"500ms"`, and a time that is not one lists the forms that are.
- An expression whose value overflows a float (`"=10**400"`, `"=exp(1000)"`) is a `bad-expression` error with
  its layer and field instead of an `OverflowError` while drawing, and an expression nested too deeply to parse
  (a 5000-term sum) is an error instead of `maximum recursion depth exceeded`. A colour expression that gives
  something that is not a colour is found by `kine check`, not the render.
- Colours: `rgb()` channels past 0..255 (and alpha past 0..1) are clamped with a `colour-clamped` warning;
  `rgb(300, 0, 0)` drew as dark red (44, 0, 0) by wrapping around, and a negative channel crashed Skia or gave
  complex numbers when mixed. `rgb(1, 2, 3, 4, 5)` is an error instead of ignoring the extras. A bad colour says
  what is wrong (`'#zzzzzz' has 'z', which is not a hex digit`, `has 5 hex digits`, `rgb() takes red, green and
  blue`) instead of `invalid literal for int() with base 16`, and `canvas.bg` errors name `canvas.bg`.
- Colour names are matched in any case (`"RED"` was an error) and messages list the 13 names Kinescript has
  instead of promising "a CSS colour name": they are iOS-style, so `red` is #ff3b30 and `blue` #0a84ff.
- A `$theme` colour used inside `box`, `shadow`, a gradient, `canvas.bg` or a `light` is checked after it is
  filled in, so a theme entry that is not a colour (or a `$name` the theme does not set) is an error on that
  field instead of a failure while drawing.
- Gradient objects are checked: `stops` with fewer than 2 colours, the string `"red"`, a mix of plain and
  `[position, colour]` stops, a bad colour, or a malformed `linear` or `radial` is an error. They drew nothing,
  raised `length of colors must be 2 or more`, or an IndexError. A stop position outside 0 to 1 (CSS `150%`)
  warns that it is drawn at the end.
- `"position": [x, y, z]` is read as x, y and z. A position that cannot be read (`"10,20"`, `[1]`) is an error;
  it was deleted while a note said it had been read, so the layer sat at 0, 0.
- A negative `radius`, `r`, `blur`, `strokeWidth` or `size`, polygon `sides` below 3, and a group with both
  `children` and `layers` (which dropped `layers`) are errors.
- Component placeholders: `{{ title }}` with spaces is filled in, and a placeholder with no value and no default
  (`{{titel}}` misspelt, or a parameter left out) is a `missing-param` error that names the component, the
  placeholder and the parameters that exist. They were drawn as the literal text `{{titel}}`. A parameter given
  as `null` takes its default (it drew "None").
- Scene components of the wrong shape (a list, a string, `layers` that is not a list of objects) and components
  that use themselves, directly or through another, are errors instead of `AttributeError` or `maximum recursion
  depth exceeded`. A built-in component parameter of the wrong type (`kinetic` `every: "fast"` or `words: 5`,
  `callout` `r: "big"`) names the component, the parameter and the parameters it takes. `until` on a `kinetic`
  (or any built-in) now ends it there; the builder's own `dur` won.
- A model layer's `light` object (`{"preset": "dramatic", "from": "left"}`) is read as the docs describe. With
  `from` in it, it was taken for a tween and rejected with `light tween: unknown key 'preset'`.
- A font family that is not installed warns that the text falls back to another font (it fell back silently),
  and a missing `.ttf` file warns too.
- Values that failed while drawing are check errors on their layer: a shader uniform that is text but not a
  colour, `sksl` that is not text, a counter `format` such as `"{:s}"`, path data `d` that does not parse
  (`"M0 0 A 1 2"`), an image `focus` that is not `[x, y]`, and caption `cues` that are not `[start, end, text]`.
- Check issues name their layer: issues raised while expanding a component, a duplicate id, a layer that is not an
  object (`layers[2]`) and errors while drawing had `layer: null`; issues outside layers read `canvas.bg: ...` or
  `markers: ...` instead of `layer 'canvas': ...`.
- Text draws characters its font lacks with an installed font that has them. Emoji, Chinese, Japanese, Korean,
  Hebrew and Arabic in a `text`, `counter` or `captions` layer drew as empty boxes in the default font; they now
  draw, Arabic letters join, accents typed as separate marks sit on their letter, emoji sequences (a family, a
  skin tone) are one picture, and right-to-left words read right to left, put in order on the line by the Unicode
  bidi rules applied word by word (`"مرحبا بالعالم 2026!"` reads as a browser shows it). 3D text also falls back
  to an installed font for each character, unshaped.
- `kine check` warns about text it cannot draw as written: a character no installed font has (`missing-glyph`,
  naming the layer and each character), Arabic letters drawn one by one by `split: "chars"` or `letterSpacing`
  (`unjoined-letters`), and right-to-left letters, separate accents or emoji sequences in 3D text
  (`unshaped-3d-text`).
- A group's opacity no longer changes what a `blend` inside it does. At group opacity 0.999 an orange `multiply`
  child over grey drew (128,64,0); at 0.9989 it drew (255,128,0), blending with nothing, so a fade on such a group
  jumped. The group now fades evenly from the blended picture to what is under it.
- A top-level `blend` in a scene with a `grade` blends with the background. Under any grade, even
  `{"contrast": 1.0001}`, a grey `multiply` rect over a `#3080ff` background drew plain grey (128,128,128) instead
  of (24,64,128), because the layers were graded in a layer of their own that started empty. The background is now
  graded with them, so `contrast`, `saturate` and the other colour keys change it too: the whole frame, as the docs
  say. A `#0b0706` background under `"contrast": 1.04` is now `#060201`.
- With `motionBlur`, a layer's first and last frames are drawn at full strength, and it no longer shows faintly
  one frame after it ends. A red layer on frames 30 to 44 drew (255,127,127) at frames 30 and 45; now red at 30
  and 44 and nothing at 45.
- `grade` grain is as strong with `motionBlur` as without. It was added to every sub-frame and partly averaged
  away (pixel spread 5.86 instead of 8.35 with 8 samples); it is now added once to the blended frame.
- Model layers on the GPU are repeatable: the same frame drawn twice differed by one level at a few hundred edge
  pixels (4x MSAA). Models are now supersampled 2x on the GPU too, at the same speed.
- Screen boxes (`kine probe`, `look --boxes`, `check`) include the stroke: a rect, circle, line, path, polygon or
  arrow with a stroke had a box half a stroke short on every side, and an arrow's box missed its head. An
  anchored path's box was also shifted from where it drew.
- `kine check` warns when text is covered by a later opaque layer (`text-hidden`, naming the layer on top), and
  when one or two words are on screen for under 0.4 s (`read-time`): a 0.2 s one-word flash passed. A text
  within half a frame of its reading time passes (4 words for 1.6 s were flagged for 12 ms), and a text that
  takes over from the same words, such as a chip's highlighted state, counts the time they were already shown.
- `kine check` no longer notes a shape that sweeps across the canvas as `offscreen` because it starts or ends off
  it; it notes one that is off whenever it is on, or for 1 s or more.
- `kine check` notes an odd canvas size (`odd-size`): `.mp4`, `.webm` and `.gif` need even sizes, so a 321x181
  scene comes out 320x180 there, without its last column and row. PNG frames, stills and `.mov` keep 321x181.
- A `.webm` with alpha keeps it as footage, as a `.mov` with alpha already did. VP9 alpha (Kinescript's own
  `--transparent` `.webm` among them) was decoded without it: the clear parts came out black instead of the
  background, and a 30% blue box fully blue. Such clips are now read with libvpx. `kine check` warns
  (`media-alpha-lost`) when this ffmpeg has no libvpx decoder.
- A phone clip stored sideways with a rotation is decoded at its full size. Its size was read before the rotation,
  so a 1920x1080 clip shown upright in a 1080x1920 canvas was decoded at 56% and came out soft. `kine probe` gives
  the size as shown (360x640 for such a clip, not 640x360) and the `rotation`.
- A video file cut short or damaged is reported. A half-copied mp4 that promises 4 s froze on its frame at 2.0 s
  without a word; `kine check` now warns (`media-truncated`) with where its picture stops, and `kine render` lists
  the same warning in its JSON. The frame it holds is the same in order, in a still, or from a worker starting there.
- Footage whose first frame is not at 0 s lasts as long as it plays. An `.mkv` starting at 5 s and running 7 s gave
  a 12 s layer: 5 s of held frame, then black.
- A clip that plays to its end shows its final frame. A 210-frame clip showed frame 208 twice and never frame 209.
- A video `dur` longer than its trimmed clip holds the clip's last frame. With `trim` [2, 4] and `dur` 6 the
  picture played on to 6.9 s of the file. `kine check` warns (`clip-hold`) when a `dur` runs past the trim end
  or the end of the file; past the file it froze the last frame silently. The held frame is the same however a
  render reaches it: a 30 fps clip in a 24 fps scene held frame 28 or 29 depending on where a render worker
  started, and opened past its picture it held the frame before its last.
- A clip at another frame rate or `speed` shows the same frame however a render reaches it: in order, in a still,
  or from a render worker starting partway through. A 30 fps clip in a 24 fps scene showed source frame 3 at frame
  2 played from the start and frame 2 rendered on its own (one frame in four differed; at `speed` 1.5, every other
  one), and a worker starting at frame 11 showed source frame 17 at frame 13 where one render showed 16. Each frame
  now shows the source frame nearest its time, the earlier of two equally near, from any start, and footage shows
  its frame's picture on every motion-blur sub-frame. `kine probe` of a media file also gives its `start`, the
  file's own time of its first frame, which source seconds count from.
- `kine probe` of a PNG says `image: true` with fps 0; ffprobe gives a still 25 fps, so it said `image: false`. A
  model file (`.glb`, `.gltf`, `.obj`) gives its triangles, vertices, materials and size instead of an ffprobe
  error. A media probe names its `kind` (video, audio, image or model), and a scene's probe has `ok` as a media
  file's does.
- A file that lists a video stream with no frames in it, such as a `.ts` cut with `-c copy` between key frames:
  `kine probe` says so in a `note` (it gave w 0, h 0 and fps 0 and nothing more), and the `no-picture` error for a
  video layer that plays it says to cut it again without `-c copy` instead of calling the file sound only. A still
  image as a video layer is a warning (`media-still`).
- A video clip's decoder is closed once the clip is off screen. Before, every clip a render had played kept its
  ffmpeg process and six prefetched frames to the end: a 60-cut sequence peaked at 1.66 GB and ran 60 decoders at
  once; it now peaks at 270 MB.
- `grade` vignette and grain no longer paint into the alpha channel of a transparent `.mov`, `.webm` or PNG. The
  vignette made the corners about half-opaque black and the grain gave every pixel some alpha, which also made
  files huge (4 s of `hello.json` as VP9 with alpha: 93 MB, now 0.46 MB). Drawn layers are graded as before.
- Film grain changes on every frame. Frame 123 at 30 fps (and about 2% of frames at most rates) repeated the
  previous frame's grain, because the frame number was recovered from the time by truncation.
- Colour tweens work on `fill`, `stroke`, `emph` and `active`, as the docs say: `"fill": {"from": "#f00", "to":
  "#00f", "dur": 1}` drew a flat grey (it was read as a gradient), and on `stroke` it stopped the render with
  `unhashable type: 'dict'`. A CSS gradient on `stroke` also stopped the render; it now draws.
- `kine check` evaluates expressions at every frame their layer is on, not only at its start, middle and end, so
  `"x": "=100+1/(t-0.7)"` is reported (`bad-expression`, with the frame) instead of failing the render at 0.7 s.
  An expression that still fails while drawing names its layer, property and time.
- `**` in an expression is a float power: `9**9**9` made `check` run for hours computing an exact integer; it is
  now an error at once (`gives a number too large for a float`). Arithmetic on text or lists (`[0]*999999999`) is
  refused when the scene loads.
- `"type": "Text"` (any capitalisation of a layer type) is that layer type. `Text` was read as a 3D model with
  shape text, because model shape names were matched first.
- A scene component whose group lists its layers under `"layers"` (not `"children"`) can be used more than once.
- Values of the wrong type are errors from the schema instead of Python errors later: `theme`, `markers`, `grade`
  and `components` that are not objects, `motionBlur` that is not an object (a number is read as its `samples`),
  `audio` that is a number, an audio `volume`, `fadeIn`, `fadeOut` or `gain` that is not a number (or keyframes,
  for gain), an infinite `canvas.duration`, a `canvas.bg` that is a number, a sequence's `clips` or `transition`
  that is not a list or object, shader `uniforms` that are not an object, a path `d` that is not a string and
  `points` that are not `[x, y]` pairs. `null` for `canvas.w`, `h` or `fps` means the default. Anything left that
  fails while loading is a `load` issue in `kine check`, not a traceback.
- A video clip opened partway through (a still, `kine look`, the start of each render worker's chunk) shows the
  same frame as one played through to that point. Its seek time was rounded up past the frame's own time, so
  ffmpeg could skip that frame and the whole chunk ran one source frame ahead.
- A render with sound keeps its last frame. The mux stopped with the shorter stream, and the sound ends at the
  scene's duration, which can come before the last frame ends: a 0.49 s scene at 30 fps has 15 frames and lost
  the 15th. The mux now cuts at the video's own length.
- A layer that starts or ends within a millionth of a frame of a frame boundary starts or ends on it. `"at": 2.2,
  "dur": 8.9` ends at 11.100000000000001 s, so at 30 fps it also showed on frame 333, and a layer placed at its
  `out` started a frame late, on 334.
- The `aurora` shader draws correctly on the CPU backend. It raised a negative number to a power, which SkSL
  leaves undefined, and Skia's raster backend drew the bands wrong.
- An mp4 or GIF of a scene with a transparent background shows it over black. The frames kept straight colour
  and lost the alpha, so a 50% red layer over nothing came out at full red; it is now half red. Asking for
  `transparent` with mp4 or GIF is an error, since neither keeps alpha.
- A `.mov` or `.webm` whose background colour is partly transparent (`#ff000080`) is written with straight
  alpha. Only a fully transparent background switched to straight alpha before, so the background's red read back
  as 128 instead of 255.
- Frame 0 with `motionBlur` is no longer dimmed. Half its samples came from before the scene starts, where
  nothing is drawn, so a white layer was 127 on frame 0; samples now stay inside the scene.
- 3D text with an animated `size`, `depth` or `bevel` draws the same whichever frames came before it. The outline
  was cached under the size rounded to 0.01 but built from the exact size of the first frame that used that
  key, so a render split across workers could differ by a few pixels.
- A hidden video layer, or a video in a hidden group, is silent. A looped video with a `trim` end loops only the
  trimmed part, picture and sound; it used to play on to the end of the file before looping.
- `trim` and `speed` are checked when the scene loads: a negative start, a start that is not a number, a `trim`
  that is not a list, and a `speed` of 0 or less are errors (`bad-trim`, `bad-value`). Before, a speed of 0 or a
  `trim` of `3` crashed the load and a negative start played the clip's sound early.
- Media whose tags are not ASCII (a Cyrillic or Japanese title) probes on Windows, where ffprobe's output was
  read in the system code page. A temp folder with `'` in its path no longer breaks joining the workers' chunks.
- `kine` writes UTF-8 when its output goes to a pipe or a file on Windows. A layer id or text in Chinese, Japanese
  or emoji could not be written in the console's code page, so a render that had finished was reported as failed
  (rc 2, a `'charmap'` error), and a name like `café` came out as a byte that is not UTF-8.
- The MCP server reads its input as UTF-8 (a scene path or text with `é` arrived as `Ã©`) and keeps serving after
  a line that is valid JSON but not a request, such as `123` or a batch, or an `initialize` with `"params": null`.
  Each of those ended the server.
- Bad arguments get an error in the JSON instead of a traceback or a wrong file:
  - `--scale` must be above 0 and give a frame no larger than 16384 px a side (`0` made a 2x2 video, `100` failed
    inside Skia).
  - `--at`, `--from` and `--to` must be finite; `--from` and `--to` must not be negative (`--from -1` rendered
    everything). `check --step` must be above 0 (`0` divided by zero).
  - `look` takes `-n` and `--cols` of 1 or more and `--width` from 16 to 4096; `--cols` past the frame count is
    cut to it (it made a sheet 1000 thumbnails wide). `look --at` reads times as `still` does: negative from the
    end, `end` for the last frame, clamped to the scene.
  - A scene path that is a folder or not UTF-8 text says so.
- Output paths are checked before anything renders. `render`, `still` and `look` refuse an extension they cannot
  write (`.mkv` got an MP4 inside, `.webp` a JPEG), a folder (a render left its temp name, `final.mp4`, inside
  it), and a file the scene reads (a render to its own footage replaced it; `-o scene.json` replaced the scene).
  `still` and `look` make missing folders; before, they said `ok` and wrote nothing. `look -o x.jpg` writes a
  JPEG.
- A PNG sequence named with a pattern, such as `-o frames/f_%04d.png`, numbers its files with it instead of
  writing `f_%04d_00000.png`.
- `still --at -1` names its file `<scene>_end-1s.png`. It was named like `--at 1`, so one overwrote the other.
- `check` looks at every layer at least once. A layer shorter than `--step` (a 0.15 s flash of text) could fall
  between two samples and go unchecked; it is now drawn at its middle.
- `watch` keeps going when the scene file disappears for a moment or is locked while an editor saves it, and
  Ctrl+C stops it without a traceback.
- Over MCP, `kine_check` on a scene that fails to load returns its issues as `kine check` does, not a one-line
  error. `kine_still` takes `"at": "end"`. `kine_probe` of a media file returns its duration, size and fps, as
  the command does. A missing argument is named. `kine_render` reports `out` as a full path and rejects an unknown
  `quality`. The temporary images behind `kine_look` and `kine_still` are deleted after they are sent.
- Render workers kept warm by the MCP server exit when the server is killed. Before, they ran until someone
  killed them.
- `kine doctor` names ffmpeg or ffprobe when one is not on the PATH and exits 1. `kine new` makes missing folders.
- A time or range outside the scene is reported instead of clamped in silence. `render --to 99` on a 2 s scene
  renders to the end and its JSON has a note saying so; `look --at 99` and `still --at 99` draw the last frame,
  and `--at -100` the first, each with a note. Over MCP, `kine_still` also returns the frame number, time and
  size it drew, with the same notes.
- `render --from` starts at the frame on screen at that time. `--from 2.99` on a 3 s scene was rounded to 3 s and
  said there was nothing to render; it now renders the last frame. A range takes every frame on screen from
  `--from` until `--to`, so `--from 1.01 --to 1.02` renders the one frame showing then. An empty range says `to
  must be after from`, and a `--from` past the end gives the time the last frame starts.
- A GIF's `frames` in the render's JSON is the number of frames in the GIF: 30 for 2 s at 30 fps, which the GIF
  plays at 15 fps, not the scene's 60. A GIF of one frame of a 60 fps scene failed with `Error writing trailer`;
  it now holds that frame.
- A scene's frame count rounds half a frame up. 2.55 s at 30 fps (76.5 frames) gave 76 while 2.45 s (73.5) gave
  74; they are now 77 and 74.
- `--scale` that makes a side of the frame smaller than 2 px is an error. `still --scale 0.0001` and `render
  --scale 0.001` drew a 2x2 image or video and said nothing.
- `render -j` uses at most one process per frame and one per CPU, and its JSON has a note when it cut the number.
  `-j 100` on a 60-frame scene started 60 processes.
- When ffmpeg or ffprobe is not on the PATH, `render`, `still`, `look`, `probe`, `check` and the MCP tools say
  which one is missing and how to install it. They said only `[WinError 2] The system cannot find the file
  specified`.
- `KINE_BACKEND` takes `cpu`, `gpu` or `auto` (the default). Any other value is an error that lists them;
  `KINE_BACKEND=bogus` was taken to mean the GPU. `gpu` is an error on a machine with no GPU instead of falling
  back to the CPU.
- `kine voice` names `KINE_VOICE_CMD` (or `KINE_VOICE_CMD_<NAME>`) when its command fails. A program that is not
  there said only `[WinError 2] The system cannot find the file specified`, and a command that printed something
  other than JSON said `Expecting value: line 1 column 1 (char 0)`. A command that prints the wrong number of
  results, and a variable that is not a command (an unclosed JSON list), are also named.
- An unexpected error in `kine` exits 3 with one line that says what failed and where, and asks for a bug report
  (`KINE_DEBUG=1` also prints the traceback). It exited 1 with a traceback, the code `check` uses for a scene with
  errors. Ctrl+C exits 130 without a traceback. `kine docs` lists the exit codes: 0 done, 1 `check` found errors
  or `doctor` found ffmpeg missing, 2 a bad argument, scene or file, 3 a bug.

## 1.3.1 (2026-10-31)

- A scene's own component can hold a group and still be used more than once: the ids of nested layers now get the
  instance id in front too, as top-level ones did. Before, a second use stopped with `duplicate layer id`.
- The site's sound section has a demo of the three voice backends speaking the same line,
  `site/demos/voices.json`, with the time each took. `bench/voices.py` measures those times.
- `kine docs`, the README and the site no longer say Chatterbox acts on tags without qualification. In the demo it
  spoke `[whispers]` in its normal voice and left a silent pause for `[laughs]`; in test takes it made a sound
  where the laugh goes in six of nine and whispered in none of seven. ElevenLabs acted both.
- `kine check` warns (`media-offscreen`) when a video, image or shader layer is more than half off the canvas for
  a second or more, and for a video or shader without an `anchor` it says why: they are placed by their top-left
  corner even when `x` and `y` are set. A sequence is reported once, under its own id. Found in #11, where a clip
  set to the middle of the canvas landed mostly off it and `check` said nothing.
- `allowOffscreen` on a group or sequence now covers the layers inside it.
- `kine docs` says plainly which layers default to `topleft`: video and shader always, an image only without `x`.

## 1.3.0 (2026-10-30)

Voices that act. A line's text can say how to speak it, each sound picks its own voice backend, and two new
backends speak it: Chatterbox on your own machine and ElevenLabs' API.

- The Kokoro voice plugin is on PyPI: `pip install kinescript-kokoro` (Python 3.10 to 3.12). Pushing a tag such
  as `kokoro-v0.1.0` publishes it from `plugins/kinescript-kokoro` (`.github/workflows/release-kokoro.yml`), after
  it has spoken a line on CI. With no voice backend installed, `kine voice` prints that command.
- The project site's hero is a narrated tour, `marketing/hero.json`.
- `kine docs` and the Kokoro plugin's README cover Kokoro's pronunciation fixes: `[word](/phonemes/)` says a word
  with the IPA phonemes given, `[word](-1)` and `[word](+1)` change its stress, and `"speaker": "af_heart,af_bella"`
  blends two voices.
- Delivery tags. `[whispers]`, `[laughs]` or `[sighs]` in a voice's text tell a backend that acts on tags how to say
  what follows. Tags are not words: `[[marks]]`, word ids and captions skip them, a backend without tags gets the
  line without them, and `kine voice` lists what a backend could not do under `ignored`.
- A sound picks its voice backend with `backend` and passes it settings with `options`; both join what decides
  whether a line is spoken again, and a sound without them keeps its old fingerprint, so no existing voice turns
  stale. `KINE_VOICE_CMD_<NAME>` runs one backend in another Python, and `KINE_VOICE_CMD` also answers for the
  backend whose module it runs. Backends get the scene's folder as `base`, for files their options name.
- `kinescript-chatterbox`: Resemble AI's Chatterbox on your own machine. Turbo acts on tags such as `[laugh]` and
  `[sigh]` (`[laughs]` reads as `[laugh]`), the standard model takes `exaggeration`, and either copies the voice of
  a clip of 5 s or more. Chatterbox gives no word times, so the plugin finds them with a wav2vec2 forced alignment
  that reads numbers as they are said and lets a tag such as a laugh fill its own place.
- `kinescript-elevenlabs`: ElevenLabs' API (Eleven v4 by default, with audio tags), any voice in the account by name
  or id, voice settings through `options`, and word times from ElevenLabs' character times. It has no
  dependencies and needs `ELEVENLABS_API_KEY`.
- What a voice backend prints goes to stderr. It used to land in `kine voice`'s JSON and in `kine mcp`'s replies,
  which Chatterbox's loading messages broke.
- Pushing a tag such as `chatterbox-v0.1.0` or `elevenlabs-v0.1.0` publishes that plugin to PyPI
  (`.github/workflows/release-plugins.yml`) after it has spoken a line on CI: Chatterbox with its own models on the
  CPU, ElevenLabs against a stand-in for its API.

## 1.2.0 (2026-10-30)

Sound. Voice-over, music and effects sit on the same timeline as the picture, are levelled and checked without
listening, and a voice can be spoken from a line of text in the scene.

- Sounds are timeline cues. An audio entry takes an `id` and a `role` (voice, music, sfx, ambience) and is timed like
  a layer, with `dur`, `until` and `prev`; layers cue from it (`"at": "vo1.out+0.3"`) and it from layers. A voice
  stretches `"duration": "auto"` to finish; music, ambience and sfx do not, as before.
- A layer's `sound` (`"sound": "pop.wav"`, or `{"src", "at": "out-0.1", "gain", ...}`) plays when the layer starts,
  moves when the layer moves, is skipped when the layer is hidden, and passes through components and sequences.
- `loop` repeats a sound's trimmed file until it ends; `pan` places it from -1 (left) to 1 (right).
- `.mov` (PCM), `.webm` (Opus) and `--from/--to` renders carry the mix. `-o mix.wav` (or `.m4a`, `.mp3`, `.flac`)
  renders the sound alone without drawing frames. `kine probe` lists every sound's start and end.
- A managed mix for scenes whose sounds have roles. Each sound is measured once (loudness, peak, leading silence)
  and set to its role's level: voice -18 LUFS, music -16, ambience -30, sfx peaking at -6 dBFS; `gain` on it is a
  change from that level. Music and ambience dip 14 dB while a voice speaks (0.08 s attack, 0.15 s hold, 0.4 s
  release), worked out from the voice's levels, so the same scene always mixes the same way. An sfx starts past
  its leading silence, so its first sound lands on its cue. The mix is measured and brought to -16 LUFS, then
  limited to -1.5 dBTP. A top-level `mix` changes the targets: `{"loudness", "peak", "levels", "duck"}`, and
  `"duck": false` turns ducking off. Scenes where no sound has a role mix as before.
- `gain` changes over time like any property: keyframes (`[[0, -30], [2, 0]]`), tweens or `=` expressions, in dB
  from the sound's start. `kine check` reports a gain that does not give a number.
- `kine check` hears the sound. It mixes and measures the scene's audio, without drawing a frame and while the
  frames are being checked (warm check time is unchanged for `examples/edit.json` and the promo), and reports a
  voice cut off (`audio-cut`), two voices at once (`voice-overlap`), music and ambience less than 10 LU under a voice
  (`voice-masked`), an sfx whose first sound comes more than 50 ms after its cue (`sfx-late`), a sound that plays
  silence (`audio-silent`), and a mix off its loudness target or over its peak ceiling (`audio-loudness`,
  `audio-peak`). Each issue has the sound's id, a time range and a fix.
- `kine look --audio` (MCP `kine_look` with `audio`) draws the sound under the contact sheet on the frames' time
  axis: a lane per role and one for the mix, each sound's span and id, the duck, and the issues in red. Its JSON
  gives each sound's loudness before and after gain, its leading silence and any shift, and the mix's loudness,
  true peak, loudness range and loudest 3 s.
- Cues from words. A sound's word times come from a words file next to it (`vo1.words.json` for `vo1.wav`), from
  a path or list in its `words` key, or from Whisper's JSON as it is. `"at": "vo1:render"` starts a layer when the
  voice says "render"; `.in`, `.out`, `.mid` and offsets work as on any cue, and repeats are `render_2`, `render_3`.
  Times follow the sound's start and trim. `kine probe` lists each sound's word ids and when they are said, and a
  cue to a word that is not there names the closest one.
- Captions of a voice: `{"type": "captions", "voice": "vo1"}` makes a cue a line from its words, starting when the
  voice starts, and karaoke and pop light each word as it is said instead of guessing from its length.
- `kine look --audio` marks each word a voice says in its lane.
- `examples/voiceover.json`, with a stand-in voice and its words file from `examples/make_media.py`.
- Voice-over from text. A sound's `text` (with `speaker` and `rate`) is what a voice says, and `kine voice
  scene.json` (MCP `kine_voice`) speaks it into its `src`, `voice/<id>.wav` unless it names one, and writes its
  words file. `[[go]]` in the text gives the next word the id `go`, so `"at": "vo1:go"` stays on that word when
  the line is rewritten. A sound is spoken again only when its text, speaker or rate changed (`--force` speaks
  all, `--only vo1` one). `kine check` reports a sound with text that is not spoken yet (`voice-missing`, an
  error) and one whose text changed since (`voice-stale`). Rendering never speaks.
- Voice backends are plugins in the `kinescript.voice` entry-point group, or a command named by `KINE_VOICE_CMD`
  for a backend in another Python, which reads the requests as JSON on stdin; scene text never goes through a
  shell. `plugins/kinescript-kokoro` is the first backend: Kokoro voices, with the time of each word for English.
- Captions that follow a voice no longer get `read-time` warnings; they keep the pace the voice speaks at.
- `examples/narrated.json`: a voice written as text, a marked word and a click on it.
- The Kokoro plugin installs from this repository:
  `pip install "kinescript-kokoro @ git+https://github.com/drknowhow/kinescript#subdirectory=plugins/kinescript-kokoro"`.
  It is not on PyPI, and `kine voice` prints this command when no backend is installed.
- The project site has a sound section: a demo whose voice Kokoro spoke from the scene's text, next to that scene,
  and the `kine look --audio` sheet of it. The timelines under the site's videos show their sounds. The README has
  a Sound section.
- `kine probe` names the file a voice spoken from text plays (`voice/<id>.wav`) instead of none.
- Fixed: theme names such as `"$muted"` were not replaced inside a scene's own components.
- Before a mix, ffmpeg is asked only for its version, not its encoder list as well, so a one-worker render starts
  drawing about 25 ms sooner. `examples/edit.json` renders in 2.20 s, as 1.1.1 does (2.19 s) on the same machine
  the same day.
- Fixed: a scene whose sounds all ended before it did rendered a video cut short at the end of the last sound. The
  mix is now padded to the scene length. Scenes whose sound already reached the end render the same audio, bit for
  bit.

## 1.1.1 (2026-10-30)

- A project site with demos, each video beside the scene file it was rendered from:
  https://drknowhow.github.io/kinescript/. The README, which PyPI shows as the project description, covers 3D,
  the MCP tools and every example, and its links work from PyPI.
- Fixed: a model frame could differ depending on which frames the same worker had drawn before it; on the GPU,
  edges moved by up to 49 levels. Models now draw into an offscreen the size of the frame from the start.
- 3D models draw faster, with the same pixels: work on a mesh that no frame changes is done once, only the
  vertices of triangles facing the camera are converted for Skia, and the ground shadow's outline skips
  points that cannot be on it. On an RTX 5060 Ti with 6 workers, `examples/model.json` exports in 1.5 s instead
  of 1.7 (one frame draws in a median 10 ms instead of 14.8) and `examples/import.json` in 0.84 s instead of
  1.1 (9 ms instead of 12.9).

Fixes from the first outside test, a promo reel built from `kine docs` alone (`examples/gpu-doom`, #11):

- A sequence is a group that ends with its last clip, so its own id is a cue: `"until": "cut.out"` instead of naming
  the last clip. `opacity`, `blur`, `fx`, `enter` and the other layer keys on a sequence apply to the whole cut, and
  `kine check` accepts them. Clip times are unchanged. A group can also end relative to one of its children.
- `**emphasis**` can start and stop inside a word: `g**P**u` colours only the P. Punctuation written outside the
  stars, as in `**word**,`, is no longer coloured.
- On Linux, importing Kinescript without the system EGL and GL libraries now names the packages to install, and the
  README lists them.
- `kine docs` says that `fx.brightness` adds to each channel and `exposure` is the key that darkens footage.

## 1.1.0 (2026-10-30)

First release on PyPI: `pip install kinescript`.

- Fixed: `kine doctor` failed with "the scene has no layers".
- Depth: every layer takes `z`, `rotateX`, `rotateY` and `backface`; a top-level `camera` pans, dollies,
  orbits and rolls with perspective, and `fixed` layers ignore its moves; a group with `"sort": "depth"` draws
  its children far to near. New motions `flip`, `flip-up`, `tumble` and `push`, also per letter with `split`.
  Built on Skia's 4x4 matrices, so no new dependency, and scenes that use no depth draw exactly as before.
  `examples/3d.json` (180 frames at 1080p) renders in 0.93 s on the GPU.
- 3D models: a `model` layer draws a lit solid, a `cube`, `sphere`, `cylinder`, `cone`, `torus` or `plane`,
  or `parts` merged into one object whose triangles are sorted together. Materials take `fill`, `shine`,
  `metal`, `rim` and `bands` (toon steps); a top-level or per-model `light` takes `studio`, `soft`, `dramatic`,
  `flat` or its own amounts. `explode` sends faces outward and the `build` motion assembles a model. The GPU
  shades per pixel in SkSL with 4x MSAA; the CPU shades per vertex with 2x supersampling. Still no new
  dependency. `examples/model.json` (180 frames at 1080p, up to 10,800 triangles drawn a frame) renders in
  2.5 s on the GPU with 6 workers; one frame takes a median 18 ms on the GPU and 72 ms on the CPU.
- 3D text and paths: `"shape": "text"` extrudes letters in any font and `"shape": "path"` extrudes SVG path
  data, filled, or stroked with `strokeWidth` for line icons; `depth` and a 45-degree `bevel` in px. Holes
  (o, a, 8) stay open, curved sides shade smoothly, and both work as `parts`. Outlines are cached per text and
  font. `examples/title3d.json` (the brand mark and wordmark, 150 frames at 1080p, up to 5,718 triangles drawn
  a frame) renders in 1.34 s on the GPU with 5 workers and 2.87 s on the CPU.
- Model files: `src` on a model layer reads `.glb` and `.gltf` (glTF 2.0) and `.obj` with its `.mtl`, in numpy:
  node transforms, base colours (a texture gives its mean colour), metallic and roughness as `metal` and
  `shine`, flat or smoothing-group normals when a file has none. A layer `fill` recolours the whole model; it
  fits inside `w`/`h`. Long triangles are cut to 1/24 of the model's size so the depth sort holds. Unreadable
  or Draco-compressed files fail at `kine check` with the file named.
- `ground` puts a soft shadow under any model on a level floor, fading as the model rises.
  `examples/import.json` (a 15,264-triangle glTF rocket, 180 frames at 1080p, up to 7,410 triangles drawn a
  frame) renders in 1.74 s on the GPU with 6 workers and 3.04 s on the CPU. `examples/make_media.py` writes
  the rocket.
- `bench/stages.py` times each frame's drawing, conversion and readback, and pipe writes to ffmpeg, plus whole
  renders, for vector, video-edit, model and motion-blur workloads. The README, site and launch-video numbers
  are re-measured: the launch video renders in 4.0 s (was quoted as 6.4 s), `examples/edit.json` in 2.3 s
  (was 6.1 s).
- Motion blur averages its sub-frames on the GPU in one pass and reads back only the result, with the same
  bytes as before. Blurred MP4 frames now take the I420 path. `examples/hello.json` with 8 samples: 8.4 ms a
  frame instead of 111 ms, 1.46 s to render instead of 14.78 s; with a transparent background as `.mov`,
  10.6 ms instead of 191 ms, 2.56 s instead of 13.92 s. Past 16 samples, or on the CPU, the numpy average uses
  16-bit sums.
- Fixed: stills and PNG sequences with motion blur saved the last sub-frame instead of the blurred frame.
- The audio mix runs in its own ffmpeg process while the frames render, and the end of a render only joins
  the streams by copying them. The output is byte-identical. The launch video at `-q high` takes 3.44 s instead
  of 3.99 s, and `examples/edit.json` 2.09 s instead of 2.34 s (medians of 5 runs). A writer thread overlapping
  the pipe to ffmpeg was tried first and made renders 4-5% slower, because drawing holds the GIL.
- Render workers stay warm for two minutes between renders in the same process (the MCP server, a script),
  so the next render skips starting them. Rendering again in one process: `examples/model.json` 1.7 s instead
  of 2.45 s, `examples/import.json` 1.08 s instead of 1.65 s, the launch video 2.2 s instead of 2.6 s.
  `kine render` renders once and exits, so it shuts its workers down as before.
- Fixed: images and probed media were cached by path alone, so the MCP server and `kine watch` kept showing a
  file's old contents after it was replaced. The caches now key on the file's modification time and size.
- `kine check` warns past 60,000 model triangles in one frame.
- `z` used to be ignored with a note; it is now depth in px toward the viewer.
- `kine check` warns when text faces away from the camera (mirrored) and when a layer crosses the camera plane.
- `kine check` validates every key against the schema, names the intended key first, and lists
  every problem at once with its layer and field. Synonyms from other tools, CSS gradients,
  Shadertoy and GLSL shaders, comments and trailing commas in JSON are read and noted.
- Missing media and trims past the end of a clip fail before rendering, with nearby file names.
- `kine docs` rewritten for small models: rules, a complete scene, every default, recipes.
- Fixed: a text frame could depend on earlier frames when weight was animated.
- Fixed: transparent .mov/.webm had dark fringes (premultiplied pixels sent as straight alpha).
- Fixed: odd output sizes crashed MP4 encoding.
- Fixed: MP4 colours. Frames were converted with BT.601 and left untagged, which players read as
  BT.709, so pure green played back as #00d700. Output is now BT.709 and tagged as such.
- Fixed: untagged HD source clips were decoded as BT.601; they now follow the player rule
  (BT.709 from 1280 wide or above 576 lines).
- Fixed: video layers were softened by Mitchell resampling even at native size; now Catmull-Rom.
- Frames reach the encoder as I420 converted on the GPU (3.1 MB a 1080p frame instead of 8.3 MB),
  and clips decode as yuv420p and become RGB on the GPU.
- One render process for short scenes and video scenes on the GPU, up to four for long ones;
  the audio mix and the segment join are one pass; x264 keeps its own GOP defaults.
  Against the previous commit: renders of the three examples are 29-38% faster, and files are
  16-34% smaller except hello at -q high (+19% at equal PSNR).
- Fixed: the contrast check skipped text and counters that used the default colour.
- A contrast warning names the shape behind the text and says to move the text clear of it.
- The bar chart recipe adds a label under the baseline, anchored at its top edge.
- Video decodes at source size on a prefetch thread (single worker on `edit.json`: 34 to 60 fps).
- GIFs render at a 720 px long side, 15 fps, 128 colours: on examples/hello.json, 0.78 MB in 1.1 s against 1.22 MB in 2.4 s before.
- `kine still --at end` and negative times; `kine probe clip.mp4`; render results include w and h.
- `look --boxes` labels only top-level layers, outside their boxes.

## 1.0.0 (2026-10-29)

First release.

- Scenes as JSON: layers, keyframes, tweens, AST-checked expressions, OKLab colour blending.
- Cue timing: `"at": "title.out+0.2"`, markers, group-relative times, cycle and missing-id errors.
- Layer types: shapes, SVG paths, arrows, text with per-unit motion, counters, images, video with trim, speed,
  loop and punch-in zoom, captions from SRT/VTT, SkSL shaders, groups and cut-list sequences.
- Motion presets including `snap` for hard cuts; shader presets `mesh`, `aurora`, `grid` and `score`.
- Components: `lowerThird`, `titleCard`, `callout`, `focus`, `progress`, `kinetic`, and user components.
- GPU rendering through Skia with a CPU fallback; frames split across processes and joined without re-encoding.
- Outputs: MP4, ProRes 4444 and VP9 with alpha, GIF, PNG sequences, with an audio mix.
- Agent tools: `kine check`, `kine look`, `kine probe`, `kine docs`, and an MCP server (`kine mcp`).
- Bundled fonts: Space Grotesk and IBM Plex Mono (SIL OFL 1.1).
