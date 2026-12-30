<p align="center"><img src="https://raw.githubusercontent.com/drknowhow/kinescript/main/brand/logo-dark.png" width="460" alt="kinescript"></p>

<p align="center"><b>Video you can diff.</b><br>Motion graphics, video edits and voice-over written as JSON, checked by agents, rendered on the GPU.</p>

<p align="center"><a href="https://drknowhow.github.io/kinescript/">Documentation</a> · <a href="https://github.com/drknowhow/kinescript">Source</a> · <a href="https://github.com/drknowhow/kinescript/blob/main/CHANGELOG.md">Changelog</a> · <a href="https://github.com/drknowhow/kinescript/blob/main/docs/promo.mp4">Launch video</a></p>

<p align="center"><img src="https://raw.githubusercontent.com/drknowhow/kinescript/main/docs/hero.gif" width="720" alt="The Kinescript launch video, rendered by Kinescript"></p>

Kinescript turns a JSON scene into video. Every layer, keyframe, cut and sound is a line of data, so a scene can
be generated, reviewed in a pull request, and changed by a script or an agent. A voice-over can start as a line of
text. The renderer is a pure function of the frame number: any frame renders on its own, which makes previews
instant and lets a render split across processes.

```bash
pip install kinescript
kine doctor
```

It needs Python 3.10 or newer and ffmpeg on your `PATH` ([details](https://github.com/drknowhow/kinescript#install)).

The [launch video](https://github.com/drknowhow/kinescript/blob/main/docs/promo.mp4) is a Kinescript scene,
[`marketing/promo.json`](https://github.com/drknowhow/kinescript/blob/main/marketing/promo.json). It is 35
seconds of 1080p and renders, with audio, in about 3.3 seconds on the development machine. The
[project site](https://drknowhow.github.io/kinescript/) shows more demos, each next to the scene file it was
rendered from.

## What it does

- **Cue timing.** Start and end times can name other layers: `"at": "title.out+0.2"`. Lengthen one layer and
  everything cued after it moves. Cycles and missing references are reported with the ids involved.
- **Animate anything.** Numbers and colours take constants, keyframes (`[[0, 0], [0.6, 1, "outBack"]]`, with
  negative times counted from the layer's end), a tween object, or an expression such as `"=540 + sin(t*3)*40"`.
  Colours interpolate in OKLab.
- **Text that moves per letter.** `"split": "chars"` (or words, or lines) with a staggered enter motion, a
  typewriter reveal with a caret, `**emphasis**` markup, and per-unit expressions (`"unitY": "=sin(T*4 + i)*12"`
  for a wave).
- **Footage.** Video layers with trim, speed, loop, cover/contain fit, punch-in `zoom` around a `focus` point, and
  rounded picture-in-picture. A `sequence` turns a cut list into clips with fade, wipe, slide, zoom, blur, iris,
  push, whip, glitch or luma transitions. Clip audio and music beds are mixed automatically.
- **Sound on the same timeline.** Voice-over, music and effects are cues like layers, a voice's words are cues
  too, a voice can be spoken from text, and sounds with a role are levelled and ducked for you
  ([Sound](https://github.com/drknowhow/kinescript#sound)).
- **Captions** from `.srt`/`.vtt`, inline cues or a voice's word times, with karaoke and pop modes.
- **Shaders.** SkSL layers with `mesh`, `aurora`, `grid` and `score` presets, or your own source.
- **Finishing.** Per-layer blur, shadow, blend modes and colour adjustments; a scene grade with vignette and film
  grain; optional motion blur.
- **Components.** `lowerThird`, `titleCard`, `callout`, `focus` (dim everything but a region), `progress`,
  `kinetic`, the charts `barChart`, `lineChart` and `pieChart`, plus your own with `{{param}}` placeholders.
- **Avatars.** A drawn or glTF character that says a line with its mouth following the words, blinks and breathes on its own, and smiles, gestures and looks on cues ([Avatars](https://github.com/drknowhow/kinescript#avatars)).
- **Review on the frame.** `kine edit scene.json` opens the scene in the browser: click a layer to change its values or drag it, comment on a layer, a word of the voice or the whole scene, draw on the frame, and the agent reads the notes back ([Editor](https://github.com/drknowhow/kinescript#editor)).
- **Outputs.** H.264 `.mp4`, ProRes 4444 `.mov` and VP9 `.webm` with alpha for compositing, `.gif`, PNG sequences.

## 2D

Paths, shapes, masks and effects are drawn by the same Skia renderer as everything else, and every frame is still a
function of the scene and its number alone.

- **Motion along paths.** `along` rides a layer along SVG path data or a path layer (`"#route"`), turned with the
  path when `orient` is set. `position` takes keyframes of points, and `{"keys": [...], "smooth": true}` passes
  through every key without stopping and without overshooting them.
- **Groups with their own time.** A group's enter with a `stagger` brings its children in one by one, in an `order`
  (`start`, `end`, `center`, `edges` or `random`). `speed`, `loop` and `timeRemap` run a group's children on a clock
  of their own, so a looping icon is one group with `"loop": 1.2`.
- **Vector shapes.** `d` takes keyframes and morphs any path into any other. Strokes take `dash` and `dashOffset`
  (marching dashes that still draw on), `corner` rounds every corner, and a rect's `radius` takes four values.
  `rough` wobbles an outline as if drawn by hand and `boil` redraws it several times a second. `combine` merges a
  group's shapes and text into one shape, so a badge with a word cut out of it is a group of a rect and a text.
  Gradients take `angle` and `sweep`, fill text and strokes, and animate.
- **Masks and blends.** `mask` shows a layer through another by its alpha or luma, or their inverse, with a
  `feather`; the mask moves on its own clock, so a lens can slide over a layer that holds still. Seven more blend
  modes: hardLight, colorDodge, colorBurn, exclusion, hue, saturation and luminosity.
- **Layer effects.** `glow`, `outline`, `innerShadow` and `displace` (noise waves that slide), sized by keys that
  animate.
- **Many at once.** `repeat` copies a shape, text, image or group up to 10,000 times, each copy placed and coloured
  by an expression of its number `i`. A `particles` layer emits by `rate` or `burst`, with `life`, `speed`,
  `gravity`, `drag`, and size, opacity and fill over each particle's life; `confetti`, `sparks`, `snow`, `dust` and
  `bubbles` are presets. Each particle comes from its number and a `seed`, so any frame renders on its own. An
  `image` with `frames` or a `sheet` plays frame-by-frame animation.
- **Type on curves.** `textPath` lays text along a path, each letter turned to it, and `offset` slides it along.
  `unitFill` and `unitBlur` colour and blur each letter by an expression, and `sweep(i, n, p, soft)` runs a
  highlight across a line.
- **SVG files.** An `.svg` in an image layer draws as vectors, sharp at any size. An `svg` layer turns the file's
  shapes into layers named by their ids, so each piece can draw on, enter in turn, morph or take a mask.
- **Motion library.** Twelve more enter and exit motions, among them `land` (drops in and bounces), `squash`,
  `elastic`, `rise-mask`, `scramble`, `glitch` and `whip`. `emphasis` plays `pulse`, `shake`, `float` and seven more
  in the middle of a layer's life, once, repeated or looped. Sequences also cut by `iris`, `push`, `whip`, `glitch`
  and `luma`, and `barChart`, `lineChart` and `pieChart` are charts whose bars grow, line draws on and slices sweep
  round.
- **Motion an agent can read.** `kine look --trails` draws each moving layer's path over the frames, a dot a frame,
  so the spacing shows eases, overshoots and stops; `--onion 3` draws the three frames before each one over it.
  `kine probe --curve title.x` gives a key's value and speed at every frame. `kine check` warns `stop-and-go`,
  `strobe` and `slow-effects`.

A dot that rides a dashed route as it draws on:

```json
{"id": "route", "type": "path", "d": "M200 700 C 600 300 1300 1000 1720 400", "stroke": "#9299a8",
 "strokeWidth": 5, "dash": [14, 10], "draw": [[0, 0], [3, 1, "inOutSine"]]},
{"id": "dot", "type": "circle", "r": 18, "fill": "#ff633f", "glow": 24,
 "along": {"d": "#route", "p": [[0, 0], [3, 1, "inOutSine"]], "orient": true}}
```

## 3D

Depth and models are drawn by the same Skia renderer as everything else, with no extra dependency. On a GPU with
the `gl` extra, model layers draw on OpenGL through a depth buffer instead, from the same JSON. Scenes that use no
depth draw exactly as before.

- **Camera and depth on any layer.** Every layer takes `z`, `rotateX`, `rotateY` and `backface`. A top-level
  `camera` pans, dollies, orbits and rolls with perspective, looks at and follows a `target` point or layer, can
  `shake` like a handheld camera, and pulls focus with depth of field (`aperture`, `focus`); `fixed` layers ignore
  its moves, and a group with
  `"sort": "depth"` draws its children far to near. The `flip`, `flip-up`, `tumble` and `push` motions work on
  whole layers and per letter with `split`. A two-sided card is a group with `"backface": "hidden"` on each side.
  `fog` fades far layers into the background colour, or a colour of your own.
- **Stages.** A group with `"sort": "pixel"` draws each child with an image of its depth and shows the nearest at
  each pixel, so models and cards pass through each other with a clean edge, and a model's `ground` shadow lies
  on a floor layer. With `"shadows": true` its models cast shadows from the key light onto the floor, walls and
  each other.
- **Model layers.** `"type": "model"` draws a lit `cube` (`r` rounds it), `sphere`, `cylinder`, `cone`, `capsule`,
  `torus` or `plane`, a `lathe` turned from a profile, a `tube` along a path (its `draw` grows it), or
  several shapes merged as `parts` so their triangles are depth-sorted together; part keys animate like layer keys.
  `repeat` draws copies of a model merged into one mesh, each placed and coloured by an expression of its number
  `i`: a waving grid of 100 cubes is one layer. Materials take `fill`, `shine`, `metal`, `rim`, `bands` (toon
  steps), `glow`, `transparency` (see-through, the far side showing) and `texture`, wrapped round the shape with the
  texture's `repeat` and `offset`: an
  image, a video that plays on the model, or `"#groupId"`, a group of layers drawn on it at each frame's time, such as
  an app on a phone's screen. `light`, for the scene or one model, takes `studio`, `soft`,
  `dramatic` or `flat`, or your own amounts, and every amount, its `azimuth`, `elevation` and colour animate. It
  follows the camera, or with `"follow": "world"` stays in the scene as the camera orbits. `lights` adds up to three
  more, directional or point, and `env` gives shiny and metal models an environment to reflect. `edges` draws
  lines along creases and the outline, or along every edge as a wireframe, hidden where something is in front of
  them. `explode` sends faces outward and the `build` motion assembles a model.
- **Extruded text and SVG paths.** `"shape": "text"` extrudes letters in any font and `"shape": "path"` extrudes
  SVG path data, filled, or stroked with `strokeWidth` for line icons. Both take a `depth` and a 45-degree `bevel`.
- **Model files.** `src` reads `.glb` and `.gltf` (glTF 2.0) and `.obj` with its `.mtl`: node transforms, base
  colours and base colour textures, emission (`emissiveFactor` and `emissiveTexture`, or `Ke` and `map_Ke`),
  transparency (`alphaMode` `BLEND`, or `d` and `Tr`), and metallic and roughness as `metal` and `shine`.
  Meshopt-compressed and quantized files (`gltfpack -c`) are read as they are; Draco-compressed ones with
  `pip install "kinescript[draco]"`.
  `animation` plays a glTF file's clips on the layer's clock: node movement, morph target weights and skins, with
  `speed`, `loop` and `start`. `ground` puts a soft shadow under any model, straight down or, with
  `"from": "light"`, cast along its key light.
- **Cutaways.** `"cut": {"from": "front", "at": 0.5, "cap": "#f2c94c"}` takes one side off a model up to `at`
  (animatable) and closes the opening with a flat face; a part inside another shows its own colour on the cut.
  `repeat` with `"spread"` scatters seeded copies in a disc, on a ring, in a box, in a ball or on its shell, kept
  `gap` apart and out of the balls in `avoid`. A `tube` can run in depth, through `points`, along a seeded `walk`,
  or as `rays` from its middle.
- **Guided tours.** `"pin": {"layer": "cell", "at": [x, y, z]}` keeps a layer, such as a `callout`, on a point of a
  turning model. `use: "tour"` turns a list of stops into an explainer: the camera flies to each stop's `focus`,
  zooms and swings round it while its `say` line plays, with an optional `title`/`body` card and a pinned `note`.
  Each stop lasts as long as its line. `dim` washes out the models a stop does not focus or `keep`, and `wash`
  does the same for any layer by hand. `kine docs explainers` documents it, with a complete scene.

`kine docs 3d` is the reference for depth, the camera and model layers.

A 3D title that builds in and turns to face the camera:

```json
{"id": "title3d", "type": "model", "shape": "text", "text": "LAUNCH",
 "x": "50%", "y": "50%", "size": 240, "weight": 800, "depth": 70, "bevel": 5,
 "rotateY": [[0, -40], [2.4, 0, "outCubic"]], "rotateX": [[0, 18], [2.4, 0, "outCubic"]],
 "shine": 0.6, "enter": {"name": "build", "dur": 1.2}}
```

## Sound

Sounds are a top-level `audio` list, timed like layers and mixed by ffmpeg while the frames render.

- **Cues both ways.** `"at": "vo1.out+0.3"` starts a layer 0.3 s after the voice ends, and a sound can start at
  `"title.in"`. A layer's `"sound": "pop.wav"` plays when it appears and moves when it moves. A voice stretches an
  `auto` duration so it is never cut off.
- **Words are cues.** A words file next to a voice (`vo1.words.json`, or Whisper's JSON as it is) times each
  word: `"at": "vo1:render"` starts a layer as the voice says "render", and `{"type": "captions", "voice": "vo1"}`
  captions it, lighting each word as it is said.
- **Voice-over from text.** Write what a voice says in `text` and `kine voice` speaks it through a plugin, writing
  the file and its word times: [Kokoro](https://github.com/drknowhow/kinescript/tree/main/plugins/kinescript-kokoro)
  (local, fast),
  [Chatterbox](https://github.com/drknowhow/kinescript/tree/main/plugins/kinescript-chatterbox) (local,
  cloned voices) or [ElevenLabs](https://github.com/drknowhow/kinescript/tree/main/plugins/kinescript-elevenlabs)
  (cloud, needs an API key), picked per sound with `backend`. `[[go]]` in the text names the next
  word, so a cue to `vo1:go` survives a rewrite of the line. Only a line whose text, speaker, rate, backend or
  options changed is spoken again, and rendering never calls a speech engine.
- **Delivery tags.** `[whispers]`, `[laughs]` or `[sighs]` in the text tell ElevenLabs how to say what follows.
  Chatterbox takes them too but acts them only some of the time: in test takes it made a sound where `[laughs]`
  goes in six of nine and whispered in none of seven. Tags are not words, so cues, marks and captions skip them,
  and Kokoro says the line without them.
- **A mix without listening.** Give a sound a `role` and it is set to that role's level: voice -18 LUFS, music
  -16, ambience -30, effects peaking at -6 dBFS. Music and ambience dip 14 dB while a voice speaks, an effect's
  leading silence is skipped so it lands on its cue, and the whole mix ends at -16 LUFS with peaks under
  -1.5 dBTP. A top-level `mix` changes the targets. Sounds without a role are mixed as given.
- **Checked and drawn.** `kine check` mixes and measures the sound and reports a voice cut off or masked by the
  music, an effect that lands late, silence, and a mix off its targets. `kine look --audio` draws the sound under
  the frames on the same time axis.
- **Everywhere.** Gain takes keyframes and expressions like any property; sounds loop and pan; the mix goes into
  MP4, MOV, WebM and `--from/--to` renders, and `-o mix.wav` renders the sound alone.

A narrated beat with a click on a marked word, over music that ducks under the voice:

```json
"audio": [
  {"id": "vo", "role": "voice", "at": 0.6, "text": "Each word it says is a [[hit]]cue."},
  {"id": "bed", "role": "music", "src": "bed.m4a", "loop": true, "until": "end", "fadeOut": 1.5}
],
"layers": [
  {"id": "cue", "type": "text", "text": "Cue", "size": 200, "at": "vo:hit", "sound": "click.wav", "enter": "pop"},
  {"id": "cc", "type": "captions", "voice": "vo", "mode": "karaoke"}
]
```

`kine voice scene.json` speaks it once. The
[voice demo](https://drknowhow.github.io/kinescript/sound.html) on the project site plays the result with sound, next
to its scene file. Install the plugin for the voice you want next to Kinescript:

```bash
pip install kinescript-kokoro       # local and fast; on Python 3.13 add --ignore-requires-python (no PyTorch)
pip install kinescript-chatterbox   # local, copies a voice from a clip, tags hit or miss; installs PyTorch
pip install kinescript-elevenlabs   # ElevenLabs' API, acts on tags; needs ELEVENLABS_API_KEY
```

A plugin can also live in another Python, for Kokoro on Python 3.14 or newer or to keep PyTorch out of
Kinescript's environment: point `KINE_VOICE_CMD`, or `KINE_VOICE_CMD_<NAME>` for one backend, at it. Each plugin's
README has the details:
[Kokoro](https://github.com/drknowhow/kinescript/tree/main/plugins/kinescript-kokoro),
[Chatterbox](https://github.com/drknowhow/kinescript/tree/main/plugins/kinescript-chatterbox),
[ElevenLabs](https://github.com/drknowhow/kinescript/tree/main/plugins/kinescript-elevenlabs).
Kokoro, Chatterbox and ElevenLabs belong to their owners. Kinescript and its plugins are not affiliated with or
endorsed by them; the names say which voice each plugin calls.

## Built for agents

An agent cannot watch a video, so Kinescript gives it things it can read:

| Command | What the agent gets |
|---|---|
| `kine docs [TOPIC]` | the scene reference, short enough to keep in context; `3d`, `avatars`, `brands` and `explainers` are topics of their own |
| `kine check scene.json` | every problem at once as JSON, each with its layer, time range and a fix |
| `kine look scene.json --boxes` | one PNG of many labelled frames, with every layer outlined and the top-level ones named |
| `kine look scene.json --wire --depth` | the same frames with every model's triangles drawn over them, and each stage's depth image, nearer brighter |
| `kine look scene.json --trails --onion 3` | the same frames with each moving layer's path, a dot a frame, so the spacing shows its speed, eases and stops, and the three frames before each one drawn fainter over it |
| `kine look scene.json --audio` | the same frames with the sound under them: a lane per role and the mix, the duck and issues, plus each sound's measured loudness |
| `kine probe scene.json --at 3.2` | resolved in/out of every layer and each visible layer's screen box and anchor |
| `kine probe scene.json --curve title.x` | the value and its speed at every frame, where it holds still and its fastest frame |
| `kine look avatars/host` | every pose of an avatar on one sheet: each mouth shape, blinks, glances, expressions and gestures, with pivots marked |
| `kine avatar check avatars/host` | an avatar folder's problems, and what it has: parts, mouth shapes and the ones that fall back, eyes, expressions and gestures |
| `kine avatar new avatars/mine` | a copy of the built-in starter avatar (`"avatar": "kine:host"` in a scene) as svg parts to redraw |
| `kine probe scene.json --mouth vo1` | the voice's mouth track: which of nine mouth shapes shows when, and whether it came from the backend's phonemes, the spelling of each word, or loudness |
| `kine still` / `kine render` | a frame, a range (`--from/--to`), a draft (`-q draft --scale 0.5`) or the final file |
| `kine receipt out.mp4` | JSON saying whether `out.mp4`, its scene and every file the scene reads (footage, sounds, fonts, models, the brand) still have the SHA-256 recorded in `out.mp4.receipt.json`, which `kine render` writes beside each video unless given `--no-receipt`; it lists the files changed, missing or newly read and exits 1 when any differ (command line only) |
| `kine watch scene.json` | the contact sheet, made again every time the file is saved |
| `kine edit scene.json` | a browser page to edit layers, comment on frames, captions and voice, and draw on the frame, for an agent to read (`--port`, `--no-open`) |
| `kine voice scene.json` | each sound with text spoken into its file, with its word times, skipping what has not changed |
| `kine brand ...` | the brand library: list, show, init, use, set, add-file, import, check, preview, and the wizard (see [Brands](#brands)) |

`kine check` reports unknown keys and bad values, missing media and out-of-range trims, text off the canvas or
in the safe margin, overlapping text, contrast under 3:1 against what is actually behind the text, tiny text and
too little reading time. When the scene has sound it mixes and measures it, without drawing a frame, while the
frames are checked, and reports a voice cut off by the scene end, two voices at once, music less than 10 LU under a
voice, an effect whose first sound comes late, a silent sound, and a mix off its loudness target or at its peak
ceiling. An unknown key names the intended key first. Common names from other tools (`color`,
`fontSize`, `duration`, `position`) are read and reported as info notes. It exits with status 1 while there are
errors.

The same tools are available over MCP (`kine mcp`) as `kine_docs`, `kine_check`, `kine_look`, `kine_still`,
`kine_probe`, `kine_render`, `kine_voice`, `kine_feedback` and `kine_brand`. They take a scene as a file path or as the JSON object itself, and `kine_look`
and `kine_still` return images inline. `kine_feedback` lists, answers and resolves the review notes kept in
`<scene>.feedback.json` (`list` returns open notes in time order, marked `stale` when the scene changed after the note).

```json
{
  "mcpServers": {
    "kinescript": {"command": "kine", "args": ["mcp"]}
  }
}
```

## Editor

<p align="center"><img src="https://raw.githubusercontent.com/drknowhow/kinescript/main/docs/editor.jpg" width="900" alt="The kine edit page: the narrated example with the word Check selected on the frame, its values and a note field in a sidebar on the right, and a time strip under the clip with a lane for every layer and sound"></p>

`kine edit scene.json` serves a page on `127.0.0.1` (it opens your browser; `--port` and `--no-open` change that). It is
for the moment after an agent has made a scene and a person has to say what is wrong with it, or fix a number.

- **Select on the frame.** Hover outlines the layer under the pointer and a click selects it. Text, shapes, captions,
  groups and layers drawn onto a screen or card face can all be picked. A sidebar on the right shows its values and a
  note field, and the frame outlines what the sidebar applies to, with a tag. Dragging a layer writes its `x` and `y`
  to the scene file in one save.
- **Edit the values that are plain numbers and text.** A layer's values, such as `text`, `size`, `fill`, `x`, `y` and timing, or a
  voice's `text`, `speaker`, `at` and `volume`. Animated values and expressions are shown as such and left to the
  agent. The page refuses to write when the file changed under it, when the scene has comments (rewriting would drop
  them), or when the result would not load.
- **A strip under the clip.** One lane for every layer, lit while it is on screen, with an eye that hides it in the
  preview only (the scene file is not touched). Sounds get their own lanes: a voice shows its words, a captions
  layer its cues. Layers, sounds and notes are colour-coded by kind, with filter chips to hide a kind. Ctrl+wheel
  zooms the strip and Shift+wheel or a sideways swipe moves it. Hold Ctrl over a lane to outline its component on
  the frame. Each sound has a play button that plays it alone, or one word of a voice.
- **Notes.** Comment on a layer, a point on it, a sound, one word, a caption or the whole scene (`+ scene`), or draw
  on the frame (`Draw`, or `D`). Notes are saved in `scene.feedback.json` beside the scene, with a hash of the scene
  so a note made before an edit is marked `stale`.

The agent reads them with the `kine_feedback` MCP tool:

| Action | What it does |
|---|---|
| `list` | open notes in time order, each with its time, layer, sound, word, point or strokes, and `stale` |
| `get` | one note, with its replies |
| `reply` | answers a note without closing it |
| `resolve` | closes a note, with an optional reply |

With `still=true`, `list` and `get` return the frame at the note's time with its point ringed and its strokes drawn in
yellow, so the agent sees what the person pointed at. The editor draws frames on the CPU, whatever `KINE_BACKEND` says,
because its server answers on several threads.

## Brands

<p align="center"><img src="https://raw.githubusercontent.com/drknowhow/kinescript/main/site/demos/brand-tidewater.jpg" width="440" alt="The brand demo in the made-up Tidewater brand's light palette: teal and coral bar and pie charts on cream"> <img src="https://raw.githubusercontent.com/drknowhow/kinescript/main/site/demos/brand-tidewater-dark.jpg" width="440" alt="The same scene in the brand's dark palette: light teal and coral charts on deep teal"></p>

A brand is a folder with a `brand.json` and its logo, font and sound files. It holds palettes (dark, light or any
names), fonts, text styles, chart colours, logos and where they go, a logo bug, motion defaults, component styles, an
intro and outro, sound defaults (voice, music bed, gains, mix) and a colour grade. A scene names it in one line:

```json
{"canvas": {"w": 1920, "h": 1080}, "brand": "brand", "variant": "light", "intro": true, "outro": true,
 "layers": [{"use": "titleCard", "title": "Tides **rising**"},
            {"id": "note", "type": "text", "text": "Q3 was our best quarter", "textStyle": "caption", "fill": "$muted",
             "x": "50%", "y": "88%"}]}
```

The built-ins draw in the brand, `$accent`, `$text` and the other palette names work anywhere a colour does, and
`"textStyle"` gives a text layer the brand's font, size, weight and tracking. The theme resolves as built-in defaults,
then the brand, then the scene's `theme`, and a part the brand lists in `lock` cannot be changed by a scene.
`kine check` reports text and chart colours below the contrast they need, logos drawn under their minimum size, and
locked parts a scene changes. The two pictures above are the same scene file in the brand's light and dark
palettes; only its `"variant"` line differs (`site/demos/brand-tidewater*.json`).

Brands live in a library, `~/.kinescript/brands` (`KINE_BRANDS` moves it):

- `kine brand init acme` makes one from the default Kinescript brand, and `kine brand use acme` copies it into the
  project's `brand/` folder. The project keeps that copy until you run `use` again, so a change to the library brand
  never changes a finished video.
- `kine brand set acme palettes.dark.accent '"#ff633f"'`, `add-file` and `remove-file` change it. Each write is
  checked and atomic, and `--rev` refuses it when the brand changed since you read it.
- `kine brand import acme logos/mark.svg` proposes dark and light palettes and chart colours from a logo's colours,
  each passing the contrast checks; `--apply` writes them.
- `kine brand wizard` opens a page on `127.0.0.1` with the palettes and their contrast, type, logos and placements,
  intro and outro, sound, a gallery of every built-in drawn in the brand, and the raw file.

The wizard, `kine brand` and the `kine_brand` MCP tool make every change through the same code, so an agent can do
all of it. `kine docs brands` documents the format.

## Avatars

<p align="center"><img src="https://raw.githubusercontent.com/drknowhow/kinescript/main/site/demos/avatar-host.jpg" width="440" alt="The built-in host, a plain figure in an orange shirt, points at a bar chart whose third bar is highest"> <img src="https://raw.githubusercontent.com/drknowhow/kinescript/main/site/demos/avatar-3d.jpg" width="440" alt="A round 3D head with an orange shirt turns toward the title Make it move"></p>

An avatar is a character drawn once, in a folder with an `avatar.json`, that a scene makes talk. A drawn avatar is SVG
parts on pivots with nine mouth shapes; a 3D one is a glTF file whose mouth shapes, blink and expressions are morph
targets by name and whose gestures are its animation clips. `say` gives it a line, and its mouth follows the words:

```json
{"id": "host", "use": "avatar", "avatar": "kine:host", "x": "20%", "y": "58%", "h": 900,
 "say": {"text": "Sales grew all year, and the [[third]]third quarter was the best one."},
 "expressions": [{"name": "surprise", "at": "host-say:third", "dur": 1.2}],
 "gaze": [{"at": 0, "target": "camera"}, {"at": "host-say:third", "target": "#sales"}],
 "gestures": [{"name": "point", "at": "host-say:third"}]}
```

- `kine voice` speaks the line and writes its word times and a mouth track (`kine probe --mouth`): shapes from
  Kokoro's phonemes where it gives them, otherwise from each word's spelling. A recorded voice with a words file
  works the same way.
- Expressions, gestures and gaze are lists on the layer, each at a cue. Between them the avatar blinks, breathes and
  glances, at times taken from its id and seed, so every render of a frame is the same.
- `"avatar": "kine:host"` is the built-in starter, a plain friendly figure in the scene's palette, with five
  expressions and six gestures. `kine avatar new avatars/mine` copies it as SVG parts to redraw. A brand can name
  avatars and their voices (`"avatar": "brand:host"`).
- `kine look avatars/mine` draws every pose on one sheet, and `kine avatar check` lists a folder's problems.
  `kine check` reports a line with no word times, mouth shapes an avatar lacks, and gestures that move the same part
  at once.

`kine avatar from-images FOLDER` builds an avatar from generated pictures: a portrait, then edits of it that change
only the mouth (nine shapes), the eyes (a blink, looks left and right) or the eyes and brows (expressions). It keys
out the background, lines each picture up with the portrait and lays what each one changed over it as a patch;
`--init` writes the prompts. `examples/avatars/maya` was made this way from fourteen Nano Banana 2.1 edits.

A part with `"effect": true` stays hidden until an expression or gesture names it: sparkles, a sweat drop, an anger
mark. `fx-NAME.svg` beside the pictures becomes one, and `source.json` adds expressions and gestures that show it.
`examples/avatars/rin`, an anime presenter, has four.

`examples/avatars/cue` (a robot whose mouth is a waveform) and `examples/avatars/slate` (a clapperboard whose clapper
is its jaw) are drawn SVG avatars from `brand/make_mascots.py`, coloured by palette roles.

`examples/avatar3d.json` is a 3D avatar built from a head that `examples/make_media.py` generates. Drawn avatars cost
little more to render than still pictures of them (`bench/stress.py avatars-4`). `kine docs avatars` documents the
format.

## Install

Requires Python 3.10+ and ffmpeg on `PATH` (for example `winget install Gyan.FFmpeg`, `brew install ffmpeg` or
`sudo apt install ffmpeg`). On Linux, `skia-python` also loads the system's EGL, GL and fontconfig libraries, even
with `KINE_BACKEND=cpu`. A bare container or server needs `sudo apt install libegl1 libgl1 libfontconfig1`, or
importing Kinescript fails with `libEGL.so.1: cannot open shared object file`.

```bash
pip install kinescript
kine doctor        # ffmpeg path, GPU availability, default font
```

On a GPU, `pip install "kinescript[gl]"` adds moderngl, and model layers draw on OpenGL. On an RTX 5060 Ti that drew a
cel-shaded test scene of 76,000 triangles in 5 to 9 ms a frame instead of 155 to 193, and parts of one model that
cross meet cleanly. Textured and see-through models and a stage's shadow map draw there too: a frame of
`examples/product.json` drew in 100 to 110 ms in 2.3.0 and draws in about 5. A model's copies (`repeat`) that move
are placed by the GPU from one copy's mesh, and a stage's models that follow one another are merged there: a frame
of a tour of 24 models drew in 14.5 to 15.0 ms and draws in 7.9 to 8.4. Without it they draw with Skia.

From a checkout: `pip install -e .`

Dependencies are `skia-python`, `numpy` and `glfw`. Space Grotesk, IBM Plex Mono and Kinescript Sans
(Regular and Bold, made for Kinescript with YepType; all SIL Open Font License) ship with the package, so default text looks the same on every machine.

## Quick start

```bash
kine new scene.json
kine check scene.json
kine look scene.json --boxes
kine render scene.json -o scene.mp4
```

```json
{
  "canvas": {"w": 1920, "h": 1080, "fps": 30, "bg": "#0a0c10"},
  "grade": {"vignette": 0.35, "grain": 0.04},
  "layers": [
    {"id": "dot", "type": "circle", "x": "50%", "y": "50%", "r": 26, "fill": "$accent",
     "dur": 1.1, "enter": {"name": "pop", "dur": 0.4}, "exit": "fade"},
    {"id": "title", "type": "text", "text": "Motion, **written.**", "x": "50%",
     "y": "46%", "size": 140, "weight": 700, "split": "chars", "at": "dot.out-0.1",
     "dur": 3.2, "enter": {"name": "snap", "stagger": 0.03}, "exit": "fade"},
    {"id": "sub", "type": "text", "text": "scenes as data", "x": "50%", "y": "62%",
     "size": 40, "fill": "$muted", "at": "title.in+0.6", "until": "title.out",
     "enter": "rise"}
  ]
}
```

More scenes in [`examples/`](https://github.com/drknowhow/kinescript/tree/main/examples):

- [`hello.json`](https://github.com/drknowhow/kinescript/blob/main/examples/hello.json): a title animation, 4.2 s.
- [`edit.json`](https://github.com/drknowhow/kinescript/blob/main/examples/edit.json): a cut list with a
  punch-in, a transition, a lower third, a callout, karaoke captions and a music bed, 10.4 s.
- [`3d.json`](https://github.com/drknowhow/kinescript/blob/main/examples/3d.json): a camera move past layers
  at several depths and a card that turns over, 6 s.
- [`model.json`](https://github.com/drknowhow/kinescript/blob/main/examples/model.json): lit primitives and a
  ring around a ball that builds in and flies apart, 6 s.
- [`title3d.json`](https://github.com/drknowhow/kinescript/blob/main/examples/title3d.json): the brand mark as an
  extruded SVG path and the wordmark as extruded text, 5 s.
- [`import.json`](https://github.com/drknowhow/kinescript/blob/main/examples/import.json): a glTF rocket on a
  ground shadow, 6 s.
- [`stage.json`](https://github.com/drknowhow/kinescript/blob/main/examples/stage.json): a ring through a panel
  and a ball that comes through it, on a floor, in a stage, 6 s.
- [`lights.json`](https://github.com/drknowhow/kinescript/blob/main/examples/lights.json): a ringed planet under a
  key light that stays in the scene as the camera orbits, a blue light from the side, a warm point light below and
  a glowing ring, 6 s.
- [`reflections.json`](https://github.com/drknowhow/kinescript/blob/main/examples/reflections.json): chrome, gold
  and gloss reflecting their environments as the camera turns, 6 s.
- [`fog.json`](https://github.com/drknowhow/kinescript/blob/main/examples/fog.json): a hall of pillars fading
  into fog as the camera walks in and a ball comes out of it, 6 s.
- [`shadows.json`](https://github.com/drknowhow/kinescript/blob/main/examples/shadows.json): a cone, a ring and a
  cube in a stage, their shadows swinging across the floor and up the wall as the key light moves, 6 s.
- [`camera.json`](https://github.com/drknowhow/kinescript/blob/main/examples/camera.json): a handheld camera
  that follows a ring past posts at several depths, orbiting it, then pans to a word, 6 s.
- [`focus.json`](https://github.com/drknowhow/kinescript/blob/main/examples/focus.json): focus pulls from a cone
  to a ring to a cube in a stage, each pixel blurred by its own depth, 6 s.
- [`textures.json`](https://github.com/drknowhow/kinescript/blob/main/examples/textures.json): boards on a crate,
  a label on a can and a map on a globe, on a tiled floor, as the camera swings round, 6 s.
- [`screens.json`](https://github.com/drknowhow/kinescript/blob/main/examples/screens.json): an animated app on a
  phone's screen and footage round a turning drum: a group and a video as textures, 6 s.
- [`edges.json`](https://github.com/drknowhow/kinescript/blob/main/examples/edges.json): a toon-shaded rocket with
  outlines, a hidden-line wireframe ring and extruded letters with their creases drawn, 6 s.
- [`glass.json`](https://github.com/drknowhow/kinescript/blob/main/examples/glass.json): a ball and a ring inside a
  glass case, and a ring that turns see-through, its inside showing, 6 s.
- [`product.json`](https://github.com/drknowhow/kinescript/blob/main/examples/product.json): a glTF can, its label
  a texture inside the file, turning on a table under a studio light and environment, with its shadow on the table
  and two more cans out of focus behind it, 6 s.
- [`cubes.json`](https://github.com/drknowhow/kinescript/blob/main/examples/cubes.json): a ripple through a grid of
  144 cubes, one model layer with `repeat`, each copy placed and coloured by an expression of its number, 6 s.
- [`shapes.json`](https://github.com/drknowhow/kinescript/blob/main/examples/shapes.json): a rounded box, a
  capsule, a lathed vase and cup, and a tube that draws a route between them, 6 s.
- [`character.json`](https://github.com/drknowhow/kinescript/blob/main/examples/character.json): a skinned glTF
  figure playing its `walk` and `wave` clips: two walk across a floor with their shadows while a third waves, 6 s.
- [`voiceover.json`](https://github.com/drknowhow/kinescript/blob/main/examples/voiceover.json): titles cued from
  the words of a voice-over, karaoke captions of it, and a music bed that dips under it, 5.4 s.
- [`narrated.json`](https://github.com/drknowhow/kinescript/blob/main/examples/narrated.json): the same idea
  with a voice written as text, a marked word and a click on it. Run `kine voice examples/narrated.json` first.
- [`logo.json`](https://github.com/drknowhow/kinescript/blob/main/examples/logo.json): the brand mark draws on,
  its arms morph into a play mark and back, and the wordmark slides out from behind it through a mask while the dot
  glows, 6 s.
- [`kinetic.json`](https://github.com/drknowhow/kinescript/blob/main/examples/kinetic.json): a title whose letters
  rise from the middle out and pop in a random order, a version badge cut out of its plate with `combine`, a line
  that drops from behind a rule through a mask, and keyframe squares looping on a dashed track, 6 s.
- [`explainer.json`](https://github.com/drknowhow/kinescript/blob/main/examples/explainer.json): hand-drawn boxes
  that boil, and a dot that rides a dashed route through `kine check`, which glows, into the video box, with a lens
  mask lighting the route round the dot, 6 s.
- [`confetti.json`](https://github.com/drknowhow/kinescript/blob/main/examples/confetti.json): a counter runs to a
  million and three confetti bursts go off behind and beside it, over drifting dust, 6 s.
- [`flipbook.json`](https://github.com/drknowhow/kinescript/blob/main/examples/flipbook.json): a pixel-art figure
  from an eight-cell sprite sheet walks up to a flame drawn as twelve numbered files, 6 s.
- [`textpath.json`](https://github.com/drknowhow/kinescript/blob/main/examples/textpath.json): a title rises letter
  by letter onto an arch, a ring of text turns once round a counter of its degrees, and a line types itself along a
  wave, 6 s.
- [`sweep.json`](https://github.com/drknowhow/kinescript/blob/main/examples/sweep.json): a highlight runs across a
  line, a word's letters take the colours of a turning wheel, and words come into focus one by one, all by unit
  expressions of `i`, `n` and `sweep`, 6 s.
- [`vector.json`](https://github.com/drknowhow/kinescript/blob/main/examples/vector.json): an SVG emblem grows from
  its own 120 px to 600, sharp all the way, beside a spinner played from an eight-cell SVG sheet, 6 s.
- [`svg.json`](https://github.com/drknowhow/kinescript/blob/main/examples/svg.json): the same emblem as an svg layer,
  brought on piece by piece by its ids in the file: the badge pops, the ring's dashes march, the star draws on and
  turns and the dots pop one by one, 6 s.
- [`motions.json`](https://github.com/drknowhow/kinescript/blob/main/examples/motions.json): twelve cards, each
  brought on by one of the motions 1.6.1 adds, from `land` and `squash` to `scramble`, `glitch` and `whip`, under a
  title that rises from behind its edge, 7 s.
- [`emphasis.json`](https://github.com/drknowhow/kinescript/blob/main/examples/emphasis.json): ten cards that pulse,
  beat, shake, wiggle, wobble, float, bob, flash, tada and spin in the middle of their lives, under a title a wave
  runs across, 6 s.
- [`transitions.json`](https://github.com/drknowhow/kinescript/blob/main/examples/transitions.json): six two-clip
  sequences cutting at once, by iris, push, whip, glitch and two luma wipes, one through a radial map and one
  through a map dark at both ends, 5 s.
- [`charts.json`](https://github.com/drknowhow/kinescript/blob/main/examples/charts.json): a bar chart whose bars
  grow in turn under their counting values, a line that draws on through five points, and a doughnut whose slices
  sweep round, 5 s.

`edit.json`, `import.json`, `textures.json`, `screens.json`, `edges.json`, `product.json`, `voiceover.json`,
`narrated.json`, `flipbook.json`, `vector.json` and `svg.json` read sample media: run `python examples/make_media.py` first to
generate it.

## Performance

Measured on the development machine (Intel Core Ultra 7 265, 20 threads, NVIDIA RTX 5060 Ti, Windows 11),
2026-10-31:

| Workload | Result |
|---|---|
| Drawing one 1080p frame of the launch video on the GPU, converted to I420 and read back as a render does | median 2.0 ms, p95 3.3 ms (all 1038 frames) |
| Launch video, 34.6 s at 1080p30, `-q high`, with audio | 3.6 s wall, about 290 frames/s (median of 5 runs) |
| `examples/edit.json`, 10.4 s with two decoded video clips | 1.95 s wall, 160 frames/s (median of 5 runs) |

[`python bench/stages.py`](https://github.com/drknowhow/kinescript/blob/main/bench/stages.py) splits the time
per frame into drawing, conversion and readback, and writing to ffmpeg for several workloads, and times whole
renders. [`python bench/stress.py`](https://github.com/drknowhow/kinescript/blob/main/bench/stress.py) generates
41 scenes that each push one thing far past the examples (2000 layers, 60 cuts, 4K, 120 s, 16-sample motion blur
with alpha, 600 caption cues, 200 morphing paths, 50 masks, a stage of 16 layers, a textured model of 102,400
triangles and more), then checks, renders and probes each one in its own process and reports time, peak memory and
whether the output holds every frame.

Rendering uses Skia on the GPU through a hidden OpenGL context, one per worker process. A long render is split into
chunks, encoded in parallel and joined without re-encoding, while another ffmpeg process mixes the audio.
`kine render` draws up to 2,000 frames of 2D without footage in one process. The MCP server splits sooner, because
its workers stay warm for two minutes between renders.

## Limits

- Without a usable GPU, Kinescript falls back to Skia's CPU rasteriser. With the Windows `skia-python` wheel this is
  very slow (about 0.65 s per 1080p frame for the launch video); use `--scale 0.5` for previews on such machines.
  `KINE_BACKEND=cpu` forces this path. Blur, shadows, masks and layer effects draw in offscreen layers, which the
  CPU fills slowly: a blur over a whole 1080p layer takes about 0.44 s, and a split text whose letters blur as they
  enter blurs a layer for each letter (up to 179 s a frame for `bench/stress.py`'s `text-split`). `kine check` warns
  `slow-effects` when a frame's effects pass 0.25 s.
- Models cast shadows on each other only inside a stage, separate layers hide each other per pixel only inside a
  stage, and a skinned vertex follows at most four joints. Without the `gl` extra, or for a model OpenGL does not
  draw (exploding, `"edges": "all"`, see-through with edge lines, and always with `--wire` and on the CPU backend),
  triangles are sorted by depth in Skia, so parts of one model that cut through each other meet at a
  stepped seam. A textured model is drawn solid whatever its `transparency`. Draco-compressed model files need the
  `draco` extra.
- Audio is mixing and levelling (trim, gain over time, fades, speed, loop, pan, role levels, ducking, a loudness
  target), with no effects such as EQ, compression of single sounds or reverb.
- Kinescript does not speak by itself: `kine voice` needs a plugin or a command. The Kokoro plugin times words
  for English voices only, and on Python 3.13 runs the ONNX export of the model; the Chatterbox plugin speaks and times English only;
  the ElevenLabs plugin needs an API key and a network connection.
- Video is decoded and resampled by ffmpeg to the scene frame rate. Jumping backwards or far ahead reopens the
  decoder, which is slower than sequential playback.
- Text wraps greedily, with no hyphenation. Right-to-left words are put in order on a line by part of the Unicode
  bidi algorithm applied to whole words; explicit embeddings and isolates are not supported. `split: "chars"` and
  `letterSpacing` draw each letter on its own, so Arabic letters do not join there (`kine check` warns
  `unjoined-letters`).
- An `svg` layer leaves out text, `<style>` sheets, `<image>`, clip paths, masks, filters, patterns, markers and the
  file's own animation, and an `.svg` in an image layer leaves out text, `<style>` sheets, `<symbol>`, `<image>` and
  markers; `kine check` names what a file loses (`svg-unsupported`). Turn text into paths when saving.
- Expressions are limited to arithmetic and the listed helpers; attribute access and other names are rejected.

## Project layout

```
kinescript/   engine: timing, props, scene, components, render (Skia), space, render3d,
              mesh and models (3D), output (encoding and the audio mix),
              verify (check, look, probe), schema, docs, mcp, cli
examples/     example scenes and the generator for sample media
plugins/      voices for kine voice, each installed on its own: kinescript-kokoro, kinescript-chatterbox,
              kinescript-elevenlabs
marketing/    the launch video as a scene and its builder; build_site.py renders the site
site/         the project site: demo scenes next to the videos rendered from them
brand/        logo files, generated art and the brand guide
bench/        per-stage timing of frames and whole renders
content/      launch post and social copy
tests/        pytest suite
```

## License

MIT, see [`LICENSE`](https://github.com/drknowhow/kinescript/blob/main/LICENSE). The bundled fonts are under the
SIL Open Font License 1.1; their notices are in
[`kinescript/fonts/`](https://github.com/drknowhow/kinescript/tree/main/kinescript/fonts).
