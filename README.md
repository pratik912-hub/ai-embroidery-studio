# AI Embroidery Studio (MVP)

A local, desktop-style workspace for turning a reference image (kurti/blouse/saree/dupatta motif, floral, border…) into **editable embroidery objects** with generated stitches, then correcting them and exporting **DST / PES / EXP / JEF / VP3 / SVG**.

Everything runs on your machine: React + TypeScript (canvas editor) and a Python/FastAPI backend (OpenCV image analysis, stitch engine, exporters).

## Run

```bash
./run.sh                 # creates .venv, installs deps, builds the UI, serves everything on http://127.0.0.1:8000
```

**Windows:** double-click `run.bat` (or `powershell -ExecutionPolicy Bypass -File run.ps1`; add `-Rebuild` after changing the UI). Needs Python 3.10+ and Node 18+ on PATH. Same setup steps, then serves on http://127.0.0.1:8000. On Windows the venv lives in `.venv\Scripts\` instead of `.venv/bin/`.

Dev mode (hot reload): `.venv/bin/uvicorn main:app --app-dir backend --port 8000` and `cd frontend && npm run dev` (http://localhost:5173 proxies `/api`).
Optional LLM assistant: `export ANTHROPIC_API_KEY=...` before starting the backend (see "Honesty" below).
Tests: `.venv/bin/python -m unittest discover -s backend/tests -v`

## Workflow
1. **File → Import image & AI Digitize** (or *Load demo floral*). Crop to the embroidery and give its real width in mm. The original photo is stored byte-for-byte in `data/uploads/` (File → *Open original photo*) and shown as the reference layer.
2. The pipeline creates editable embroidery objects. Stitch type and parameters are chosen per object by the digitizing rules in `engine/autoparams.py` (see below). Anything a photo cannot show is flagged **needs review**.
3. Correct it with the Wilcom-style tools (left toolbar):

| Tool | Key | What it does |
|---|---|---|
| Select | V | select, move, resize/rotate handles, box select, Shift adds |
| Reshape | N | drag outline nodes, **entry (green) / exit (red)** points and the **stitch-angle handle** |
| Node editing | E | click an edge to insert a node, Alt/right-click deletes, drag to move |
| Freehand | B | drag a stroke: closed → fill with auto parameters, open → running line |
| Outline | O | closed outline sewn as running or triple run |
| Satin column | C | click the centre line; width in tool options |
| Tatami | T | click a boundary; underlay chosen from the area |
| Running | R | open running line |
| Manual stitch | M | every click is a needle penetration |
| Motif run | I | a stitched motif (vine/diamond/leaf/zigzag/loop) repeated along a path |
| Applique | A | placement run → stop → tack-down → stop → satin cover |
| Branching | Y | select 2+ objects, click the start: sequenced nearest-first, entry/exit chained, grouped |
| Knife (split) | X | drag a line across one object to split it |
| Measure | Q | distance, angle, Δx/Δy |
| Zoom / Pan | Z / H | click/box zoom, Alt zoom out; Space or middle mouse pans in any tool |

4. **Menus**: File, Edit (cut/copy/paste, select same colour/type, select objects needing review), View (reference, 3D threads, stitch-direction indicators, needle points, entry/exit, jumps, detected regions, compare wipe/side-by-side, simulation), Design (evaluate, auto parameters, optimise sequence + auto start/end, fit to hoop), Object (group/ungroup, branch, knife, lock/hide, sequence), Stitch (type, density ±, pull comp ±, swap/clear entry-exit), Machine (generic presets incl. multi-head, tie-in/tie-off, trims, settings), Settings, Tools, Help.
5. **Right panel**: *Properties* (all object parameters incl. spacing, underlay, pull comp, column width, entry/exit, motif, group, review flags; or the design overview with **Evaluation**, analysis, statistics, quality warnings with one-click fixes, machine settings), *Sequence* (colour blocks in sewing order with needle numbers, move blocks, needle map), *Assistant*, *Pattern* (repeat/border/mirror), *Threads & fabric* (palettes, fabric profile → re-derives every object's parameters).
6. **Bottom bar**: stitches, objects, colours, size, estimated time and pieces/hour, machine (needles × heads, hoop), zoom, cursor.
7. **Export** DST / TBF / U01 / PES / EXP / JEF / VP3 / SVG / production worksheet. Every machine file is re-read after writing and compared with the design.

## Digitizing rules (`engine/autoparams.py`)
Per object, from measured geometry + fabric profile (never one setting for everything):
* lines: width < 0.75 mm → running (1.8 mm on tight curves, else 2.3 mm); 0.75–1.25 mm → **triple run**; ≥ 1.25 mm → **satin column** of the measured width
* petals/leaves/buds 2.2–14 mm wide → **fishbone** (vein on the curved centre line, split satin)
* **borders, rings, spokes, scalloped outlines, curved bands** (thin everywhere but not one simple column) → **band-network satin**: the centre line is split into branches at junctions and every branch gets its own satin column that turns with it; sewn by *branching* (centre run out along a branch, satin back over it) so a connected border needs no jumps (`engine/bands.py`)
* round flower heads/rosettes 8–50 mm → **radial satin** towards the centre (or the centre hole/mirror) with long-short inner ends so needle holes don't pile up; centre guessed when no hole is detected (flagged)
* columns ≤ 7 mm, elongated → **turning satin**; spacing 0.30/0.36/0.42 mm by width; underlay none < 2 mm, centre walk < 3.5 mm, edge (+zigzag) wider
* wide areas → **tatami** 0.40 mm spacing, 3.5 mm length, angle from the photo's thread direction when visible (else flagged), edge + tatami underlay for large areas
* pull compensation 0.12 + 0.035 × width (capped), × fabric factor; tatami rows overshoot by half of it
* all satins are a true zig-zag (one needle point per row, alternating edges); no tiny along-the-edge stitches
* fabric profiles (cotton, silk/georgette, chiffon/net, velvet, denim, knit/lycra) scale spacing, pull comp, stitch length and underlay weight. Industry rules of thumb, **not validated by stitch-outs here**.

## Machine output
* Compiler: tie-in/tie-off lock stitches, trims for long connections (configurable) and at colour changes, short same-colour connections stitched instead of jumped, applique STOPs, long stitches split at the machine maximum.
* Needle plan: colour → needle (explicit map, else next free needle), written into **TBF** and **U01**, printed on the worksheet; warnings when colours exceed needles or a needle is shared.
* Multi-head: heads only change throughput (the same design runs on every head): pieces/hour = heads × 3600 / (cycle + 60 s hooping), an estimate.

## Evaluation (Design → Evaluate)
Three separate scores. **Visual similarity**: the real stitches are rasterised (0.42 mm threads) and compared with the photo (coverage F1 against a detector-independent "differs from the fabric" mask, colour ΔE, structure SSIM). **Stitch quality**: rule-based checker. **Machine readiness**: hoop, stitch count, needles, stitch length, jumps/trims, empty objects, DST round-trip. These are automatic proxies, not a professional's judgement. Batch evaluation on a folder of photos: `python backend/tools/eval_photos.py <photo_dir> <out_dir>` (writes photo|stitches comparison images). **Against a professional file**: `python backend/tools/compare_dst.py <photo> <pro.dst> <out_dir>` registers the professional DST onto the photo (scale, 180°, mirror, offset; independent of our output), estimates the photo's real width, digitizes at that width and reports which stitched areas we miss (red) or add (blue), plus stitch-construction statistics (satin/fill/run %, stitch lengths) for both files.

Shortcuts: see Help → Keyboard shortcuts (tool keys above, Ctrl+Z/Y/C/X/V/D/G/A/S, Delete, arrows nudge, + / − / F zoom).

## Architecture
```
frontend/src   React+TS. Canvas 2D renderer (render.ts), interaction (CanvasView), zustand store with undo/redo (store.ts)
backend/
  pipeline/analyze.py   image -> objects (stages 1-12, each stage reports its method + limitation)
  pipeline/digitize.py  photo -> objects (detail pipeline used by the app)
  pipeline/evaluate.py  visual similarity / stitch quality / machine readiness
  engine/autoparams.py  digitizing rules: stitch type + parameters per object, fabric profiles, uncertainty flags
  engine/stitches.py    run, triple, satin (column/turning/split), fishbone, tatami (edge travel, pull comp), zigzag, motif, manual,
                        applique, 7 underlay types, entry/exit handling                       <- replaceable
  engine/compile.py     object order -> machine command stream (ties, trims, stops, connections), needle plan, stats, estimates
  engine/optimize.py    overlap-aware sequence optimiser + auto start/end points
  engine/quality.py     rule-based checks (agrees with autoparams), each with a machine-readable fix
  engine/export.py      DST/TBF/U01/PES/EXP/JEF/VP3 (pyembroidery) + SVG + worksheet + independent DST decoder + re-read verifier
  tools/eval_photos.py  batch evaluation on real photos
  engine/interface.py   EmbroideryEngine interface (BuiltinEngine; Ink/Stitch = documented, unimplemented extension point)
  assistant.py          rule-based intents, or Claude if ANTHROPIC_API_KEY is set
  main.py               FastAPI routes
```
Canvas choice: plain HTML Canvas 2D with a custom scene renderer, because the design can contain 100k+ line segments (stitches) and needs custom handles/rulers/simulation; SVG DOM nodes or Konva/Fabric would be slow at that size.
Stitch generation lives only in the backend. The editor sends object parameters and gets stitches back (cached by content hash), so a real engine can replace `engine/stitches.py` without touching the UI. Geometry is stored in millimetres (origin = hoop centre), never as pixels.

## Image analysis (v2: detail pipeline, `backend/pipeline/digitize.py`)
Built for real garment photos (kurti / blouse / dupatta embroidery shot on the fabric):
1. **Crop** (drag on the photo in the import dialog) and give the real width of that area in mm. This matters: all stitch rules work in mm.
2. **Fabric removal**: dominant + border colours = fabric/floor; shading-tolerant Lab distance; fabric folds/shadows removed because they have no stitch texture and are a shade of the fabric colour.
3. **Thread colours**: mean-shift flattens stitch texture, then k-means (up to 16 colours).
4. **Structure**: thread-line width is measured from the image; thin, low-branching structures = **lines** (kantha outlines, stems, border rows), traced along their centre and joined across dash gaps -> running stitch. Outlines cut the rest into **bodies** (one object per petal/bud/leaf). Small compact blobs = **dots** (sequins).
5. **Stitches** (`engine/turning.py`): satin and fishbone **turn with the shape**: the centre line is computed from chord midpoints (refined along local normals) and every stitch is laid along the local normal, like professional turning satin. Stitches longer than *Split at* (default 7 mm) become **split satin** with staggered break points.
   Petals/buds/leaves -> **fishbone (leaf satin)** with the vein on the long axis; narrow columns -> satin; wide areas -> tatami; fills are grown 0.25 mm so outlines sit on top without gaps; order = fills, line work, dots.

## What is real, what is rule-based, what is mock
| Part | Status |
|---|---|
| Fabric removal, colour segmentation, line/body/dot separation, skeleton tracing, vectorisation, lobe separation, thread-texture direction | **Real, classical computer vision** (OpenCV/scikit-image) – "rule-based" |
| Object labelling (flower/petal/leaf/stem/border/dot…) and stitch-type choice | **Heuristic rules** with confidence + reason per object; *not* a trained recogniser |
| Assistant | **Rule-based** by default. With `ANTHROPIC_API_KEY` it calls Claude (code path written but **not tested** without a key) |
| Demo floral image | **Synthetic** (generated by `pipeline/sample.py`); it is labelled "Demo" and goes through the real pipeline |
| Fabric presets, density/time/thread numbers | Editable starting values / **estimates**, not validated by embroidery testing |
No neural segmentation/vision model is used yet. Phone photos of real embroidery on busy backgrounds will need manual clean-up (that is the point of the editor).

## Export formats – what is and isn't possible
| Format | Status | Notes |
|---|---|---|
| **DST** | ✅ implemented | Stitch-only Tajima file: stitches, jumps, trims, colour-stop commands (applique STOPs are encoded like colour changes, as DST has no separate stop). **No thread colours, no objects.** Long stitches are split into real stitches (12.1 mm limit). Y axis flipped to machine convention and verified by round-trip with an independent decoder. |
| **TBF** (Tajima) | ✅ implemented (pyembroidery) | Stitch file with explicit **needle numbers** per colour block (needle plan). Verified by re-reading. |
| **U01** (Barudan) | ✅ implemented (pyembroidery) | Stitch file with explicit needle numbers. Verified by re-reading. |
| Production worksheet | ✅ implemented | Printable HTML for the operator: size, stitches, needle plan, stops, trims, estimates. |
| PES, EXP, JEF, VP3 | ✅ implemented (pyembroidery) | Stitch-only; PES/JEF/VP3 carry colours (palette-mapped). VP3 has no STOP command, so applique stops are lost there. |
| **SVG** | ✅ implemented | Vector shapes in mm, one group per object with stitch parameters as `data-*` (+ Ink/Stitch fill params), optional stitch-preview layer. Not a machine file. |
| **EMB** (Wilcom native) | ❌ not supported | Proprietary object format; no public spec or open writer. Needs Wilcom's SDK/licence. **Workaround:** open the DST/PES (stitches) and import the SVG (vector shapes) in EmbroideryStudio, then *Save As .EMB* there. |
| **EMD** | ❌ not supported | No open specification or writer library found and provenance varies by vendor; nothing is claimed. Confirm which application produces your EMD files. |
None of the machine files has been sewn on a physical machine or opened in Wilcom EmbroideryStudio here (neither is available); they are verified by re-reading the bytes. Please open the exported DST/SVG and report what you see so the engine can be tuned.

## Known limitations / next steps
* Stitch generator is basic: no pull/push-compensation modelling, no corner/branch handling for satin on complex shapes, fills connect rows with simple travel (jumps where the connection would leave the shape), no tie-ins/tie-offs.
* Fishbone uses one centre line per shape (branched leaves need splitting); band-network satin handles branched borders, but very irregular blobs that are neither bands nor round still get tatami. Tatami fills still use straight rows (no curved/contour fill yet).
* Detail pipeline weak spots: very pale petals with strong sheen can split into 2 shades; where several white stitches meet (stem/petal joins) small white blobs appear; olive thread on olive fabric is partly lost; the garment label is detected as an object (delete it). Line work creates many jumps (each dashed line is its own object).
* Segmentation is colour-only; shaded petals may split. Next: SAM/vision-model segmentation, repeated-motif detection → symmetric reconstruction, Gujarati/zari-specific rules.
* Colours are screen colours, not matched to a thread brand chart (generic ~40-colour chart only).
* Ink/Stitch integration and a Wilcom-compatible path are extension points only.
