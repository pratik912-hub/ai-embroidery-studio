# AI Embroidery Studio (MVP)

A local, desktop-style workspace for turning a reference image (kurti/blouse/saree/dupatta motif, floral, border…) into **editable embroidery objects** with generated stitches, then correcting them and exporting **DST / PES / EXP / JEF / VP3 / SVG**.

Everything runs on your machine: React + TypeScript (canvas editor) and a Python/FastAPI backend (OpenCV image analysis, stitch engine, exporters).

## Run

```bash
./run.sh                 # creates .venv, installs deps, builds the UI, serves everything on http://127.0.0.1:8000
```

Dev mode (hot reload): `.venv/bin/uvicorn main:app --app-dir backend --port 8000` and `cd frontend && npm run dev` (http://localhost:5173 proxies `/api`).
Optional LLM assistant: `export ANTHROPIC_API_KEY=...` before starting the backend (see "Honesty" below).
Tests: `.venv/bin/python -m unittest discover -s backend/tests -v`

## Workflow
1. **Import image / AI Digitize** (or *Load demo floral*): the reference is shown on the canvas and analysed.
2. The pipeline creates one editable object per detected region (name, category, stitch type, colour, angle, density, underlay, stitch length, sequence…). Toggle **Detected regions** to see what was found.
3. Edit on the canvas: select / move / rotate / resize (handles or tools), draw shapes, paths, manual digitizing (click points → fill / satin column / run line), library shapes, duplicate, delete, lock, hide, solo, reorder.
4. **3D threads** view (default): every stitch is rendered as a shaded thread with shadow and highlight, and penetration gaps (TrueView-like). Toggle it off for plain stitch lines. **Compare** original vs generated (wipe or side-by-side), **overlay** the reference with opacity, **Simulate** the stitch-out (play/pause/scrub, colour changes, jumps).
5. **Inspector** (no selection): AI analysis + pipeline stages, statistics, machine settings, quality warnings with one-click / batch fixes. **Assistant**: contextual commands that really edit the design. **Pattern**: linear / grid / circular / along-path / border / mirror. **Threads & fabric**: colour usage, merge/snap, palettes, needles, fabric presets.
6. **Export**. DST is re-read by an independent decoder after writing and the result is shown.
7. **Save** (stored in `data/projects/`) / **Open**; the whole editable project can also be downloaded as `.aesproj.json`. Autosave restores your last session.

Shortcuts: V select · M move · R rotate · S resize · H pan (or hold Space / middle mouse) · D shape · P path · A add · G digitize · Ctrl+Z/Y · Ctrl+D · Ctrl+A · Ctrl+S · Delete · arrows nudge · Esc.

## Architecture
```
frontend/src   React+TS. Canvas 2D renderer (render.ts), interaction (CanvasView), zustand store with undo/redo (store.ts)
backend/
  pipeline/analyze.py   image -> objects (stages 1-12, each stage reports its method + limitation)
  engine/stitches.py    running, satin, tatami (scanline), zigzag, underlay generators      <- replaceable
  engine/compile.py     object order -> machine command stream, stats, thread/time estimates
  engine/optimize.py    overlap-aware sequence optimiser (fewer colour changes/jumps)
  engine/quality.py     rule-based checks + stitch recommendation, each with a machine-readable fix
  engine/export.py      DST/PES/EXP/JEF/VP3 (pyembroidery) + SVG writer + independent DST decoder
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
| **DST** | ✅ implemented | Stitch-only Tajima file: stitches, jumps, trims, colour-stop commands. **No thread colours, no objects.** Long stitches are split into real stitches (12.1 mm limit). Y axis flipped to machine convention and verified by round-trip. |
| PES, EXP, JEF, VP3 | ✅ implemented (pyembroidery) | Stitch-only; PES/JEF/VP3 carry colours (palette-mapped). |
| **SVG** | ✅ implemented | Vector shapes in mm, one group per object with stitch parameters as `data-*` (+ Ink/Stitch fill params), optional stitch-preview layer. Not a machine file. |
| **EMB** (Wilcom native) | ❌ not supported | Proprietary object format; no public spec or open writer. Needs Wilcom's SDK/licence. **Workaround:** open the DST/PES (stitches) and import the SVG (vector shapes) in EmbroideryStudio, then *Save As .EMB* there. |
| **EMD** | ❌ not supported | No open specification or writer library found and provenance varies by vendor; nothing is claimed. Confirm which application produces your EMD files. |
Not yet evaluated inside Wilcom EmbroideryStudio (not available here). Please open the exported DST/SVG and report what you see so the engine can be tuned.

## Known limitations / next steps
* Stitch generator is basic: no pull/push-compensation modelling, no corner/branch handling for satin on complex shapes, fills connect rows with simple travel (jumps where the connection would leave the shape), no tie-ins/tie-offs.
* Turning satin/fishbone use one centre line per shape; branched shapes (Y-shaped leaves) need splitting into separate objects first. Tatami fills still use straight rows (no curved/contour fill yet).
* Detail pipeline weak spots: very pale petals with strong sheen can split into 2 shades; where several white stitches meet (stem/petal joins) small white blobs appear; olive thread on olive fabric is partly lost; the garment label is detected as an object (delete it). Line work creates many jumps (each dashed line is its own object).
* Segmentation is colour-only; shaded petals may split. Next: SAM/vision-model segmentation, repeated-motif detection → symmetric reconstruction, Gujarati/zari-specific rules.
* Colours are screen colours, not matched to a thread brand chart (generic ~40-colour chart only).
* Ink/Stitch integration and a Wilcom-compatible path are extension points only.
