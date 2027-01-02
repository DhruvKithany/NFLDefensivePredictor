# UI Notes

## What Changed

- Replaced the Streamlit UI (preserved in [legacy/app.py](legacy/app.py)) with a FastAPI backend ([app/server.py](app/server.py)) and a custom static frontend ([web/index.html](web/index.html), [web/style.css](web/style.css), [web/app.js](web/app.js)) with zero frontend frameworks or build steps.
- Built custom controls by hand: dashed drop zone with text-inverted button, custom-styled sample select, joined segmented controls for Down, Formation, and Receiver alignment, 2px range sliders with a separate fill element (zero gradients) and 16px circular thumb, and 6px square checkboxes.
- Implemented a two-pane layout at 1100px and wider (360px sticky left pane + 1px vertical hairline + flexible right pane) that stacks below 1100px, inside a 1200px max-width container with 48px side padding.
- Loaded the first sample automatically on startup so results appear immediately, and added 250ms debounced live updates on situation changes.
- Completed a 3-round Playwright review across 1440px, 820px, and 390px in both light and dark modes:
  - Round 1: Removed duplicate top-class label under each Defensive look row, kept all 5 Formation buttons on one row, sharpened checkbox borders, and made Pass + Run percentages sum to 100.0%.
  - Round 2: Adjusted mobile Run/Pass numeral sizing (`36px` at 390px) so both numerals stay on one line.
  - Round 3: Verified all 6 viewports have zero horizontal overflow, clean hairline dividers, and WCAG AA contrast.

## Known Limitations

- The native `<select>` dropdown popup menu itself is rendered by the host OS/browser, though the closed control is custom-styled to match the palette and radius.
- GitHub Pages serves `docs/index.html` with its default HTTP cache headers; asset URLs (`style.css`, `state.js`, `diagram.js`, `app.js`, and `data.json`) are cache-busted via query parameters stamped during release build, so returning visitors may briefly receive a cached HTML shell until revalidation.

## Static Recorded Visualizer (`docs/index.html`)

### Release Workflow & Fail-Closed Validation

1. Export recorded snapshot data: `python -m src.exportStaticVisualizer`
2. Stamp release metadata & cache-busting query strings into `docs/index.html` and `docs/visualizer/release.json`: `python scripts/build_visualizer_release.py`
3. Verify release integrity (fail-closed check run in CI): `python scripts/build_visualizer_release.py --check`
4. Run visualizer unit tests:
   - `node --test tests/js/state.test.mjs`
   - `node --test tests/js/diagramGeometry.test.mjs`

The validator fails closed if any `__VISUALIZER_*__` placeholder remains unstamped, if `data.json` SHA-256 does not match the stamped meta tag or `release.json`, or if schema version (`2`) mismatches.

### Hash State & Notice Behavior

- URL hash parameters encode the selected play, view mode (`frame` / `diagram` / `split`), coverage overlay, and filter state.
- When a hash contains an invalid, unknown, or filtered-out play/state value, the app falls back to a valid default and surfaces a non-blocking status notice in `#stateNotice` (`role="status" aria-live="polite" aria-atomic="true"`).

### Focus & Accessibility Rules

- `#stagePanel` carries `tabindex="-1"` so the skip link (`Skip to film stage`) reliably moves keyboard focus to the stage container.
- `#verdictRow` does **not** use `aria-live` to avoid repetitive screen-reader chatter when cycling plays.
- `#exportStatus` and `#copyStatus` remain exposed to the accessibility tree with `role="status" aria-live="polite" aria-atomic="true"`.
- Filmstrip `.railScrollWrap` displays left/right panel-colored gradient fades toggled by `.canScrollLeft` / `.canScrollRight` with an `8px` scrollbar thumb.

### Export v1 Snapshot Schema

Clicking **Export Snapshot JSON** downloads a versioned JSON payload (`exportSchemaVersion: 1`) containing:
- Release metadata (`releaseId`, `schemaVersion`, `dataSha256`)
- Active play identifiers, source classification (`real` / `synthetic`), and detected player counts
- Predicted defensive look probabilities, Run/Pass split, ranked play calls, and selected coverage overlay
- Actual outcome metadata (when verified against public play-by-play)

### Browser Acceptance Checklist

- [ ] Desktop (`1440px+`): Grid places `rail` across top, `stage` + `under` (Ranked Play Calls + Coverage Overlay) on left, flat `inspector` on right; no sticky void under stage.
- [ ] Split view stacks automatically below `1400px` (`isNarrowSplit` supported), with `.stageFrameWrap` matching `--frame-aspect` (zero letterbox bars).
- [ ] Scorebug shows no ellipsis truncation; `.sbMetaVenue` hides `<=1280px`, `.sbFormation` `<=560px`, `.sbYardline` `<=380px`.
- [ ] Tablet (`<=1023px`): Single column order `rail` → `stage` → `inspector` → `under`.
- [ ] Mobile (`390px` / `320px`): Flex order `stage` → `inspector` → `under` → `rail`; zero horizontal overflow; interactive tap targets `>=44px`; `.covChip` stays single-line (`white-space: nowrap`).
- [ ] Legend displays `Zone / Man`, conditional `Blitz` arrow (`→`), and `#diagramScaleNote` when X-axis is stretched.
- [ ] Invalid hash triggers `#stateNotice` politely without throwing or locking navigation.
- [ ] `#releaseLabel` populates in the footer; `#exportStatus` and `#copyStatus` announce updates.
