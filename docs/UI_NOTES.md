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
