# UI Notes

## What Changed

- Replaced the default Streamlit sidebar and card-based dashboard with a single-column `1100px` max-width editorial layout in [assets/style.css](assets/style.css) and [ui/components.py](ui/components.py).
- Hid Streamlit chrome (toolbar, menu, footer, default sidebar) and added a `15px` top bar with a `1px` hairline rule.
- Added a left-aligned hero (`56px` headline, `17px` body copy), bordered upload area (`8px` radius), and an inline `"or use a sample"` toggle.
- Moved game situation controls into a two-column hairline-ruled form with live tabular numeral headers, segmented controls for Down and Formation, and plain checkboxes for Motion and Shift.
- Stacked results vertically: quiet-tone vision overlay (`muted blue` offense, `muted red` defense) with caption and two-item legend, `72px` Run vs Pass numerals with a `4px` split bar, hairline-separated Defensive Look rows with `4px` probability bars, a hairline-ruled Ranked Offensive Plays table with uncertainty range lines, and a `13px` footer disclaimer.
- Added light and dark mode support via `prefers-color-scheme` CSS variables and `prefers-reduced-motion` guards.

## Streamlit Limitations

- `st.segmented_control` in Streamlit 1.67 applies high-specificity BaseWeb inline/emotion styles for its active accent border and horizontal button group, which can clip the rightmost `PISTOL` label inside a narrow 2-column split at `820px` width and retain Streamlit's default active border color.
- Streamlit's `st.file_uploader` renders an internal chip with a delete button once a file is uploaded that cannot be fully stripped with external CSS alone.
- `full_page=True` screenshots in Playwright only capture the visible scroll container height of `.stApp`; scrolled captures (`light_1440_results.png`, `dark_1440_results.png`, `light_1440_plays.png`) were taken alongside viewport-width captures (`1440px`, `820px`, `390px`).
