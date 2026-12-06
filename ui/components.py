import cv2
import streamlit as st


def injectStyles(cssPath="assets/style.css"):
  with open(cssPath, "r", encoding="utf-8") as f:
    css=f.read()
  st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def renderTopBar(title="Pre-Snap Defensive Predictor"):
  st.markdown(
    f'<div class="top-bar"><span class="top-bar-title">{title}</span></div>',
    unsafe_allow_html=True,
  )


def renderHero():
  st.markdown(
    """
    <div class="hero">
      <h1 class="hero-title">Read the defense before the snap.</h1>
      <p class="hero-sub">
        Upload a pre-snap field image to detect player alignments, estimate coverage and pressure probabilities,
        and rank offensive play types by expected value.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
  )


def renderSectionHeader(label, title=None):
  titleHtml=f'<h2 class="section-title">{title}</h2>' if title else ""
  st.markdown(
    f'<div class="section-spacer"><div class="section-label">{label}</div>{titleHtml}</div>',
    unsafe_allow_html=True,
  )


def renderControlHeader(label, valueStr):
  st.markdown(
    f'<div class="control-header"><span class="control-label">{label}</span>'
    f'<span class="control-val">{valueStr}</span></div>',
    unsafe_allow_html=True,
  )


def renderQuietError(errMsg):
  st.markdown(
    f'<div class="quiet-error">Detection stopped: {errMsg}. Try a clearer pre-snap frame with visible yard lines.</div>',
    unsafe_allow_html=True,
  )


def renderVisionSection(overlayBgr, nPlayers, nLines):
  renderSectionHeader("Vision", "Field detection")
  rgb=cv2.cvtColor(overlayBgr, cv2.COLOR_BGR2RGB)
  st.markdown('<div class="vision-frame">', unsafe_allow_html=True)
  st.image(rgb, use_container_width=True)
  st.markdown(
    f"""
    <div class="vision-meta">
      <span>{nPlayers} players, {nLines} yard lines</span>
      <div class="legend-items">
        <span><span class="legend-dot" style="background:#467db9;"></span>Offense</span>
        <span><span class="legend-dot" style="background:#be5a55;"></span>Defense</span>
      </div>
    </div>
    </div>
    """,
    unsafe_allow_html=True,
  )


def renderRunPassSection(runPassDict):
  renderSectionHeader("Tendency", "Run vs pass")
  passPct=float(runPassDict.get("Pass", 0.5)) * 100.0
  runPct=float(runPassDict.get("Run", 0.5)) * 100.0
  st.markdown(
    f"""
    <div class="results-fade">
      <div class="rp-row">
        <div>
          <div class="section-label">Pass</div>
          <div class="rp-num">{passPct:.1f}%</div>
        </div>
        <div>
          <div class="section-label">Run</div>
          <div class="rp-num">{runPct:.1f}%</div>
        </div>
      </div>
      <div class="rp-split-track">
        <div class="rp-split-pass" style="width:{passPct:.1f}%"></div>
        <div class="rp-split-run" style="width:{runPct:.1f}%"></div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
  )


def renderDefensiveLookSection(defLookDict):
  renderSectionHeader("Alignment and coverage", "Defensive look")
  rowsSpec=[
    ("Shell", defLookDict.get("shell", {}), 3),
    ("Man vs zone", defLookDict.get("manZone", {}), 3),
    ("Coverage type", defLookDict.get("coverage", {}), 5),
    ("Blitz", defLookDict.get("blitz", {}), 2),
    ("Run box", defLookDict.get("runBox", {}), 3),
    ("Run front", defLookDict.get("runFront", {}), 3),
  ]
  htmlParts=['<div class="results-fade">']
  for label, probs, maxItems in rowsSpec:
    items=sorted(probs.items(), key=lambda x: x[1], reverse=True)[:maxItems]
    if not items:
      continue
    topName, topP=items[0]
    barsHtml=[]
    for idx, (clsName, p) in enumerate(items):
      pct=max(0.0, min(100.0, float(p) * 100.0))
      fillCls="prob-fill-top" if idx == 0 else "prob-fill-rest"
      barsHtml.append(
        f'<div class="prob-item">'
        f'<div class="prob-item-head"><span>{clsName}</span><span>{pct:.1f}%</span></div>'
        f'<div class="prob-track"><div class="{fillCls}" style="width:{pct:.1f}%"></div></div>'
        f'</div>'
      )
    htmlParts.append(
      f'<div class="def-row">'
      f'<div class="section-label">{label}</div>'
      f'<div>'
      f'<div class="def-top"><span class="def-top-name">{topName}</span><span class="def-top-pct">{topP*100.0:.1f}%</span></div>'
      f'{"".join(barsHtml)}'
      f'</div>'
      f'</div>'
    )
  htmlParts.append("</div>")
  st.markdown("".join(htmlParts), unsafe_allow_html=True)


def renderRankedPlaysSection(rankedPlays):
  renderSectionHeader("Play value", "Ranked offensive plays")
  if not rankedPlays:
    return

  # Scale range line across [-0.4, +0.6] EPA window
  loBound=-0.4
  hiBound=0.6
  span=hiBound - loBound

  def toPct(v):
    return max(2.0, min(98.0, (v - loBound) / span * 100.0))

  rowsHtml=[]
  for idx, p in enumerate(rankedPlays, start=1):
    epa=float(p["expectedEpa"])
    std=float(p["uncertaintyStd"])
    leftPct=toPct(epa - std)
    rightPct=toPct(epa + std)
    midPct=toPct(epa)
    widthPct=max(2.0, rightPct - leftPct)
    rowCls=' class="plays-row-top"' if idx == 1 else ""
    rowsHtml.append(
      f'<tr{rowCls}>'
      f'<td>{idx}</td>'
      f'<td>{p["playType"]}</td>'
      f'<td>{epa:+.3f} EPA</td>'
      f'<td>'
      f'<div class="range-wrap">'
      f'<div class="range-axis"></div>'
      f'<div class="range-span" style="left:{leftPct:.1f}%;width:{widthPct:.1f}%"></div>'
      f'<div class="range-dot" style="left:{midPct:.1f}%"></div>'
      f'</div>'
      f' <span style="font-size:13px;color:var(--secondary);margin-left:8px;">+/- {std:.3f}</span>'
      f'</td>'
      f'</tr>'
    )

  st.markdown(
    f"""
    <div class="results-fade">
      <table class="plays-table">
        <thead>
          <tr>
            <th>Rank</th>
            <th>Play type</th>
            <th>Expected value</th>
            <th>Uncertainty</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rowsHtml)}
        </tbody>
      </table>
    </div>
    """,
    unsafe_allow_html=True,
  )


def renderFooter():
  st.markdown(
    """
    <div class="app-footer">
      Play value rankings are heuristics estimated from observational NFL play-by-play data.
      Play calling reflects coach selection bias based on unrecorded pre-snap reads and personnel matchups,
      so expected EPA differences should not be interpreted as causal treatment effects.
    </div>
    """,
    unsafe_allow_html=True,
  )
