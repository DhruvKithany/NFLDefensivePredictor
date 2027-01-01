const state={
  plays: [],
  currentIndex: 0,
  selectedPlay: "Deep Pass",
  selectedCov: "Cover-3",
  currentData: null,
};

const el={
  sampleSelect: document.getElementById("sampleSelect"),
  prevBtn: document.getElementById("prevBtn"),
  nextBtn: document.getElementById("nextBtn"),
  situationLedger: document.getElementById("situationLedger"),
  visionLedger: document.getElementById("visionLedger"),
  errorState: document.getElementById("errorState"),
  resultsWrap: document.getElementById("resultsWrap"),
  countWarning: document.getElementById("countWarning"),
  overlayImg: document.getElementById("overlayImg"),
  visionCaption: document.getElementById("visionCaption"),
  passPct: document.getElementById("passPct"),
  runPct: document.getElementById("runPct"),
  rpSplitPass: document.getElementById("rpSplitPass"),
  rpSplitRun: document.getElementById("rpSplitRun"),
  rationaleList: document.getElementById("rationaleList"),
  defLookList: document.getElementById("defLookList"),
  playsBody: document.getElementById("playsBody"),
  diagramLabel: document.getElementById("diagramLabel"),
  playCanvas: document.getElementById("playCanvas"),
  evidenceList: document.getElementById("evidenceList"),
};

function setSegActive(groupId, activeVal){
  document.querySelectorAll(`#${groupId} .segBtn`).forEach((b) => {
    if (String(b.dataset.val) === String(activeVal)){
      b.classList.add("segBtnActive");
    } else {
      b.classList.remove("segBtnActive");
    }
  });
}

function drawArrow(ctx, x1, y1, x2, y2, color, width=2){
  ctx.save();
  ctx.strokeStyle=color;
  ctx.fillStyle=color;
  ctx.lineWidth=width;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  const ang=Math.atan2(y2 - y1, x2 - x1);
  const hl=7;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - hl * Math.cos(ang - Math.PI / 6), y2 - hl * Math.sin(ang - Math.PI / 6));
  ctx.lineTo(x2 - hl * Math.cos(ang + Math.PI / 6), y2 - hl * Math.sin(ang + Math.PI / 6));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawZone(ctx, cx, cy, rx, ry, fillCol, strokeCol){
  ctx.save();
  ctx.fillStyle=fillCol;
  ctx.strokeStyle=strokeCol;
  ctx.lineWidth=1.2;
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function drawMaddenDiagram(){
  const data=state.currentData;
  if (!data || !data.offCoords || !data.defCoords) return;
  const canvas=el.playCanvas;
  const ctx=canvas.getContext("2d");
  const W=canvas.width;
  const H=canvas.height;
  const isDark=window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle=isDark ? "#0d110e" : "#eef3ee";
  ctx.fillRect(0, 0, W, H);

  const rawX=[...data.offCoords.map((p) => p[0]), ...data.defCoords.map((p) => p[0])];
  const rawY=[...data.offCoords.map((p) => p[1]), ...data.defCoords.map((p) => p[1])];
  const minX=Math.min(-6.5, ...(rawX.length ? rawX : [-6])) - 2.0;
  const maxX=Math.max(13.5, ...(rawX.length ? rawX : [12])) + 3.5;
  const maxAbsY=Math.max(9.0, ...(rawY.length ? rawY.map((v) => Math.abs(v)) : [9])) + 3.0;
  const minY=-maxAbsY;
  const maxY=maxAbsY;
  const toX=(rx) => ((rx - minX) / Math.max(1, maxX - minX)) * (W - 60) + 30;
  const toY=(ry) => ((ry - minY) / Math.max(1, maxY - minY)) * (H - 44) + 22;
  const pxPerX=(W - 60) / Math.max(1, maxX - minX);
  const pxPerY=(H - 44) / Math.max(1, maxY - minY);

  ctx.strokeStyle=isDark ? "rgba(255,255,255,0.10)" : "rgba(0,0,0,0.09)";
  ctx.lineWidth=1;
  for (let yx=-10; yx <= 25; yx += 5){
    const px=toX(yx);
    if (px < 20 || px > W - 20) continue;
    ctx.beginPath();
    ctx.moveTo(px, 16);
    ctx.lineTo(px, H - 16);
    ctx.stroke();
  }
  ctx.strokeStyle=isDark ? "rgba(255,255,255,0.28)" : "rgba(0,0,0,0.25)";
  ctx.lineWidth=1.5;
  ctx.beginPath();
  ctx.moveTo(toX(0), 16);
  ctx.lineTo(toX(0), H - 16);
  ctx.stroke();

  const offPts=data.offCoords.map(([rx, ry]) => [rx, ry, toX(rx), toY(ry)]);
  const defPts=data.defCoords.map(([rx, ry]) => [rx, ry, toX(rx), toY(ry)]);
  const sortedOff=[...offPts].sort((a, b) => a[1] - b[1]);
  const olOff=sortedOff.filter(([rx, ry]) => rx >= -2.2 && Math.abs(ry) <= 4.0);
  const olSet=new Set(olOff);
  const backOff=sortedOff.filter((p) => !olSet.has(p) && p[0] < -2.2 && Math.abs(p[1]) <= 4.5);
  const backSet=new Set(backOff);
  const skillOff=sortedOff.filter((p) => !olSet.has(p) && !backSet.has(p));
  const cov=state.selectedCov;
  const play=state.selectedPlay;
  el.diagramLabel.textContent=`Showing ${play} vs ${cov}`;

  const deepZoneFill="rgba(0, 113, 227, 0.14)";
  const deepZoneStroke="rgba(0, 113, 227, 0.55)";
  const underFill="rgba(142, 142, 147, 0.16)";
  const underStroke="rgba(142, 142, 147, 0.55)";
  const blitzCol="#be5a55";

  const maxDefX=data.defCoords.length ? Math.max(...data.defCoords.map((p) => p[0])) : 10;
  const deepX=Math.max(8.5, Math.min(maxX - 3.0, maxDefX + 1.5));
  const underX=Math.max(3.5, Math.min(5.5, deepX * 0.45));
  const zSpan=Math.max(6.0, maxAbsY * 0.72);
  const dRx=Math.min(52, Math.max(26, 2.4 * pxPerX));
  const dRy=Math.min(54, Math.max(22, (zSpan * 0.30) * pxPerY));
  const uRx=Math.min(34, Math.max(18, 1.6 * pxPerX));
  const uRy=Math.min(30, Math.max(16, (zSpan * 0.22) * pxPerY));

  if (cov === "Cover-3"){
    [-zSpan * 0.72, 0, zSpan * 0.72].forEach((y) => drawZone(ctx, toX(deepX), toY(y), dRx, dRy, deepZoneFill, deepZoneStroke));
    [-zSpan * 0.7, -zSpan * 0.24, zSpan * 0.24, zSpan * 0.7].forEach((y) => drawZone(ctx, toX(underX), toY(y), uRx, uRy, underFill, underStroke));
  } else if (cov === "Cover-2"){
    [-zSpan * 0.5, zSpan * 0.5].forEach((y) => drawZone(ctx, toX(deepX), toY(y), dRx, dRy * 1.25, deepZoneFill, deepZoneStroke));
    [-zSpan * 0.75, -zSpan * 0.37, 0, zSpan * 0.37, zSpan * 0.75].forEach((y) => drawZone(ctx, toX(underX), toY(y), uRx * 0.9, uRy * 0.9, underFill, underStroke));
  } else if (cov === "Quarters"){
    [-zSpan * 0.78, -zSpan * 0.26, zSpan * 0.26, zSpan * 0.78].forEach((y) => drawZone(ctx, toX(deepX), toY(y), dRx * 0.9, dRy * 0.85, deepZoneFill, deepZoneStroke));
    [-zSpan * 0.5, 0, zSpan * 0.5].forEach((y) => drawZone(ctx, toX(underX), toY(y), uRx, uRy, underFill, underStroke));
  } else if (cov === "Cover-6"){
    drawZone(ctx, toX(deepX), toY(-zSpan * 0.55), dRx, dRy * 1.15, deepZoneFill, deepZoneStroke);
    [zSpan * 0.25, zSpan * 0.75].forEach((y) => drawZone(ctx, toX(deepX), toY(y), dRx * 0.9, dRy * 0.85, deepZoneFill, deepZoneStroke));
    [-zSpan * 0.55, 0, zSpan * 0.55].forEach((y) => drawZone(ctx, toX(underX), toY(y), uRx, uRy, underFill, underStroke));
  } else if (cov === "Cover-1"){
    drawZone(ctx, toX(deepX), toY(0), dRx, dRy * 1.15, deepZoneFill, deepZoneStroke);
    drawZone(ctx, toX(underX), toY(0), uRx, uRy, underFill, underStroke);
    const manDefs=defPts.filter(([rx]) => rx < deepX - 1).slice(0, skillOff.length);
    manDefs.forEach(([, , dx, dy], idx) => {
      const tgt=skillOff[idx];
      if (tgt){
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle="rgba(190, 90, 85, 0.7)";
        ctx.lineWidth=1.4;
        ctx.beginPath();
        ctx.moveTo(dx, dy);
        ctx.lineTo(tgt[2], tgt[3]);
        ctx.stroke();
        ctx.restore();
      }
    });
  } else if (cov === "Cover-0"){
    const blitzers=[...defPts].sort((a, b) => a[0] - b[0]).slice(0, 5);
    blitzers.forEach(([, , dx, dy]) => {
      drawArrow(ctx, dx, dy, toX(-1.5), dy, blitzCol, 1.8);
    });
    const covDefs=[...defPts].sort((a, b) => b[0] - a[0]).slice(0, skillOff.length);
    covDefs.forEach(([, , dx, dy], idx) => {
      const tgt=skillOff[idx];
      if (tgt){
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle="rgba(190, 90, 85, 0.75)";
        ctx.lineWidth=1.4;
        ctx.beginPath();
        ctx.moveTo(dx, dy);
        ctx.lineTo(tgt[2], tgt[3]);
        ctx.stroke();
        ctx.restore();
      }
    });
  }

  const offRouteCol="#0071e3";
  const clampY=(y) => Math.max(minY + 1.5, Math.min(maxY - 1.5, y));

  if (play === "Deep Pass"){
    skillOff.forEach(([rx, ry, sx, sy], idx) => {
      if (idx === 0 || idx === skillOff.length - 1){
        drawArrow(ctx, sx, sy, toX(Math.min(maxX - 1.5, 14)), sy, offRouteCol, 2.2);
      } else {
        const postY=clampY(ry < 0 ? ry + 3.5 : ry - 3.5);
        const stemX=toX(7.5);
        ctx.strokeStyle=offRouteCol;
        ctx.lineWidth=2.0;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(stemX, sy);
        ctx.stroke();
        drawArrow(ctx, stemX, sy, toX(Math.min(maxX - 1.5, 13.5)), toY(postY), offRouteCol, 2.0);
      }
    });
  } else if (play === "Short Pass"){
    skillOff.forEach(([rx, ry, sx, sy], idx) => {
      if (idx % 2 === 0){
        const slantY=clampY(ry < 0 ? ry + 3.5 : ry - 3.5);
        drawArrow(ctx, sx, sy, toX(6.0), toY(slantY), offRouteCol, 2.0);
      } else {
        const outY=clampY(ry < 0 ? ry - 2.5 : ry + 2.5);
        ctx.strokeStyle=offRouteCol;
        ctx.lineWidth=2.0;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(toX(4.5), sy);
        ctx.stroke();
        drawArrow(ctx, toX(4.5), sy, toX(4.5), toY(outY), offRouteCol, 2.0);
      }
    });
  } else if (play === "Play Action Pass"){
    backOff.forEach(([rx, ry, sx, sy]) => {
      drawArrow(ctx, sx, sy, toX(0.5), toY(clampY(ry + 1.2)), "#8e8e93", 2.0);
    });
    skillOff.forEach(([rx, ry, sx, sy]) => {
      const crossY=clampY(ry < 0 ? ry + 5.0 : ry - 5.0);
      drawArrow(ctx, sx, sy, toX(Math.min(maxX - 1.5, 11.5)), toY(crossY), offRouteCol, 2.2);
    });
  } else if (play === "Inside Run"){
    const runner=backOff[backOff.length - 1] || sortedOff[Math.floor(sortedOff.length / 2)];
    if (runner){
      drawArrow(ctx, runner[2], runner[3], toX(6.0), toY(0.5), offRouteCol, 3.0);
    }
  } else if (play === "Outside Run"){
    const runner=backOff[backOff.length - 1] || sortedOff[Math.floor(sortedOff.length / 2)];
    if (runner){
      const edgeY=clampY(zSpan * 0.65);
      ctx.strokeStyle=offRouteCol;
      ctx.lineWidth=3.0;
      ctx.beginPath();
      ctx.moveTo(runner[2], runner[3]);
      ctx.lineTo(toX(-1.5), toY(edgeY * 0.75));
      ctx.stroke();
      drawArrow(ctx, toX(-1.5), toY(edgeY * 0.75), toX(6.5), toY(edgeY), offRouteCol, 3.0);
    }
  }

  offPts.forEach(([, , px, py]) => {
    ctx.fillStyle="#467db9";
    ctx.beginPath();
    ctx.arc(px, py, 5.5, 0, Math.PI * 2);
    ctx.fill();
  });
  defPts.forEach(([, , px, py]) => {
    ctx.fillStyle="#be5a55";
    ctx.beginPath();
    ctx.arc(px, py, 5.5, 0, Math.PI * 2);
    ctx.fill();
  });
}

function renderLedger(targetEl, rows){
  targetEl.innerHTML=rows.map(([k, v]) => `<div class="metaRow"><span class="metaKey">${k}</span><span class="metaVal">${v}</span></div>`).join("");
}

function renderPlay(idx){
  const data=state.plays[idx];
  if (!data) return;
  state.currentIndex=idx;
  state.currentData=data;
  el.sampleSelect.value=String(idx);
  el.errorState.hidden=true;
  el.resultsWrap.hidden=false;

  const s=data.situation || {};
  renderLedger(el.situationLedger, [
    ["Source", data.source === "broadcast" ? "Real broadcast (FOX)" : "Synthetic render"],
    ["Down & distance", `${s.down} & ${s.yardsToGo}`],
    ["Yardline (to EZ)", s.yardlineExtracted ? `${s.yardline100}` : `${s.yardline100} (default)`],
    ["Score diff", s.scoreDiff > 0 ? `+${s.scoreDiff}` : `${s.scoreDiff}`],
    ["Game clock", `${s.gameSecondsRemaining}s`],
    ["Win prob", `${Math.round((s.posWinProb || 0.5) * 100)}%`],
    ["Formation", s.offenseFormation || "—"],
    ["Alignment", s.receiverAlignment || "—"],
  ]);

  if (data.countWarning){
    el.countWarning.hidden=false;
    el.countWarning.textContent=data.countWarning;
  } else {
    el.countWarning.hidden=true;
    el.countWarning.textContent="";
  }

  el.overlayImg.src=data.overlayPath;
  el.visionCaption.textContent=`${data.nPlayers} players (${data.nOffense} offense, ${data.nDefense} defense), ${data.nLines} yard lines`;

  const passP=Number(((data.runPass.Pass || 0) * 100).toFixed(1));
  const runP=Number((100 - passP).toFixed(1));
  el.passPct.textContent=`${passP.toFixed(1)}%`;
  el.runPct.textContent=`${runP.toFixed(1)}%`;
  el.rpSplitPass.style.width=`${passP.toFixed(1)}%`;
  el.rpSplitRun.style.width=`${runP.toFixed(1)}%`;
  el.rationaleList.innerHTML=(data.rationale || []).map((b) => `<li>${b}</li>`).join("");

  const topCovEntry=Object.entries(data.defensiveLook.coverage || {}).sort((a, b) => b[1] - a[1])[0];
  if (topCovEntry && ["Cover-3","Cover-2","Cover-1","Quarters","Cover-6","Cover-0"].includes(topCovEntry[0])){
    state.selectedCov=topCovEntry[0];
    setSegActive("covSeg", state.selectedCov);
  }
  if (data.rankedPlays && data.rankedPlays.length > 0){
    state.selectedPlay=data.rankedPlays[0].playType;
    setSegActive("playSeg", state.selectedPlay);
  }

  const lookOrder=[
    ["Shell", data.defensiveLook.shell, 3, "base 53.9% · n=1,534"],
    ["Man or zone", data.defensiveLook.manZone, 3, "base 69.8% · n=1,534"],
    ["Coverage", data.defensiveLook.coverage, 5, "base 32.9% · n=1,534"],
    ["Blitz", data.defensiveLook.blitz, 2, "base 72.7% · n=1,534"],
    ["Run box", data.defensiveLook.runBox, 3, "base 58.6% · n=998"],
    ["Run front", data.defensiveLook.runFront, 3, "base 56.9% · n=998"]
  ];

  el.defLookList.innerHTML=lookOrder.map(([label, probs, limit, metaNote]) => {
    const sorted=Object.entries(probs || {}).sort((a, b) => b[1] - a[1]).slice(0, limit);
    if (sorted.length === 0) return "";
    const [topName, topVal]=sorted[0];
    const topPct=(topVal * 100).toFixed(1);
    const topBar=`<div class="probItem"><div class="probTrack"><div class="probFillTop" style="width:${topPct}%"></div></div></div>`;
    const restBars=sorted.slice(1).map(([cls, p]) => {
      const pct=(p * 100).toFixed(1);
      return `<div class="probItem"><div class="probHead"><span>${cls}</span><span>${pct}%</span></div><div class="probTrack"><div class="probFillRest" style="width:${pct}%"></div></div></div>`;
    }).join("");
    return `<div class="defRow"><div><div class="fieldLabel">${label}</div><div class="fieldLabel" style="margin-top:4px;font-size:11px;opacity:0.8;">${metaNote}</div></div><div><div class="defTop"><span class="defTopName">${topName}</span><span class="defTopPct">${topPct}%</span></div>${topBar}${restBars}</div></div>`;
  }).join("");

  const lo=-0.4;
  const hi=0.6;
  const span=hi - lo;
  const toPct=(v) => Math.max(2, Math.min(98, ((v - lo) / span) * 100));

  el.playsBody.innerHTML=(data.rankedPlays || []).map((p, i) => {
    const epa=p.expectedEpa;
    const std=p.uncertaintyStd;
    const left=toPct(epa - std);
    const right=toPct(epa + std);
    const mid=toPct(epa);
    const width=Math.max(2, right - left);
    const isSel=(p.playType === state.selectedPlay);
    const cls=`playsBodyRow${i === 0 ? " playsTop" : ""}${isSel ? " playsRowSelected" : ""}`;
    const sign=epa >= 0 ? "+" : "";
    return `<tr class="${cls}" data-play="${p.playType}"><td>${i+1}</td><td>${p.playType}</td><td class="playsValCell">${sign}${epa.toFixed(3)} EPA</td><td><span class="rangeBox"><span class="rangeAxis"></span><span class="rangeSpan" style="left:${left.toFixed(1)}%;width:${width.toFixed(1)}%"></span><span class="rangeDot" style="left:${mid.toFixed(1)}%"></span></span><span class="uncText">+/- ${std.toFixed(3)}</span></td></tr>`;
  }).join("");

  document.querySelectorAll("#playsBody tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      state.selectedPlay=tr.dataset.play;
      setSegActive("playSeg", state.selectedPlay);
      document.querySelectorAll("#playsBody tr").forEach((r) => r.classList.remove("playsRowSelected"));
      tr.classList.add("playsRowSelected");
      drawMaddenDiagram();
    });
  });

  drawMaddenDiagram();

  if (data.evidence){
    const ev=data.evidence;
    const sc=ev.stageConfidences || {};
    const dc=ev.defenseConfidences || {};
    const evRows=[
      ["Detected counts", ev.countsText],
      ["Mapping method", ev.mappingErrLabel ? `${ev.mappingMethod} (${ev.mappingErrLabel})` : `${ev.mappingMethod}`],
      ["Stage confidences", `Detect ${(sc.detect*100).toFixed(1)}%, Field ${(sc.fieldMap*100).toFixed(1)}%, Formation ${(sc.formation*100).toFixed(1)}%`],
      ["Defense confidences", `Shell ${(dc.shell*100).toFixed(1)}%, Man/zone ${(dc.manZone*100).toFixed(1)}%, Coverage ${(dc.coverage*100).toFixed(1)}%, Blitz ${(dc.blitz*100).toFixed(1)}%`],
      ["Play value confidence", `${(sc.recommend*100).toFixed(1)}%`]
    ];
    el.evidenceList.innerHTML=evRows.map(([k, v]) => `<div class="evidenceRow"><span class="fieldLabel">${k}</span><span>${v}</span></div>`).join("");
  }
}

async function init(){
  document.querySelectorAll("#playSeg .segBtn").forEach((b) => {
    b.addEventListener("click", () => {
      state.selectedPlay=b.dataset.val;
      setSegActive("playSeg", state.selectedPlay);
      drawMaddenDiagram();
    });
  });
  document.querySelectorAll("#covSeg .segBtn").forEach((b) => {
    b.addEventListener("click", () => {
      state.selectedCov=b.dataset.val;
      setSegActive("covSeg", state.selectedCov);
      drawMaddenDiagram();
    });
  });

  try {
    const resp=await fetch("visualizer/data.json");
    const payload=await resp.json();
    state.plays=payload.plays || [];
    const vs=payload.visionSummary || {};
    renderLedger(el.visionLedger, [
      ["Set A exact 11v11", `${((vs.setA_exact11v11Share || 0) * 100).toFixed(2)}% (12/${vs.setA_evaluatedPlays || 37})`],
      ["Homography err", `${vs.setA_mappingErrorMeanYards ?? 2.877} yd mean / ${vs.setA_mappingErrorP90Yards ?? 6.312} p90`],
      ["Shell (22 DB)", `${((vs.downstream_shellAcc_truePos || 0) * 100).toFixed(1)}% → ${((vs.downstream_shellAcc_visionPos || 0) * 100).toFixed(1)}%`],
      ["Man/Zone (22 DB)", `${((vs.downstream_manZoneAcc_truePos || 0) * 100).toFixed(1)}% → ${((vs.downstream_manZoneAcc_visionPos || 0) * 100).toFixed(1)}%`],
      ["Blitz (22 DB)", `${((vs.downstream_blitzAcc_truePos || 0) * 100).toFixed(1)}% → ${((vs.downstream_blitzAcc_visionPos || 0) * 100).toFixed(1)}%`],
    ]);

    if (state.plays.length === 0){
      el.errorState.hidden=false;
      el.errorState.textContent="No recorded plays found in visualizer/data.json.";
      return;
    }

    const bOpts=state.plays.map((p, i) => [p, i]).filter(([p]) => p.source === "broadcast").map(([p, i]) => `<option value="${i}">${p.label || p.name}</option>`).join("");
    const sOpts=state.plays.map((p, i) => [p, i]).filter(([p]) => p.source !== "broadcast").map(([p, i]) => `<option value="${i}">${p.label || p.name}</option>`).join("");
    el.sampleSelect.innerHTML=
      (bOpts ? `<optgroup label="Real broadcast frames (${state.plays.filter((p) => p.source === "broadcast").length})">${bOpts}</optgroup>` : "") +
      (sOpts ? `<optgroup label="Held-out synthetic plays (${state.plays.filter((p) => p.source !== "broadcast").length})">${sOpts}</optgroup>` : "");
    el.sampleSelect.addEventListener("change", () => renderPlay(Number(el.sampleSelect.value)));
    el.prevBtn.addEventListener("click", () => renderPlay((state.currentIndex - 1 + state.plays.length) % state.plays.length));
    el.nextBtn.addEventListener("click", () => renderPlay((state.currentIndex + 1) % state.plays.length));
    renderPlay(0);
  } catch (err) {
    el.errorState.hidden=false;
    el.errorState.textContent="Failed to load visualizer/data.json.";
  }
}

init();
