const state={
  file: null,
  sampleName: "",
  down: 2,
  offenseFormation: "SHOTGUN",
  receiverAlignment: "2x2",
  debounceTimer: null
};

const el={
  dropZone: document.getElementById("dropZone"),
  fileInput: document.getElementById("fileInput"),
  chooseBtn: document.getElementById("chooseBtn"),
  sampleSelect: document.getElementById("sampleSelect"),
  yardsToGo: document.getElementById("yardsToGo"),
  yardline100: document.getElementById("yardline100"),
  scoreDiff: document.getElementById("scoreDiff"),
  gameSec: document.getElementById("gameSec"),
  winProb: document.getElementById("winProb"),
  motionSnap: document.getElementById("motionSnap"),
  shiftLineset: document.getElementById("shiftLineset"),
  loadingState: document.getElementById("loadingState"),
  errorState: document.getElementById("errorState"),
  resultsWrap: document.getElementById("resultsWrap"),
  overlayImg: document.getElementById("overlayImg"),
  visionCaption: document.getElementById("visionCaption"),
  passPct: document.getElementById("passPct"),
  runPct: document.getElementById("runPct"),
  rpSplitPass: document.getElementById("rpSplitPass"),
  rpSplitRun: document.getElementById("rpSplitRun"),
  defLookList: document.getElementById("defLookList"),
  playsBody: document.getElementById("playsBody"),
  countWarning: document.getElementById("countWarning"),
  evidenceList: document.getElementById("evidenceList")
};

function updateRangeFill(inputEl, fillId, valId, fmtFn){
  const min=parseFloat(inputEl.min);
  const max=parseFloat(inputEl.max);
  const val=parseFloat(inputEl.value);
  const pct=((val - min) / (max - min)) * 100;
  document.getElementById(fillId).style.width=`${pct}%`;
  document.getElementById(valId).textContent=fmtFn(val);
}

function syncAllSliders(){
  updateRangeFill(el.yardsToGo, "yardsToGoFill", "yardsToGoVal", (v) => `${Math.round(v)}`);
  updateRangeFill(el.yardline100, "yardline100Fill", "yardline100Val", (v) => `${Math.round(v)}`);
  updateRangeFill(el.scoreDiff, "scoreDiffFill", "scoreDiffVal", (v) => (v > 0 ? `+${Math.round(v)}` : `${Math.round(v)}`));
  updateRangeFill(el.gameSec, "gameSecFill", "gameSecVal", (v) => `${Math.round(v)}s`);
  updateRangeFill(el.winProb, "winProbFill", "winProbVal", (v) => `${Math.round(v * 100)}%`);
}

function setSegActive(groupId, activeVal){
  const btns=document.querySelectorAll(`#${groupId} .segBtn`);
  btns.forEach((b) => {
    if (String(b.dataset.val) === String(activeVal)){
      b.classList.add("segBtnActive");
    } else {
      b.classList.remove("segBtnActive");
    }
  });
}

function bindSegGroup(groupId, stateKey){
  const btns=document.querySelectorAll(`#${groupId} .segBtn`);
  btns.forEach((b) => {
    b.addEventListener("click", () => {
      state[stateKey]=b.dataset.val;
      setSegActive(groupId, state[stateKey]);
      schedulePredict(false);
    });
  });
}

function applyAutoSituation(autoSit){
  if (!autoSit) return;
  state.down=autoSit.down;
  state.offenseFormation=autoSit.offenseFormation;
  state.receiverAlignment=autoSit.receiverAlignment;
  el.yardsToGo.value=autoSit.yardsToGo;
  el.yardline100.value=autoSit.yardline100;
  el.scoreDiff.value=autoSit.scoreDiff;
  el.gameSec.value=autoSit.gameSecondsRemaining;
  el.winProb.value=autoSit.posWinProb;
  setSegActive("downSeg", state.down);
  setSegActive("formSeg", state.offenseFormation);
  setSegActive("alignSeg", state.receiverAlignment);
  syncAllSliders();
}

function renderResults(data){
  el.loadingState.hidden=true;
  if (!data.ok){
    el.resultsWrap.hidden=true;
    el.errorState.hidden=false;
    el.errorState.textContent=data.error || "Could not process image.";
    return;
  }

  el.errorState.hidden=true;
  el.resultsWrap.hidden=false;

  if (data.countWarning){
    el.countWarning.hidden=false;
    el.countWarning.textContent=data.countWarning;
  } else {
    el.countWarning.hidden=true;
    el.countWarning.textContent="";
  }

  el.overlayImg.src=`data:image/png;base64,${data.overlayBase64}`;
  el.visionCaption.textContent=`${data.nPlayers} players (${data.nOffense} offense, ${data.nDefense} defense), ${data.nLines} yard lines`;

  const passP=Number(((data.runPass.Pass || 0) * 100).toFixed(1));
  const runP=Number((100 - passP).toFixed(1));
  el.passPct.textContent=`${passP.toFixed(1)}%`;
  el.runPct.textContent=`${runP.toFixed(1)}%`;
  el.rpSplitPass.style.width=`${passP.toFixed(1)}%`;
  el.rpSplitRun.style.width=`${runP.toFixed(1)}%`;

  const lookOrder=[
    ["Shell", data.defensiveLook.shell, 3],
    ["Man or zone", data.defensiveLook.manZone, 3],
    ["Coverage", data.defensiveLook.coverage, 5],
    ["Blitz", data.defensiveLook.blitz, 2],
    ["Run box", data.defensiveLook.runBox, 3],
    ["Run front", data.defensiveLook.runFront, 3]
  ];

  el.defLookList.innerHTML=lookOrder.map(([label, probs, limit]) => {
    const sorted=Object.entries(probs || {}).sort((a, b) => b[1] - a[1]).slice(0, limit);
    if (sorted.length === 0) return "";
    const [topName, topVal]=sorted[0];
    const topPct=(topVal * 100).toFixed(1);
    const topBar=`<div class="probItem"><div class="probTrack"><div class="probFillTop" style="width:${topPct}%"></div></div></div>`;
    const restBars=sorted.slice(1).map(([cls, p]) => {
      const pct=(p * 100).toFixed(1);
      return `<div class="probItem"><div class="probHead"><span>${cls}</span><span>${pct}%</span></div><div class="probTrack"><div class="probFillRest" style="width:${pct}%"></div></div></div>`;
    }).join("");
    return `<div class="defRow"><div class="fieldLabel">${label}</div><div><div class="defTop"><span class="defTopName">${topName}</span><span class="defTopPct">${topPct}%</span></div>${topBar}${restBars}</div></div>`;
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
    const cls=i === 0 ? ' class="playsTop"' : "";
    const sign=epa >= 0 ? "+" : "";
    return `<tr${cls}><td>${i+1}</td><td>${p.playType}</td><td class="playsValCell">${sign}${epa.toFixed(3)} EPA</td><td><span class="rangeBox"><span class="rangeAxis"></span><span class="rangeSpan" style="left:${left.toFixed(1)}%;width:${width.toFixed(1)}%"></span><span class="rangeDot" style="left:${mid.toFixed(1)}%"></span></span><span class="uncText">+/- ${std.toFixed(3)}</span></td></tr>`;
  }).join("");

  if (data.evidence){
    const ev=data.evidence;
    const sc=ev.stageConfidences || {};
    const dc=ev.defenseConfidences || {};
    const evRows=[
      ["Detected counts", ev.countsText],
      ["Mapping method", `${ev.mappingMethod} (est. ${ev.mappingErrEstYards} yd error)`],
      ["Stage confidences", `Detect ${(sc.detect*100).toFixed(1)}%, Field ${(sc.fieldMap*100).toFixed(1)}%, Formation ${(sc.formation*100).toFixed(1)}%`],
      ["Defense confidences", `Shell ${(dc.shell*100).toFixed(1)}%, Man/zone ${(dc.manZone*100).toFixed(1)}%, Coverage ${(dc.coverage*100).toFixed(1)}%, Blitz ${(dc.blitz*100).toFixed(1)}%`],
      ["Play value confidence", `${(sc.recommend*100).toFixed(1)}%`]
    ];
    el.evidenceList.innerHTML=evRows.map(([k, v]) => `<div class="evidenceRow"><span class="fieldLabel">${k}</span><span>${v}</span></div>`).join("");
  }
}

async function runPredict(autoExtract=false){
  el.loadingState.hidden=false;
  const fd=new FormData();
  if (state.file){
    fd.append("image", state.file);
  } else if (state.sampleName){
    fd.append("sampleName", state.sampleName);
  }
  fd.append("autoExtract", autoExtract ? "true" : "false");
  fd.append("down", String(state.down));
  fd.append("yardsToGo", el.yardsToGo.value);
  fd.append("yardline100", el.yardline100.value);
  fd.append("scoreDiff", el.scoreDiff.value);
  fd.append("gameSecondsRemaining", el.gameSec.value);
  fd.append("posWinProb", el.winProb.value);
  fd.append("offenseFormation", state.offenseFormation);
  fd.append("receiverAlignment", state.receiverAlignment);
  fd.append("hasMotionAtSnap", el.motionSnap.checked ? "1" : "0");
  fd.append("hasShiftSinceLineset", el.shiftLineset.checked ? "1" : "0");

  try {
    const resp=await fetch("/api/predict", { method: "POST", body: fd });
    const data=await resp.json();
    if (autoExtract && data.autoSituation){
      applyAutoSituation(data.autoSituation);
    }
    renderResults(data);
  } catch (err) {
    el.loadingState.hidden=true;
    el.resultsWrap.hidden=true;
    el.errorState.hidden=false;
    el.errorState.textContent="Request failed. Check server status.";
  }
}

function schedulePredict(autoExtract=false){
  clearTimeout(state.debounceTimer);
  state.debounceTimer=setTimeout(() => runPredict(autoExtract), 250);
}

async function initApp(){
  setSegActive("downSeg", state.down);
  setSegActive("formSeg", state.offenseFormation);
  setSegActive("alignSeg", state.receiverAlignment);
  syncAllSliders();

  bindSegGroup("downSeg", "down");
  bindSegGroup("formSeg", "offenseFormation");
  bindSegGroup("alignSeg", "receiverAlignment");

  [el.yardsToGo, el.yardline100, el.scoreDiff, el.gameSec, el.winProb].forEach((inp) => {
    inp.addEventListener("input", () => {
      syncAllSliders();
      schedulePredict(false);
    });
  });

  [el.motionSnap, el.shiftLineset].forEach((chk) => {
    chk.addEventListener("change", () => schedulePredict(false));
  });

  el.chooseBtn.addEventListener("click", () => el.fileInput.click());
  el.fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]){
      state.file=e.target.files[0];
      state.sampleName="";
      runPredict(true);
    }
  });

  el.dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    el.dropZone.classList.add("dropZoneActive");
  });
  el.dropZone.addEventListener("dragleave", () => el.dropZone.classList.remove("dropZoneActive"));
  el.dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    el.dropZone.classList.remove("dropZoneActive");
    if (e.dataTransfer.files && e.dataTransfer.files[0]){
      state.file=e.dataTransfer.files[0];
      state.sampleName="";
      runPredict(true);
    }
  });

  const sResp=await fetch("/api/samples");
  const sData=await sResp.json();
  const samples=sData.samples || [];
  el.sampleSelect.innerHTML=samples.map((s) => `<option value="${s}">${s}</option>`).join("");
  el.sampleSelect.addEventListener("change", () => {
    state.file=null;
    state.sampleName=el.sampleSelect.value;
    runPredict(true);
  });

  if (samples.length > 0){
    state.sampleName=samples[0];
    el.sampleSelect.value=samples[0];
    runPredict(true);
  }
}

initApp();
