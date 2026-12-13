/* ═══════════════════════════════════════════════════════════════════════════
   MNIST Neural Net — interactive UI + live animated network diagram
   ═══════════════════════════════════════════════════════════════════════════ */

// ── DOM refs ─────────────────────────────────────────────────────────────────
const drawCanvas   = document.querySelector('#drawing-canvas');
const drawCtx      = drawCanvas.getContext('2d');
const trainButton  = document.querySelector('#train-button');
const spinner      = document.querySelector('#spinner');
const canvasHint   = document.querySelector('#canvas-hint');
const netCanvas    = document.querySelector('#net-canvas');
const netCtx       = netCanvas.getContext('2d');

// ── Canvas drawing ───────────────────────────────────────────────────────────
let drawing = false;
drawCtx.strokeStyle = 'white';
drawCtx.lineWidth   = 18;
drawCtx.lineCap     = 'round';
drawCtx.lineJoin    = 'round';

function clearCanvas() {
  drawCtx.fillStyle = 'black';
  drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  document.querySelector('#result-placeholder').style.display = '';
  document.querySelector('#result-content').style.display     = 'none';
  document.querySelector('#confidence-bars').innerHTML = '';
  if (canvasHint) canvasHint.style.display = '';
}

function canvasPoint(e) {
  const r = drawCanvas.getBoundingClientRect();
  return {
    x: (e.clientX - r.left) * drawCanvas.width  / r.width,
    y: (e.clientY - r.top)  * drawCanvas.height / r.height,
  };
}

drawCanvas.addEventListener('pointerdown', e => {
  drawing = true;
  drawCanvas.setPointerCapture(e.pointerId);
  const p = canvasPoint(e);
  drawCtx.beginPath();
  drawCtx.moveTo(p.x, p.y);
  if (canvasHint) canvasHint.style.display = 'none';
});
drawCanvas.addEventListener('pointermove', e => {
  if (!drawing) return;
  const p = canvasPoint(e);
  drawCtx.lineTo(p.x, p.y);
  drawCtx.stroke();
});
drawCanvas.addEventListener('pointerup',     () => { drawing = false; });
drawCanvas.addEventListener('pointercancel', () => { drawing = false; });

// ── MNIST preprocessing ───────────────────────────────────────────────────────
function mnistPixels() {
  const src = drawCtx.getImageData(0, 0, 280, 280);
  let minX = 280, minY = 280, maxX = -1, maxY = -1;
  for (let y = 0; y < 280; y++)
    for (let x = 0; x < 280; x++)
      if (src.data[(y * 280 + x) * 4] > 20) {
        minX = Math.min(minX, x); maxX = Math.max(maxX, x);
        minY = Math.min(minY, y); maxY = Math.max(maxY, y);
      }
  if (maxX < 0) throw new Error('Please draw a digit first.');
  const pad = 12;
  minX = Math.max(0, minX - pad); minY = Math.max(0, minY - pad);
  maxX = Math.min(279, maxX + pad); maxY = Math.min(279, maxY + pad);
  const crop = document.createElement('canvas');
  crop.width = maxX - minX + 1; crop.height = maxY - minY + 1;
  crop.getContext('2d').putImageData(src, -minX, -minY);
  const small = document.createElement('canvas');
  small.width = small.height = 28;
  const sc = small.getContext('2d');
  const scale = Math.min(20 / crop.width, 20 / crop.height);
  const w = crop.width * scale, h = crop.height * scale;
  sc.drawImage(crop, (28 - w) / 2, (28 - h) / 2, w, h);
  const pixels = sc.getImageData(0, 0, 28, 28).data;
  return Array.from({ length: 784 }, (_, i) => pixels[i * 4] / 255);
}

// ── Prediction display ────────────────────────────────────────────────────────
function showPrediction(data) {
  document.querySelector('#result-placeholder').style.display = 'none';
  const content = document.querySelector('#result-content');
  content.style.display = '';
  document.querySelector('#result-digit').textContent = data.prediction;
  document.querySelector('#result-conf').textContent  = `${data.confidence}%`;
  const bars = document.querySelector('#confidence-bars');
  bars.innerHTML = data.probabilities.map((pct, digit) => {
    const win = digit === data.prediction;
    return `<div class="conf-row ${win ? 'winner-row' : ''}">
      <span class="digit-key">${digit}</span>
      <div class="conf-track"><div class="conf-fill ${win ? 'winner' : ''}" style="width:${pct}%"></div></div>
      <span class="pct-label">${pct.toFixed(1)}%</span>
    </div>`;
  }).join('');
}

async function predictDigit() {
  const btn = document.querySelector('#predict-button');
  btn.disabled = true;
  document.querySelector('#result-placeholder').textContent = 'Predicting…';
  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pixels: mnistPixels() }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    showPrediction(data);
    applyNetworkData(data.visualization, true);   // true = trigger pulse animation
  } catch (err) {
    document.querySelector('#result-placeholder').style.display = '';
    document.querySelector('#result-placeholder').textContent = err.message;
    document.querySelector('#result-content').style.display = 'none';
  } finally {
    btn.disabled = false;
  }
}

// ═══════════════════════════════════════════════════════════════════════════════
//  LIVE NETWORK DIAGRAM  — canvas, 60 fps, lerp-animated
// ═══════════════════════════════════════════════════════════════════════════════

// ── Colour helpers ────────────────────────────────────────────────────────────
function hexToRgb(hex) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return [r, g, b];
}
const C_POS = hexToRgb('#6c8bff');  // positive weight colour
const C_NEG = hexToRgb('#ff5a5a');  // negative weight colour
const C_ACT = hexToRgb('#22d98a');  // activation / node fill
const C_BG  = hexToRgb('#1b1f2a');  // node base fill

function weightRgba(weight, maxW, baseAlpha = 0.75) {
  const t = Math.min(Math.abs(weight) / (maxW || 1), 1);
  const [r, g, b] = weight >= 0 ? C_POS : C_NEG;
  const alpha = 0.04 + t * baseAlpha;
  const width  = 0.4  + t * 2.2;
  return { r, g, b, alpha, width };
}

function nodeRgb(activity) {
  const t = Math.min(Math.max(activity, 0), 1);
  return [
    Math.round(C_BG[0] + (C_ACT[0] - C_BG[0]) * t),
    Math.round(C_BG[1] + (C_ACT[1] - C_BG[1]) * t),
    Math.round(C_BG[2] + (C_ACT[2] - C_BG[2]) * t),
  ];
}

// ── State shared between animation frames ─────────────────────────────────────
const net = {
  mode: null,
  hidden_size: 0,
  // Current (smoothly interpolated) values
  edges: [],         // { x1,y1,x2,y2, r,g,b, alpha,width, targetAlpha,targetWidth,targetR,targetG,targetB }
  inputNodes:  [],   // { x,y, activity, targetActivity, radius }
  hiddenNodes: [],
  outputNodes: [],   // also carries .label
  // Pulse system
  pulses: [],        // { x,y, progress(0→1), dx,dy, len, r,g,b, layer }
  pendingPulse: false,
  pulseLayer: 0,     // which layer's pulses are live
};

// ── Layout geometry ───────────────────────────────────────────────────────────
// All positions are in a 730×420 logical space, scaled to fit the canvas.
const VIEW_W = 730, VIEW_H = 420;

function gridPositions() {
  return Array.from({ length: 16 }, (_, i) => ({
    x: 72 + (i % 4) * 24,
    y: 115 + Math.floor(i / 4) * 55,
  }));
}
function verticalPositions(count, x) {
  const span = Math.min(count - 1, 1);
  return Array.from({ length: count }, (_, i) => ({
    x,
    y: 80 + i * (280 / Math.max(count - 1, 1)),
  }));
}

// ── Scale helper: logical → canvas pixels ─────────────────────────────────────
function scaleX(lx) { return lx * netCanvas.width  / VIEW_W; }
function scaleY(ly) { return ly * netCanvas.height / VIEW_H; }

// ── Lerp ─────────────────────────────────────────────────────────────────────
function lerp(a, b, t) { return a + (b - a) * t; }
const EDGE_LERP   = 0.06;
const NODE_LERP   = 0.08;
const PULSE_SPEED = 0.012;   // fraction of edge length per frame
const PULSE_RADIUS = 3.5;

// ── Build / update network state from API data ────────────────────────────────
function applyNetworkData(data, triggerPulse = false) {
  if (!data) return;

  document.querySelector('#network-description').textContent =
    data.mode === 'expanded'
      ? `Expanded view — all ${data.hidden_size} hidden neurons and their current learned connections.`
      : `Compact view — hidden layer has ${data.hidden_size} neurons, collapsed into input-to-output influence map.`;

  const inputPos  = gridPositions();
  const outputPos = verticalPositions(10, 665);

  const inputActivity  = data.input_activity  || Array(16).fill(0);
  const outputActivity = data.output_activity || Array(10).fill(0);

  // ── Nodes ─────────────────────────────────────────────────────────────────
  // Input
  if (!net.inputNodes.length) {
    net.inputNodes = inputPos.map((p, i) => ({ ...p, activity: 0, targetActivity: inputActivity[i], radius: 8 }));
  } else {
    inputPos.forEach((p, i) => { net.inputNodes[i].targetActivity = inputActivity[i]; });
  }

  // Output
  if (!net.outputNodes.length) {
    net.outputNodes = outputPos.map((p, i) => ({ ...p, activity: 0, targetActivity: outputActivity[i], radius: 12, label: i }));
  } else {
    outputPos.forEach((p, i) => { net.outputNodes[i].targetActivity = outputActivity[i]; });
  }

  // Hidden (expanded mode only)
  if (data.mode === 'expanded') {
    const hiddenPos = verticalPositions(data.hidden_size, 385);
    const hiddenAct = data.hidden_activity || Array(data.hidden_size).fill(0);
    if (!net.hiddenNodes.length || net.hidden_size !== data.hidden_size) {
      net.hiddenNodes = hiddenPos.map((p, i) => ({ ...p, activity: 0, targetActivity: hiddenAct[i], radius: 8 }));
    } else {
      hiddenPos.forEach((p, i) => { net.hiddenNodes[i].targetActivity = hiddenAct[i]; });
    }
    net.hidden_size = data.hidden_size;
  } else {
    net.hiddenNodes = [];
  }

  net.mode = data.mode;

  // ── Edges ─────────────────────────────────────────────────────────────────
  const newEdges = [];

  if (data.mode === 'expanded') {
    const hiddenPos = verticalPositions(data.hidden_size, 385);
    const maxA = maxMag(data.input_to_hidden);
    const maxB = maxMag(data.hidden_to_output);

    data.input_to_hidden.forEach((row, src) =>
      row.forEach((w, tgt) => {
        const s = weightRgba(w, maxA, 0.65);
        newEdges.push({
          x1: inputPos[src].x,  y1: inputPos[src].y,
          x2: hiddenPos[tgt].x, y2: hiddenPos[tgt].y,
          r: s.r, g: s.g, b: s.b, alpha: 0, width: s.width * 0.3,
          targetR: s.r, targetG: s.g, targetB: s.b,
          targetAlpha: s.alpha, targetWidth: s.width,
          layer: 0,
        });
      })
    );
    data.hidden_to_output.forEach((row, src) =>
      row.forEach((w, tgt) => {
        const s = weightRgba(w, maxB, 0.65);
        newEdges.push({
          x1: hiddenPos[src].x, y1: hiddenPos[src].y,
          x2: outputPos[tgt].x, y2: outputPos[tgt].y,
          r: s.r, g: s.g, b: s.b, alpha: 0, width: s.width * 0.3,
          targetR: s.r, targetG: s.g, targetB: s.b,
          targetAlpha: s.alpha, targetWidth: s.width,
          layer: 1,
        });
      })
    );
  } else {
    const maxW = maxMag(data.input_to_output);
    data.input_to_output.forEach((row, src) =>
      row.forEach((w, tgt) => {
        const s = weightRgba(w, maxW, 0.60);
        newEdges.push({
          x1: inputPos[src].x,  y1: inputPos[src].y,
          x2: outputPos[tgt].x, y2: outputPos[tgt].y,
          r: s.r, g: s.g, b: s.b, alpha: 0, width: s.width * 0.3,
          targetR: s.r, targetG: s.g, targetB: s.b,
          targetAlpha: s.alpha, targetWidth: s.width,
          layer: 0,
        });
      })
    );
  }

  // Carry over current animated values when edge count matches
  if (net.edges.length === newEdges.length) {
    newEdges.forEach((e, i) => {
      e.alpha = net.edges[i].alpha;
      e.width = net.edges[i].width;
      e.r = net.edges[i].r;
      e.g = net.edges[i].g;
      e.b = net.edges[i].b;
    });
  }
  net.edges = newEdges;

  // ── Trigger forward-pass pulse animation ──────────────────────────────────
  if (triggerPulse) {
    net.pulses = [];
    net.pulseLayer = 0;
    spawnPulses(0);
  }
}

function maxMag(matrix) {
  return Math.max(...matrix.flat().map(Math.abs), 0.001);
}

// ── Pulse spawning ────────────────────────────────────────────────────────────
function spawnPulses(layer) {
  const edges = net.edges.filter(e => e.layer === layer);
  // Spawn one pulse per unique source node to keep it readable (not every edge)
  const seen = new Set();
  edges.forEach(e => {
    const key = `${e.x1},${e.y1}`;
    if (seen.has(key)) return;
    seen.add(key);
    const dx = e.x2 - e.x1, dy = e.y2 - e.y1;
    const len = Math.hypot(dx, dy) || 1;
    net.pulses.push({
      x: e.x1, y: e.y1,
      startX: e.x1, startY: e.y1,
      endX: e.x2,   endY: e.y2,
      dx: dx / len, dy: dy / len,
      len, progress: 0,
      r: 220, g: 220, b: 255,
      layer,
      done: false,
    });
  });
}

// ── Main animation loop ───────────────────────────────────────────────────────
let lastFrameTime = 0;
let idleT = 0;    // drives idle shimmer

function drawFrame(timestamp) {
  requestAnimationFrame(drawFrame);

  // Resize canvas to its CSS display size (device-pixel aware)
  const dpr = window.devicePixelRatio || 1;
  const rect = netCanvas.getBoundingClientRect();
  const targetW = Math.round(rect.width  * dpr);
  const targetH = Math.round(rect.height * dpr);
  if (netCanvas.width !== targetW || netCanvas.height !== targetH) {
    netCanvas.width  = targetW;
    netCanvas.height = targetH;
  }

  const W = netCanvas.width, H = netCanvas.height;
  netCtx.clearRect(0, 0, W, H);

  idleT += 0.012;
  const dt = timestamp - lastFrameTime;
  lastFrameTime = timestamp;

  // ── 1. Lerp edge colours / widths toward targets ──────────────────────────
  const anyPulseActive = net.pulses.length > 0;
  net.edges.forEach(e => {
    e.alpha = lerp(e.alpha, e.targetAlpha, EDGE_LERP);
    e.width = lerp(e.width, e.targetWidth, EDGE_LERP);
    e.r     = lerp(e.r, e.targetR, EDGE_LERP);
    e.g     = lerp(e.g, e.targetG, EDGE_LERP);
    e.b     = lerp(e.b, e.targetB, EDGE_LERP);
  });

  // ── 2. Draw edges ─────────────────────────────────────────────────────────
  net.edges.forEach(e => {
    // Idle shimmer: a slow sine wave slightly pulses alpha when nothing else is happening
    const shimmer = anyPulseActive ? 0 : 0.015 * Math.sin(idleT + e.x1 * 0.05 + e.y1 * 0.03);
    const alpha = Math.max(0, e.alpha + shimmer);

    netCtx.beginPath();
    netCtx.moveTo(scaleX(e.x1), scaleY(e.y1));
    netCtx.lineTo(scaleX(e.x2), scaleY(e.y2));
    netCtx.strokeStyle = `rgba(${Math.round(e.r)},${Math.round(e.g)},${Math.round(e.b)},${alpha.toFixed(3)})`;
    netCtx.lineWidth   = e.width * (W / VIEW_W);
    netCtx.lineCap     = 'round';
    netCtx.stroke();
  });

  // ── 3. Advance & draw pulses ──────────────────────────────────────────────
  let allDone = true;
  net.pulses.forEach(p => {
    if (p.done) return;
    p.progress += PULSE_SPEED;
    if (p.progress >= 1) { p.done = true; return; }
    allDone = false;
    const t  = p.progress;
    const px = scaleX(lerp(p.startX, p.endX, t));
    const py = scaleY(lerp(p.startY, p.endY, t));

    // Glow aura
    const grd = netCtx.createRadialGradient(px, py, 0, px, py, PULSE_RADIUS * 3.5 * dpr);
    grd.addColorStop(0,   `rgba(${p.r},${p.g},${p.b},0.55)`);
    grd.addColorStop(0.4, `rgba(${p.r},${p.g},${p.b},0.18)`);
    grd.addColorStop(1,   `rgba(${p.r},${p.g},${p.b},0)`);
    netCtx.beginPath();
    netCtx.arc(px, py, PULSE_RADIUS * 3.5 * dpr, 0, Math.PI * 2);
    netCtx.fillStyle = grd;
    netCtx.fill();

    // Core dot
    netCtx.beginPath();
    netCtx.arc(px, py, PULSE_RADIUS * dpr, 0, Math.PI * 2);
    netCtx.fillStyle = `rgba(${p.r},${p.g},${p.b},0.95)`;
    netCtx.fill();
  });

  // When layer-0 pulses finish, spawn layer-1 pulses (hidden→output)
  if (net.pulses.length && allDone) {
    const nextLayer = net.pulseLayer + 1;
    const hasNext = net.edges.some(e => e.layer === nextLayer);
    if (hasNext) {
      net.pulseLayer = nextLayer;
      net.pulses = [];
      spawnPulses(nextLayer);
    } else {
      net.pulses = [];   // all layers done
      // Flash output nodes
      net.outputNodes.forEach(n => { n.activity = Math.max(n.activity, n.targetActivity * 0.5); });
    }
  }

  // ── 4. Lerp node activations ──────────────────────────────────────────────
  [...net.inputNodes, ...net.hiddenNodes, ...net.outputNodes].forEach(n => {
    n.activity = lerp(n.activity, n.targetActivity, NODE_LERP);
  });

  // ── 5. Draw nodes ─────────────────────────────────────────────────────────
  drawNodes(net.inputNodes,  false);
  drawNodes(net.hiddenNodes, true);
  drawNodes(net.outputNodes, true, true);

  // ── 6. Layer labels ───────────────────────────────────────────────────────
  drawLabels();
}

function drawNodes(nodes, showLabel, isOutput = false) {
  if (!nodes.length) return;
  nodes.forEach((n, i) => {
    const cx = scaleX(n.x), cy = scaleY(n.y);
    const r  = n.radius * (netCanvas.width / VIEW_W);
    const [nr, ng, nb] = nodeRgb(n.activity);

    // Glow when active
    if (n.activity > 0.1) {
      const glowR = r * (1.8 + n.activity * 1.4);
      const grd = netCtx.createRadialGradient(cx, cy, r * 0.5, cx, cy, glowR);
      const [ar, ag, ab] = C_ACT;
      grd.addColorStop(0,   `rgba(${ar},${ag},${ab},${(n.activity * 0.35).toFixed(3)})`);
      grd.addColorStop(1,   `rgba(${ar},${ag},${ab},0)`);
      netCtx.beginPath();
      netCtx.arc(cx, cy, glowR, 0, Math.PI * 2);
      netCtx.fillStyle = grd;
      netCtx.fill();
    }

    // Node fill
    netCtx.beginPath();
    netCtx.arc(cx, cy, r, 0, Math.PI * 2);
    netCtx.fillStyle = `rgb(${nr},${ng},${nb})`;
    netCtx.fill();

    // Node border
    const borderAlpha = 0.35 + n.activity * 0.65;
    const [ar, ag, ab] = n.activity > 0.15 ? C_ACT : [61, 69, 96];
    netCtx.strokeStyle = `rgba(${ar},${ag},${ab},${borderAlpha.toFixed(2)})`;
    netCtx.lineWidth   = (1.2 + n.activity * 0.8) * (netCanvas.width / VIEW_W);
    netCtx.stroke();

    // Label for output nodes
    if (isOutput) {
      netCtx.font      = `bold ${Math.round(r * 1.1)}px Inter, sans-serif`;
      netCtx.fillStyle = n.activity > 0.5 ? '#000' : '#e8eaf0';
      netCtx.textAlign = 'center';
      netCtx.textBaseline = 'middle';
      netCtx.fillText(n.label, cx, cy);
    }
  });
}

function drawLabels() {
  const dpr   = window.devicePixelRatio || 1;
  const scale = netCanvas.width / VIEW_W;
  netCtx.font      = `600 ${Math.round(10 * scale)}px Inter, sans-serif`;
  netCtx.fillStyle = '#7a7f96';
  netCtx.textAlign = 'center';
  netCtx.textBaseline = 'alphabetic';

  netCtx.fillText('INPUT',  scaleX(108), scaleY(34));
  netCtx.fillText('16 regions', scaleX(108), scaleY(47));
  netCtx.fillText('OUTPUT', scaleX(665), scaleY(34));
  netCtx.fillText('0 – 9',  scaleX(665), scaleY(47));

  if (net.mode === 'expanded' && net.hidden_size) {
    netCtx.fillText('HIDDEN',           scaleX(385), scaleY(34));
    netCtx.fillText(`${net.hidden_size} neurons`, scaleX(385), scaleY(47));
  }
}

// Start the loop
requestAnimationFrame(drawFrame);

// ── Training ──────────────────────────────────────────────────────────────────
async function updateTrainingStatus() {
  const data = await (await fetch('/api/training-status')).json();
  document.querySelector('#training-message').textContent = data.message;
  spinner.classList.toggle('active', !!data.running);
  trainButton.disabled    = !!data.running;
  trainButton.textContent = data.running ? 'Training…' : 'Start Training';

  const history = document.querySelector('#history');
  history.innerHTML = data.history.map(item => `
    <div class="history-row">
      <span class="epoch-num">Epoch ${item.epoch}</span>
      <span class="loss-val">Loss: ${item.loss}</span>
      <span class="acc-val">Acc: ${(item.accuracy * 100).toFixed(2)}%</span>
    </div>`).join('');

  if (data.visualization) applyNetworkData(data.visualization, false);
}

trainButton.addEventListener('click', async () => {
  const response = await fetch('/api/train', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      learning_rate: document.querySelector('#learning-rate').value,
      epochs:        document.querySelector('#epochs').value,
      hidden_size:   document.querySelector('#hidden-size').value,
    }),
  });
  const data = await response.json();
  document.querySelector('#training-message').textContent = data.message || data.error;
  updateTrainingStatus();
});

// ── Init ──────────────────────────────────────────────────────────────────────
document.querySelector('#predict-button').addEventListener('click', predictDigit);
document.querySelector('#clear-button').addEventListener('click', clearCanvas);
clearCanvas();
fetch('/api/model-visualization').then(r => r.json()).then(d => applyNetworkData(d, false));
setInterval(updateTrainingStatus, 700);
