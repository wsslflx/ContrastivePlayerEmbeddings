// Interaction probe for outputs/viz/player_space.html (no dependencies: Node >= 22 + Chrome).
// Drives headless Chrome over the DevTools protocol, simulates rotate/hover/click, and prints
// WebGL context counts, console warnings and uncaught exceptions (with stack traces).
//   node scripts/viz_probe.mjs "file://$PWD/outputs/viz/player_space.html#view=pca3" <scenario>
// Scenarios: interact, rotate, hover, click, click2d, click3d, events3d, switch, select.
// A healthy page prints no EXCEPTION/Throttling lines, and `rotate` must not change selection.
// CHROME=/path/to/chrome overrides the browser binary.
import { spawn } from "node:child_process";
const [,, url, scenario = "interact"] = process.argv;
const chrome = spawn(process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", [
  "--headless=new", "--remote-debugging-port=9333", "--user-data-dir=/tmp/wpe-cdp-profile",
  "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--window-size=1400,1000", "about:blank"],
  { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let targets;
for (let i = 0; i < 50; i++) { try { targets = await (await fetch("http://127.0.0.1:9333/json")).json(); break; } catch { await sleep(200); } }
const page = targets.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r));
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener("message", (m) => {
  const msg = JSON.parse(m.data);
  if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); return; }
  if (msg.method === "Runtime.consoleAPICalled") logs.push(`console.${msg.params.type}: ${msg.params.args.map((a) => a.value ?? a.description).join(" ")}`);
  if (msg.method === "Runtime.exceptionThrown") {
    const d = msg.params.exceptionDetails;
    const frames = (d.stackTrace?.callFrames || []).slice(0, 14).map((f) => `    at ${f.functionName || "(anon)"} ${f.url.split("/").pop().slice(0, 40)}:${f.lineNumber + 1}:${f.columnNumber + 1}`);
    logs.push(`EXCEPTION @${Date.now() % 100000}: ${(d.exception?.description ?? d.text).split("\n").slice(0, 12).join("\n")}\n${frames.join("\n")}`);
  }
  if (msg.method === "Log.entryAdded") logs.push(`log.${msg.params.entry.level}: ${msg.params.entry.text}`);
});
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const ev = async (expr) => (await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true })).result?.result?.value;
await send("Runtime.enable"); await send("Log.enable"); await send("Page.enable");
await send("Page.addScriptToEvaluateOnNewDocument", { source: `
  window.__gl = { created: 0, lost: 0, restored: 0 };
  const orig = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (type, ...a) {
    const known = this.__ctx;
    const ctx = orig.call(this, type, ...a);
    if (/webgl/.test(type) && ctx && !known) {
      this.__ctx = true; window.__gl.created++;
      this.addEventListener("webglcontextlost", () => { window.__gl.lost++; console.warn("webglcontextlost"); });
      this.addEventListener("webglcontextrestored", () => { window.__gl.restored++; });
    }
    return ctx;
  };` });
await send("Page.navigate", { url });
await sleep(4000);
const state = async (tag) => {
  const s = await ev(`JSON.stringify({gl: window.__gl, canvases: document.querySelectorAll('#plot canvas').length,
    scenes: Object.keys(document.getElementById('plot')._fullLayout || {}).filter(k => k.startsWith('scene')).length,
    hasGl: !!document.getElementById('plot')._fullLayout?.scene?._scene?.glplot})`);
  console.log(tag.padEnd(28), s);
};
await state("loaded");
const mouse = (type, x, y, extra = {}) => send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: 1, ...extra });
const drag = async (x0, y0, x1, y1, steps = 12) => {
  await mouse("mousePressed", x0, y0);
  for (let k = 1; k <= steps; k++) { await mouse("mouseMoved", x0 + (x1 - x0) * k / steps, y0 + (y1 - y0) * k / steps, { buttons: 1 }); await sleep(10); }
  await mouse("mouseReleased", x1, y1);
};
if (scenario === "interact") {
  for (let r = 1; r <= 6; r++) {
    for (let k = 0; k < 5; k++) await drag(400 + k * 20, 450, 600 - k * 15, 520 + k * 10);       // rotate
    for (let k = 0; k < 20; k++) { await mouse("mouseMoved", 300 + k * 25, 400 + (k % 5) * 30, { button: "none" }); await sleep(15); } // hover
    for (let k = 0; k < 6; k++) { const x = 380 + k * 40, y = 480 - k * 20; await mouse("mousePressed", x, y); await mouse("mouseReleased", x, y); await sleep(250); } // clicks
    await state(`round ${r} (drag/hover/click)`);
  }
} else if (["rotate", "hover", "click"].includes(scenario)) {
  for (let r = 1; r <= 4; r++) {
    if (scenario === "rotate") for (let k = 0; k < 10; k++) await drag(400 + k * 20, 450, 600 - k * 15, 520 + k * 10);
    if (scenario === "hover") for (let k = 0; k < 60; k++) { await mouse("mouseMoved", 300 + (k * 37) % 500, 350 + (k * 53) % 300, { button: "none" }); await sleep(20); }
    if (scenario === "click") for (let k = 0; k < 8; k++) { const x = 380 + k * 30, y = 480 - k * 15; await mouse("mousePressed", x, y); await mouse("mouseReleased", x, y); await sleep(300); }
    await state(`round ${r} (${scenario})`);
  }
  console.log("selected:", await ev("state.selected"), "hash:", await ev("location.hash"));
} else if (scenario === "click2d") {
  const pos = await ev(`(() => { const fl = document.getElementById('plot')._fullLayout, r = document.getElementById('plot').getBoundingClientRect();
    const tr = document.getElementById('plot')._fullData[1]; const i = 5;
    return [r.left + fl._size.l + fl.xaxis.l2p(tr.x[i]), r.top + fl._size.t + fl.yaxis.l2p(tr.y[i]), tr.customdata[i]]; })()`);
  await mouse("mouseMoved", pos[0], pos[1], { button: "none" }); await sleep(200);
  await mouse("mousePressed", pos[0], pos[1]); await mouse("mouseReleased", pos[0], pos[1]); await sleep(500);
  console.log("expected", pos[2], "selected", await ev("state.selected"));
} else if (scenario === "click3d") {
  let hit = null;
  for (let y = 380; y <= 620 && hit === null; y += 12) for (let x = 330; x <= 650 && hit === null; x += 12) {
    await mouse("mouseMoved", x, y, { button: "none" }); await sleep(30);
    await mouse("mousePressed", x, y); await mouse("mouseReleased", x, y); await sleep(60);
    hit = await ev("state.selected");
  }
  console.log("3D click selected:", hit);
  for (let k = 0; k < 15; k++) await drag(400 + k * 10, 450, 600 - k * 12, 520 + k * 8);  // rotate with rings shown
  for (let k = 0; k < 40; k++) { await mouse("mouseMoved", 300 + (k * 37) % 500, 350 + (k * 53) % 300, { button: "none" }); await sleep(20); }
  console.log("after rotating: selected still", await ev("state.selected"));
  await state("click3d end");
} else if (scenario === "events3d") {
  await ev(`(() => { const pl = document.getElementById('plot'); window.__ev = [];
    for (const n of ['pointerdown','pointermove','pointerup','mousedown','mousemove','mouseup'])
      pl.addEventListener(n, (e) => { const l = window.__ev; if (l.length && l[l.length-1][0] === n) l[l.length-1][1]++; else l.push([n, 1]); }, true);
    pl.on('plotly_click', () => window.__ev.push(['PLOTLY_CLICK', 1])); })()`);
  await drag(380, 470, 560, 540);
  await sleep(500);
  console.log(JSON.stringify(await ev("window.__ev")));
} else if (scenario === "switch") {
  for (let k = 0; k < 50; k++) { await ev(`(() => { state.view = ${k % 2 ? '"pca3"' : '"umap2"'}; render(); })()`); await sleep(250); }
  await state("after 25 switches to 3D");
  for (let k = 0; k < 8; k++) await drag(400 + k * 20, 450, 600 - k * 15, 520 + k * 10);
  await state("after rotating");
} else if (scenario === "select") {
  // programmatic re-renders like clicking points / switching tabs / comparing
  for (let r = 1; r <= 4; r++) {
    await ev(`(async () => { for (let k = 0; k < 10; k++) { select(k * 37 % P.length); await new Promise(r => setTimeout(r, 60)); } })()`);
    await state(`round ${r} (10x select)`);
  }
  await ev(`(async () => { for (let k = 0; k < 6; k++) { state.view = k % 2 ? "pca3" : "umap2"; render(); await new Promise(r => setTimeout(r, 150)); } })()`);
  await state("after 6 view switches");
}
console.log("--- console/log (deduplicated) ---");
const counts = new Map(); for (const l of logs) counts.set(l, (counts.get(l) || 0) + 1);
for (const [l, n] of counts) console.log(`${n}x ${l.startsWith('EXCEPTION') ? l : l.slice(0, 160)}`);
ws.close(); chrome.kill();
