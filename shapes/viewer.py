"""Browser viewer for Shapes / MultitaskShapes. Serves on 127.0.0.1 only; only small JSON frames are sent.

Interactive play:  python shapes/viewer.py                 (multitask, sufficient set, 10 episodes per task)
                   python shapes/viewer.py --env shapes    (plain Shapes)
From the laptop:   ssh -L 8765:localhost:8765 <remote>     then open http://localhost:8765
(VS Code Remote-SSH forwards the port automatically.)
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


class Viewer:
    def __init__(self, env, port=8765, interactive=False, reset_fn=None):
        self.env, self.reset_fn, self.lock = env, reset_fn or env.reset, threading.Lock()
        self.meta = {**env.meta(), "interactive": interactive}
        self.frame = env.frame()
        viewer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, body, ctype="application/json"):
                body = body.encode()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = urlparse(self.path).path
                if path == "/":
                    self.send(PAGE, "text/html; charset=utf-8")
                elif path in ("/meta", "/state"):
                    self.send(json.dumps(viewer.meta if path == "/meta" else viewer.frame))
                else:
                    self.send_error(404)

            def do_POST(self):
                url = urlparse(self.path)
                if url.path == "/act" and viewer.meta["interactive"]:
                    viewer.act(parse_qs(url.query)["a"][0])
                self.send(json.dumps(viewer.frame))

        for p in range(port, port + 20):  # next free port if taken
            try:
                self.server = ThreadingHTTPServer(("127.0.0.1", p), Handler)
                break
            except OSError:
                continue
        self.port = p
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        print(f"[shapes viewer] http://localhost:{p}   laptop: ssh -L {p}:localhost:{p} <remote>", flush=True)

    def update(self, frame):
        self.frame = frame

    def act(self, a):
        with self.lock:
            note = None
            try:
                if a == "reset":
                    self.reset_fn()
                elif a == "next":  # multitask only: switch task now
                    self.env.next_task()
                    self.reset_fn()
                else:
                    self.env.step(int(a))
            except StopIteration as err:  # finite sampling strategy used up
                note = f"strategy exhausted: {err}"
            self.frame = {**self.env.frame(), "note": note}

    def wait(self):
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            self.server.shutdown()


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Shapes</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 16px; background: #fafafa; color: #222;
         display: flex; gap: 28px; flex-wrap: wrap; align-items: flex-start; }
  table { border-collapse: collapse; font-size: 12px; margin-top: 10px; }
  td, th { border: 1px solid #ddd; padding: 2px 8px; text-align: left; }
  th { background: #f0f0f0; }
  tr.prop td { background: #f0f0f0; }
  td.ch, tr.prop td.ch { background: #ffe08a; }
  #status { font-family: monospace; font-size: 13px; margin-top: 8px; white-space: pre-wrap; overflow-wrap: anywhere; }
  .hint { color: #777; font-size: 12px; margin-top: 4px; }
</style></head>
<body>
<div id="left">
  <svg id="grid"></svg>
  <div id="status"></div>
  <div class="hint" id="info"></div>
  <div class="hint" id="keys"></div>
  <table id="conds"></table>
</div>
<div><table id="factors"></table></div>
<script>
const C = 72;  // px per cell; scene primitives come in cell units from env.scene()
const KEYS = {ArrowLeft: 0, ArrowRight: 1, ArrowUp: 2, ArrowDown: 3, p: 4, d: 5, n: 6, r: "reset", t: "next"};
const $ = id => document.getElementById(id);
let meta = null;

function prim(p) {
  const paint = `fill="${p.face || "none"}"` + (p.edge && p.lw > 0
    ? ` stroke="${p.edge}" stroke-width="${p.lw * C}" stroke-linejoin="round"` : "");
  if (p.circ) return `<circle cx="${p.circ[0] * C}" cy="${p.circ[1] * C}" r="${p.circ[2] * C}" ${paint}/>`;
  return `<polygon points="${p.pts.map(q => q[0] * C + "," + q[1] * C).join(" ")}" ${paint}/>`;
}

function init() {
  const g = $("grid"), w = meta.W * C, h = meta.H * C;
  g.setAttribute("width", w); g.setAttribute("height", h);
  $("left").style.width = w + "px";
  let t = "<tr><th>i</th><th>type</th><th>ref</th><th>name</th><th>feature</th></tr>";
  meta.types.forEach((ty, i) => t += `<tr${meta.is_prop[i] ? ' class="prop"' : ""}><td>${i}</td><td>${ty}</td>` +
                                     `<td>${meta.REF[i] < 0 ? "⊥" : meta.REF[i]}</td><td id="n${i}"></td><td id="v${i}"></td></tr>`);
  $("factors").innerHTML = t;
  $("info").textContent = `m=${meta.m} k=${meta.k} feature_base=${meta.feature_base}` +
                          (meta.multitask ? ` · ${meta.strategy}` : "") + " · referents 0-indexed";
  $("keys").textContent = meta.interactive ? "← → ↑ ↓ move · p pickup · d drop · n noop · r reset" +
                                             (meta.multitask ? " · t next task" : "")
                                           : "view-only (training / eval)";
}

function draw(f) {
  const w = meta.W * C, h = meta.H * C;
  let g = `<rect width="${w}" height="${h}" fill="#fff"/>`;
  for (let i = 1; i < meta.H; i++) g += `<line x1="0" y1="${i * C}" x2="${w}" y2="${i * C}" stroke="${meta.style.line}"/>`;
  for (let j = 1; j < meta.W; j++) g += `<line x1="${j * C}" y1="0" x2="${j * C}" y2="${h}" stroke="${meta.style.line}"/>`;
  f.scene.forEach(p => g += prim(p));
  g += `<rect x="1" y="1" width="${w - 2}" height="${h - 2}" fill="none" stroke="${meta.style.frame}" stroke-width="2"/>`;
  $("grid").innerHTML = g;

  f.s.forEach((v, i) => {
    const cls = f.changed.includes(i) ? "ch" : "";
    $("v" + i).textContent = v; $("n" + i).textContent = f.names[i];
    $("v" + i).className = cls; $("n" + i).className = cls;
  });
  let rows = "<tr><th>e</th><th>spec</th><th>go-to</th><th>pick-up</th></tr>";
  const cond = (e, j) => `<td${f.conds_changed[e][j] ? ' class="ch"' : ""}>${+f.conds[e][j]}</td>`;
  f.refs.forEach((ri, e) => rows += `<tr><td>${e}${ri.target ? "*" : ""}</td><td>${f.specs[e]}</td>` +
                                    cond(e, 0) + cond(e, 1) + "</tr>");
  $("conds").innerHTML = rows;
  const end = (f.terminated ? "  TERMINATED" : "") + (f.truncated ? "  TRUNCATED" : "");
  $("status").textContent = `t=${f.t}  r=${f.r}  return=${f.ret}  action=${f.action ?? "-"}${end}\n` +
    (meta.multitask
      ? `task ${f.task + 1}/${f.n_tasks ?? "∞"} · episode ${f.episode_in_task}/${f.episodes_per_task ?? "∞"} · ${f.cond}\n` +
        `u = {${f.utterance.join(", ")}}\nagent sees u: (${f.agent_utterance.map(w => `'${w}'`).join(", ")})` +
        (f.agent_cond ? `\nagent sees condition: '${f.agent_cond}'` : "")
      : `goal=${f.goal ?? "-"}`) + (f.note ? `\n${f.note}` : "");
}

async function loop() {
  try { draw(await (await fetch("/state")).json()); }
  catch (e) { $("status").textContent = "disconnected"; }
  setTimeout(loop, 100);
}

document.addEventListener("keydown", async ev => {
  const a = KEYS[ev.key];
  if (!meta || !meta.interactive || a === undefined) return;
  ev.preventDefault();
  draw(await (await fetch("/act?a=" + a, {method: "POST"})).json());
});

fetch("/meta").then(r => r.json()).then(m => { meta = m; init(); loop(); });
</script>
</body></html>
"""


if __name__ == "__main__":
    import argparse
    from multitask_shapes import MultitaskShapes
    from shapes import Shapes
    ap = argparse.ArgumentParser(description="Interactive Shapes viewer (served on 127.0.0.1:PORT).")
    ap.add_argument("--env", default="multitask", choices=["multitask", "shapes"])
    ap.add_argument("--strategy", default="sufficient", choices=["sufficient", "anchored", "canonical"])
    ap.add_argument("--episodes-per-task", type=int, default=10, help="0 = only switch with the t key")
    ap.add_argument("--cond", default="go-to", help="go-to | pick-up | random")
    ap.add_argument("--goal", choices=["go-to", "pick-up"], help="--env shapes: demo goal on a random referent")
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--feature-base", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    shapes = Shapes(m=args.m, k=args.k, feature_base=args.feature_base)
    if args.env == "multitask":
        env = MultitaskShapes(shapes, args.strategy, args.episodes_per_task or None, args.cond, seed=args.seed)
        reset = env.reset
    else:
        env = shapes

        def reset():
            shapes.reset()
            if args.goal:
                shapes.set_task(goal=(shapes.ref_spec(int(shapes.np_random.integers(shapes.n_refs))), args.goal))
    env.reset(seed=args.seed)
    if args.env == "shapes" and args.goal:
        reset()
    Viewer(env, port=args.port, interactive=True, reset_fn=reset).wait()
