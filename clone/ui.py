"""The mind's live panel: what it sees, what it says, and the prompt, editable
while it runs. Standard library only, no CDN — the exhibition runs offline.

    http://localhost:8810     (this machine only; CLONE_UI_PORT)

Every prompt change is appended to state/prompts.jsonl and every note carries
the prompt version it was written under, so a run stays readable afterwards.
"""

import http.server
import json
import os
import threading
import time
from urllib.parse import parse_qs, urlparse

import cv2

PORT = int(os.getenv("CLONE_UI_PORT", 8810))
HOST = os.getenv("CLONE_UI_HOST", "127.0.0.1")


def start(mind, eye):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path == "/":
                    return self._send(200, PAGE, "text/html; charset=utf-8")
                if url.path == "/cam":
                    return self._mjpeg()
                if url.path == "/state":
                    after = float(parse_qs(url.query).get("after", ["0"])[0])
                    return self._send(200, mind.ui_state(after))
                if url.path.startswith("/frame/"):
                    name = os.path.basename(url.path)
                    path = os.path.join(mind.frames_dir, name)
                    if os.path.exists(path):
                        with open(path, "rb") as f:
                            return self._send(200, f.read(), "image/jpeg")
                return self._send(404, {"error": "not found"})
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_POST(self):
            url = urlparse(self.path)
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
            if url.path == "/prompt":
                return self._send(200, mind.set_live(data))
            if url.path == "/look":
                mind.look_now.set()
                return self._send(200, {"ok": True})
            if url.path == "/wake":
                mind.wake_now.set()
                mind.look_now.set()
                return self._send(200, {"ok": True})
            if url.path == "/end-scene":
                mind.end_scene_now.set()
                return self._send(200, {"ok": True})
            return self._send(404, {"error": "not found"})

        def _mjpeg(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while True:
                f = eye.latest()
                if f is not None:
                    small = cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA)
                    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if ok:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
                time.sleep(0.15)

    srv = http.server.ThreadingHTTPServer((HOST, PORT), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True, name="ui").start()
    print(f"[ui] http://{HOST}:{PORT}")
    return srv




PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lean Mind</title>
<style>
:root{--bg:#f6f5f2;--panel:#fff;--ink:#1d1d1b;--mute:#76746e;--line:#e2dfd8;--accent:#2f5d8a;--warn:#a4472f;--wake:#6a5a2e}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--panel:#1d1d1b;--ink:#ecebe7;--mute:#9a978f;--line:#33322f;--accent:#7fb0e0;--warn:#e08a6f;--wake:#d8c27f}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
header{display:flex;gap:12px;align-items:baseline;padding:12px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:16px;margin:0;font-weight:600}
header .s{color:var(--mute);font-size:13px}
main{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:16px;padding:16px}
@media (max-width:900px){main{grid-template-columns:1fr}}
section{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;min-width:0}
h2{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--mute);margin:0 0 8px;font-weight:600}
#cam{width:100%;border-radius:4px;display:block;background:#000;aspect-ratio:16/9}
textarea{width:100%;min-height:64px;resize:vertical;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:8px;font:14px/1.4 ui-monospace,Menlo,monospace}
label{display:block;font-size:13px;color:var(--mute);margin:10px 0 4px}
label code{font-size:12px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:end;margin-top:10px}
.row label{margin:0 0 4px}
.num{width:84px;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:6px}
button{background:var(--accent);color:#fff;border:0;border-radius:6px;padding:8px 14px;font-weight:600;cursor:pointer}
button.ghost{background:transparent;color:var(--accent);border:1px solid var(--accent)}
#status{font-size:13px;color:var(--mute)}
#feed{display:flex;flex-direction:column;gap:10px;max-height:calc(100vh - 120px);overflow-y:auto}
.note{border-left:3px solid var(--line);padding:2px 0 2px 10px}
.note.new{border-left-color:var(--accent)}
.note.wake_blind,.note.wake_look{border-left-color:var(--wake)}
.meta{font-size:12px;color:var(--mute);display:flex;gap:8px;flex-wrap:wrap}
.meta a{color:var(--accent);text-decoration:none}
.cap{color:var(--warn)}
.text{white-space:pre-wrap;margin-top:2px}
.end{font-size:12px;color:var(--mute);text-align:center;border-top:1px dashed var(--line);padding-top:4px}
details{margin-top:12px}
summary{cursor:pointer;color:var(--mute);font-size:13px}
pre{white-space:pre-wrap;font:13px/1.4 ui-monospace,Menlo,monospace;background:var(--bg);padding:8px;border-radius:6px;max-height:360px;overflow:auto}
</style></head><body>
<header><h1>Lean Mind</h1><span class="s" id="hdr"></span></header>
<main>
 <div style="display:flex;flex-direction:column;gap:16px;min-width:0">
  <section><h2>Eyes</h2><img id="cam" src="/cam" alt="live view"></section>
  <section>
   <h2>Prompts — apply to the next turn</h2>
   <label for="system">System</label>
   <textarea id="system"></textarea>
   <label for="room">The room's turn, after the image <code>{clock} {since}</code> — empty = image only</label>
   <textarea id="room" style="min-height:40px"></textarea>
   <details open><summary>Awakening</summary>
    <label for="awaken_blind">Eyes closed <code>{gap} {clock}</code></label>
    <textarea id="awaken_blind"></textarea>
    <label for="awaken_look">Eyes open <code>{seed} {gap} {clock}</code></label>
    <textarea id="awaken_look"></textarea>
   </details>
   <div class="row">
    <div><label for="scene_turns">Scene turns</label><input class="num" id="scene_turns" type="number" min="1" max="30"></div>
    <div><label for="loop_threshold">Loop at</label><input class="num" id="loop_threshold" type="number" step="0.05" min="0" max="1"></div>
    <div><label for="max_tokens">Max tokens</label><input class="num" id="max_tokens" type="number" min="1" max="2000"></div>
    <div><label for="temperature">Temp</label><input class="num" id="temperature" type="number" step="0.05" min="0" max="2"></div>
    <div><label for="xtc_probability">XTC p</label><input class="num" id="xtc_probability" type="number" step="0.05" min="0" max="1"></div>
    <div><label for="show_page">Page</label><select class="num" id="show_page"><option value="1">show</option><option value="0">hide</option></select></div>
   </div>
   <div class="row">
    <button id="apply">Apply</button>
    <button class="ghost" id="look">Look now</button>
    <button class="ghost" id="endscene">End scene</button>
    <button class="ghost" id="wake">Wake up</button>
   </div>
   <div id="status" style="margin-top:8px"></div>
   <details><summary>The page it keeps (read-only)</summary><pre id="pagetext">(no page yet)</pre></details>
   <details><summary>Last prompt exactly as sent</summary><pre id="lastprompt"></pre></details>
  </section>
 </div>
 <section><h2>What it says</h2><div id="feed"></div></section>
</main>
<script>
const FIELDS=['system','room','awaken_blind','awaken_look','scene_turns','loop_threshold','max_tokens','temperature','xtc_probability','show_page'];
const NUMS=new Set(['scene_turns','loop_threshold','max_tokens','temperature','xtc_probability']);
let after=0, loaded=false, dirty=false;
const $=id=>document.getElementById(id);
FIELDS.forEach(id=>$(id).addEventListener('input',()=>{dirty=true;$('status').textContent='edited — not applied yet'}));
const fmt=ts=>new Date(ts*1000).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit',second:'2-digit'});
const KIND={wake_blind:'waking · eyes closed',wake_look:'waking · eyes open',look:'look'};
function addNote(n){
  const d=document.createElement('div'); d.className='note new '+(n.kind||'');
  const words=n.text.trim().split(/\s+/).filter(Boolean).length;
  d.innerHTML=`<div class="meta"><span>${fmt(n.ts)}</span><span>${KIND[n.kind]||n.kind||''}</span><span>scene ${n.scene??'?'}</span><span>Δ${n.change}</span><span>${words} words</span><span>loop ${n.loop??'–'}</span><span>v${n.prompt_v??'?'}</span>${n.hit_cap?'<span class="cap">hit cap</span>':''}${n.frame?`<a href="/frame/${n.frame}" target="_blank">frame</a>`:''}</div><div class="text"></div>`;
  d.querySelector('.text').textContent=n.text;
  $('feed').prepend(d); setTimeout(()=>d.classList.remove('new'),8000);
}
function addEnd(e){
  const d=document.createElement('div'); d.className='end';
  d.textContent=`scene ${e.scene} ends — ${e.reason}, ${e.turns} exchanges`;
  $('feed').prepend(d);
}
async function poll(){
  try{
    const r=await fetch('/state?after='+after); const s=await r.json();
    const items=[...s.notes.map(n=>({t:n.ts,f:()=>addNote(n)})),...s.events.map(e=>({t:e.ts,f:()=>addEnd(e)}))].sort((a,b)=>a.t-b.t);
    items.forEach(i=>i.f()); if(items.length) after=items[items.length-1].t;
    $('hdr').textContent=`${s.total_notes} replies · scene ${s.scene} (${s.scene_len}/${s.live.scene_turns}) · ${s.pages} page versions · ${s.editing?'rewriting the page…':s.busy?'looking…':'watching'}`;
    $('pagetext').textContent=s.page||'(no page yet)';
    $('lastprompt').textContent=s.last_prompt||'';
    if(!loaded||!dirty){
      FIELDS.forEach(k=>{$(k).value=k==='show_page'?(s.live[k]?'1':'0'):s.live[k]}); loaded=true;
      if(!dirty)$('status').textContent=`prompt v${s.live.v}, applied ${fmt(s.live.ts)}`;
    }
  }catch(e){$('hdr').textContent='mind not answering'}
  setTimeout(poll,1500);
}
$('apply').onclick=async()=>{
  const body={}; FIELDS.forEach(k=>{body[k]=k==='show_page'?$(k).value==='1':NUMS.has(k)?+$(k).value:$(k).value});
  const r=await fetch('/prompt',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const s=await r.json(); dirty=false; $('status').textContent=`prompt v${s.v} applied — the next turn uses it`;
};
const post=(u,msg)=>fetch(u,{method:'POST'}).then(()=>$('status').textContent=msg);
$('look').onclick=()=>post('/look','looking now…');
$('endscene').onclick=()=>post('/end-scene','scene will end before the next look');
$('wake').onclick=()=>post('/wake','waking up…');
poll();
</script></body></html>"""
