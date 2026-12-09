"""Small read-only local web dashboard for live pipeline progress."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>StoryAI Progress</title>
<style>
:root{font-family:Inter,Segoe UI,system-ui,sans-serif;color:#e7edf6;background:#10151d;font-synthesis:none}
*{box-sizing:border-box}body{margin:0;min-height:100vh;background:radial-gradient(ellipse at 15% 0,#1d3044 0,transparent 42%),#10151d}
main{width:min(900px,100% - 32px);margin:0 auto;padding:40px 0 56px}
header{display:flex;align-items:center;justify-content:space-between;margin-bottom:24px}
h1{font-size:22px;letter-spacing:-.03em;margin:0;font-weight:650}.brand{display:flex;gap:12px;align-items:center}.mark{height:36px;width:36px;border-radius:11px;background:linear-gradient(145deg,#51d6b2,#3685fb);display:grid;place-items:center;color:#0b1820;font-weight:900}
.status{font-size:12px;color:#91a2b8;display:flex;gap:8px;align-items:center}.dot{width:8px;height:8px;border-radius:50%;background:#627086}.dot.on{background:#48d7a7;box-shadow:0 0 12px #48d7a766}.dot.done{background:#6ca7ff}
.card{background:#171e29;border:1px solid #263244;border-radius:16px;padding:22px;box-shadow:0 16px 48px #0002}.top{display:flex;justify-content:space-between;gap:20px;align-items:flex-start}.eyebrow{font-size:12px;text-transform:uppercase;letter-spacing:.12em;color:#8fa1b9}.step{font-size:25px;margin:7px 0 3px;letter-spacing:-.035em}.activity{color:#b4c0d1;line-height:1.5;margin-top:10px;min-height:24px}.updated{font-size:12px;color:#8190a4;text-align:right;white-space:nowrap}
.location{display:flex;gap:10px;margin:22px 0 20px;flex-wrap:wrap}.tag{border:1px solid #344155;border-radius:9px;padding:8px 11px;font-size:13px;color:#cfdae8;background:#1b2532}
.progress-head{display:flex;justify-content:space-between;gap:12px;align-items:baseline;margin-bottom:10px}.metric{font-size:14px;font-weight:600}.scope{font-size:12px;color:#91a2b8;margin-left:6px;font-weight:400}.amount{font-variant-numeric:tabular-nums;color:#b9c7d9;font-size:13px}
.track{height:12px;background:#273343;border-radius:99px;overflow:hidden}.bar{height:100%;width:0;background:linear-gradient(90deg,#45d2ac,#49a5ff);border-radius:99px;transition:width .35s ease}.bar.indeterminate{width:32%;background:linear-gradient(90deg,#344d62,#68a8de,#344d62);background-size:200% 100%;animation:slide 1.7s linear infinite}@keyframes slide{to{background-position:-200% 0}}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:20px}.stat{background:#121923;border:1px solid #222e3d;border-radius:12px;padding:14px}.label{font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:#8494a8}.value{font-size:20px;font-weight:620;margin-top:7px;font-variant-numeric:tabular-nums}.hint{font-size:12px;color:#8595a9;margin-top:3px}
.quality{margin-top:16px}.quality table{width:100%;border-collapse:collapse;margin-top:12px;font-size:13px;font-variant-numeric:tabular-nums}.quality th{font-weight:500;color:#8494a8;text-align:right;padding:6px 8px;border-bottom:1px solid #263244;font-size:11px;text-transform:uppercase;letter-spacing:.06em}.quality td{text-align:right;padding:6px 8px;border-bottom:1px solid #1f2936;color:#cfdae8}.quality th:first-child,.quality td:first-child{text-align:left}.quality td.warn{color:#ffb86b;font-weight:600}.quality .hint{margin-top:10px}
footer{font-size:12px;color:#6f7f93;text-align:center;margin-top:16px}@media(max-width:580px){main{padding-top:24px}.card{padding:17px}.top{display:block}.updated{text-align:left;margin-top:8px}.step{font-size:22px}.stats{grid-template-columns:1fr 1fr}.stat:last-child{grid-column:span 2}.value{font-size:18px}}
</style></head><body><main>
<header><div class="brand"><div class="mark">S</div><h1>StoryAI Progress</h1></div><div class="status"><span id="dot" class="dot"></span><span id="status">Connecting…</span></div></header>
<section class="card">
<div class="top"><div><div class="eyebrow">Current activity</div><div class="step" id="step">Waiting for progress…</div><div class="activity" id="activity">The dashboard will update as the run advances.</div></div><div class="updated" id="updated">—</div></div>
<div class="location"><div class="tag" id="book">Book —</div><div class="tag" id="chapter">Chapter —</div></div>
<div class="progress-head"><div><span class="metric" id="metric">Progress</span><span class="scope" id="scope"></span></div><div class="amount" id="amount">—</div></div>
<div class="track" id="track"><div class="bar indeterminate" id="bar"></div></div>
<div class="stats"><div class="stat"><div class="label">ETA</div><div class="value" id="eta">—</div><div class="hint" id="etaScope">Waiting for estimate</div></div><div class="stat"><div class="label">Rate</div><div class="value" id="rate">—</div><div class="hint" id="rateScope">Current work rate</div></div><div class="stat"><div class="label">Elapsed</div><div class="value" id="elapsed">—</div><div class="hint">Since progress began</div></div></div>
</section>
<section class="card quality" id="qualityCard" hidden><div class="eyebrow">Chapter quality</div><table><thead><tr><th>Chapter</th><th>Words</th><th>Dialogue</th><th>Filter /1k</th><th>Like a /1k</th><th>Banned</th><th>Thought runs</th><th>Revisions</th><th>Speaker guesses</th></tr></thead><tbody id="quality"></tbody></table><div class="hint">Orange = over its limit (dialogue: under target). Speaker guesses are listed in progress.log.</div></section><footer>Read-only local monitor · refreshes every second</footer></main>
<script>
const $=id=>document.getElementById(id), number=n=>new Intl.NumberFormat().format(n);
function elapsed(seconds){if(seconds==null)return '—';let s=Math.floor(seconds),h=Math.floor(s/3600),m=Math.floor(s%3600/60),r=s%60;return h?`${h}h ${String(m).padStart(2,'0')}m`:m?`${m}m ${String(r).padStart(2,'0')}s`:`${r}s`}
function eta(seconds){if(seconds==null)return '—';let s=Math.floor(seconds),h=Math.floor(s/3600),m=Math.floor(s%3600/60),r=s%60;return h?`${h}h ${String(m).padStart(2,'0')}m`:m?`${m}m ${String(r).padStart(2,'0')}s`:`${r}s`}
function draw(p){$('step').textContent=p.step_label||'Waiting';$('activity').textContent=p.activity||'No detailed activity right now.';$('book').textContent=p.book?`Book ${p.book} of ${p.books||'—'}`:'Book —';$('chapter').textContent=p.chapter?`Chapter ${p.chapter} of ${p.chapters||'—'}`:'Chapter —';
$('updated').textContent=p.updated?`Updated ${new Date(p.updated).toLocaleString()}`:'—';$('metric').textContent=p.metric_label||'Step progress';$('scope').textContent=p.metric_scope?`· ${p.metric_scope}`:'';
const bar=$('bar'),track=$('track');if(p.percent!=null){bar.classList.remove('indeterminate');bar.style.width=`${p.percent}%`;track.setAttribute('aria-valuenow',String(Math.round(p.percent)));$('amount').textContent=`${number(p.current)} / ${number(p.total)} · ${Math.round(p.percent)}%`}else{bar.classList.add('indeterminate');bar.style.width='';track.removeAttribute('aria-valuenow');$('amount').textContent='Step in progress'}
$('eta').textContent=p.eta||'—';$('etaScope').textContent=p.eta_scope||'—';$('rate').textContent=p.rate||'—';$('rateScope').textContent=p.metric_scope||'Current work rate';$('elapsed').textContent=elapsed(p.elapsed_seconds);
const age=p.updated?Math.max(0,(Date.now()-Date.parse(p.updated))/1000):0;$('eta').textContent=eta(p.eta_seconds==null?null:Math.max(0,p.eta_seconds-age));$('elapsed').textContent=elapsed(p.elapsed_seconds==null?null:p.elapsed_seconds+age);
drawQuality(p.quality||[]);const done=!!p.finished;$('dot').className='dot '+(done?'done':'on');$('status').textContent=done?'Complete':'Running'}
function cell(text,warn){const td=document.createElement('td');td.textContent=text;if(warn)td.className='warn';return td}
function drawQuality(rows){const card=$('qualityCard'),body=$('quality');card.hidden=!rows.length;body.textContent='';for(const r of rows){const tr=document.createElement('tr');tr.append(cell(`Book ${r.book} · ch ${r.chapter}`),cell(number(r.words)),cell(`${r.dialogue}%`,r.dialogue<r.dialogue_target),cell(r.filter_per_1k,r.filter_max!=null&&r.filter_per_1k>r.filter_max),cell(r.simile_per_1k,r.simile_max!=null&&r.simile_per_1k>r.simile_max),cell(r.avoid_hits,r.avoid_hits>0),cell(r.thought_runs,r.thought_runs>0),cell(r.revisions),cell(r.fallbacks));body.append(tr)}}
async function poll(){try{const r=await fetch('/api/progress',{cache:'no-store'});if(!r.ok)throw new Error('server');draw(await r.json())}catch(e){$('dot').className='dot';$('status').textContent='Reconnecting…'}}
poll();setInterval(poll,1000);
</script></body></html>"""


class ProgressDashboard:
    """Serve a tiny progress page and JSON snapshot on localhost only."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.host = host
        self.port = port
        self._snapshot: Dict[str, Any] = {"step_label": "Waiting", "finished": False}
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def update(self, snapshot: Dict[str, Any]) -> None:
        with self._lock:
            self._snapshot = dict(snapshot)

    def start(self) -> str:
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/progress":
                    with dashboard._lock:
                        body = json.dumps(dashboard._snapshot).encode("utf-8")
                    content_type = "application/json; charset=utf-8"
                elif self.path in ("/", "/index.html"):
                    body = _PAGE.encode("utf-8")
                    content_type = "text/html; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, _format: str, *_args: Any) -> None:
                return

        try:
            self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        except OSError:
            # Pick an available local port when the default is already used.
            self._server = ThreadingHTTPServer((self.host, 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="storyai-progress-dashboard",
            daemon=True,
        )
        self._thread.start()
        return f"http://{self.host}:{self.port}/"

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._server = None
        self._thread = None
