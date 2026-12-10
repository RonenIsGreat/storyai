"""Small read-only local web dashboard for live pipeline progress."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>StoryAI Progress</title>
<style>
:root{font-family:Inter,Segoe UI,system-ui,sans-serif;color:#e7edf6;background:#10151d;font-synthesis:none}
*{box-sizing:border-box}body{margin:0;min-height:100vh;background:radial-gradient(ellipse at 15% 0,#1d3044 0,transparent 42%),#10151d}
main{width:min(920px,100% - 32px);margin:0 auto;padding:36px 0 56px}
header{display:flex;align-items:center;justify-content:space-between;margin-bottom:22px}
h1{font-size:22px;letter-spacing:-.03em;margin:0;font-weight:650}.brand{display:flex;gap:12px;align-items:center}.mark{height:36px;width:36px;border-radius:11px;background:linear-gradient(145deg,#51d6b2,#3685fb);display:grid;place-items:center;color:#0b1820;font-weight:900}
.status{font-size:12px;color:#91a2b8;display:flex;gap:8px;align-items:center}.dot{width:8px;height:8px;border-radius:50%;background:#627086}.dot.on{background:#48d7a7;box-shadow:0 0 12px #48d7a766}.dot.done{background:#6ca7ff}
.card{background:#171e29;border:1px solid #263244;border-radius:16px;padding:22px;box-shadow:0 16px 48px #0002;margin-top:16px}
.eyebrow{font-size:12px;text-transform:uppercase;letter-spacing:.12em;color:#8fa1b9}
.row{margin-top:18px}.row:first-of-type{margin-top:14px}.row-head{display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:8px}
.row-label{font-size:15px;font-weight:620}.row-pct{font-size:22px;font-weight:650;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.row-sub{font-size:12.5px;color:#9fb0c5;margin-top:7px;font-variant-numeric:tabular-nums}
.track{height:12px;background:#273343;border-radius:99px;overflow:hidden}.track.thin{height:8px}
.bar{height:100%;width:0;background:linear-gradient(90deg,#45d2ac,#49a5ff);border-radius:99px;transition:width .6s ease}
.bar.series{background:linear-gradient(90deg,#8c7cf7,#49a5ff)}.bar.item{background:linear-gradient(90deg,#f2b35b,#f07f5e)}
.bar.indeterminate{width:32%;background:linear-gradient(90deg,#344d62,#68a8de,#344d62);background-size:200% 100%;animation:slide 1.7s linear infinite}@keyframes slide{to{background-position:-200% 0}}
.phases{display:flex;gap:8px;flex-wrap:wrap;margin-top:16px}.phase{border:1px solid #344155;border-radius:999px;padding:6px 12px;font-size:12.5px;color:#9fb0c5;background:#141b25;display:flex;gap:7px;align-items:center}
.phase.done{color:#8fe6c6;border-color:#2c5a4c;background:#132520}.phase.active{color:#fff;border-color:#4a8be0;background:#17283d;box-shadow:0 0 0 3px #4a8be022}
.phase .pd{color:inherit;opacity:.75}.phase.done::before{content:"✓"}.phase.active::before{content:"●";color:#49a5ff;font-size:10px}
.note{font-size:12px;color:#8494a8;margin-top:14px}
.top{display:flex;justify-content:space-between;gap:20px;align-items:flex-start}.step{font-size:23px;margin:7px 0 3px;letter-spacing:-.035em}.activity{color:#b4c0d1;line-height:1.5;margin-top:8px;min-height:22px}.updated{font-size:12px;color:#8190a4;text-align:right;white-space:nowrap}
.location{display:flex;gap:10px;margin:18px 0 16px;flex-wrap:wrap}.tag{border:1px solid #344155;border-radius:9px;padding:7px 11px;font-size:13px;color:#cfdae8;background:#1b2532}
.progress-head{display:flex;justify-content:space-between;gap:12px;align-items:baseline;margin-bottom:9px}.metric{font-size:14px;font-weight:600}.scope{font-size:12px;color:#91a2b8;margin-left:6px;font-weight:400}.amount{font-variant-numeric:tabular-nums;color:#b9c7d9;font-size:13px}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:18px}.stat{background:#121923;border:1px solid #222e3d;border-radius:12px;padding:13px}.label{font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:#8494a8}.value{font-size:19px;font-weight:620;margin-top:6px;font-variant-numeric:tabular-nums}.hint{font-size:12px;color:#8595a9;margin-top:3px}
.quality table{width:100%;border-collapse:collapse;margin-top:12px;font-size:13px;font-variant-numeric:tabular-nums}.quality th{font-weight:500;color:#8494a8;text-align:right;padding:6px 8px;border-bottom:1px solid #263244;font-size:11px;text-transform:uppercase;letter-spacing:.06em}.quality td{text-align:right;padding:6px 8px;border-bottom:1px solid #1f2936;color:#cfdae8}.quality th:first-child,.quality td:first-child{text-align:left}.quality td.warn{color:#ffb86b;font-weight:600}
.health table{width:100%;border-collapse:collapse;margin-top:12px;font-size:13px;font-variant-numeric:tabular-nums}.health th{font-weight:500;color:#8494a8;text-align:right;padding:6px 8px;border-bottom:1px solid #263244;font-size:11px;text-transform:uppercase;letter-spacing:.06em}.health td{text-align:right;padding:6px 8px;border-bottom:1px solid #1f2936;color:#cfdae8}.health th:first-child,.health td:first-child{text-align:left}.health tr.issue td{color:#ffb86b}.health tr.issue td:first-child::before{content:"⚠ "}
.health-head{display:flex;justify-content:space-between;align-items:baseline;gap:12px}.badge{font-size:12px;border-radius:99px;padding:4px 10px;border:1px solid #2c5a4c;color:#8fe6c6;background:#132520}.badge.warn{border-color:#6b4b22;color:#ffb86b;background:#2a1f12}
.recent{list-style:none;margin:14px 0 0;padding:0;font-size:12.5px;color:#b4c0d1}.recent li{padding:7px 0;border-top:1px solid #1f2936;line-height:1.45}.recent .when{color:#7f8fa4;margin-right:8px;font-variant-numeric:tabular-nums}.recent .what{color:#ffb86b;margin-right:6px}
footer{font-size:12px;color:#6f7f93;text-align:center;margin-top:16px}
@media(max-width:620px){main{padding-top:22px}.card{padding:17px}.top{display:block}.updated{text-align:left;margin-top:8px}.stats{grid-template-columns:1fr 1fr}.row-pct{font-size:19px}.quality{overflow-x:auto}}
</style></head><body><main>
<header><div class="brand"><div class="mark">S</div><h1>StoryAI Progress</h1></div><div class="status"><span id="dot" class="dot"></span><span id="status">Connecting…</span></div></header>

<section class="card" id="overallCard">
<div class="eyebrow">Overall</div>
<div class="row" id="seriesRow"><div class="row-head"><span class="row-label" id="seriesLabel">Series</span><span class="row-pct" id="seriesPct">—</span></div><div class="track"><div class="bar series" id="seriesBar"></div></div><div class="row-sub" id="seriesSub">Waiting for an estimate</div></div>
<div class="row" id="bookRow" hidden><div class="row-head"><span class="row-label" id="bookLabel">Book</span><span class="row-pct" id="bookPct">—</span></div><div class="track"><div class="bar" id="bookBar"></div></div><div class="row-sub" id="bookSub"></div><div class="phases" id="phases"></div></div>
<div class="row" id="itemRow" hidden><div class="row-head"><span class="row-label" id="itemLabel">Now</span><span class="row-pct" id="itemPct">—</span></div><div class="track thin"><div class="bar item" id="itemBar"></div></div><div class="row-sub" id="itemSub"></div></div>
<div class="note" id="estimateNote" hidden>Estimates use starting guesses until the first chapter is written; after that they follow your machine's measured speed.</div>
</section>

<section class="card">
<div class="top"><div><div class="eyebrow">Current step</div><div class="step" id="step">Waiting for progress…</div><div class="activity" id="activity">The dashboard will update as the run advances.</div></div><div class="updated" id="updated">—</div></div>
<div class="location"><div class="tag" id="book">Book —</div><div class="tag" id="chapter">Chapter —</div></div>
<div id="stepProgress"><div class="progress-head"><div><span class="metric" id="metric">Step progress</span><span class="scope" id="scope"></span></div><div class="amount" id="amount">—</div></div>
<div class="track thin" id="track"><div class="bar indeterminate" id="bar"></div></div></div>
<div class="stats">
<div class="stat"><div class="label">Step ETA</div><div class="value" id="eta">—</div><div class="hint" id="etaScope">Waiting for estimate</div></div>
<div class="stat"><div class="label">Rate</div><div class="value" id="rate">—</div><div class="hint" id="rateScope">Current work rate</div></div>
<div class="stat"><div class="label">Elapsed</div><div class="value" id="elapsed">—</div><div class="hint">Since this run began</div></div>
<div class="stat"><div class="label">Writing</div><div class="value" id="writeSpeed">—</div><div class="hint" id="writeHint">per chapter</div></div>
<div class="stat"><div class="label">Audio</div><div class="value" id="audioSpeed">—</div><div class="hint" id="audioHint">per chapter</div></div>
<div class="stat"><div class="label">Chapters</div><div class="value" id="chapterCount">—</div><div class="hint" id="chapterHint">written / voiced (this book)</div></div>
</div>
</section>

<section class="card quality" id="qualityCard" hidden><div class="eyebrow">Chapter quality</div><table><thead><tr><th>Chapter</th><th>Words</th><th>Dialogue</th><th>Filter /1k</th><th>Like a /1k</th><th>Banned</th><th>Thought runs</th><th>Revisions</th><th>Speaker guesses</th></tr></thead><tbody id="quality"></tbody></table><div class="hint" style="margin-top:10px">Orange = over its limit (dialogue: under target). Speaker guesses are listed in progress.log.</div></section>
<section class="card health" id="healthCard" hidden><div class="health-head"><div class="eyebrow">Run health</div><span class="badge" id="healthBadge">No issues</span></div>
<table><thead id="healthHead"></thead><tbody id="health"></tbody></table>
<ul class="recent" id="recent"></ul>
<div class="hint" style="margin-top:10px">⚠ = a step was skipped or worked around so the run could keep going. Each finished book gets a report.md next to its MP3s; details are in output/progress.log.</div></section>
<footer>Read-only local monitor · refreshes every second</footer></main>
<script>
const $=id=>document.getElementById(id), number=n=>new Intl.NumberFormat().format(n);
function dur(seconds){if(seconds==null)return '—';let s=Math.max(0,Math.floor(seconds)),d=Math.floor(s/86400),h=Math.floor(s%86400/3600),m=Math.floor(s%3600/60),r=s%60;return d?`${d}d ${String(h).padStart(2,'0')}h`:h?`${h}h ${String(m).padStart(2,'0')}m`:m?`${m}m ${String(r).padStart(2,'0')}s`:`${r}s`}
function clock(iso){if(!iso)return '';const t=new Date(iso),now=new Date(),same=t.toDateString()===now.toDateString();return t.toLocaleString([],same?{hour:'numeric',minute:'2-digit'}:{weekday:'short',hour:'numeric',minute:'2-digit'})}
function setRow(prefix,part,age){const row=$(prefix+'Row');if(!part){if(prefix!=='series')row.hidden=true;return}row.hidden=false;$(prefix+'Label').textContent=part.label||'';$(prefix+'Pct').textContent=`${Math.round(part.percent)}%`;$(prefix+'Bar').style.width=`${Math.min(100,part.percent)}%`;
const left=part.eta_seconds==null?null:Math.max(0,part.eta_seconds-age);$(prefix+'Sub').textContent=part.eta==='done'?'Done':left==null?'':`About ${dur(left)} left`+(part.finish_at?` · done around ${clock(part.finish_at)}`:'')+(part.estimated?' · chapter count still estimated':'')}
function drawOverall(o,age){if(!o)return;setRow('series',o.series,age);setRow('book',o.book,age);setRow('item',o.item,age);
const ph=$('phases');ph.textContent='';for(const p of o.phases||[]){const el=document.createElement('span');el.className='phase '+p.state;el.append(p.name);if(p.detail){const d=document.createElement('span');d.className='pd';d.textContent=p.detail;el.append(d)}ph.append(el)}
const sp=o.speeds||{};$('writeSpeed').textContent=sp.write_minutes_per_chapter!=null?`${sp.write_minutes_per_chapter} min`:'—';$('writeHint').textContent=sp.write_measured?'per chapter (measured)':'per chapter (starting guess)';
$('audioSpeed').textContent=sp.audio_minutes_per_chapter!=null?`${sp.audio_minutes_per_chapter} min`:'off';$('audioHint').textContent=sp.audio_minutes_per_chapter==null?'not in this run':sp.audio_measured?'per chapter (measured)':'per chapter (starting guess)';
$('estimateNote').hidden=!!o.measured;
const w=(o.phases||[]).find(p=>p.name==='Write'),a=(o.phases||[]).find(p=>p.name==='Audio');$('chapterCount').textContent=w?(w.detail.split(' ')[0]+(a?' · '+a.detail.split(' ')[0]:'')):'—'}
function draw(p){const age=p.updated?Math.max(0,(Date.now()-Date.parse(p.updated))/1000):0;
$('step').textContent=p.step_label||'Waiting';$('activity').textContent=p.activity||'No detailed activity right now.';$('book').textContent=p.book?`Book ${p.book} of ${p.books||'—'}`:'Book —';$('chapter').textContent=p.chapter?`Chapter ${p.chapter} of ${p.chapters||'—'}`:'Chapter —';
$('updated').textContent=p.updated?`Updated ${new Date(p.updated).toLocaleTimeString()}`:'—';$('metric').textContent=p.metric_label||'Step progress';$('scope').textContent=p.metric_scope?`· ${p.metric_scope}`:'';
const bar=$('bar'),track=$('track');if(p.percent!=null){bar.classList.remove('indeterminate');bar.style.width=`${p.percent}%`;track.setAttribute('aria-valuenow',String(Math.round(p.percent)));$('amount').textContent=`${number(p.current)} / ${number(p.total)} · ${Math.round(p.percent)}%`}else{bar.classList.add('indeterminate');bar.style.width='';track.removeAttribute('aria-valuenow');$('amount').textContent='Step in progress'}
const item=(p.overall||{}).item;if(p.eta_seconds==null&&item&&item.eta_seconds!=null){$('eta').textContent=dur(Math.max(0,item.eta_seconds-age));$('etaScope').textContent=item.label.toLowerCase()}else{$('eta').textContent=dur(p.eta_seconds==null?null:Math.max(0,p.eta_seconds-age));$('etaScope').textContent=p.eta_scope||'—'}$('rate').textContent=p.rate||'—';$('rateScope').textContent=p.metric_scope||'Current work rate';$('elapsed').textContent=dur(p.elapsed_seconds==null?null:p.elapsed_seconds+age);
drawOverall(p.overall,age);drawQuality(p.quality||[]);const done=!!p.finished;$('dot').className='dot '+(done?'done':'on');$('status').textContent=done?'Complete':'Running'}
function cell(text,warn){const td=document.createElement('td');td.textContent=text;if(warn)td.className='warn';return td}
function drawQuality(rows){const card=$('qualityCard'),body=$('quality');card.hidden=!rows.length;body.textContent='';for(const r of rows){const tr=document.createElement('tr');tr.append(cell(`Book ${r.book} · ch ${r.chapter}`),cell(number(r.words)),cell(`${r.dialogue}%`,r.dialogue<r.dialogue_target),cell(r.filter_per_1k,r.filter_max!=null&&r.filter_per_1k>r.filter_max),cell(r.simile_per_1k,r.simile_max!=null&&r.simile_per_1k>r.simile_max),cell(r.avoid_hits,r.avoid_hits>0),cell(r.thought_runs,r.thought_runs>0),cell(r.revisions),cell(r.fallbacks));body.append(tr)}}
async function poll(){try{const r=await fetch('/api/progress',{cache:'no-store'});if(!r.ok)throw new Error('server');draw(await r.json())}catch(e){$('dot').className='dot';$('status').textContent='Reconnecting…'}}
function drawHealth(h){const card=$('healthCard');if(!h||!h.rows||!h.rows.length){card.hidden=true;return}card.hidden=false;
const badge=$('healthBadge');badge.className='badge'+(h.issues?' warn':'');badge.textContent=h.issues?`${h.issues} issue${h.issues===1?'':'s'}`:'No issues';
const books=h.books||[],head=$('healthHead'),body=$('health');head.textContent='';body.textContent='';const hr=document.createElement('tr');const th=t=>{const e=document.createElement('th');e.textContent=t;return e};hr.append(th('Event'));for(const b of books)hr.append(th(`Book ${b}`));hr.append(th('Total'));head.append(hr);
for(const r of h.rows){const tr=document.createElement('tr');if(r.kind==='issue')tr.className='issue';tr.append(cell(r.label));for(const b of books)tr.append(cell(r.books[String(b)]||''));tr.append(cell(r.total));body.append(tr)}
const list=$('recent');list.textContent='';for(const e of h.recent||[]){const li=document.createElement('li'),w=document.createElement('span'),k=document.createElement('span');w.className='when';w.textContent=clock(e.time);k.className='what';k.textContent=e.label+':';li.append(w,k,e.text);list.append(li)}}
async function pollHealth(){try{const r=await fetch('/api/health',{cache:'no-store'});if(r.ok)drawHealth(await r.json())}catch(e){}}
poll();setInterval(poll,1000);pollHealth();setInterval(pollHealth,5000);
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
        self._provider: Optional[Callable[[], Dict[str, Any]]] = None
        self._health: Optional[Callable[[], Dict[str, Any]]] = None

    def set_provider(self, provider: Callable[[], Dict[str, Any]]) -> None:
        """Build each served snapshot fresh from *provider* (the progress
        reporter), so bars and ETAs move between pipeline events. The last
        pushed snapshot is served if the provider fails."""
        self._provider = provider

    def set_health_provider(self, provider: Callable[[], Dict[str, Any]]) -> None:
        """Serve ``/api/health`` from *provider* (see :func:`storyai.report.run_health`)."""
        self._health = provider

    def _health_snapshot(self) -> Dict[str, Any]:
        if self._health is None:
            return {"rows": [], "recent": [], "issues": 0, "books": []}
        try:
            return dict(self._health())
        except Exception:  # a display helper must never stop a run
            return {"rows": [], "recent": [], "issues": 0, "books": []}

    def _current(self) -> Dict[str, Any]:
        if self._provider is not None:
            try:
                return dict(self._provider())
            except Exception:  # read while the run updates it: use the last one
                pass
        with self._lock:
            return dict(self._snapshot)

    def update(self, snapshot: Dict[str, Any]) -> None:
        with self._lock:
            self._snapshot = dict(snapshot)

    def start(self) -> str:
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/progress":
                    body = json.dumps(dashboard._current()).encode("utf-8")
                    content_type = "application/json; charset=utf-8"
                elif self.path == "/api/health":
                    body = json.dumps(dashboard._health_snapshot()).encode("utf-8")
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
