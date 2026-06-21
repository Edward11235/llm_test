#!/usr/bin/env python3
"""Training dashboard at http://localhost:8899 — loss curve, progress, ETA."""
import os, sys, json, time, http.server, threading, re

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>LeetCode LLM Training</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#0d1117;color:#c9d1d9;font-family:monospace;padding:20px}
h1{color:#58a6ff;margin-bottom:10px;font-size:20px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin-top:15px}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:15px}
.card h2{font-size:14px;color:#8b949e;margin-bottom:8px;text-transform:uppercase}
.metric{font-size:36px;font-weight:bold;color:#58a6ff}
.metric.green{color:#3fb950}.metric.yellow{color:#d2991d}
canvas{width:100%;height:280px}
#bar{width:100%;height:20px;background:#21262d;border-radius:10px;overflow:hidden;margin:10px 0}
#fill{height:100%;background:linear-gradient(90deg,#238636,#3fb950);border-radius:10px;transition:width 0.5s;width:0}
.info{font-size:12px;color:#8b949e;margin-top:5px}
.log{background:#0d1117;border:1px solid #30363d;border-radius:5px;padding:10px;margin-top:15px;max-height:200px;overflow-y:auto;font-size:12px}
.log .line{padding:2px 0;border-bottom:1px solid #161b22}
</style></head><body>
<h1>LeetCode LLM Training Monitor</h1>
<div id="bar"><div id="fill"></div></div>
<div class="info" id="step-info">Loading...</div>
<div class="grid">
<div class="card"><h2>Loss</h2><div class="metric yellow" id="loss-val">--</div><canvas id="loss-chart"></canvas></div>
<div class="card">
<h2>Throughput</h2><div class="metric green" id="tok-val">--</div><div class="info">tokens/sec</div>
<div style="margin-top:15px"><h2>Learning Rate</h2><div class="metric" id="lr-val" style="font-size:24px">--</div></div>
<div style="margin-top:15px"><h2>Elapsed</h2><div class="metric" id="time-val" style="font-size:24px">--</div></div>
</div></div>
<div class="log" id="log-box"><div class="line">Waiting...</div></div>
<div class="card" style="margin-top:15px"><h2>Generated Code (correct samples)</h2>
<div class="log" id="code-box" style="max-height:400px"><div class="line">No samples yet...</div></div></div>
<script>
var lossHistory=[],maxPoints=200;
function drawChart(){
 var c=document.getElementById('loss-chart'),ctx=c.getContext('2d');
 var W=c.width=c.offsetWidth*2,H=c.height=c.offsetHeight*2;
 ctx.fillStyle='#161b22';ctx.fillRect(0,0,W,H);
 if(lossHistory.length<2)return;
 var pad=50,pw=W-pad*2,ph=H-pad*2;
 var xs=lossHistory.map(function(_,i){return pad+i/(lossHistory.length-1)*pw});
 var maxL=Math.max.apply(null,lossHistory.concat([1]));
 var minL=Math.min.apply(null,lossHistory.concat([0]));
 var range=maxL-minL||1;
 var ys=lossHistory.map(function(v){return pad+(1-(v-minL)/range)*ph});
 ctx.strokeStyle='#21262d';ctx.lineWidth=1;
 for(var i=0;i<=4;i++){var y=pad+i*ph/4;ctx.beginPath();ctx.moveTo(pad,y);ctx.lineTo(W-pad,y);ctx.stroke();ctx.fillStyle='#8b949e';ctx.font='10px monospace';ctx.fillText((maxL-i*range/4).toFixed(2),2,y+4)}
 ctx.strokeStyle='#d2991d';ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(xs[0],ys[0]);
 for(var i=1;i<xs.length;i++)ctx.lineTo(xs[i],ys[i]);ctx.stroke();
 var grad=ctx.createLinearGradient(0,pad,0,H-pad);
 grad.addColorStop(0,'rgba(210,153,29,0.3)');grad.addColorStop(1,'rgba(210,153,29,0)');
 ctx.fillStyle=grad;ctx.lineTo(xs[xs.length-1],H-pad);ctx.lineTo(xs[0],H-pad);ctx.fill()
}
function fmtTime(s){var h=Math.floor(s/3600),m=Math.floor((s%3600)/60),ss=Math.floor(s%60);if(h)return h+'h '+m+'m '+ss+'s';if(m)return m+'m '+ss+'s';return ss+'s'}
function parseTime(str){var m=str.match(/\((.+)\)/);return m?m[1]:str}
async function refresh(){
 try{
  var r=await fetch('/api/progress'),d=await r.json();
  document.getElementById('fill').style.width=d.progress+'%';
  document.getElementById('loss-val').textContent=d.loss.toFixed(4);
  document.getElementById('tok-val').textContent=Math.round(d.tok_per_sec).toLocaleString();
  document.getElementById('lr-val').textContent=d.lr;
  document.getElementById('time-val').textContent=parseTime(d.elapsed);
  document.getElementById('step-info').textContent='Step '+d.step+'/'+d.total_steps+' ('+d.progress+'%) - ETA: '+parseTime(d.eta);
  if(d.loss>0){lossHistory.push(d.loss);if(lossHistory.length>maxPoints)lossHistory.shift();drawChart()}
  if(d.last_msg){var log=document.getElementById('log-box');log.innerHTML=d.log_lines.map(function(l){return '<div class=line>'+l+'</div>'}).join('');log.scrollTop=log.scrollHeight}
  // Load code samples
  try{
   var sr=await fetch('/api/samples'),sd=await sr.json();
   var box=document.getElementById('code-box');
   box.innerHTML=sd.map(function(s){
    return '<div class=line><b style=color:#3fb950>'+s.problem+'</b> <span style=color:#8b949e>r='+s.reward+'</span><br><pre style=color:#c9d1d9;margin:4px 0;white-space:pre-wrap;font-size:11px>'+s.body+'</pre></div>';
   }).join('');
   if(sd.length)box.scrollTop=box.scrollHeight;
  }catch(e){}
 }catch(e){console.error(e)}
}
setInterval(refresh,2000);refresh();
</script></body></html>"""

class Handler(http.server.BaseHTTPRequestHandler):
    rundir = progress_path = None
    log_lines = []
    def log_message(self,f,*a):pass
    def do_GET(self):
        if self.path in ('/','/index.html'):self._html()
        elif self.path=='/api/progress':self._json()
        elif self.path=='/api/samples':self._samples()
        else:self.send_error(404)
    def _html(self):
        self.send_response(200);self.send_header('Content-Type','text/html');self.end_headers()
        self.wfile.write(DASHBOARD_HTML.encode())
    def _json(self):
        d={'progress':0,'step':0,'total_steps':'?','loss':0,'lr':'?','tok_per_sec':0,'elapsed':'0s','eta':'?','last_msg':'','log_lines':[]}
        if self.progress_path and os.path.exists(self.progress_path):
            try:
                with open(self.progress_path) as f:content=f.read()
                for line in content.strip().split('\n'):
                    if ':' in line:
                        k,_,v=line.partition(':');k,v=k.strip(),v.strip()
                        if k=='progress':d['progress']=float(v.replace('%',''))
                        elif k in('elapsed','eta'):d[k]=v
                    elif 'Step' in line:
                        d['last_msg']=line
                        lm=re.search(r'loss=([\d.]+)',line)
                        lrm=re.search(r'lr=([\de.+-]+)',line)
                        tm=re.search(r'([\d.]+)\s*tok/s',line)
                        sm=re.search(r'Step\s+(\d+)/(\d+)',line)
                        if lm:d['loss']=float(lm.group(1))
                        if lrm:d['lr']=lrm.group(1)
                        if tm:d['tok_per_sec']=float(tm.group(1))
                        if sm:d['step'],d['total_steps']=int(sm.group(1)),sm.group(2)
                if d['last_msg']:
                    self.log_lines.append(d['last_msg'])
                    if len(self.log_lines)>20:self.log_lines=self.log_lines[-20:]
                d['log_lines']=self.log_lines
            except:pass
        self.send_response(200);self.send_header('Content-Type','application/json')
        self.send_header('Access-Control-Allow-Origin','*');self.end_headers()
        self.wfile.write(json.dumps(d).encode())
    def _samples(self):
        """Serve generated code samples from samples.json."""
        samples_path = os.path.join(self.rundir, 'samples.json') if self.rundir else None
        data = []
        if samples_path and os.path.exists(samples_path):
            try:
                with open(samples_path) as f:
                    data = json.load(f)
            except: pass
        self.send_response(200);self.send_header('Content-Type','application/json')
        self.send_header('Access-Control-Allow-Origin','*');self.end_headers()
        self.wfile.write(json.dumps(data).encode())

def start(rundir,port=8899):
    pp=os.path.join(rundir,'progress.txt')
    Handler.rundir=rundir;Handler.progress_path=pp
    os.makedirs(rundir,exist_ok=True)
    if not os.path.exists(pp):
        with open(pp,'w') as f:f.write("progress: 0.0%\nelapsed: 0s\neta: ?\n")
    srv=http.server.HTTPServer(('0.0.0.0',port),Handler)
    t=threading.Thread(target=srv.serve_forever,daemon=True);t.start()
    print(f"  Dashboard: http://localhost:{port}");return srv

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--port',type=int,default=8899)
    p.add_argument('--rundir',default=os.path.join(SCRIPT_DIR,'runs','v3_clean'))
    a=p.parse_args()
    srv=start(a.rundir,a.port)
    print("  Ctrl+C to stop\n")
    try:
        while True:time.sleep(1)
    except KeyboardInterrupt:
        print("\n  Done");srv.shutdown()
