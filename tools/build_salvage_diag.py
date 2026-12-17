"""Build a separate instrumented copy of SpaceSalvage-lite (airmouse main 29d2a6a)."""
from pathlib import Path
import io, subprocess, zipfile, sys

root = Path(__file__).resolve().parents[1]
import os
out = Path(os.environ.get("SALVAGE_OUT", root / "dist/diagnostic/SpaceSalvage"))
out.mkdir(parents=True, exist_ok=True)
raw = Path(sys.argv[1]).read_bytes() if len(sys.argv)>1 else subprocess.check_output(
    ["git","show","29d2a6a:SpaceSalvage-lite.zip"], cwd=root)
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    for name in ("index.html","game.js","sky.js","style.css","bridge.py","README.md",
                 "assets/orbit.png","assets/salvage.png","assets/tug.png"):
        path = out/name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(z.read("SpaceSalvage/"+name))

def patch(name, pairs):
    path = out/name
    s = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if s.count(old)!=1:
            raise ValueError(old)
        s = s.replace(old,new)
    path.write_text(s,encoding="utf-8",newline="\n")

patch("bridge.py",[
 ("LABELS = {", "LABELS = {'index_double_click',"),
 ("    def do_GET(self):", """    def do_POST(self):
        origin = '127.0.0.1:%d' % self.server.server_port
        if (self.path != '/record' or self.headers.get('Host') != origin or
            self.headers.get('Origin') != 'http://'+origin or not getattr(self.server,'record',None)):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get('Content-Length','0'))
            if not 0 < size <= 2048:
                raise ValueError()
            row = json.loads(self.rfile.read(size))
            if not isinstance(row,dict) or not isinstance(row.get('unix_ms'),int):
                raise ValueError()
            row['arrival_ms'] = time.time_ns()//1000000
            with self.server.output_lock, self.server.record.open('a',encoding='utf8') as fp:
                print(json.dumps(row,ensure_ascii=False),file=fp)
        except (ValueError,OSError):
            self.send_error(400)
            return
        self.send_response(204)
        self.end_headers()

    def do_GET(self):"""),
 ("    p.add_argument('--open'", "    p.add_argument('--record',type=Path)\n    p.add_argument('--open'"),
 ("        address = 'http", "        srv.record=args.record\n        srv.output_lock=threading.Lock()\n        address = 'http")])
patch("game.js", [
 ("function activate(){", """function record(event,detail={}){
  if(location.protocol!=='http:')return;
  const row={event,unix_ms:Date.now(),seq:++eventSeq,mode:link.mode,x:Math.round(aim.x),y:Math.round(aim.y),score,...detail};
  if(!navigator.sendBeacon('/record',JSON.stringify(row)))console.warn('event queue full');
}
let eventSeq=0;
function activate(){
  record('ready');
  window.addEventListener('keydown', e=>{
    const label={Digit1:'index_click',Digit2:'index_double_click',Digit3:'middle_click',Digit4:'pinch',Digit5:'clutch_thumb_ring'}[e.code];
    if(label&&!e.repeat&&!e.ctrlKey&&!e.altKey&&!e.metaKey)record('mark',{label});
  });
  window.addEventListener('pointerdown',e=>record('down',{button:e.button,field:e.target===field,frozen:frozen(),modal:!!modal,complete}),true);
  window.addEventListener('pointerup',e=>record('up',{button:e.button}),true);
  window.addEventListener('blur',()=>record('blur'));"""),
 ("const o=target();down=", "const o=target();record('aim',{object:o?.kind??'empty'});down="),
 ("if(dist(start,aim)>55||frozen()||complete)return;", "if(dist(start,aim)>55||frozen()||complete){record('ignored',{distance:dist(start,aim),frozen:frozen(),complete});return;}"),
 ("function scan(o){", "function scan(o){record('scan',{object:o?.kind??'empty'});"),
 ("pulse(screen(o),gold,150", "record('unlock',{object:o.kind});pulse(screen(o),gold,150"),
 ("thermal=!thermal;", "thermal=!thermal;record('thermal',{thermal});"),
 ("held=o;combo=null;", "held=o;record('grab');combo=null;"),
 ("const o=held;held=null;", "const o=held;record('release',{accept,inside:dist(aim,dock)<142});held=null;"),
 ("score++;skills.add", "score++;record('recycled');skills.add"),
 ("lastWheel=ct;", "lastWheel=ct;record('zoom',{zoom:cam.z});"),
 ("index_click:'食指',","index_click:'食指',index_double_click:'双击',")])
