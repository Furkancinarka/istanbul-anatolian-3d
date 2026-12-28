"""Tiny local server for the viewer. Only reachable from this computer."""
import http.server,os,subprocess,sys,tempfile,threading,webbrowser,functools
PORT=int(os.environ.get('PORT',8917)); ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'app')
class H(http.server.SimpleHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    extensions_map={**http.server.SimpleHTTPRequestHandler.extensions_map,'.js':'text/javascript','.webp':'image/webp','.gz':'application/octet-stream','.json':'application/json'}
    def end_headers(s): s.send_header('Cache-Control','no-cache'); super().end_headers()
    def log_message(s,*a): pass
def show(u):
    # Laptops with two GPUs give browsers the slow one by default. A separate Edge/Chrome window can ask for the fast one.
    for root in ('ProgramFiles(x86)','ProgramFiles','LOCALAPPDATA'):
        for exe in (r'Microsoft\Edge\Application\msedge.exe',r'Google\Chrome\Application\chrome.exe'):
            p=os.path.join(os.environ.get(root,''),exe)
            if os.path.isfile(p):
                subprocess.Popen([p,f'--app={u}','--force_high_performance_gpu','--start-maximized','--no-first-run',f'--user-data-dir={os.path.join(tempfile.gettempdir(),"istanbul-3d-window")}']); return
    webbrowser.open(u)
class S(http.server.ThreadingHTTPServer): request_queue_size=128; daemon_threads=True
if __name__=='__main__':
    u=f'http://localhost:{PORT}/'
    try: srv=S(('127.0.0.1',PORT),functools.partial(H,directory=ROOT))
    except OSError: print('Already running at',u); show(u); sys.exit()
    print('Istanbul Anatolian side 3D is running at',u,'\nKeep this window open while you explore. Close it to stop.')
    if '--no-open' not in sys.argv: threading.Timer(.6,show,[u]).start()
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
