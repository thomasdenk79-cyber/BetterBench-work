#!/usr/bin/env python3
"""Minimal CDP client (no third-party websocket) for Edge headless screenshots/metrics."""
import base64, json, os, socket, struct, subprocess, sys, tempfile, time, urllib.request

class WS:
    def __init__(self, url):
        u = url.split('://',1)[1]
        hostport, path = u.split('/',1)
        host, port = hostport.split(':')
        self.s = socket.create_connection((host, int(port)), timeout=15)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (f"GET /{path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\n"
               f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
        self.s.sendall(req.encode())
        buf=b''
        while b'\r\n\r\n' not in buf:
            buf += self.s.recv(4096)
        if b' 101 ' not in buf.split(b'\r\n')[0]:
            raise RuntimeError('handshake failed '+repr(buf[:100]))
        self.buf = buf.split(b'\r\n\r\n',1)[1]
    def send(self, obj):
        data = json.dumps(obj).encode()
        hdr = bytearray([0x81])
        n=len(data)
        if n<126: hdr.append(0x80|n)
        elif n<65536: hdr.append(0x80|126); hdr+=struct.pack('>H',n)
        else: hdr.append(0x80|127); hdr+=struct.pack('>Q',n)
        mask=os.urandom(4); hdr+=mask
        masked=bytes(b ^ mask[i%4] for i,b in enumerate(data))
        self.s.sendall(bytes(hdr)+masked)
    def _readn(self,n):
        while len(self.buf)<n:
            chunk=self.s.recv(65536)
            if not chunk: raise EOFError
            self.buf+=chunk
        out,self.buf=self.buf[:n],self.buf[n:]
        return out
    def recv(self):
        while True:
            h=self._readn(2)
            op=h[0]&0x0f; ln=h[1]&0x7f
            if ln==126: ln=struct.unpack('>H',self._readn(2))[0]
            elif ln==127: ln=struct.unpack('>Q',self._readn(8))[0]
            masked=h[1]&0x80
            mask=self._readn(4) if masked else b''
            data=self._readn(ln)
            if masked: data=bytes(b ^ mask[i%4] for i,b in enumerate(data))
            if op==1: return json.loads(data.decode())
            if op==9:  # ping -> pong
                self.s.sendall(b'\x8a\x80'+os.urandom(4)); continue
            if op==8: raise EOFError
    def call(self, mid, method, params=None):
        self.send({'id':mid,'method':method,'params':params or {}})
        while True:
            msg=self.recv()
            if msg.get('id')==mid:
                if 'error' in msg: raise RuntimeError(msg['error'])
                return msg.get('result',{})

def start(url, width, height, port=9333):
    profile = tempfile.mkdtemp(prefix='bb-edge-')
    proc = subprocess.Popen(['microsoft-edge-stable','--headless=new','--disable-gpu',
        '--no-sandbox','--hide-scrollbars','--no-first-run','--no-default-browser-check',
        f'--remote-debugging-port={port}', f'--user-data-dir={profile}',
        f'--window-size={width},{height}', url],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ws_url=None
    for _ in range(80):
        try:
            tabs=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json', timeout=1))
            for t in tabs:
                if t.get('type')=='page':
                    ws_url=t['webSocketDebuggerUrl']; break
            if ws_url: break
        except Exception:
            time.sleep(0.15)
    if not ws_url:
        proc.kill(); raise RuntimeError('devtools not ready')
    return proc, WS(ws_url)

def main():
    url, out = sys.argv[1], sys.argv[2]
    w, h = int(sys.argv[3]), int(sys.argv[4])
    wait = float(sys.argv[5]) if len(sys.argv)>5 else 1.0
    port = int(sys.argv[6]) if len(sys.argv)>6 else 9333
    proc, ws = start(url, w, h, port)
    try:
        ws.call(1, 'Page.enable')
        time.sleep(wait)
        ws.call(2, 'Emulation.setDeviceMetricsOverride',
                {'width': w, 'height': h, 'deviceScaleFactor': 1, 'mobile': False})
        time.sleep(0.4)
        shot = ws.call(3, 'Page.captureScreenshot', {'format': 'png', 'captureBeyondViewport': False})
        open(out,'wb').write(base64.b64decode(shot['data']))
        print('wrote', out)
    finally:
        try: proc.terminate(); proc.wait(timeout=3)
        except Exception: proc.kill()

if __name__=='__main__': main()
