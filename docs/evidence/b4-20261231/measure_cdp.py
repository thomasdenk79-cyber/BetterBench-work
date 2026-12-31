#!/usr/bin/env python3
"""CDP layout + network/console evidence for a local HTML report (file://)."""
import argparse, json, os, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cdp_shot import WS  # minimal websocket client

METRICS_JS = r"""
(() => {
  const se = document.documentElement;
  const tables = [...document.querySelectorAll('.tscroll')].map(el => ({
    cw: el.clientWidth, sw: el.scrollWidth, ov: el.scrollWidth - el.clientWidth,
    cap: ((el.querySelector('caption') || (el.closest('section') || {}).querySelector
            ?.('.table-caption') || {}).textContent || '').trim()
  }));
  const svg = document.querySelector('svg.b4-chart');
  const tickEl = svg ? svg.querySelector('.tick') : null;
  const tickUserPx = tickEl ? parseFloat(getComputedStyle(tickEl).fontSize) : null;
  const chartScale = svg && svg.viewBox && svg.viewBox.baseVal.width
    ? svg.getBoundingClientRect().width / svg.viewBox.baseVal.width : null;
  const axisCap = document.querySelector('.axis-caption');
  const overviewTable = document.querySelector('.b4-overview-table .tscroll');
  const overviewCap = document.querySelector('.b4-overview-table .table-caption');
  const thead = document.querySelector('.b4-overview-table thead');
  const top = sel => { const e = document.querySelector(sel);
    return e ? Math.round(e.getBoundingClientRect().top + window.scrollY) : null; };
  const bottom = sel => { const e = document.querySelector(sel);
    return e ? Math.round(e.getBoundingClientRect().bottom + window.scrollY) : null; };
  const fs = sel => { const e = document.querySelector(sel);
    return e ? parseFloat(getComputedStyle(e).fontSize) : null; };
  const ext = [...document.querySelectorAll('*')].filter(e => {
    const s = (e.getAttribute('src') || '') + ' ' + (e.getAttribute('href') || '');
    return /https?:\/\//.test(s);
  }).length;
  const html = document.documentElement.innerHTML;
  const httpLiteral = [...html.matchAll(/https?:\/\/[^\s"'<>]*/g)].map(m => m[0]);
  const texts = (document.body.innerText || '');
  const sizeMatch = texts.match(/Dateigröße:\s*([\d.,]+\s*B)/);
  return JSON.stringify({
    vw: window.innerWidth, page_overflow: se.scrollWidth - window.innerWidth,
    body_scrollWidth: document.body.scrollWidth,
    max_table_overflow: Math.max(0, ...tables.map(t => t.ov)),
    tables_over: tables.filter(t => t.ov > 0).map(t => ({ov: t.ov, cw: t.cw, sw: t.sw, cap: t.cap.slice(0, 60)})),
    first_tile_top: top('.tile'), b4_overview_top: top('.b4-overview'),
    b4_kpis_top: top('.b4-kpis'), first_chart_top: top('.b4-chart-card'),
    first_chart_bottom: bottom('.b4-chart-card'),
    h1: (document.querySelector('h1') || {}).textContent || '',
    has_english_throughput_finding: texts.includes('Total throughput peaked'),
    has_decision_context: !!document.querySelector('.decision-context'),
    has_conclusion: !!document.querySelector('.b4-conclusion') || texts.includes('Fazit:'),
    has_pflichtfeld_reasons: texts.includes('keine verifizierte Server-Telemetrie') && texts.includes('keine Server-KV-/Expert-Volumina'),
    effective_tick_px: (tickUserPx !== null && chartScale) ? +(tickUserPx * chartScale).toFixed(2) : null,
    chart_scale: chartScale ? +chartScale.toFixed(3) : null,
    axis_caption_px: axisCap ? parseFloat(getComputedStyle(axisCap).fontSize) : null,
    axis_caption_count: document.querySelectorAll('.axis-caption').length,
    overview_table: overviewTable ? {
      cw: overviewTable.clientWidth, sw: overviewTable.scrollWidth,
      ov: overviewTable.scrollWidth - overviewTable.clientWidth,
      caption_outside_scroll: !!overviewCap
    } : null,
    thead_css_top: thead ? getComputedStyle(thead.querySelector('th') || thead).top : null,
    overview_table_top: top('.b4-overview-table'),
    fonts: {body: fs('body'), td: fs('td'), th: fs('thead th'), tick: fs('.tick')},
    external_refs: ext, http_literal_findings: httpLiteral,
    gif_count: document.querySelectorAll('img.b4-gif').length,
    synthetic_badge: !!document.querySelector('.data-status.synth') || texts.includes('synthetisch / kein Hardwarelauf'),
    filesize_text: sizeMatch ? sizeMatch[1] : null,
    doc_height: se.scrollHeight,
    has_hardening_raw_dump: html.includes('## 1. Setup / machine block') || html.includes('<details class="hardening"><pre'),
    has_c1_cx_chart: !!document.querySelector('.b4-chart-card figcaption .t') && texts.includes('C1..CX'),
    has_pareto_legend: texts.includes('Punkt = Variante'),
  });
})()
"""


def launch(port):
    import subprocess, tempfile
    profile = tempfile.mkdtemp(prefix='bb-edge-')
    proc = subprocess.Popen([
        'microsoft-edge-stable', '--headless=new', '--disable-gpu', '--no-sandbox',
        '--hide-scrollbars', '--no-first-run', '--no-default-browser-check',
        f'--remote-debugging-port={port}', f'--user-data-dir={profile}',
        '--window-size=1600,1000', 'about:blank'],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ws_url = None
    for _ in range(80):
        try:
            tabs = json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json', timeout=1))
            for t in tabs:
                if t.get('type') == 'page':
                    ws_url = t['webSocketDebuggerUrl']; break
            if ws_url: break
        except Exception:
            time.sleep(0.15)
    if not ws_url:
        proc.kill(); raise RuntimeError('devtools not ready')
    return proc, WS(ws_url)


class Recorder:
    def __init__(self, ws):
        self.ws = ws
        self.events = []
        self.next_id = 1
    def call(self, method, params=None):
        mid = self.next_id; self.next_id += 1
        self.ws.send({'id': mid, 'method': method, 'params': params or {}})
        while True:
            msg = self.ws.recv()
            if msg.get('id') == mid:
                if 'error' in msg: raise RuntimeError(msg['error'])
                return msg.get('result', {})
            if 'method' in msg:
                self.events.append(msg)


def measure(target, width, height, port):
    proc, ws = launch(port)
    rec = Recorder(ws)
    try:
        rec.call('Page.enable')
        rec.call('Network.enable')
        rec.call('Runtime.enable')
        rec.call('Log.enable')
        rec.call('Emulation.setDeviceMetricsOverride',
                 {'width': width, 'height': height, 'deviceScaleFactor': 1, 'mobile': False})
        rec.call('Page.navigate', {'url': target})
        time.sleep(1.2)
        res = rec.call('Runtime.evaluate', {'expression': METRICS_JS, 'returnByValue': True})
        # pull any trailing events
        rec.call('Runtime.evaluate', {'expression': '1', 'returnByValue': True})
        data = json.loads(res['result']['value'])
        requests = []
        console_errors = []
        exceptions = []
        for ev in rec.events:
            m = ev.get('method')
            p = ev.get('params') or {}
            if m == 'Network.requestWillBeSent':
                requests.append(p.get('request', {}).get('url'))
            elif m == 'Runtime.consoleAPICalled' and p.get('type') in ('error', 'warning'):
                console_errors.append({'type': p.get('type'),
                                       'text': ' '.join(str(a.get('value', a.get('description', '')))
                                                        for a in p.get('args', []))})
            elif m == 'Log.entryAdded':
                e = p.get('entry') or {}
                if e.get('level') in ('error', 'warning'):
                    console_errors.append({'level': e.get('level'), 'text': e.get('text')})
            elif m == 'Runtime.exceptionThrown':
                exceptions.append(str(p.get('exceptionDetails', {}).get('text') or p))
        non_data = [u for u in requests if isinstance(u, str)
                    and not u.startswith('data:')]
        data_counts = {}
        for u in requests:
            if isinstance(u, str) and u.startswith('data:'):
                key = u.split(',', 1)[0]
                data_counts[key] = data_counts.get(key, 0) + 1
        data['network_requests'] = non_data
        data['data_uri_requests'] = data_counts
        data['external_network_requests'] = [u for u in requests
                                             if isinstance(u, str)
                                             and u.startswith(('http://', 'https://'))]
        data['console_errors'] = console_errors
        data['runtime_exceptions'] = exceptions
        return data
    finally:
        try:
            proc.terminate(); proc.wait(timeout=3)
        except Exception:
            proc.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('target')
    ap.add_argument('width', type=int)
    ap.add_argument('height', type=int)
    ap.add_argument('--port', type=int, default=9350)
    args = ap.parse_args()
    print(json.dumps(measure(Path(args.target).resolve().as_uri(), args.width,
                             args.height, args.port)))


if __name__ == '__main__':
    main()
