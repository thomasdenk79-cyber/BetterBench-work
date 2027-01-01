#!/usr/bin/env python3
"""Generate synthetic OWNER CONTRACT visual evidence using Edge/CDP.

No GPU or engine is contacted: the populated and missing-data trajectory
reports are built from mock ``growing.stream_chat`` and synthetic normalized
telemetry, marked ``synthetic: true``.  Screenshots and measurements are
written next to this script (never /tmp).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
B4_EVIDENCE = ROOT / "docs" / "evidence" / "b4-20261231"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(B4_EVIDENCE))

from cdp_shot import WS  # noqa: E402
from betterbench import b4_report, growing, power, trajectory  # noqa: E402
from betterbench.html_report import render_html  # noqa: E402
from betterbench.report import render_markdown  # noqa: E402
from test_trajectory_acceptance import MINI, Result, _run  # noqa: E402

VIEWPORTS = [(1600, 1000), (1024, 768), (390, 844)]
PORT_BASE = 9450

METRICS_JS = r"""
(() => {
  const se = document.documentElement;
  const svg = document.querySelector('svg.b4-chart');
  const tickEl = svg ? svg.querySelector('.tick') : null;
  const tickUserPx = tickEl ? parseFloat(getComputedStyle(tickEl).fontSize) : null;
  const chartScale = svg && svg.viewBox && svg.viewBox.baseVal.width
    ? svg.getBoundingClientRect().width / svg.viewBox.baseVal.width : null;
  const svgs = [...document.querySelectorAll('svg.b4-chart')];
  const tickBoxes = [];
  let adjacentOverlap = 0, leftClipped = false;
  for (const s of svgs) {
    const rect = s.getBoundingClientRect();
    const texts = [...s.querySelectorAll('text.tick,text.lab')].map(t => {
      const r = t.getBoundingClientRect();
      return {text: (t.textContent || '').trim(), x: r.left, y: r.top,
              right: r.right, bottom: r.bottom, w: r.width, h: r.height,
              cls: t.getAttribute('class')};
    });
    texts.sort((a, b) => a.x - b.x || a.y - b.y);
    for (let i = 1; i < texts.length; i++) {
      const a = texts[i - 1], b = texts[i];
      if (Math.abs(a.y - b.y) < 2 && a.right > b.x) {
        adjacentOverlap = Math.max(adjacentOverlap, a.right - b.x);
      }
    }
    for (const t of texts) {
      if (t.x < rect.left - 0.5) leftClipped = true;
      tickBoxes.push(t);
    }
  }
  const axisCap = document.querySelector('.axis-caption');
  const top = sel => { const e = document.querySelector(sel);
    return e ? Math.round(e.getBoundingClientRect().top + window.scrollY) : null; };
  const bottom = sel => { const e = document.querySelector(sel);
    return e ? Math.round(e.getBoundingClientRect().bottom + window.scrollY) : null; };
  const ext = [...document.querySelectorAll('*')].filter(e => {
    const s = (e.getAttribute('src') || '') + ' ' + (e.getAttribute('href') || '');
    return /https?:\/\//.test(s);
  }).length;
  const tables = [...document.querySelectorAll('.tscroll')].map(el => ({
    ov: el.scrollWidth - el.clientWidth,
    sticky_first: getComputedStyle(el.querySelector('tbody td') || el).position
  }));
  return JSON.stringify({
    vw: window.innerWidth, viewport_height: window.innerHeight,
    page_overflow: se.scrollWidth - window.innerWidth,
    max_table_overflow: Math.max(0, ...tables.map(t => t.ov)),
    tables_over: tables.filter(t => t.ov > 0).length,
    sticky_first_col: tables.some(t => t.sticky_first === 'sticky'),
    first_tile_top: top('.tile'), b4_overview_top: top('.b4-overview'),
    b4_kpis_top: top('.b4-kpis'), first_chart_top: top('.b4-chart-card'),
    first_chart_bottom: bottom('.b4-chart-card'),
    effective_tick_px: (tickUserPx !== null && chartScale)
      ? +(tickUserPx * chartScale).toFixed(2) : null,
    chart_scale: chartScale ? +chartScale.toFixed(3) : null,
    axis_caption_px: axisCap ? parseFloat(getComputedStyle(axisCap).fontSize) : null,
    axis_caption_count: document.querySelectorAll('.axis-caption').length,
    tick_count: tickBoxes.length,
    tick_adjacent_overlap_px: +adjacentOverlap.toFixed(2),
    tick_left_clipped: leftClipped,
    external_refs: ext,
    gif_count: document.querySelectorAll('img.b4-gif').length,
    synthetic_badge: (document.body.innerText || '').includes('synthetisch / kein Hardwarelauf'),
    doc_height: se.scrollHeight
  });
})()
"""


def launch(port):
    import subprocess, tempfile
    profile = tempfile.mkdtemp(prefix='bb-oc-edge-')
    proc = subprocess.Popen([
        'microsoft-edge-stable', '--headless=new', '--disable-gpu',
        '--no-sandbox', '--hide-scrollbars', '--no-first-run',
        '--no-default-browser-check', f'--remote-debugging-port={port}',
        f'--user-data-dir={profile}', '--window-size=1600,1000', 'about:blank'],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ws_url = None
    for _ in range(80):
        try:
            tabs = json.load(urllib.request.urlopen(
                f'http://127.0.0.1:{port}/json', timeout=1))
            for t in tabs:
                if t.get('type') == 'page':
                    ws_url = t['webSocketDebuggerUrl']
                    break
            if ws_url:
                break
        except Exception:
            time.sleep(0.15)
    if not ws_url:
        proc.kill()
        raise RuntimeError('Edge DevTools not ready')
    return proc, WS(ws_url)


class Recorder:
    def __init__(self, ws):
        self.ws, self.events, self.next_id = ws, [], 1

    def call(self, method, params=None):
        mid = self.next_id
        self.next_id += 1
        self.ws.send({'id': mid, 'method': method, 'params': params or {}})
        while True:
            msg = self.ws.recv()
            if msg.get('id') == mid:
                if 'error' in msg:
                    raise RuntimeError(msg['error'])
                return msg.get('result', {})
            if 'method' in msg:
                self.events.append(msg)


def capture(target: str, width: int, height: int, shot: Path | None, port: int):
    proc, ws = launch(port)
    rec = Recorder(ws)
    try:
        rec.call('Page.enable')
        rec.call('Network.enable')
        rec.call('Runtime.enable')
        rec.call('Log.enable')
        rec.call('Emulation.setDeviceMetricsOverride',
                 {'width': width, 'height': height, 'deviceScaleFactor': 1,
                  'mobile': False})
        rec.call('Page.navigate', {'url': target})
        time.sleep(1.2)
        res = rec.call('Runtime.evaluate',
                       {'expression': METRICS_JS, 'returnByValue': True})
        data = json.loads(res['result']['value'])
        if shot:
            png = rec.call('Page.captureScreenshot',
                           {'format': 'png', 'captureBeyondViewport': False})
            shot.write_bytes(__import__('base64').b64decode(png['data']))
            data['screenshot_sha256'] = hashlib.sha256(shot.read_bytes()).hexdigest()
            data['pixels'] = png_stats(shot)
        rec.call('Runtime.evaluate', {'expression': '1', 'returnByValue': True})
        requests, console_errors, exceptions = [], [], []
        for ev in rec.events:
            m, p = ev.get('method'), ev.get('params') or {}
            if m == 'Network.requestWillBeSent':
                requests.append(p.get('request', {}).get('url'))
            elif m == 'Runtime.consoleAPICalled' and p.get('type') in ('error', 'warning'):
                console_errors.append(' '.join(
                    str(a.get('value', a.get('description', '')))
                    for a in p.get('args', [])))
            elif m == 'Log.entryAdded':
                e = p.get('entry') or {}
                if e.get('level') in ('error', 'warning'):
                    console_errors.append(e.get('text'))
            elif m == 'Runtime.exceptionThrown':
                exceptions.append(str(p.get('exceptionDetails', {}).get('text') or p))
        data['network_requests'] = [u for u in requests if not u.startswith('data:')]
        data['external_network_requests'] = [
            u for u in requests if isinstance(u, str)
            and u.startswith(('http://', 'https://'))]
        data['console_errors'] = console_errors
        data['runtime_exceptions'] = exceptions
        return data
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            proc.kill()


def make_docs():
    async def fake(endpoint, model, messages, **kw):
        pid = kw.get('prompt_id') or ''
        if '-compact-' in pid:
            return Result(text='compact summary of A1 session',
                          prompt_tokens=max(1, sum(len(str(m.get('content', '')))
                                                   for m in messages) // 4),
                          completion_tokens=4)
        r = Result(text='synthetic answer for visual report',
                   prompt_tokens=max(1, sum(len(str(m.get('content', '')))
                                            for m in messages) // 4),
                   completion_tokens=8)
        r.ttfa_ms = 32.0
        r.update_gaps_ms = [11.0] * 7
        r.raw_delivery_gaps_ms = [11.0] * 7
        r.chunking = 'per_token'
        return r

    growing.stream_chat = fake
    doc = _run(trajectory.run_trajectory('http://mock.invalid', 'mock',
                                         **dict(MINI, cx=2, max_cycles_per_agent=2)),
               timeout=20)
    doc['synthetic'] = True
    doc['env'] = {'model': 'mock', 'endpoint': 'http://mock.invalid/v1',
                  'timestamp': '2027-01-01T00:00:00Z', 'revision': 'synthetic'}
    for m in doc['measurements']:
        m['telemetry'] = {
            'status': 'ok', 'reason': None,
            'kv_used': 120.0, 'kv_capacity': 200.0,
            'kv_used_tokens': 120, 'kv_capacity_tokens': 200,
            'kv_free_tokens': 80, 'kv_allocated_tokens': 180,
            'expert_demand_hit_rate': 0.8, 'ratio': 0.6,
            'ple_mapped_bytes': 10 * 1024 * 1024,
            'ple_resident_unique_bytes': 7 * 1024 * 1024,
            'source': 'mock-prometheus', 'unit': 'tokens',
            'scope': 'model:mock', 't_ns': 10_000_000_000}
    doc['telemetry'] = {'schema': 'server-kv-telemetry/1', 'available': True,
                        'reason': None, 'samples': [doc['measurements'][0]['telemetry']],
                        'probes': []}
    # Synthetic power series (explicitly synthetic; no hardware measurement).
    base = 1767261000
    rows = []
    for i in range(8):
        ts = datetime.fromtimestamp(base + i, timezone.utc).strftime(
            '%Y-%m-%dT%H:%M:%SZ')
        rows.append(f'{ts}, 0, GPU-SYNTH, 95, 1800, {240.0 + 5 * i}, 60, 9000')
    ps = power.parse_power_csv('\n'.join(rows) + '\n')
    doc['power_series'] = ps
    doc['power_energy'] = {'available': True,
                           'stages': power.energy_windows(ps, {'1k': {
                               'start': base, 'end': base + 7, 'tokens': 100,
                               'token_basis': 'completion_tokens'}})}

    missing = json.loads(json.dumps(doc))
    missing['telemetry'] = {'schema': 'server-kv-telemetry/1', 'available': False,
                            'reason': 'no server telemetry supplied',
                            'samples': [], 'probes': []}
    missing['power_series'] = {'available': False, 'samples': [],
                               'reason': 'no power log supplied'}
    missing['power_energy'] = {'available': False,
                               'reason': 'no power log supplied'}
    for m in missing['measurements']:
        m['telemetry'] = {'status': 'unknown',
                          'reason': 'no server telemetry supplied',
                          'kv_used': None, 'kv_capacity': None,
                          'demand_hit_rate': None,
                          'expert_demand_hit_rate': None}
    return doc, missing


def png_stats(path: Path) -> dict:
    """Decode PNG scanlines (stdlib only) to inspect actual rendered pixels."""
    import struct, zlib
    raw = path.read_bytes()
    assert raw[:8] == b'\x89PNG\r\n\x1a\n'
    pos, idat, width, height, bitdepth, ctype = 8, bytearray(), 0, 0, 0, 0
    while pos < len(raw):
        ln = struct.unpack('>I', raw[pos:pos + 4])[0]
        tag = raw[pos + 4:pos + 8]
        data = raw[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if tag == b'IHDR':
            width, height, bitdepth, ctype = struct.unpack('>IIBB', data[:10])
        elif tag == b'IDAT':
            idat.extend(data)
        elif tag == b'IEND':
            break
    assert bitdepth == 8 and ctype in (2, 6), (bitdepth, ctype)
    bpp = 3 if ctype == 2 else 4
    buf = zlib.decompress(bytes(idat))
    stride = width * bpp
    prev = bytearray(stride)
    nonwhite = right_edge = bottom_edge = 0
    offset = 0
    for y in range(height):
        ftype = buf[offset]
        offset += 1
        line = bytearray(buf[offset:offset + stride])
        offset += stride
        for i in range(stride):
            a = line[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if ftype == 1:
                line[i] = (line[i] + a) & 255
            elif ftype == 2:
                line[i] = (line[i] + b) & 255
            elif ftype == 3:
                line[i] = (line[i] + (a + b) // 2) & 255
            elif ftype == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 255
        for x in range(width):
            r, g, b = line[x * bpp:x * bpp + 3]
            if r < 245 or g < 245 or b < 245:
                nonwhite += 1
                if x >= width - 3:
                    right_edge += 1
                if y >= height - 3:
                    bottom_edge += 1
        prev = line
    total = width * height
    return {'width': width, 'height': height,
            'nonwhite_fraction': round(nonwhite / total, 4),
            'right_edge_nonwhite': right_edge,
            'bottom_edge_nonwhite': bottom_edge}


def main():
    populated, missing = make_docs()
    html_pop, html_missing = render_html(populated), render_html(missing)
    md_pop, md_missing = render_markdown(populated), render_markdown(missing)
    (HERE / 'oc-populated.html').write_text(html_pop, encoding='utf-8')
    (HERE / 'oc-populated.md').write_text(md_pop, encoding='utf-8')
    (HERE / 'oc-missing.html').write_text(html_missing, encoding='utf-8')
    (HERE / 'oc-missing.md').write_text(md_missing, encoding='utf-8')
    tool_version = None
    import subprocess
    try:
        tool_version = subprocess.check_output(
            ['microsoft-edge-stable', '--version'], text=True).strip()
    except Exception:
        tool_version = 'Edge (cdp_shot.py fallback)'
    out = {
        'tool': {'kind': 'edge-cdp', 'version': tool_version,
                 'fallback_for': 'Playwright (not installed in .venv)'},
        'synthetic': True,
        'views': {}, 'screenshots': [], 'animation': {}, 'parity': {},
        'ticks': {},
    }
    port = PORT_BASE
    for name, html_file in (('populated', 'oc-populated.html'),
                            ('missing', 'oc-missing.html')):
        target = (HERE / html_file).resolve().as_uri()
        for w, h in VIEWPORTS:
            key = f'{name}-{w}'
            shot = HERE / f'oc-{name}-{w}.png'
            data = capture(target, w, h, shot, port)
            port += 1
            out['views'][key] = data
            out['screenshots'].append(shot.name)
    # Animation two timepoints on populated report (0.5 s apart, GIF frames)
    target = (HERE / 'oc-populated.html').resolve().as_uri()
    proc, ws = launch(port)
    rec = Recorder(ws)
    port += 1
    try:
        rec.call('Page.enable')
        rec.call('Emulation.setDeviceMetricsOverride',
                 {'width': 1600, 'height': 1000, 'deviceScaleFactor': 1,
                  'mobile': False})
        rec.call('Page.navigate', {'url': target})
        time.sleep(1.0)
        rec.call('Runtime.evaluate', {
            'expression': "document.querySelector('img.b4-gif')"
                          "?.scrollIntoView({block:'center'})",
            'returnByValue': True})
        time.sleep(0.4)
        import base64
        t0 = HERE / 'oc-anim-t0.png'
        t0.write_bytes(base64.b64decode(rec.call(
            'Page.captureScreenshot',
            {'format': 'png', 'captureBeyondViewport': False})['data']))
        time.sleep(0.45)
        t1 = HERE / 'oc-anim-t1.png'
        t1.write_bytes(base64.b64decode(rec.call(
            'Page.captureScreenshot',
            {'format': 'png', 'captureBeyondViewport': False})['data']))
        rec.call('Emulation.setEmulatedMedia', {
            'features': [{'name': 'prefers-reduced-motion', 'value': 'reduce'}]})
        time.sleep(0.35)
        st = HERE / 'oc-anim-static.png'
        st.write_bytes(base64.b64decode(rec.call(
            'Page.captureScreenshot',
            {'format': 'png', 'captureBeyondViewport': False})['data']))
        reduced_hidden = rec.call('Runtime.evaluate', {
            'expression': "(() => { const g = document.querySelector('img.b4-gif');"
                          " return g ? getComputedStyle(g).display : 'missing'; })()",
            'returnByValue': True})['result']['value']
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
    h0 = hashlib.sha256(t0.read_bytes()).hexdigest()
    h1 = hashlib.sha256(t1.read_bytes()).hexdigest()
    out['animation'] = {'t0_png': h0, 't1_png': h1,
                        't0_file': t0.name, 't1_file': t1.name,
                        'static_file': st.name,
                        'reduced_motion_gif_display': reduced_hidden,
                        'distinct': h0 != h1,
                        't0_pixels': png_stats(t0), 't1_pixels': png_stats(t1),
                        'static_pixels': png_stats(st)}
    out['screenshots'] += [t0.name, t1.name, st.name]
    # 390 px axis collision stress with long tick labels (1,234.567 / 100,000.00)
    stress_samples = [{'t_rel_s': i * 0.388,
                       'power_w': 100000.0 + 1234.567 * i}
                      for i in range(27)]
    stress_pm = {'available': True,
                 'gpus': {'GPU-SYNTH': {'gpu_uuid': 'GPU-SYNTH',
                                        'samples': stress_samples}}}
    stress_svg = b4_report.render_watt_svg([{'label': 'SYNTH', 'power': stress_pm}])
    head = html_pop.split('</head>')[0] + '</head><body>'
    stress_html = head + stress_svg + '</body></html>'
    stress_path = HERE / 'oc-tick-stress.html'
    stress_path.write_text(stress_html, encoding='utf-8')
    stress = capture(stress_path.resolve().as_uri(), 390, 844, None, port)
    port += 1
    out['ticks']['stress'] = {
        'adjacent_overlap_px': stress['tick_adjacent_overlap_px'],
        'left_clipped': stress['tick_left_clipped'],
        'effective_tick_px': stress['effective_tick_px'],
        'axis_caption_count': stress['axis_caption_count'],
        'page_overflow': stress['page_overflow'],
        'tick_count': stress['tick_count'],
    }
    # Core-number parity from the same normalized model (HTML/MD)
    core = ['120', '200', '0.8000', 'not supplied', 'Datenstatus: synthetisch']
    out['parity'] = {
        'html_md_core_numbers_identical': all(
            n in html_pop and n in md_pop for n in core),
        'missing_html_md_reasons_identical': (
            'no server telemetry supplied' in html_missing
            and 'no server telemetry supplied' in md_missing),
        'core_needles': core,
    }
    all_views = list(out['views'].values())
    chart_views = [v for v in all_views if v['tick_count'] > 0]
    out['ticks'].update({
        'adjacent_overlap_px': max(v['tick_adjacent_overlap_px'] for v in all_views),
        'left_clipped': any(v['tick_left_clipped'] for v in all_views),
        'min_effective_tick_px': min(v['effective_tick_px'] or 0
                                     for v in chart_views),
        'axis_captions_present': all(v['axis_caption_count'] > 0
                                     for v in chart_views),
        'chart_first_screen_visible': {
            k: (v['first_chart_bottom'] is not None
                and v['first_chart_top'] < v['viewport_height'])
            for k, v in out['views'].items()},
        'kpi_first_screen_visible': {
            k: (v['b4_kpis_top'] is not None
                and v['b4_kpis_top'] < v['viewport_height'])
            for k, v in out['views'].items()},
    })
    (HERE / 'measurements.json').write_text(
        json.dumps(out, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print('wrote measurements.json + screenshots in', HERE)


if __name__ == '__main__':
    main()
