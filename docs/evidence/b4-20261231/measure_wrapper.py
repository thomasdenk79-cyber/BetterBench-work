import sys, subprocess, re, html
target, w, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out = sys.argv[4]
js = r'''
<script>
window.addEventListener('load', () => {
  const f = document.getElementById('f');
  const d = f.contentDocument, win = f.contentWindow;
  setTimeout(() => {
    const vw = win.innerWidth;
    const se = d.documentElement;
    const tables = [...d.querySelectorAll('.tscroll')].map(el => ({
      cw: el.clientWidth, sw: el.scrollWidth, ov: el.scrollWidth - el.clientWidth,
      cap: (el.querySelector('caption')||{}).textContent || ''
    }));
    const tile = d.querySelector('.tile');
    const firstTileTop = tile ? tile.getBoundingClientRect().top : null;
    const fs = sel => { const e = d.querySelector(sel); return e ? parseFloat(win.getComputedStyle(e).fontSize) : null; };
    const ext = [...d.querySelectorAll('*')].filter(e => {
      const s = (e.getAttribute('src')||'') + ' ' + (e.getAttribute('href')||'');
      return /https?:\/\//.test(s);
    }).length;
    const gifs = [...d.querySelectorAll('img.b4-gif')].length;
    const maxTableOv = Math.max(0, ...tables.map(t => t.ov));
    const res = {
      vw, page_overflow: se.scrollWidth - vw, body_scrollWidth: d.body.scrollWidth,
      max_table_overflow: maxTableOv,
      tables_over: tables.filter(t => t.ov > 0).map(t => ({ov: t.ov, cw: t.cw, sw: t.sw, cap: t.cap.slice(0,60)})),
      first_tile_top: firstTileTop,
      fonts: {body: fs('body'), td: fs('td'), th: fs('thead th'), tick: fs('.tick')},
      external_refs: ext, gif_count: gifs,
      doc_height: se.scrollHeight
    };
    document.getElementById('out').textContent = JSON.stringify(res);
    document.title = 'DONE';
  }, 400);
});
</script>
'''
page = f'''<!doctype html><html><head><meta charset="utf-8"><style>html,body{{margin:0}}iframe{{border:0;width:{w}px;height:{h}px}}</style></head>
<body><iframe id="f" src="file://{target}" width="{w}" height="{h}"></iframe><pre id="out">PENDING</pre>{js}</body></html>'''
open(out+'.html','w').write(page)
cmd = ['microsoft-edge-stable','--headless=new','--disable-gpu','--no-sandbox','--allow-file-access-from-files','--virtual-time-budget=3000','--dump-dom', f'file://{out}.html']
r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
m = re.search(r'<pre id="out">(.*?)</pre>', r.stdout, re.S)
print(html.unescape(m.group(1)) if m else 'NO RESULT\n'+r.stderr[:500])
