// Cloudflare Worker for Aperture World v1.9.1
// Static Assets + Free D1 Anonymous Analytics (+ Retouch Param Averages) + Fast R2 ONNX Model Delivery

const ALLOWED_R2_MODELS = new Set([
  'model_quantized.onnx',
  'photo-x4.onnx',
  'realesrgan_x4plus.onnx',
  'lama_fp16.onnx'
]);

const TRACK_BOT_UA_RE = /(HeadlessChrome|Playwright|Puppeteer|Selenium|PhantomJS|WebDriver|\bbot\b|bot\/|crawler|spider|slurp|curl|wget|python|aiohttp|httpx|axios|node-fetch|undici|postman|insomnia|lighthouse|pagespeed|gtmetrix|pingdom|uptimerobot)/i;

function isFilteredTrackRequest(request) {
  const ua = (request.headers.get('User-Agent') || '').trim();
  if (!ua) return true;
  return TRACK_BOT_UA_RE.test(ua);
}

function getKstDay() {
  return new Date(Date.now() + 9 * 3600 * 1000).toISOString().slice(0, 10);
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    // 1. Fast zero-egress R2 ONNX model delivery
    if (url.pathname.startsWith('/r2-models/') && (request.method === 'GET' || request.method === 'HEAD')) {
      const name = url.pathname.slice('/r2-models/'.length);
      if (!ALLOWED_R2_MODELS.has(name)) {
        return new Response('Model not found', { status: 404 });
      }
      if (!env.MODELS) {
        return new Response('R2 binding MODELS not configured', { status: 503 });
      }
      const obj = request.method === 'HEAD' ? await env.MODELS.head(name) : await env.MODELS.get(name);
      if (!obj) {
        return new Response('Model object not found in R2', { status: 404 });
      }
      const headers = new Headers();
      headers.set('Content-Type', 'application/octet-stream');
      if (typeof obj.size === 'number') headers.set('Content-Length', String(obj.size));
      if (obj.httpEtag) headers.set('ETag', obj.httpEtag);
      headers.set('Cache-Control', 'public, max-age=31536000, immutable');
      headers.set('Cross-Origin-Resource-Policy', 'same-origin');
      headers.set('X-Content-Type-Options', 'nosniff');
      return new Response(request.method === 'HEAD' ? null : obj.body, { status: 200, headers });
    }

    // 2. Anonymous usage event collection
    if (url.pathname === '/api/track' && request.method === 'POST') {
      if (isFilteredTrackRequest(request)) {
        return new Response(null, { status: 204 });
      }
      try {
        const body = await request.json();
        const ev = String(body?.ev || '').slice(0, 40);
        const cid = String(body?.cid || 'anon').slice(0, 64);
        const dev = body?.dev === 'mobile' ? 'mobile' : 'desktop';
        const day = /^\d{4}-\d{2}-\d{2}$/.test(body?.day) ? body.day : getKstDay();

        if (!ev || !env.DB) return new Response(null, { status: 204 });

        if (ev === 'visit') {
          await env.DB.batch([
            env.DB.prepare(
              `INSERT INTO daily_visits (day, cid, dev) VALUES (?, ?, ?) ON CONFLICT(day, cid) DO NOTHING`
            ).bind(day, cid, dev),
            env.DB.prepare(
              `INSERT INTO daily_summary (day, pv, events, mob, pc)
               VALUES (?, 1, 0, ?, ?)
               ON CONFLICT(day) DO UPDATE SET
                 pv = pv + 1,
                 mob = mob + excluded.mob,
                 pc = pc + excluded.pc`
            ).bind(day, dev === 'mobile' ? 1 : 0, dev === 'desktop' ? 1 : 0)
          ]);
        } else if (ev === 'export_params') {
          if (body?.params && typeof body.params === 'object') {
            const stmts = [];
            for (const [k, raw] of Object.entries(body.params)) {
              const val = Number(raw);
              if (!k || k.length > 16 || !Number.isFinite(val) || val < -200 || val > 200) continue;
              stmts.push(
                env.DB.prepare(
                  `INSERT INTO param_stats (day, k, sum_val, cnt)
                   VALUES (?, ?, ?, 1)
                   ON CONFLICT(day, k) DO UPDATE SET
                     sum_val = sum_val + excluded.sum_val,
                     cnt = cnt + 1`
                ).bind(day, k, val)
              );
            }
            if (stmts.length) await env.DB.batch(stmts);
          }
        } else {
          await env.DB.batch([
            env.DB.prepare(
              `INSERT INTO daily_summary (day, pv, events, mob, pc)
               VALUES (?, 0, 1, 0, 0)
               ON CONFLICT(day) DO UPDATE SET events = events + 1`
            ).bind(day),
            env.DB.prepare(
              `INSERT INTO daily_features (day, ev, cnt)
               VALUES (?, ?, 1)
               ON CONFLICT(day, ev) DO UPDATE SET cnt = cnt + 1`
            ).bind(day, ev)
          ]);
        }
        return new Response(null, { status: 204 });
      } catch {
        return new Response(null, { status: 204 });
      }
    }

    // 3. Password-protected admin stats endpoint
    if (url.pathname === '/api/stats' && request.method === 'GET') {
      const expected = env.ADMIN_PASS || '24326';
      const provided = request.headers.get('X-Admin-Pass') || '';
      if (!provided || provided !== expected) {
        return Response.json({ error: 'Unauthorized' }, { status: 401 });
      }
      if (!env.DB) {
        return Response.json({ error: 'D1 binding DB not configured' }, { status: 500 });
      }
      const days = Math.min(90, Math.max(1, parseInt(url.searchParams.get('days') || '7', 10) || 7));
      const nowKst = Date.now() + 9 * 3600 * 1000;
      const startDay = new Date(nowKst - (days - 1) * 86400000).toISOString().slice(0, 10);

      const [sumRows, uvRows, featRows, paramRows] = await Promise.all([
        env.DB.prepare(`SELECT day, pv, events, mob, pc FROM daily_summary WHERE day >= ? ORDER BY day ASC`).bind(startDay).all(),
        env.DB.prepare(`SELECT day, COUNT(DISTINCT cid) AS uv FROM daily_visits WHERE day >= ? GROUP BY day`).bind(startDay).all(),
        env.DB.prepare(`SELECT ev, SUM(cnt) AS cnt FROM daily_features WHERE day >= ? GROUP BY ev ORDER BY cnt DESC LIMIT 12`).bind(startDay).all(),
        env.DB.prepare(`SELECT k, ROUND(SUM(sum_val) * 1.0 / SUM(cnt), 1) AS avg, SUM(cnt) AS cnt FROM param_stats WHERE day >= ? GROUP BY k ORDER BY cnt DESC LIMIT 12`).bind(startDay).all().catch(() => ({ results: [] }))
      ]);

      const uvTotalRow = await env.DB.prepare(`SELECT COUNT(DISTINCT cid) AS uv FROM daily_visits WHERE day >= ?`).bind(startDay).first();

      const sumMap = new Map((sumRows.results || []).map(r => [r.day, r]));
      const uvMap = new Map((uvRows.results || []).map(r => [r.day, r.uv]));
      const series = [];
      let pv = 0, events = 0, mobile = 0, desktop = 0;

      for (let i = days - 1; i >= 0; i--) {
        const d = new Date(nowKst - i * 86400000).toISOString().slice(0, 10);
        const s = sumMap.get(d) || { pv: 0, events: 0, mob: 0, pc: 0 };
        const u = uvMap.get(d) || 0;
        pv += s.pv || 0;
        events += s.events || 0;
        mobile += s.mob || 0;
        desktop += s.pc || 0;
        series.push({ day: d, uv: u, pv: s.pv || 0, ev: s.events || 0, mob: s.mob || 0, pc: s.pc || 0 });
      }

      return Response.json({
        source: 'd1',
        days,
        uv: uvTotalRow?.uv || 0,
        pv,
        events,
        mobile,
        desktop,
        series,
        features: featRows.results || [],
        paramStats: paramRows.results || []
      }, {
        headers: { 'Cache-Control': 'no-store' }
      });
    }

    // 4. Serve static HTML & built-in AI models from Workers Static Assets
    if (env.ASSETS) {
      const resp = await env.ASSETS.fetch(request);
      const headers = new Headers(resp.headers);
      // Enable crossOriginIsolated (SharedArrayBuffer) for WASM SIMD multi-threading
      // 'credentialless' allows MediaPipe/CDN assets to load without CORP headers.
      headers.set('Cross-Origin-Opener-Policy', 'same-origin');
      headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
      const ct = (resp.headers.get('Content-Type') || '').toLowerCase();
      if (url.pathname === '/' || url.pathname.endsWith('.html') || ct.includes('text/html')) {
        headers.set('Cache-Control', 'no-cache, no-store, must-revalidate');
        headers.set('Pragma', 'no-cache');
      }
      if (url.pathname.startsWith('/ai-models/') || url.pathname.startsWith('/engine/')) {
        headers.set('Cross-Origin-Resource-Policy', 'same-origin');
        if (url.pathname.startsWith('/engine/')) {
          headers.set('Cache-Control', 'no-cache, must-revalidate');
        }
      }
      return new Response(resp.body, {
        status: resp.status,
        statusText: resp.statusText,
        headers
      });
    }
    return new Response('Not found', { status: 404 });
  }
};
