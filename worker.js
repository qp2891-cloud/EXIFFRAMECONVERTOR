// Cloudflare Worker for Aperture World v2.0.12
// Static Assets + Free D1 Anonymous Analytics + Feedback Channel (D1 + Admin Auth + Async Webhook) + Fast R2 ONNX Model Delivery

const ALLOWED_R2_MODELS = new Set([
  'model_quantized.onnx',
  'photo-x4.onnx',
  'realesrgan_x4plus.onnx',
  'lama_fp16.onnx',
  'optional/restoreformer_pp_int8w.onnx'
]);

// Optional large ONNX models hosted in R2 under /ai-models/<key> (excluded from Static Assets 25 MiB limit)
const ALLOWED_AI_R2_MODELS = new Set([
  'optional/restoreformer_pp_int8w.onnx',
  'optional/restoreformer_pp_fp16w.onnx',
  'optional/realesrgan_x4plus_fp16.onnx',
  'optional/fbcnn_color.onnx',
  'optional/nafnet_fp16.onnx',
  'optional/scunet_c25_fp16.onnx'
]);

const ALLOWED_FEEDBACK_CATEGORIES = new Set(['bug', 'mobile', 'ai', 'feature', 'other']);
const FEEDBACK_CATEGORY_LABELS = {
  bug: '버그 제보',
  mobile: '모바일 불편',
  ai: 'AI · 화질',
  feature: '기능 제안',
  other: '기타'
};
const ALLOWED_FEEDBACK_STATUSES = new Set(['new', 'checked', 'resolved']);
const FEEDBACK_RATE_LIMIT_PER_HOUR = 5;

const TRACK_BOT_UA_RE = /(HeadlessChrome|Playwright|Puppeteer|Selenium|PhantomJS|WebDriver|\bbot\b|bot\/|crawler|spider|slurp|curl|wget|python|aiohttp|httpx|axios|node-fetch|undici|postman|insomnia|lighthouse|pagespeed|gtmetrix|pingdom|uptimerobot)/i;

function isFilteredTrackRequest(request) {
  const ua = (request.headers.get('User-Agent') || '').trim();
  if (!ua) return true;
  return TRACK_BOT_UA_RE.test(ua);
}

function getKstDay() {
  return new Date(Date.now() + 9 * 3600 * 1000).toISOString().slice(0, 10);
}

function checkAdminAuth(request, env) {
  const expected = typeof env?.ADMIN_PASS === 'string' ? env.ADMIN_PASS.trim() : '';
  if (!expected) {
    return Response.json(
      { error: 'Admin auth not configured' },
      { status: 503, headers: { 'Cache-Control': 'no-store' } }
    );
  }
  const provided = request.headers.get('X-Admin-Pass') || '';
  if (!provided || provided !== expected) {
    return Response.json(
      { error: 'Unauthorized' },
      { status: 401, headers: { 'Cache-Control': 'no-store' } }
    );
  }
  return null;
}

async function sha256Hex(str) {
  const data = new TextEncoder().encode(String(str));
  const buf = await crypto.subtle.digest('SHA-256', data);
  const bytes = new Uint8Array(buf);
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, '0');
  }
  return out;
}

async function getClientIpHash(request) {
  const rawIp =
    (request.headers.get('CF-Connecting-IP') || '').trim() ||
    ((request.headers.get('X-Forwarded-For') || '').split(',')[0] || '').trim() ||
    'unknown';
  return sha256Hex('aw-fb-v1:' + rawIp);
}

async function ensureFeedbackTable(db) {
  await db.prepare(
    `CREATE TABLE IF NOT EXISTS feedback_reports (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      created_at TEXT NOT NULL,
      category TEXT NOT NULL,
      message TEXT NOT NULL,
      contact TEXT NOT NULL DEFAULT '',
      app_version TEXT NOT NULL DEFAULT '',
      build_tag TEXT NOT NULL DEFAULT '',
      device_type TEXT NOT NULL DEFAULT '',
      viewport TEXT NOT NULL DEFAULT '',
      pro_ai INTEGER NOT NULL DEFAULT 0,
      diag_json TEXT NOT NULL DEFAULT '{}',
      ip_hash TEXT NOT NULL DEFAULT '',
      status TEXT NOT NULL DEFAULT 'new'
    )`
  ).run();
}

async function sendAdminFeedbackWebhook(webhookUrl, report) {
  try {
    const catLabel = FEEDBACK_CATEGORY_LABELS[report.category] || report.category;
    const excerpt = String(report.message || '').replace(/\s+/g, ' ').trim().slice(0, 300);
    const lines = [
      `[Aperture World] 새 제보 #${report.id ?? '?'} (${catLabel})`,
      `버전: v${report.app_version || '?'} (${report.build_tag || '?'}) · ${report.device_type || '?'} ${report.viewport || ''} · 고급AI ${report.pro_ai ? 'ON' : 'OFF'}`,
      `내용: ${excerpt}`
    ];
    if (report.contact) {
      lines.push('연락처: 기재됨 (관리자 화면에서 확인)');
    }
    const summaryText = lines.join('\n');

    const parsed = new URL(webhookUrl);
    if (parsed.hostname.toLowerCase() === 'api.telegram.org' && parsed.pathname.endsWith('/sendMessage')) {
      const chatId = (parsed.searchParams.get('chat_id') || '').trim();
      if (!chatId) return;
      const endpoint = parsed.origin + parsed.pathname;
      await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ chat_id: chatId, text: summaryText })
      });
      return;
    }

    if (/discord(?:app)?\.com\/api\/webhooks\//i.test(webhookUrl)) {
      await fetch(webhookUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ content: summaryText })
      });
    } else if (/hooks\.slack\.com\//i.test(webhookUrl)) {
      await fetch(webhookUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: summaryText })
      });
    } else {
      await fetch(webhookUrl, {
        method: 'POST',
        headers: {
          'Content-Type': 'text/plain; charset=utf-8',
          Title: 'Aperture World Feedback'
        },
        body: summaryText
      });
    }
  } catch {
    // Strictly isolated: notification failure never blocks user feedback submission.
  }
}

function normalizeModelKey(rawPath) {
  let decoded;
  try {
    decoded = decodeURIComponent(rawPath);
  } catch {
    return null;
  }
  if (!decoded || decoded.startsWith('/') || decoded.includes('\\') || decoded.includes('..')) {
    return null;
  }
  return decoded;
}

const MODEL_IMMUTABLE_CACHE_CONTROL = 'public, max-age=31536000, immutable';
const NO_STORE_CACHE_CONTROL = 'no-store, no-cache, max-age=0';
const APP_SHELL_NO_STORE_CC = 'no-cache, no-store, must-revalidate';

function applyNoStoreHeaders(headers, ccValue = NO_STORE_CACHE_CONTROL) {
  headers.set('Cache-Control', ccValue);
  headers.set('CDN-Cache-Control', 'no-store');
  headers.set('Pragma', 'no-cache');
  headers.set('Expires', '0');
}

function errorModelResponse(message, status, baseHeaders = null) {
  const headers = baseHeaders ? new Headers(baseHeaders) : new Headers();
  applyModelCorsHeaders(headers);
  applyNoStoreHeaders(headers);
  headers.set('Content-Type', 'text/plain; charset=utf-8');
  return new Response(message, { status, headers });
}

function applyModelCorsHeaders(headers) {
  headers.set('Access-Control-Allow-Origin', '*');
  headers.set('Access-Control-Allow-Methods', 'GET, HEAD, OPTIONS');
  headers.set('Access-Control-Allow-Headers', 'Range, If-None-Match, If-Modified-Since, Content-Type');
  headers.set('Access-Control-Expose-Headers', 'Accept-Ranges, Content-Length, Content-Range, ETag, Content-Type, Cache-Control');
  headers.set('Access-Control-Max-Age', '86400');
  headers.set('Cross-Origin-Resource-Policy', 'cross-origin');
}

function parseSingleByteRange(rangeHeader, totalSize) {
  if (!rangeHeader || typeof totalSize !== 'number' || totalSize <= 0) return null;
  const m = /^bytes=(\d*)-(\d*)$/i.exec(rangeHeader.trim());
  if (!m) return { invalid: true };
  const startStr = m[1];
  const endStr = m[2];
  if (!startStr && !endStr) return { invalid: true };

  let start, end;
  if (!startStr) {
    const suffix = parseInt(endStr, 10);
    if (!Number.isFinite(suffix) || suffix <= 0) return { invalid: true };
    start = Math.max(0, totalSize - suffix);
    end = totalSize - 1;
  } else {
    start = parseInt(startStr, 10);
    end = endStr ? parseInt(endStr, 10) : totalSize - 1;
    if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || start > end) {
      return { invalid: true };
    }
    if (start >= totalSize) return { unsatisfiable: true };
    if (end >= totalSize) end = totalSize - 1;
  }
  return { start, end, length: end - start + 1 };
}

function matchesIfNoneMatch(ifNoneMatch, etag) {
  if (!ifNoneMatch || !etag) return false;
  if (ifNoneMatch.trim() === '*') return true;
  const norm = s => s.trim().replace(/^W\//i, '').replace(/^"|"$/g, '');
  const target = norm(etag);
  return ifNoneMatch.split(',').some(part => norm(part) === target);
}

async function serveR2Model(request, env, key) {
  const headers = new Headers();
  applyModelCorsHeaders(headers);

  if (request.method === 'OPTIONS') {
    return new Response(null, { status: 204, headers });
  }
  if (request.method !== 'GET' && request.method !== 'HEAD') {
    headers.set('Allow', 'GET, HEAD, OPTIONS');
    return errorModelResponse('Method Not Allowed', 405, headers);
  }
  if (!env.MODELS) {
    return errorModelResponse('R2 binding MODELS not configured', 503, headers);
  }

  const rangeHeader = request.method === 'GET' ? request.headers.get('Range') : null;
  const ifNoneMatch = request.headers.get('If-None-Match');

  let obj = null;
  let totalSize = null;
  let parsedRange = null;

  try {
    if (rangeHeader) {
      const headObj = await env.MODELS.head(key);
      if (!headObj) {
        return errorModelResponse('Model object not found in R2', 404, headers);
      }
      totalSize = headObj.size;
      parsedRange = parseSingleByteRange(rangeHeader, totalSize);
      if (parsedRange?.invalid || parsedRange?.unsatisfiable) {
        headers.set('Content-Range', `bytes */${totalSize}`);
        headers.set('Accept-Ranges', 'bytes');
        return errorModelResponse('Range Not Satisfiable', 416, headers);
      }
      obj = await env.MODELS.get(key, {
        range: { offset: parsedRange.start, length: parsedRange.length }
      });
    } else {
      obj = request.method === 'HEAD' ? await env.MODELS.head(key) : await env.MODELS.get(key);
      if (obj) totalSize = obj.size;
    }
  } catch {
    return errorModelResponse('R2 model storage error', 502, headers);
  }

  if (!obj) {
    return errorModelResponse('Model object not found in R2', 404, headers);
  }

  const etag = obj.httpEtag || (obj.etag ? `"${obj.etag}"` : null);
  headers.set('Accept-Ranges', 'bytes');
  headers.set('Cache-Control', MODEL_IMMUTABLE_CACHE_CONTROL);
  headers.set('X-Content-Type-Options', 'nosniff');
  if (etag) headers.set('ETag', etag);

  if (!rangeHeader && matchesIfNoneMatch(ifNoneMatch, etag)) {
    if (obj.body && typeof obj.body.cancel === 'function') {
      try { await obj.body.cancel(); } catch {}
    }
    return new Response(null, { status: 304, headers });
  }

  headers.set('Content-Type', obj.httpMetadata?.contentType || 'application/octet-stream');

  if (parsedRange) {
    headers.set('Content-Range', `bytes ${parsedRange.start}-${parsedRange.end}/${totalSize}`);
    headers.set('Content-Length', String(parsedRange.length));
    return new Response(obj.body, { status: 206, headers });
  }

  if (typeof totalSize === 'number') {
    headers.set('Content-Length', String(totalSize));
  }
  return new Response(request.method === 'HEAD' ? null : obj.body, { status: 200, headers });
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);

    // 1. Fast zero-egress R2 ONNX model delivery (/r2-models/*)
    if (url.pathname.startsWith('/r2-models/')) {
      const name = normalizeModelKey(url.pathname.slice('/r2-models/'.length));
      if (!name || !ALLOWED_R2_MODELS.has(name)) {
        return errorModelResponse('Model not found', 404);
      }
      return serveR2Model(request, env, name);
    }

    // 1b. R2 proxy for optional large ONNX models under /ai-models/ (e.g. optional/restoreformer_pp_int8w.onnx)
    if (url.pathname.startsWith('/ai-models/')) {
      const rel = normalizeModelKey(url.pathname.slice('/ai-models/'.length));
      if (!rel) {
        return errorModelResponse('Forbidden model path', 403);
      }
      if (ALLOWED_AI_R2_MODELS.has(rel)) {
        return serveR2Model(request, env, rel);
      }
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

    // 2b. User feedback channel (/api/feedback: POST submit, GET/PATCH admin-only)
    if (url.pathname === '/api/feedback') {
      const noStore = { 'Cache-Control': 'no-store' };
      if (request.method === 'POST') {
        if (!env?.DB) {
          return Response.json({ error: 'D1 binding DB not configured' }, { status: 503, headers: noStore });
        }
        let body;
        try {
          body = await request.json();
        } catch {
          return Response.json({ error: 'Invalid JSON body' }, { status: 400, headers: noStore });
        }
        if (!body || typeof body !== 'object') {
          return Response.json({ error: 'Invalid request payload' }, { status: 400, headers: noStore });
        }

        const category = String(body.category || '').trim().toLowerCase();
        if (!ALLOWED_FEEDBACK_CATEGORIES.has(category)) {
          return Response.json({ error: 'Invalid category' }, { status: 400, headers: noStore });
        }
        const message = String(body.message ?? '').trim();
        if (message.length < 5 || message.length > 1000) {
          return Response.json({ error: 'Message must be between 5 and 1000 characters' }, { status: 400, headers: noStore });
        }
        const contact = String(body.contact ?? '').trim();
        if (contact.length > 120) {
          return Response.json({ error: 'Contact must be 120 characters or fewer' }, { status: 400, headers: noStore });
        }

        let diagJson = '{}';
        if (body.diag !== undefined && body.diag !== null) {
          try {
            diagJson = typeof body.diag === 'string' ? body.diag : JSON.stringify(body.diag);
          } catch {
            return Response.json({ error: 'Invalid diagnostics payload' }, { status: 400, headers: noStore });
          }
          if (new TextEncoder().encode(diagJson).byteLength > 2048) {
            return Response.json({ error: 'Diagnostics payload exceeds 2KB limit' }, { status: 400, headers: noStore });
          }
        }

        const app_version = String(body.appVersion ?? '').trim().slice(0, 32);
        const build_tag = String(body.buildTag ?? '').trim().slice(0, 32);
        const device_type = String(body.deviceType ?? '').trim().slice(0, 16);
        const viewport = String(body.viewport ?? '').trim().slice(0, 24);
        const pro_ai = body.proAi ? 1 : 0;

        try {
          await ensureFeedbackTable(env.DB);
          const ipHash = await getClientIpHash(request);
          const nowIso = new Date().toISOString();
          const sinceIso = new Date(Date.now() - 3600 * 1000).toISOString();

          const rlRow = await env.DB.prepare(
            `SELECT COUNT(*) AS cnt FROM feedback_reports WHERE ip_hash = ? AND created_at >= ?`
          ).bind(ipHash, sinceIso).first();

          if (Number(rlRow?.cnt || 0) >= FEEDBACK_RATE_LIMIT_PER_HOUR) {
            return Response.json(
              { error: 'Rate limit exceeded (max 5 per hour)' },
              { status: 429, headers: noStore }
            );
          }

          const ins = await env.DB.prepare(
            `INSERT INTO feedback_reports (created_at, category, message, contact, app_version, build_tag, device_type, viewport, pro_ai, diag_json, ip_hash, status)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'new')`
          ).bind(
            nowIso,
            category,
            message,
            contact,
            app_version,
            build_tag,
            device_type,
            viewport,
            pro_ai,
            diagJson,
            ipHash
          ).run();

          const id = ins?.meta?.last_row_id ?? null;

          const webhookUrl = typeof env?.ADMIN_WEBHOOK_URL === 'string' ? env.ADMIN_WEBHOOK_URL.trim() : '';
          if (webhookUrl && /^https?:\/\//i.test(webhookUrl)) {
            const p = sendAdminFeedbackWebhook(webhookUrl, {
              id,
              created_at: nowIso,
              category,
              message,
              contact,
              app_version,
              build_tag,
              device_type,
              viewport,
              pro_ai
            });
            if (ctx && typeof ctx.waitUntil === 'function') ctx.waitUntil(p);
            else p.catch(() => {});
          }

          return Response.json({ ok: true, id }, { status: 201, headers: noStore });
        } catch {
          return Response.json({ error: 'Database error' }, { status: 500, headers: noStore });
        }
      }

      if (request.method === 'GET') {
        const authErr = checkAdminAuth(request, env);
        if (authErr) return authErr;
        if (!env?.DB) {
          return Response.json({ error: 'D1 binding DB not configured' }, { status: 503, headers: noStore });
        }
        const limit = Math.min(200, Math.max(1, parseInt(url.searchParams.get('limit') || '50', 10) || 50));
        const status = (url.searchParams.get('status') || 'all').trim().toLowerCase();
        if (status !== 'all' && !ALLOWED_FEEDBACK_STATUSES.has(status)) {
          return Response.json({ error: 'Invalid status filter' }, { status: 400, headers: noStore });
        }
        try {
          await ensureFeedbackTable(env.DB);
          const listStmt = status === 'all'
            ? env.DB.prepare(
              `SELECT id, created_at, category, message, contact, app_version, build_tag, device_type, viewport, pro_ai, diag_json, status
               FROM feedback_reports ORDER BY id DESC LIMIT ?`
            ).bind(limit)
            : env.DB.prepare(
              `SELECT id, created_at, category, message, contact, app_version, build_tag, device_type, viewport, pro_ai, diag_json, status
               FROM feedback_reports WHERE status = ? ORDER BY id DESC LIMIT ?`
            ).bind(status, limit);
          const [listRes, newRow] = await Promise.all([
            listStmt.all(),
            env.DB.prepare(`SELECT COUNT(*) AS cnt FROM feedback_reports WHERE status = 'new'`).first()
          ]);
          return Response.json(
            {
              items: listRes?.results || [],
              newCount: Number(newRow?.cnt || 0),
              status,
              limit
            },
            { status: 200, headers: noStore }
          );
        } catch {
          return Response.json({ error: 'Database error' }, { status: 500, headers: noStore });
        }
      }

      if (request.method === 'PATCH') {
        const authErr = checkAdminAuth(request, env);
        if (authErr) return authErr;
        if (!env?.DB) {
          return Response.json({ error: 'D1 binding DB not configured' }, { status: 503, headers: noStore });
        }
        let body;
        try {
          body = await request.json();
        } catch {
          return Response.json({ error: 'Invalid JSON body' }, { status: 400, headers: noStore });
        }
        const id = Number(body?.id);
        const status = String(body?.status || '').trim().toLowerCase();
        if (!Number.isInteger(id) || id <= 0 || !ALLOWED_FEEDBACK_STATUSES.has(status)) {
          return Response.json({ error: 'Invalid id or status' }, { status: 400, headers: noStore });
        }
        try {
          await ensureFeedbackTable(env.DB);
          const upd = await env.DB.prepare(
            `UPDATE feedback_reports SET status = ? WHERE id = ?`
          ).bind(status, id).run();
          if (Number(upd?.meta?.changes ?? 0) === 0) {
            return Response.json({ error: 'Feedback not found' }, { status: 404, headers: noStore });
          }
          return Response.json({ ok: true, id, status }, { status: 200, headers: noStore });
        } catch {
          return Response.json({ error: 'Database error' }, { status: 500, headers: noStore });
        }
      }

      return Response.json(
        { error: 'Method Not Allowed' },
        { status: 405, headers: { ...noStore, Allow: 'GET, POST, PATCH' } }
      );
    }

    // 3. Password-protected admin stats endpoint
    if (url.pathname === '/api/stats' && request.method === 'GET') {
      const authErr = checkAdminAuth(request, env);
      if (authErr) return authErr;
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

    // 3b. Version check endpoint (/api/version alias for /version.json, always no-store)
    if (url.pathname === '/api/version' && (request.method === 'GET' || request.method === 'HEAD')) {
      if (env.ASSETS) {
        try {
          const verUrl = new URL('/version.json', url.origin);
          const vResp = await env.ASSETS.fetch(new Request(verUrl.href, { method: request.method }));
          const vHeaders = new Headers(vResp.headers);
          applyNoStoreHeaders(vHeaders, APP_SHELL_NO_STORE_CC);
          if (!vHeaders.get('Content-Type')) vHeaders.set('Content-Type', 'application/json; charset=utf-8');
          return new Response(request.method === 'HEAD' ? null : vResp.body, {
            status: vResp.status,
            statusText: vResp.statusText,
            headers: vHeaders
          });
        } catch {
          const errH = new Headers({ 'Content-Type': 'application/json; charset=utf-8' });
          applyNoStoreHeaders(errH, APP_SHELL_NO_STORE_CC);
          return new Response(JSON.stringify({ error: 'version_unavailable' }), { status: 502, headers: errH });
        }
      }
      const nfH = new Headers({ 'Content-Type': 'application/json; charset=utf-8' });
      applyNoStoreHeaders(nfH, APP_SHELL_NO_STORE_CC);
      return new Response(JSON.stringify({ error: 'not_found' }), { status: 404, headers: nfH });
    }

    // 4. Serve static HTML & built-in AI models from Workers Static Assets
    if (env.ASSETS) {
      if ((url.pathname === '/admin' || url.pathname === '/admin/') && (request.method === 'GET' || request.method === 'HEAD')) {
        try {
          const idxUrl = new URL('/index.html', url.origin);
          const aResp = await env.ASSETS.fetch(new Request(idxUrl.href, { method: request.method }));
          const aHeaders = new Headers(aResp.headers);
          aHeaders.set('Cross-Origin-Opener-Policy', 'same-origin');
          aHeaders.set('Cross-Origin-Embedder-Policy', 'credentialless');
          applyNoStoreHeaders(aHeaders, APP_SHELL_NO_STORE_CC);
          if (!aHeaders.get('Content-Type')) aHeaders.set('Content-Type', 'text/html; charset=utf-8');
          return new Response(request.method === 'HEAD' ? null : aResp.body, {
            status: aResp.status,
            statusText: aResp.statusText,
            headers: aHeaders
          });
        } catch {
          const errHeaders = new Headers();
          applyNoStoreHeaders(errHeaders);
          return new Response('Admin shell unavailable', { status: 502, headers: errHeaders });
        }
      }
      let resp;
      try {
        resp = await env.ASSETS.fetch(request);
      } catch {
        const errHeaders = new Headers();
        if (url.pathname.startsWith('/ai-models/') || url.pathname.startsWith('/r2-models/')) {
          applyModelCorsHeaders(errHeaders);
        }
        applyNoStoreHeaders(errHeaders);
        return new Response('Asset fetch error', { status: 502, headers: errHeaders });
      }
      const headers = new Headers(resp.headers);
      // Enable crossOriginIsolated (SharedArrayBuffer) for WASM SIMD multi-threading
      // 'credentialless' allows MediaPipe/CDN assets to load without CORP headers.
      headers.set('Cross-Origin-Opener-Policy', 'same-origin');
      headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
      const ct = (resp.headers.get('Content-Type') || '').toLowerCase();
      const isModelPath = url.pathname.startsWith('/ai-models/') || url.pathname.startsWith('/r2-models/') || url.pathname.startsWith('/models/');
      const isAppShellPath = (
        url.pathname === '/' ||
        url.pathname === '/index.html' ||
        url.pathname.endsWith('.html') ||
        url.pathname === '/sw.js' ||
        url.pathname === '/version.json' ||
        url.pathname === '/api/version'
      );
      if (resp.status >= 400) {
        // Never allow browser or edge caches to cache 403/404/5xx error responses
        if (isModelPath) applyModelCorsHeaders(headers);
        applyNoStoreHeaders(headers);
      } else if (isAppShellPath || ct.includes('text/html')) {
        applyNoStoreHeaders(headers, APP_SHELL_NO_STORE_CC);
        if (isModelPath) headers.set('Cross-Origin-Resource-Policy', 'same-origin');
      } else if (url.pathname.startsWith('/ai-models/')) {
        headers.set('Cross-Origin-Resource-Policy', 'same-origin');
        if (resp.status === 200 || resp.status === 206) {
          headers.set('Cache-Control', MODEL_IMMUTABLE_CACHE_CONTROL);
        } else {
          applyNoStoreHeaders(headers);
        }
      } else if (url.pathname.startsWith('/engine/')) {
        headers.set('Cross-Origin-Resource-Policy', 'same-origin');
        if ((url.searchParams.has('v') || url.searchParams.has('h')) && (resp.status === 200 || resp.status === 206)) {
          headers.set('Cache-Control', 'public, max-age=31536000, immutable');
        } else {
          headers.set('Cache-Control', 'no-cache, must-revalidate');
        }
      }
      return new Response(resp.body, {
        status: resp.status,
        statusText: resp.statusText,
        headers
      });
    }
    const notFoundHeaders = new Headers();
    applyNoStoreHeaders(notFoundHeaders);
    return new Response('Not found', { status: 404, headers: notFoundHeaders });
  }
};
