// Cloudflare Worker for Aperture World v1.8
// Static Assets + Free D1 Anonymous Analytics + Workers AI Vision Auto-Grade (with D1 Daily Quota & Fallback)

const DEFAULT_GLOBAL_LIMIT = 200; // Safe daily cap within Cloudflare Workers AI 10,000 Neurons/day free tier
const DEFAULT_USER_LIMIT = 15;    // Per-browser daily cap to prevent single-user exhaustion
const PRIMARY_AI_MODEL = '@cf/meta/llama-4-scout-17b-16e-instruct';
const FALLBACK_AI_MODEL = '@cf/meta/llama-3.2-11b-vision-instruct';

function getKstDay() {
  return new Date(Date.now() + 9 * 3600 * 1000).toISOString().slice(0, 10);
}

function getUtcDay() {
  // Cloudflare Workers AI free Neurons reset daily at 00:00 UTC (= 09:00 KST)
  return new Date().toISOString().slice(0, 10);
}

function clampInt(v, lo, hi) {
  const n = Number(v);
  if (!Number.isFinite(n)) return 0;
  return Math.max(lo, Math.min(hi, Math.round(n)));
}

async function ensureAiTables(db) {
  if (!db) return;
  try {
    await db.batch([
      db.prepare(`CREATE TABLE IF NOT EXISTS daily_ai_global (utc_day TEXT PRIMARY KEY, used INTEGER NOT NULL DEFAULT 0)`),
      db.prepare(`CREATE TABLE IF NOT EXISTS daily_ai_user (utc_day TEXT NOT NULL, cid TEXT NOT NULL, used INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (utc_day, cid))`)
    ]);
  } catch {}
}

async function getQuotaState(env, cid) {
  const utcDay = getUtcDay();
  const globalLimit = Math.max(1, parseInt(env.AI_DAILY_LIMIT || String(DEFAULT_GLOBAL_LIMIT), 10) || DEFAULT_GLOBAL_LIMIT);
  const userLimit = Math.max(1, parseInt(env.AI_USER_LIMIT || String(DEFAULT_USER_LIMIT), 10) || DEFAULT_USER_LIMIT);
  const hasAiBinding = !!env.AI;

  let globalUsed = 0;
  let userUsed = 0;
  if (env.DB) {
    try {
      const gRow = await env.DB.prepare(`SELECT used FROM daily_ai_global WHERE utc_day = ?`).bind(utcDay).first();
      globalUsed = gRow?.used || 0;
      if (cid) {
        const uRow = await env.DB.prepare(`SELECT used FROM daily_ai_user WHERE utc_day = ? AND cid = ?`).bind(utcDay, cid).first();
        userUsed = uRow?.used || 0;
      }
    } catch {
      await ensureAiTables(env.DB);
    }
  }

  const globalRemaining = Math.max(0, globalLimit - globalUsed);
  const userRemaining = Math.max(0, userLimit - userUsed);
  const available = hasAiBinding && globalRemaining > 0 && userRemaining > 0;

  return {
    available,
    hasAiBinding,
    utcDay,
    globalUsed,
    globalLimit,
    globalRemaining,
    userUsed,
    userLimit,
    userRemaining,
    resetLabel: '매일 오전 9시 초기화'
  };
}

function parseAiJson(raw) {
  let txt = '';
  if (typeof raw === 'string') txt = raw;
  else if (typeof raw?.response === 'string') txt = raw.response;
  else if (raw?.response && typeof raw.response === 'object') return raw.response;
  else if (raw?.choices?.[0]?.message?.content) txt = String(raw.choices[0].message.content);

  const cleaned = txt.replace(/```json\s*/gi, '').replace(/```/g, '').trim();
  const start = cleaned.indexOf('{');
  const end = cleaned.lastIndexOf('}');
  if (start < 0 || end <= start) return null;
  try {
    return JSON.parse(cleaned.slice(start, end + 1));
  } catch {
    return null;
  }
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    // 1. Anonymous usage event collection
    if (url.pathname === '/api/track' && request.method === 'POST') {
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

    // 2. Public AI quota check (for UI badge & toggle state)
    if (url.pathname === '/api/ai/quota' && request.method === 'GET') {
      const cid = String(url.searchParams.get('cid') || '').slice(0, 64);
      const quota = await getQuotaState(env, cid);
      return Response.json(quota, { headers: { 'Cache-Control': 'no-store' } });
    }

    // 3. Workers AI Vision Portrait Diagnosis & Auto-Grade
    if (url.pathname === '/api/ai/grade' && request.method === 'POST') {
      try {
        const body = await request.json();
        const cid = String(body?.cid || 'anon').slice(0, 64);
        const imageDataUrl = String(body?.image || '');

        const quota = await getQuotaState(env, cid);
        if (!quota.hasAiBinding) {
          return Response.json(
            { ok: false, fallback: true, reason: 'AI_NOT_CONFIGURED', quota },
            { status: 503, headers: { 'Cache-Control': 'no-store' } }
          );
        }
        if (quota.globalRemaining <= 0 || quota.userRemaining <= 0) {
          return Response.json(
            {
              ok: false,
              fallback: true,
              reason: quota.globalRemaining <= 0 ? 'GLOBAL_QUOTA_EXCEEDED' : 'USER_QUOTA_EXCEEDED',
              quota
            },
            { status: 429, headers: { 'Cache-Control': 'no-store' } }
          );
        }
        if (!/^data:image\/(jpeg|jpg|png|webp);base64,/i.test(imageDataUrl) || imageDataUrl.length > 750000) {
          return Response.json(
            { ok: false, fallback: true, reason: 'INVALID_IMAGE', quota },
            { status: 400, headers: { 'Cache-Control': 'no-store' } }
          );
        }

        const systemPrompt =
          'You are a professional Korean portrait photo retoucher. Analyze the photo lighting, exposure, backlighting, skin tone, white balance cast, and contrast. ' +
          'Return ONLY a single valid JSON object with integer slider values for subtle, natural, flattering portrait enhancement:\n' +
          '{"exp":-25..30,"con":-15..20,"high":-35..20,"shad":-10..42,"white":-15..18,"black":-15..15,"temp":-22..22,"tint":-16..16,"sat":-15..18,"vib":-10..24,"clarity":-8..16,"summary":"한국어 한 문장 진단(35자 이내)"}';

        const messages = [
          { role: 'system', content: systemPrompt },
          {
            role: 'user',
            content: [
              { type: 'text', text: '이 인물 사진의 조명·피부톤·색온도를 분석해서 자연스럽고 화사한 보정 슬라이더 JSON을 반환해줘.' },
              { type: 'image_url', image_url: { url: imageDataUrl } }
            ]
          }
        ];

        const preferredModel = env.AI_MODEL || PRIMARY_AI_MODEL;
        let aiRes = null;
        let usedModel = preferredModel;

        try {
          aiRes = await env.AI.run(preferredModel, { messages, max_tokens: 280, temperature: 0.2 });
        } catch (primaryErr) {
          if (preferredModel !== FALLBACK_AI_MODEL) {
            usedModel = FALLBACK_AI_MODEL;
            aiRes = await env.AI.run(FALLBACK_AI_MODEL, { messages, max_tokens: 280, temperature: 0.2 });
          } else {
            throw primaryErr;
          }
        }

        const parsed = parseAiJson(aiRes);
        if (!parsed) {
          return Response.json(
            { ok: false, fallback: true, reason: 'PARSE_FAILED', quota },
            { status: 502, headers: { 'Cache-Control': 'no-store' } }
          );
        }

        const adjustments = {
          exp: clampInt(parsed.exp, -25, 30),
          con: clampInt(parsed.con, -15, 20),
          high: clampInt(parsed.high, -35, 20),
          shad: clampInt(parsed.shad, -10, 42),
          white: clampInt(parsed.white, -15, 18),
          black: clampInt(parsed.black, -15, 15),
          temp: clampInt(parsed.temp, -22, 22),
          tint: clampInt(parsed.tint, -16, 16),
          sat: clampInt(parsed.sat, -15, 18),
          vib: clampInt(parsed.vib, -10, 24),
          clarity: clampInt(parsed.clarity, -8, 16)
        };
        const summary = String(parsed.summary || '조명과 피부톤을 분석해 맞춤 보정값을 적용했습니다.').slice(0, 90);

        // Increment D1 quota counters & analytics
        const utcDay = getUtcDay();
        const kstDay = getKstDay();
        if (env.DB) {
          try {
            await ensureAiTables(env.DB);
            await env.DB.batch([
              env.DB.prepare(
                `INSERT INTO daily_ai_global (utc_day, used) VALUES (?, 1)
                 ON CONFLICT(utc_day) DO UPDATE SET used = used + 1`
              ).bind(utcDay),
              env.DB.prepare(
                `INSERT INTO daily_ai_user (utc_day, cid, used) VALUES (?, ?, 1)
                 ON CONFLICT(utc_day, cid) DO UPDATE SET used = used + 1`
              ).bind(utcDay, cid),
              env.DB.prepare(
                `INSERT INTO daily_summary (day, pv, events, mob, pc)
                 VALUES (?, 0, 1, 0, 0)
                 ON CONFLICT(day) DO UPDATE SET events = events + 1`
              ).bind(kstDay),
              env.DB.prepare(
                `INSERT INTO daily_features (day, ev, cnt)
                 VALUES (?, 'aiProGrade', 1)
                 ON CONFLICT(day, ev) DO UPDATE SET cnt = cnt + 1`
              ).bind(kstDay)
            ]);
          } catch {}
        }

        const nextQuota = await getQuotaState(env, cid);
        return Response.json(
          { ok: true, adjustments, summary, model: usedModel, quota: nextQuota },
          { headers: { 'Cache-Control': 'no-store' } }
        );
      } catch (err) {
        const quota = await getQuotaState(env, '');
        return Response.json(
          { ok: false, fallback: true, reason: 'AI_ERROR', detail: String(err?.message || err).slice(0, 160), quota },
          { status: 502, headers: { 'Cache-Control': 'no-store' } }
        );
      }
    }

    // 4. Password-protected admin stats endpoint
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

      const [sumRows, uvRows, featRows, aiQuota] = await Promise.all([
        env.DB.prepare(`SELECT day, pv, events, mob, pc FROM daily_summary WHERE day >= ? ORDER BY day ASC`).bind(startDay).all(),
        env.DB.prepare(`SELECT day, COUNT(DISTINCT cid) AS uv FROM daily_visits WHERE day >= ? GROUP BY day`).bind(startDay).all(),
        env.DB.prepare(`SELECT ev, SUM(cnt) AS cnt FROM daily_features WHERE day >= ? GROUP BY ev ORDER BY cnt DESC LIMIT 12`).bind(startDay).all(),
        getQuotaState(env, '')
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
        ai: {
          hasAiBinding: aiQuota.hasAiBinding,
          utcDay: aiQuota.utcDay,
          used: aiQuota.globalUsed,
          limit: aiQuota.globalLimit,
          remaining: aiQuota.globalRemaining,
          userLimit: aiQuota.userLimit
        }
      }, {
        headers: { 'Cache-Control': 'no-store' }
      });
    }

    // 5. Serve static HTML & AI models from Workers Static Assets
    if (env.ASSETS) {
      return env.ASSETS.fetch(request);
    }
    return new Response('Not found', { status: 404 });
  }
};
