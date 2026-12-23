'use strict';
/**
 * ===== DeskMate proxy =====
 * سيرفر صغير (Node 18+، بلا أي مكتبات) يقف بين التطبيق ومزوّدي الذكاء الاصطناعي.
 *
 * - المفاتيح هنا فقط، في متغيّرات البيئة. التطبيق لا يعرف أي مفتاح.
 * - إضافة مزوّد = سطر واحد في providers.json.
 * - لو مزوّد رجّع 429 أو فشل، ننتقل للتالي تلقائياً ونسجّل له فترة تهدئة.
 * - لا يُسجَّل أي محتوى رسائل في اللوج (خصوصية المستخدم).
 */

const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');

const PORT = Number(process.env.PORT || 8787);
const TOKEN = (process.env.PROXY_TOKEN || '').trim();
const PROVIDERS_FILE = process.env.PROVIDERS_FILE || path.join(__dirname, 'providers.json');
const MAX_BODY_BYTES = 512 * 1024;
const UPSTREAM_TIMEOUT_MS = Number(process.env.UPSTREAM_TIMEOUT_MS || 45000);
const RATE_WINDOW_MS = 5 * 60 * 1000;
const RATE_MAX = Number(process.env.RATE_MAX || 60);

if (!TOKEN) {
  console.error('[fatal] ضع PROXY_TOKEN في متغيرات البيئة (راجع .env.example).');
  process.exit(1);
}

// ===== تحميل المزوّدين =====

function expandEnv(value) {
  return String(value).replace(/\$\{([A-Z0-9_]+)\}/g, (_, name) => process.env[name] || '');
}

function loadProviders() {
  const raw = JSON.parse(fs.readFileSync(PROVIDERS_FILE, 'utf8'));
  const list = Array.isArray(raw) ? raw : raw.providers || [];
  const order = (process.env.AI_ORDER || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
  let providers = list.map((p) => ({
    id: p.id,
    protocol: (p.protocol || 'openai').toLowerCase(),
    url: expandEnv(p.url || ''),
    model: process.env['MODEL_' + String(p.id).toUpperCase()] || p.model || '',
    key: (process.env[p.keyEnv] || '').trim(),
    keyEnv: p.keyEnv,
  }));
  if (order.length) {
    providers = providers.slice().sort((a, b) => {
      const ia = order.indexOf(a.id);
      const ib = order.indexOf(b.id);
      return (ia < 0 ? 999 : ia) - (ib < 0 ? 999 : ib);
    });
  }
  return providers;
}

let PROVIDERS = loadProviders();

// ===== التهدئة =====

const cooldownUntil = new Map();
const lastError = new Map();

function coolingDown(id) {
  return (cooldownUntil.get(id) || 0) > Date.now();
}

function cool(id, kind, retryAfterMs) {
  const table = {
    rate: Math.max(retryAfterMs || 0, 60_000),
    auth: 30 * 60_000,
    bad: 5 * 60_000,
    server: 45_000,
    net: 20_000,
    unknown: 30_000,
  };
  cooldownUntil.set(id, Date.now() + (table[kind] || table.unknown));
}

// ===== حد الطلبات لكل IP =====

const hits = new Map();

function rateLimited(ip) {
  const now = Date.now();
  const rec = hits.get(ip) || { start: now, count: 0 };
  if (now - rec.start > RATE_WINDOW_MS) {
    rec.start = now;
    rec.count = 0;
  }
  rec.count += 1;
  hits.set(ip, rec);
  return rec.count > RATE_MAX;
}

// ===== بناء الطلبات لكل واجهة =====

function mergeTurns(messages) {
  const out = [];
  for (const m of messages) {
    const role = m.role === 'assistant' ? 'assistant' : 'user';
    if (out.length && out[out.length - 1].role === role) {
      out[out.length - 1].content += '\n\n' + m.content;
    } else {
      out.push({ role, content: String(m.content || '') });
    }
  }
  if (out.length && out[0].role === 'assistant') out.unshift({ role: 'user', content: 'تابع المحادثة السابقة.' });
  return out;
}

function buildRequest(provider, messages, maxTokens) {
  const system = messages.filter((m) => m.role === 'system').map((m) => m.content).join('\n\n');
  const turns = mergeTurns(messages.filter((m) => m.role !== 'system'));
  const headers = { 'Content-Type': 'application/json' };
  let url = provider.url;
  let body;

  if (provider.protocol === 'gemini') {
    headers['x-goog-api-key'] = provider.key;
    url = url.replace(/\/+$/, '') + '/models/' + provider.model + ':generateContent';
    body = {
      contents: turns.map((t) => ({ role: t.role === 'assistant' ? 'model' : 'user', parts: [{ text: t.content }] })),
      generationConfig: { temperature: 0.3, maxOutputTokens: maxTokens },
    };
    if (system) body.systemInstruction = { parts: [{ text: system }] };
  } else if (provider.protocol === 'anthropic') {
    headers['x-api-key'] = provider.key;
    headers['anthropic-version'] = '2023-06-01';
    body = { model: provider.model, max_tokens: maxTokens, temperature: 0.3, messages: turns };
    if (system) body.system = system;
  } else {
    headers['Authorization'] = 'Bearer ' + provider.key;
    if (provider.id === 'openrouter') {
      headers['HTTP-Referer'] = 'https://deskmate.app';
      headers['X-Title'] = 'DeskMate';
    }
    body = {
      model: provider.model,
      messages: system ? [{ role: 'system', content: system }].concat(turns) : turns,
      temperature: 0.3,
      max_tokens: maxTokens,
      stream: false,
    };
  }
  return { url, headers, body };
}

function extractText(provider, json) {
  if (!json) return '';
  if (provider.protocol === 'gemini') {
    const parts = json?.candidates?.[0]?.content?.parts || [];
    return parts.map((p) => p.text || '').join('').trim();
  }
  if (provider.protocol === 'anthropic') {
    return (json.content || []).filter((p) => p.type === 'text').map((p) => p.text).join('').trim();
  }
  const content = json?.choices?.[0]?.message?.content;
  if (typeof content === 'string') return content.trim();
  if (Array.isArray(content)) return content.map((c) => c.text || '').join('').trim();
  return '';
}

function errorText(json, raw) {
  if (json && json.error) {
    if (typeof json.error === 'string') return json.error;
    if (json.error.message) return String(json.error.message);
  }
  if (json && json.message) return String(json.message);
  return String(raw || '').slice(0, 200);
}

async function callProvider(provider, messages, maxTokens) {
  const { url, headers, body } = buildRequest(provider, messages, maxTokens);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), UPSTREAM_TIMEOUT_MS);
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers,
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    const raw = await res.text();
    let json = null;
    try {
      json = JSON.parse(raw);
    } catch (_) {
      /* ليست JSON */
    }
    if (!res.ok) {
      const kind =
        res.status === 429 ? 'rate' : res.status === 401 || res.status === 403 || res.status === 402 ? 'auth' : res.status >= 500 ? 'server' : 'bad';
      const retryAfter = Number(res.headers.get('retry-after') || 0) * 1000;
      const err = new Error(errorText(json, raw) || 'HTTP ' + res.status);
      err.kind = kind;
      err.retryAfterMs = retryAfter;
      err.status = res.status;
      throw err;
    }
    const text = extractText(provider, json);
    if (!text) {
      const err = new Error('رد فارغ');
      err.kind = 'unknown';
      throw err;
    }
    return text;
  } catch (e) {
    if (e.name === 'AbortError') {
      const err = new Error('انتهت مدة الانتظار');
      err.kind = 'net';
      throw err;
    }
    if (!e.kind) e.kind = 'net';
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

async function chat(messages, modelOverride, providerId, maxTokens) {
  const configured = PROVIDERS.filter((p) => p.key && p.url);
  if (!configured.length) {
    return { ok: false, status: 503, message: 'مفيش مزوّد مضبوط على السيرفر (ضع مفتاحاً واحداً على الأقل في متغيّرات البيئة).', attempts: [] };
  }
  const pinned = providerId ? configured.filter((p) => p.id === providerId) : configured;
  const ready = pinned.filter((p) => !coolingDown(p.id));
  const candidates = ready.length ? ready : pinned.slice().sort((a, b) => (cooldownUntil.get(a.id) || 0) - (cooldownUntil.get(b.id) || 0));

  const attempts = [];
  for (const provider of candidates) {
    const used = modelOverride ? Object.assign({}, provider, { model: modelOverride }) : provider;
    try {
      const text = await callProvider(used, messages, maxTokens);
      cooldownUntil.delete(provider.id);
      lastError.delete(provider.id);
      return { ok: true, text, provider: provider.id, model: used.model, attempts };
    } catch (e) {
      cool(provider.id, e.kind, e.retryAfterMs);
      lastError.set(provider.id, e.message);
      attempts.push({ provider: provider.id, error: e.message });
      console.warn('[fallback] ' + provider.id + ' -> ' + (e.status || '') + ' ' + e.message);
    }
  }
  return { ok: false, status: 429, message: 'كل المزوّدين مشغولين أو فشلوا الآن.', attempts };
}

// ===== HTTP =====

function send(res, status, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

function authorized(req) {
  const header = req.headers['authorization'] || '';
  const bearer = header.startsWith('Bearer ') ? header.slice(7).trim() : '';
  const direct = (req.headers['x-deskmate-token'] || '').toString().trim();
  const given = bearer || direct;
  if (given.length !== TOKEN.length) return false;
  let diff = 0;
  for (let i = 0; i < TOKEN.length; i += 1) diff |= given.charCodeAt(i) ^ TOKEN.charCodeAt(i);
  return diff === 0;
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > MAX_BODY_BYTES) {
        reject(new Error('too-large'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

const server = http.createServer(async (req, res) => {
  const ip = (req.headers['x-forwarded-for'] || req.socket.remoteAddress || 'unknown').toString().split(',')[0].trim();
  const url = new URL(req.url, 'http://localhost');

  if (req.method === 'GET' && (url.pathname === '/health' || url.pathname === '/')) {
    const list = PROVIDERS.map((p) => ({ id: p.id, protocol: p.protocol, model: p.model, hasKey: Boolean(p.key), coolingDown: coolingDown(p.id), lastError: lastError.get(p.id) || null }));
    return send(res, 200, { ok: true, service: 'deskmate-proxy', providers: list, order: list.map((p) => p.id) });
  }

  if (url.pathname !== '/v1/chat' && url.pathname !== '/chat') {
    return send(res, 404, { error: { message: 'not found' } });
  }
  if (req.method !== 'POST') return send(res, 405, { error: { message: 'method not allowed' } });
  if (!authorized(req)) return send(res, 401, { error: { message: 'unauthorized' } });
  if (rateLimited(ip)) return send(res, 429, { error: { message: 'too many requests' } });

  let payload;
  try {
    const raw = await readBody(req);
    payload = JSON.parse(raw || '{}');
  } catch (e) {
    return send(res, e.message === 'too-large' ? 413 : 400, { error: { message: 'bad request' } });
  }

  const messages = Array.isArray(payload.messages) ? payload.messages.filter((m) => m && typeof m.content === 'string') : [];
  if (!messages.length) return send(res, 400, { error: { message: 'messages مطلوبة' } });

  const maxTokens = Math.min(Math.max(Number(payload.max_tokens) || 900, 1), 4000);
  const result = await chat(messages, payload.model ? String(payload.model) : '', payload.provider ? String(payload.provider) : '', maxTokens);

  if (!result.ok) {
    return send(res, result.status, { error: { message: result.message }, attempts: result.attempts });
  }
  // شكل OpenAI حتى يقرأه التطبيق بلا حالات خاصة
  return send(res, 200, {
    choices: [{ index: 0, message: { role: 'assistant', content: result.text }, finish_reason: 'stop' }],
    provider: result.provider,
    model: result.model,
    attempts: result.attempts,
  });
});

server.listen(PORT, () => {
  const ready = PROVIDERS.filter((p) => p.key && p.url).map((p) => p.id);
  console.log('[deskmate-proxy] listening on :' + PORT);
  console.log('[deskmate-proxy] providers with keys: ' + (ready.length ? ready.join(', ') : 'none — ضع مفتاحاً واحداً على الأقل'));
  if (!ready.length) console.warn('[deskmate-proxy] warning: no provider keys set; requests will return 503');
});
