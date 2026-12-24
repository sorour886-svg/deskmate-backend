// DeskMate proxy for Cloudflare Workers
// Same behavior as server/server.js: PROXY_TOKEN auth, multi-provider fallback, cooldown.
// Keys live only in Worker secrets (env), never in this code.

const PROVIDERS = [
 { id: 'groq', protocol: 'openai', url: 'https://api.groq.com/openai/v1/chat/completions', model: 'openai/gpt-oss-120b', keyEnv: 'GROQ_API_KEY' },
 { id: 'cloudflare', protocol: 'openai', url: 'https://api.cloudflare.com/client/v4/accounts/${CLOUDFLARE_ACCOUNT_ID}/ai/v1/chat/completions', model: '@cf/meta/llama-3.3-70b-instruct-fp8-fast', keyEnv: 'CLOUDFLARE_API_TOKEN' },
 { id: 'gemini', protocol: 'gemini', url: 'https://generativelanguage.googleapis.com/v1beta', model: 'gemini-2.5-flash', keyEnv: 'GEMINI_API_KEY' },
 { id: 'openrouter', protocol: 'openai', url: 'https://openrouter.ai/api/v1/chat/completions', model: 'openrouter/free', keyEnv: 'OPENROUTER_API_KEY' },
 { id: 'cerebras', protocol: 'openai', url: 'https://api.cerebras.ai/v1/chat/completions', model: 'gpt-oss-120b', keyEnv: 'CEREBRAS_API_KEY' },
 { id: 'mistral', protocol: 'openai', url: 'https://api.mistral.ai/v1/chat/completions', model: 'mistral-small-latest', keyEnv: 'MISTRAL_API_KEY' },
 { id: 'deepseek', protocol: 'openai', url: 'https://api.deepseek.com/v1/chat/completions', model: 'deepseek-v4-flash', keyEnv: 'DEEPSEEK_API_KEY' },
 { id: 'anthropic', protocol: 'anthropic', url: 'https://api.anthropic.com/v1/messages', model: 'claude-haiku-5-5', keyEnv: 'ANTHROPIC_API_KEY' },
];

// Per-isolate cooldown + rate limit state (best effort; Workers isolates are short lived).
const cooldownUntil = new Map();
const lastError = new Map();
const hits = new Map();
const RATE_WINDOW_MS = 5 * 60 * 1000;
const MAX_BODY_BYTES = 8 * 1024 * 1024; // PDFs/صور: حتى 8 ميجا
const UPSTREAM_TIMEOUT_MS = 45000;

function coolingDown(id) {
 return (cooldownUntil.get(id) || 0) > Date.now();
}

function cool(id, kind, retryAfterMs) {
 const table = { rate: Math.max(retryAfterMs || 0, 60000), auth: 1800000, bad: 300000, server: 45000, net: 20000, unknown: 30000 };
 cooldownUntil.set(id, Date.now() + (table[kind] || table.unknown));
}

function rateLimited(ip, limit) {
 const now = Date.now();
 const rec = hits.get(ip) || { start: now, count: 0 };
 if (now - rec.start > RATE_WINDOW_MS) { rec.start = now; rec.count = 0; }
 rec.count += 1;
 hits.set(ip, rec);
 return rec.count > limit;
}

function expandEnv(value, env) {
 return String(value).replace(/\$\{([A-Z0-9_]+)\}/g, (_, name) => env[name] || '');
}

function loadProviders(env) {
 const order = String(env.AI_ORDER || '').split(',').map((s) => s.trim()).filter(Boolean);
 let list = PROVIDERS.map((p) => ({
 id: p.id,
 protocol: p.protocol,
 url: expandEnv(p.url, env),
 model: env['MODEL_' + p.id.toUpperCase()] || p.model,
 key: String(env[p.keyEnv] || '').trim(),
 keyEnv: p.keyEnv,
 }));
 if (order.length) {
 list = list.slice().sort((a, b) => {
 const ia = order.indexOf(a.id);
 const ib = order.indexOf(b.id);
 return (ia < 0 ? 999 : ia) - (ib < 0 ? 999 : ib);
 });
 }
 return list;
}

// يحوّل محتوى الرسالة (نص أو أجزاء OpenAI المتعددة) إلى أجزاء موحّدة:
// { type:'text', text } أو { type:'image', mimeType, data }
function toParts(content) {
 if (Array.isArray(content)) {
 const parts = [];
 for (const part of content) {
 if (!part) continue;
 if (part.type === 'text' && typeof part.text === 'string') parts.push({ type: 'text', text: part.text });
 else if (part.type === 'image_url') {
 const url = (part.image_url && (part.image_url.url || part.image_url)) || '';
 const m = /^data:([^;]+);base64,(.+)$/.exec(String(url));
 if (m) parts.push({ type: 'image', mimeType: m[1], data: m[2] });
 }
 }
 return parts;
 }
 return [{ type: 'text', text: String(content || '') }];
}

function mergeTurns(messages) {
 const out = [];
 for (const m of messages) {
 const role = m.role === 'assistant' ? 'assistant' : 'user';
 const parts = toParts(m.content);
 if (out.length && out[out.length - 1].role === role) {
 out[out.length - 1].parts = out[out.length - 1].parts.concat(parts);
 } else {
 out.push({ role, parts });
 }
 }
 if (out.length && out[0].role === 'assistant') out.unshift({ role: 'user', parts: [{ type: 'text', text: 'تابع المحادثة السابقة.' }] });
 return out;
}

function textOf(turn) {
 return turn.parts.filter((p) => p.type === 'text').map((p) => p.text).join('\n\n');
}

function buildRequest(provider, messages, maxTokens) {
 const system = messages
 .filter((m) => m.role === 'system')
 .map((m) => (typeof m.content === 'string' ? m.content : toParts(m.content).filter((p) => p.type === 'text').map((p) => p.text).join('\n\n')))
 .join('\n\n');
 const turns = mergeTurns(messages.filter((m) => m.role !== 'system'));
 const headers = { 'Content-Type': 'application/json' };
 let url = provider.url;
 let body;

 if (provider.protocol === 'gemini') {
 headers['x-goog-api-key'] = provider.key;
 url = url.replace(/\/+$/, '') + '/models/' + provider.model + ':generateContent';
 body = {
 contents: turns.map((t) => ({
 role: t.role === 'assistant' ? 'model' : 'user',
 parts: t.parts.map((p) => (p.type === 'image'
 ? { inlineData: { mimeType: p.mimeType, data: p.data } }
 : { text: p.text })),
 })),
 generationConfig: { temperature: 0.3, maxOutputTokens: maxTokens },
 };
 if (system) body.systemInstruction = { parts: [{ text: system }] };
 } else if (provider.protocol === 'anthropic') {
 headers['x-api-key'] = provider.key;
 headers['anthropic-version'] = '2023-06-01';
 body = {
 model: provider.model,
 max_tokens: maxTokens,
 temperature: 0.3,
 messages: turns.map((t) => ({
 role: t.role,
 content: t.parts.map((p) => (p.type === 'image'
 ? { type: 'image', source: { type: 'base64', media_type: p.mimeType, data: p.data } }
 : { type: 'text', text: p.text })),
 })),
 };
 if (system) body.system = system;
 } else {
 headers['Authorization'] = 'Bearer ' + provider.key;
 if (provider.id === 'openrouter') {
 headers['HTTP-Referer'] = 'https://deskmate.app';
 headers['X-Title'] = 'DeskMate';
 }
 const openAiTurns = turns.map((t) => ({
 role: t.role,
 content: t.parts.length === 1 && t.parts[0].type === 'text'
 ? t.parts[0].text
 : t.parts.map((p) => (p.type === 'image'
 ? { type: 'image_url', image_url: { url: 'data:' + p.mimeType + ';base64,' + p.data } }
 : { type: 'text', text: p.text })),
 }));
 body = {
 model: provider.model,
 messages: system ? [{ role: 'system', content: system }].concat(openAiTurns) : openAiTurns,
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
 const parts = (json.candidates && json.candidates[0] && json.candidates[0].content && json.candidates[0].content.parts) || [];
 return parts.map((p) => p.text || '').join('').trim();
 }
 if (provider.protocol === 'anthropic') {
 return (json.content || []).filter((p) => p.type === 'text').map((p) => p.text).join('').trim();
 }
 const c = json.choices && json.choices[0] && json.choices[0].message && json.choices[0].message.content;
 if (typeof c === 'string') return c.trim();
 if (Array.isArray(c)) return c.map((x) => x.text || '').join('').trim();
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
 const res = await fetch(url, { method: 'POST', headers, body: JSON.stringify(body), signal: controller.signal });
 const raw = await res.text();
 let json = null;
 try { json = JSON.parse(raw); } catch (_) { /* not json */ }
 if (!res.ok) {
 const kind = res.status === 429 ? 'rate' : (res.status === 401 || res.status === 403 || res.status === 402) ? 'auth' : res.status >= 500 ? 'server' : 'bad';
 const retryAfter = Number(res.headers.get('retry-after') || 0) * 1000;
 const err = new Error(errorText(json, raw) || 'HTTP ' + res.status);
 err.kind = kind; err.retryAfterMs = retryAfter; err.status = res.status;
 throw err;
 }
 const text = extractText(provider, json);
 if (!text) { const err = new Error('رد فارغ'); err.kind = 'unknown'; throw err; }
 return text;
 } catch (e) {
 if (e.name === 'AbortError') { const err = new Error('انتهت مدة الانتظار'); err.kind = 'net'; throw err; }
 if (!e.kind) e.kind = 'net';
 throw e;
 } finally {
 clearTimeout(timer);
 }
}

async function chat(providers, messages, modelOverride, providerId, maxTokens) {
 const configured = providers.filter((p) => p.key && p.url);
 if (!configured.length) return { ok: false, status: 503, message: 'مفيش مزوّد مضبوط على السيرفر (ضع مفتاحاً واحداً على الأقل في الأسرار).', attempts: [] };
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
 }
 }
 return { ok: false, status: 429, message: 'كل المزوّدين مشغولين أو فشلوا الآن.', attempts };
}

function pcmToWav(base64, sampleRate) {
 const bin = atob(base64);
 const len = bin.length;
 const pcm = new Uint8Array(len);
 for (let i = 0; i < len; i += 1) pcm[i] = bin.charCodeAt(i);
 const header = new ArrayBuffer(44);
 const view = new DataView(header);
 const writeStr = (off, s) => { for (let i = 0; i < s.length; i += 1) view.setUint8(off + i, s.charCodeAt(i)); };
 writeStr(0, 'RIFF');
 view.setUint32(4, 36 + len, true);
 writeStr(8, 'WAVE');
 writeStr(12, 'fmt ');
 view.setUint32(16, 16, true);
 view.setUint16(20, 1, true);
 view.setUint16(22, 1, true);
 view.setUint32(24, sampleRate, true);
 view.setUint32(28, sampleRate * 2, true);
 view.setUint16(32, 2, true);
 view.setUint16(34, 16, true);
 writeStr(36, 'data');
 view.setUint32(40, len, true);
 const out = new Uint8Array(44 + len);
 out.set(new Uint8Array(header), 0);
 out.set(pcm, 44);
 return out;
}

function send(status, obj, extraHeaders) {
 return new Response(JSON.stringify(obj), {
 status,
 headers: Object.assign({
 'Content-Type': 'application/json; charset=utf-8',
 'Cache-Control': 'no-store',
 }, extraHeaders || {}),
 });
}

function authorized(request, token) {
 const header = request.headers.get('authorization') || '';
 const bearer = header.startsWith('Bearer ') ? header.slice(7).trim() : '';
 const direct = (request.headers.get('x-deskmate-token') || '').trim();
 const given = bearer || direct;
 if (!token || given.length !== token.length) return false;
 let diff = 0;
 for (let i = 0; i < token.length; i += 1) diff |= given.charCodeAt(i) ^ token.charCodeAt(i);
 return diff === 0;
}

export default {
 async fetch(request, env) {
 const token = String(env.PROXY_TOKEN || '').trim();
 const providers = loadProviders(env);
 const url = new URL(request.url);
 const ip = request.headers.get('cf-connecting-ip') || 'unknown';

 if (request.method === 'GET' && (url.pathname === '/health' || url.pathname === '/')) {
 const list = providers.map((p) => ({
 id: p.id, protocol: p.protocol, model: p.model,
 hasKey: Boolean(p.key), coolingDown: coolingDown(p.id), lastError: lastError.get(p.id) || null,
 }));
 return send(200, { ok: true, service: 'deskmate-proxy', runtime: 'cloudflare-workers', providers: list, order: list.map((p) => p.id) });
 }

 const isTranscribe = url.pathname === '/v1/transcribe' || url.pathname === '/transcribe';
 const isLiveToken = url.pathname === '/v1/live-token' || url.pathname === '/live-token';
 const isTts = url.pathname === '/v1/tts' || url.pathname === '/tts';
 if (!isTranscribe && !isTts && !isLiveToken && url.pathname !== '/v1/chat' && url.pathname !== '/chat') return send(404, { error: { message: 'not found' } });
 if (request.method !== 'POST') return send(405, { error: { message: 'method not allowed' } });
 if (!authorized(request, token)) return send(401, { error: { message: 'unauthorized' } });
 if (rateLimited(ip, Number(env.RATE_MAX || 60))) return send(429, { error: { message: 'too many requests' } });

 // ===== تفريغ صوتي (Whisper على Groq) =====
 if (isTranscribe) {
 const groqKey = String(env.GROQ_API_KEY || '').trim();
 if (!groqKey) return send(503, { error: { message: 'no transcription key' } });
 let form;
 try { form = await request.formData(); } catch (e) { return send(400, { error: { message: 'multipart مطلوب' } }); }
 const file = form.get('file');
 if (!file || typeof file === 'string') return send(400, { error: { message: 'file مطلوب' } });
 const upstream = new FormData();
 upstream.append('file', file, file.name || 'voice.m4a');
 upstream.append('model', String(env.WHISPER_MODEL || 'whisper-large-v3'));
 upstream.append('language', String(form.get('language') || 'ar'));
 upstream.append('response_format', 'json');
 let res;
 try {
 res = await fetch('https://api.groq.com/openai/v1/audio/transcriptions', {
 method: 'POST', headers: { Authorization: 'Bearer ' + groqKey }, body: upstream,
 });
 } catch (e) {
 return send(502, { error: { message: 'transcription network error' } });
 }
 const raw = await res.text();
 if (!res.ok) return send(res.status === 429 ? 429 : 502, { error: { message: 'transcription failed', detail: raw.slice(0, 300) } });
 let parsed = {};
 try { parsed = JSON.parse(raw); } catch (e) { }
 return send(200, { text: String(parsed.text || '').trim() });
 }

 // ===== صوت طبيعي بالعربي (Gemini TTS) — بيرجّع WAV جاهز للتشغيل =====
 if (isTts) {
 const key = String(env.GEMINI_API_KEY || '').trim();
 if (!key) return send(503, { error: { message: 'no tts key' } });
 let body = {};
 try { body = JSON.parse((await request.text()) || '{}'); } catch (e) { return send(400, { error: { message: 'bad request' } }); }
 const text = String(body.text || '').slice(0, 900).trim();
 if (!text) return send(400, { error: { message: 'text مطلوب' } });
 const voice = String(body.voice || env.TTS_VOICE || 'Kore');
 const style = String(body.style || 'Egyptian Arabic, Cairo, a young man talking to a friend - warm, relaxed, conversational, not formal.');
 const models = [
 String(env.TTS_MODEL || '').trim(),
 'gemini-2.5-flash-preview-tts',
 'gemini-2.5-pro-preview-tts',
 'gemini-2.0-flash-preview-tts',
 ].filter(Boolean);
 let lastDetail = '';
 for (const model of models) {
 try {
 const res = await fetch('https://generativelanguage.googleapis.com/v1beta/models/' + model + ':generateContent', {
 method: 'POST',
 headers: { 'x-goog-api-key': key, 'Content-Type': 'application/json' },
 body: JSON.stringify({
 contents: [{ parts: [{ text: style + '\n\n' + text }] }],
 generationConfig: {
 responseModalities: ['AUDIO'],
 speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: voice } } },
 },
 }),
 });
 const raw = await res.text();
 if (!res.ok) { lastDetail = model + ': ' + raw.slice(0, 180); continue; }
 let parsed = {};
 try { parsed = JSON.parse(raw); } catch (e) { lastDetail = model + ': bad json'; continue; }
 const cand = (parsed.candidates && parsed.candidates[0]) || null;
 const parts = (cand && cand.content && cand.content.parts) || [];
 let audio = null;
 for (const p of parts) {
 const d = p.inlineData || p.inline_data;
 if (d && d.data) { audio = d; break; }
 }
 if (!audio) { lastDetail = model + ': no audio (' + String(cand && cand.finishReason) + ')'; continue; }
 // معدل العيّنة الحقيقي من Gemini نفسه (audio/L16;codec=pcm;rate=24000) — مش تخمين
 const mime = String(audio.mimeType || audio.mime_type || '');
 const rateMatch = /rate=(\d+)/i.exec(mime);
 const rate = rateMatch ? Number(rateMatch[1]) : Number(env.TTS_SAMPLE_RATE || 24000);
 const wav = pcmToWav(audio.data, rate);
 return new Response(wav, {
 status: 200,
 headers: {
 'Content-Type': 'audio/wav',
 'Content-Length': String(wav.byteLength),
 'Cache-Control': 'no-store',
 'X-DeskMate-Model': model,
 'X-DeskMate-Voice': voice,
 'X-DeskMate-Rate': String(rate),
 },
 });
 } catch (e) {
 lastDetail = model + ': ' + String((e && e.message) || e);
 }
 }
 return send(502, { error: { message: 'tts failed', detail: lastDetail.slice(0, 300) } });
 }

 // ===== توكن مؤقت لجلسة Gemini Live (الصوت اللحظي) =====
 if (isLiveToken) {
 const liveKey = String(env.GEMINI_API_KEY || '').trim();
 if (!liveKey) return send(503, { error: { message: 'no live key' } });
 const liveModel = String(env.LIVE_MODEL || 'gemini-live-1');
 const liveMinutes = Math.min(Math.max(Number(env.LIVE_TOKEN_MINUTES) || 30, 1), 1440);
 const nowMs = Date.now();
 const iso = (ms) => new Date(ms).toISOString().replace(/\.000Z$/, 'Z');
 const expireTime = iso(nowMs + liveMinutes * 60000);
 const newSessionExpireTime = iso(nowMs + 60000);
 const baseBody = { uses: 1, expireTime, newSessionExpireTime };
 const constrainedBody = Object.assign({}, baseBody, {
 bidiGenerateContentSetup: { model: 'models/' + liveModel },
 });
 const callUpstream = async (payloadBody) => {
 const r = await fetch('https://generativelanguage.googleapis.com/v1beta/auth_tokens', {
 method: 'POST',
 headers: { 'x-goog-api-key': liveKey, 'Content-Type': 'application/json' },
 body: JSON.stringify(payloadBody),
 });
 return { ok: r.ok, status: r.status, raw: await r.text() };
 };
 let attempt;
 let constrained = true;
 try {
 attempt = await callUpstream(constrainedBody);
 if (!attempt.ok && attempt.status === 400) {
 constrained = false;
 attempt = await callUpstream(baseBody);
 }
 } catch (e) {
 return send(502, { error: { message: 'live token network error' } });
 }
 if (!attempt.ok) return send(attempt.status === 429 ? 429 : 502, { error: { message: 'live token failed', detail: attempt.raw.slice(0, 300) } });
 let liveParsed = {};
 try { liveParsed = JSON.parse(attempt.raw); } catch (e) { }
 const liveToken = String(liveParsed.name || liveParsed.token || '');
 if (!liveToken) return send(502, { error: { message: 'live token missing', detail: attempt.raw.slice(0, 300) } });
 const wsBase = 'wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContentConstrained';
 return send(200, {
 token: liveToken,
 wsUrl: wsBase + '?access_token=' + encodeURIComponent(liveToken),
 model: liveModel,
 expiresAt: expireTime,
 newSessionExpiresAt: newSessionExpireTime,
 constrained,
 uses: 1,
 });
 }

 let payload;
 try {
 const raw = await request.text();
 if (raw.length > MAX_BODY_BYTES) return send(413, { error: { message: 'bad request' } });
 payload = JSON.parse(raw || '{}');
 } catch (e) {
 return send(400, { error: { message: 'bad request' } });
 }

 const messages = Array.isArray(payload.messages)
 ? payload.messages.filter((m) => m && (typeof m.content === 'string' || Array.isArray(m.content)))
 : [];
 if (!messages.length) return send(400, { error: { message: 'messages مطلوبة' } });

 const maxTokens = Math.min(Math.max(Number(payload.max_tokens) || 900, 1), 4000);
 const result = await chat(providers, messages, payload.model ? String(payload.model) : '', payload.provider ? String(payload.provider) : '', maxTokens);

 if (!result.ok) return send(result.status, { error: { message: result.message }, attempts: result.attempts });

 return send(200, {
 choices: [{ index: 0, message: { role: 'assistant', content: result.text }, finish_reason: 'stop' }],
 provider: result.provider,
 model: result.model,
 attempts: result.attempts,
 });
 },
};

