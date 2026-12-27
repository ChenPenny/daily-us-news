/**
 * Daily US News English — Self-hosted Web Push Backend (Cloudflare Worker + KV)
 * Zero external dependencies. Implements VAPID (RFC 8292) & aes128gcm (RFC 8291).
 *
 * Required KV binding:
 *   SUBS             -> Cloudflare KV namespace storing push subscriptions
 *
 * Required Secrets / Environment Variables:
 *   VAPID_PUBLIC_KEY -> base64url-encoded 65-byte uncompressed P-256 public key
 *   VAPID_PRIVATE_KEY-> base64url-encoded 32-byte P-256 private scalar (d)
 *   VAPID_SUBJECT    -> e.g. "mailto:your-email@example.com"
 *   SEND_SECRET      -> random secret token used by GitHub Actions POST /send
 *   ALLOWED_ORIGIN   -> optional, defaults to "https://chenpenny.github.io"
 */

const enc = (s) => new TextEncoder().encode(s);

function concat(...arrays) {
  const total = arrays.reduce((sum, a) => sum + a.length, 0);
  const out = new Uint8Array(total);
  let offset = 0;
  for (const a of arrays) {
    out.set(a, offset);
    offset += a.length;
  }
  return out;
}

function bytesToB64u(bytes) {
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function b64uToBytes(str) {
  const pad = "=".repeat((4 - (str.length % 4)) % 4);
  const bin = atob(str.replace(/-/g, "+").replace(/_/g, "/") + pad);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function hmacSha256(keyBytes, dataBytes) {
  const key = await crypto.subtle.importKey(
    "raw",
    keyBytes,
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  return new Uint8Array(await crypto.subtle.sign("HMAC", key, dataBytes));
}

async function hkdf(salt, ikm, info, length) {
  const prk = await hmacSha256(salt.length ? salt : new Uint8Array(32), ikm);
  const t1 = await hmacSha256(prk, concat(info, new Uint8Array([0x01])));
  return t1.slice(0, length);
}

async function sha256Hex(str) {
  const buf = await crypto.subtle.digest("SHA-256", enc(str));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function importVapidPrivateKey(pubKeyB64u, privKeyB64u) {
  const pubRaw = b64uToBytes(pubKeyB64u);
  const privRaw = b64uToBytes(privKeyB64u);
  if (pubRaw.length !== 65 || pubRaw[0] !== 0x04) {
    throw new Error("VAPID_PUBLIC_KEY must be a 65-byte uncompressed P-256 key (base64url).");
  }
  if (privRaw.length !== 32) {
    throw new Error("VAPID_PRIVATE_KEY must be a 32-byte P-256 private scalar (base64url).");
  }
  const jwk = {
    kty: "EC",
    crv: "P-256",
    x: bytesToB64u(pubRaw.slice(1, 33)),
    y: bytesToB64u(pubRaw.slice(33, 65)),
    d: bytesToB64u(privRaw),
    ext: true,
  };
  return crypto.subtle.importKey(
    "jwk",
    jwk,
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["sign"]
  );
}

async function buildVapidAuthHeader(endpoint, env, privateKey) {
  const aud = new URL(endpoint).origin;
  const exp = Math.floor(Date.now() / 1000) + 12 * 3600;
  const sub = env.VAPID_SUBJECT || "mailto:admin@example.com";
  const headerB64 = bytesToB64u(enc(JSON.stringify({ typ: "JWT", alg: "ES256" })));
  const payloadB64 = bytesToB64u(enc(JSON.stringify({ aud, exp, sub })));
  const unsigned = `${headerB64}.${payloadB64}`;
  const sig = new Uint8Array(
    await crypto.subtle.sign({ name: "ECDSA", hash: "SHA-256" }, privateKey, enc(unsigned))
  );
  return `vapid t=${unsigned}.${bytesToB64u(sig)}, k=${env.VAPID_PUBLIC_KEY}`;
}

async function encryptAes128Gcm(subscription, payloadObj) {
  const uaPub = b64uToBytes(subscription.keys.p256dh);
  const auth = b64uToBytes(subscription.keys.auth);

  const localKeys = await crypto.subtle.generateKey(
    { name: "ECDH", namedCurve: "P-256" },
    true,
    ["deriveBits"]
  );
  const asPub = new Uint8Array(await crypto.subtle.exportKey("raw", localKeys.publicKey));
  const uaKey = await crypto.subtle.importKey(
    "raw",
    uaPub,
    { name: "ECDH", namedCurve: "P-256" },
    false,
    []
  );
  const sharedSecret = new Uint8Array(
    await crypto.subtle.deriveBits({ name: "ECDH", public: uaKey }, localKeys.privateKey, 256)
  );

  const keyInfo = concat(enc("WebPush: info\0"), uaPub, asPub);
  const ikm = await hkdf(auth, sharedSecret, keyInfo, 32);

  const salt = crypto.getRandomValues(new Uint8Array(16));
  const cek = await hkdf(salt, ikm, enc("Content-Encoding: aes128gcm\0"), 16);
  const nonce = await hkdf(salt, ikm, enc("Content-Encoding: nonce\0"), 12);

  const plaintext = concat(enc(JSON.stringify(payloadObj)), new Uint8Array([0x02]));
  const aesKey = await crypto.subtle.importKey("raw", cek, "AES-GCM", false, ["encrypt"]);
  const ciphertext = new Uint8Array(
    await crypto.subtle.encrypt({ name: "AES-GCM", iv: nonce }, aesKey, plaintext)
  );

  const header = new Uint8Array(21 + asPub.length);
  header.set(salt, 0);
  new DataView(header.buffer).setUint32(16, 4096, false);
  header[20] = asPub.length;
  header.set(asPub, 21);

  return concat(header, ciphertext);
}

function corsHeaders(request, env) {
  const origin = request.headers.get("Origin") || "";
  const allowed = (env.ALLOWED_ORIGIN || "https://chenpenny.github.io").replace(/\/$/, "");
  const isLocal = origin.startsWith("http://localhost:") || origin.startsWith("http://127.0.0.1:");
  const allowOrigin = origin === allowed || isLocal ? origin : allowed;
  return {
    "Access-Control-Allow-Origin": allowOrigin,
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
    "Vary": "Origin",
  };
}

function jsonResp(data, status, headers) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", ...headers },
  });
}

export default {
  async fetch(request, env) {
    const cors = corsHeaders(request, env);
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: cors });
    }

    const url = new URL(request.url);
    const path = url.pathname.replace(/\/+$/, "") || "/";

    try {
      if (request.method === "GET" && path === "/health") {
        return jsonResp({ ok: true }, 200, cors);
      }

      if (request.method === "GET" && path === "/vapid-public-key") {
        if (!env.VAPID_PUBLIC_KEY) {
          return jsonResp({ error: "VAPID_PUBLIC_KEY is not configured" }, 500, cors);
        }
        return jsonResp({ publicKey: env.VAPID_PUBLIC_KEY }, 200, cors);
      }

      if (request.method === "POST" && path === "/subscribe") {
        const sub = await request.json();
        if (!sub || !sub.endpoint || !sub.keys || !sub.keys.p256dh || !sub.keys.auth) {
          return jsonResp({ error: "Invalid PushSubscription" }, 400, cors);
        }
        const id = "sub:" + (await sha256Hex(sub.endpoint));
        await env.SUBS.put(id, JSON.stringify({ ...sub, savedAt: new Date().toISOString() }));
        return jsonResp({ ok: true, id }, 200, cors);
      }

      if (request.method === "POST" && path === "/unsubscribe") {
        const body = await request.json();
        if (!body || !body.endpoint) {
          return jsonResp({ error: "Missing endpoint" }, 400, cors);
        }
        const id = "sub:" + (await sha256Hex(body.endpoint));
        await env.SUBS.delete(id);
        return jsonResp({ ok: true }, 200, cors);
      }

      if (request.method === "POST" && path === "/send") {
        const authHeader = request.headers.get("Authorization") || "";
        if (!env.SEND_SECRET || authHeader !== `Bearer ${env.SEND_SECRET}`) {
          return jsonResp({ error: "Unauthorized" }, 401, cors);
        }

        const payload = await request.json();
        const message = {
          title: String(payload.title || "📖 每日英文新聞更新"),
          body: String(payload.body || "今天的新課程已經上架，點此開始學習！"),
          url: String(payload.url || "https://chenpenny.github.io/daily-us-news/"),
        };

        const privateKey = await importVapidPrivateKey(env.VAPID_PUBLIC_KEY, env.VAPID_PRIVATE_KEY);

        let sent = 0;
        let removed = 0;
        let failed = 0;
        let cursor = undefined;
        const errors = [];

        do {
          const list = await env.SUBS.list({ prefix: "sub:", cursor });
          for (const key of list.keys) {
            const raw = await env.SUBS.get(key.name);
            if (!raw) continue;
            const sub = JSON.parse(raw);
            try {
              const bodyBytes = await encryptAes128Gcm(sub, message);
              const vapidAuth = await buildVapidAuthHeader(sub.endpoint, env, privateKey);
              const res = await fetch(sub.endpoint, {
                method: "POST",
                headers: {
                  "Authorization": vapidAuth,
                  "Content-Encoding": "aes128gcm",
                  "Content-Type": "application/octet-stream",
                  "TTL": "86400",
                },
                body: bodyBytes,
              });
              if (res.status >= 200 && res.status < 300) {
                sent++;
              } else if (res.status === 404 || res.status === 410) {
                await env.SUBS.delete(key.name);
                removed++;
              } else {
                failed++;
                const t = await res.text().catch(() => "");
                errors.push(`${res.status}: ${t.slice(0, 120)}`);
              }
            } catch (err) {
              failed++;
              errors.push(String(err).slice(0, 120));
            }
          }
          cursor = list.list_complete ? undefined : list.cursor;
        } while (cursor);

        return jsonResp({ ok: true, sent, removed, failed, errors: errors.slice(0, 5) }, 200, cors);
      }

      return jsonResp({ error: "Not found" }, 404, cors);
    } catch (err) {
      return jsonResp({ error: String(err) }, 500, cors);
    }
  },
};
