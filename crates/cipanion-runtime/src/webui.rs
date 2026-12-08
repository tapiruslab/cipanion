//! Zero-dependency embedded Web UI & Progressive Web App assets for Cipanion Studio.

/// Build-time edition label (`"standard"`, `"edge"`, or `"server"`).
pub const EDITION_NAME: &str = if cfg!(all(feature = "edge", not(feature = "studio-ui"))) {
    "edge"
} else if cfg!(all(feature = "server-engine", not(feature = "studio-ui"))) {
    "server"
} else {
    "standard"
};

/// Complete single-file HTML/CSS/JS application served at `GET /` and `GET /index.html`.
#[cfg(feature = "studio-ui")]
pub const INDEX_HTML: &str = include_str!("webui.html");

/// Minimal headless status page when compiled without `studio-ui` (`edge` / `server` headless builds).
#[cfg(not(feature = "studio-ui"))]
pub const INDEX_HTML: &str = concat!(
    "<!doctype html><html><head><meta charset='utf-8'><title>Cipanion Headless</title></head>",
    "<body style='font-family:system-ui;background:#0a0a0a;color:#e5e7eb;padding:24px'>",
    "<h2>Cipanion v",
    env!("CARGO_PKG_VERSION"),
    " (Headless)</h2>",
    "<p>API active on OpenAI <code>/v1/*</code>, Anthropic <code>/v1/messages</code>, Ollama <code>/api/*</code>, <code>/health</code>, and <code>/metrics</code>.</p>",
    "</body></html>"
);

/// Web App Manifest served at `GET /manifest.webmanifest` for standalone desktop/mobile PWA install.
pub const MANIFEST_JSON: &str = r##"{
  "id": "/",
  "name": "Cipanion Studio",
  "short_name": "Cipanion",
  "description": "Zero-dependency local & 3-tier NVMe AI Studio with Model Hub, Hybrid RAG, and TAP System-1.",
  "start_url": "/",
  "scope": "/",
  "display": "standalone",
  "background_color": "#0a0a0a",
  "theme_color": "#1c1d31",
  "orientation": "any",
  "categories": ["productivity", "developer", "utilities"],
  "icons": [
    {
      "src": "/icons/icon-192.png",
      "sizes": "192x192",
      "type": "image/png",
      "purpose": "any"
    },
    {
      "src": "/icons/icon-192.png",
      "sizes": "192x192",
      "type": "image/png",
      "purpose": "maskable"
    },
    {
      "src": "/icons/icon-512.png",
      "sizes": "512x512",
      "type": "image/png",
      "purpose": "any"
    },
    {
      "src": "/icons/icon-512.png",
      "sizes": "512x512",
      "type": "image/png",
      "purpose": "maskable"
    }
  ]
}"##;

/// Minimal offline-capable Service Worker served at `GET /sw.js`.
/// Caches only the Studio shell assets and never intercepts live AI/API/SSE endpoints.
pub const SERVICE_WORKER_JS: &str = concat!(
    "const CACHE_NAME = \"cipanion-studio-shell-v22-",
    env!("CARGO_PKG_VERSION"),
    "\";\n",
    r#"const SHELL_ASSETS = ["./", "./manifest.webmanifest", "./icons/icon-192.png", "./icons/icon-512.png"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_ASSETS).catch(() => {})).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (
    url.pathname.startsWith("/api/") ||
    url.pathname.startsWith("/v1/") ||
    url.pathname === "/metrics" ||
    url.pathname === "/health" ||
    url.pathname === "/mcp" ||
    url.pathname === "/systemone"
  ) {
    return;
  }
  event.respondWith(
    fetch(req, { cache: "no-store" })
      .then((res) => {
        if (res && res.ok) {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, copy)).catch(() => {});
        }
        return res;
      })
      .catch(() => caches.match(req).then((hit) => hit || caches.match("./")))
  );
});
"#
);

/// Official 192x192 PNG app icon served at `GET /icons/icon-192.png`.
#[cfg(feature = "studio-ui")]
pub const ICON_192_PNG: &[u8] = include_bytes!("assets/icon-192.png");
#[cfg(not(feature = "studio-ui"))]
pub const ICON_192_PNG: &[u8] = &[];

/// Official 512x512 PNG app icon served at `GET /icons/icon-512.png`.
#[cfg(feature = "studio-ui")]
pub const ICON_512_PNG: &[u8] = include_bytes!("assets/icon-512.png");
#[cfg(not(feature = "studio-ui"))]
pub const ICON_512_PNG: &[u8] = &[];

