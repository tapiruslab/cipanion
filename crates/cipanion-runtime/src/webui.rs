//! Zero-dependency embedded Web UI assets for Cipanion Studio (`GET /`).

/// Complete single-file HTML/CSS/JS application served at `GET /` and `GET /index.html`.
pub const INDEX_HTML: &str = include_str!("webui.html");
