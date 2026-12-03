//! Zero-dependency Engine Update Checker & SHA-256-Verified Self-Updater.
//!
//! - Checks the lightweight official version feed (`https://tapirusdb.com/cipanion/version.json`)
//!   with automatic fallback to GitHub Releases (`releases/latest`) via OS `curl` / `curl.exe`.
//! - Caches results for 6 hours to avoid startup latency or network chatter.
//! - Respects `CIPANION_NO_UPDATE_CHECK=1` for strictly offline / air-gapped deployments.
//! - Supports `CIPANION_UPDATE_FEED_URL` for custom enterprise mirrors or local testing.
//! - Executes self-updates exclusively through the official SHA-256-verifying installers
//!   (`install.ps1` on Windows, `install.sh` on macOS/Linux) with strict semver validation.

use std::cmp::Ordering;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::error::{Result, RuntimeError};
use crate::json::{JsonValue, json_string, parse_json};

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const DEFAULT_UPDATE_FEED_URL: &str = "https://tapirusdb.com/cipanion/version.json";
pub const GITHUB_LATEST_RELEASE_URL: &str =
    "https://api.github.com/repos/tapiruslab/cipanion/releases/latest";
pub const OFFICIAL_INSTALL_PS1: &str = "https://tapirusdb.com/cipanion/install.ps1";
pub const OFFICIAL_INSTALL_SH: &str = "https://tapirusdb.com/cipanion/install.sh";
pub const OFFICIAL_DOWNLOAD_PAGE: &str = "https://tapirusdb.com/cipanion";
const CACHE_TTL: Duration = Duration::from_secs(6 * 3600);

/// Structured engine update check snapshot returned by `GET /api/system/update-check` and CLI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateInfo {
    pub current_version: String,
    pub latest_version: String,
    pub min_pwa_engine_version: String,
    pub update_available: bool,
    pub released_at: String,
    pub release_url: String,
    pub download_page: String,
    pub notes_en: String,
    pub notes_bm: String,
    pub checked_at_unix: u64,
    pub source: String,
    pub error: Option<String>,
}

/// Result of launching a self-update operation (`POST /api/system/update` or `cipanion update`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelfUpdateReport {
    pub started: bool,
    pub from_version: String,
    pub to_version: String,
    pub detached: bool,
    pub message: String,
}

/// Thread-safe 6-hour in-memory cache for update checks.
pub struct UpdateCheckCache {
    slot: Mutex<Option<(Instant, UpdateInfo)>>,
}

impl Default for UpdateCheckCache {
    fn default() -> Self {
        Self::new()
    }
}

impl UpdateCheckCache {
    pub fn new() -> Self {
        Self {
            slot: Mutex::new(None),
        }
    }

    pub fn check(&self, force_refresh: bool) -> UpdateInfo {
        if !force_refresh
            && let Ok(guard) = self.slot.lock()
            && let Some((ts, ref info)) = *guard
            && ts.elapsed() < CACHE_TTL
        {
            return info.clone();
        }
        let fresh = check_for_updates_live();
        if let Ok(mut guard) = self.slot.lock() {
            *guard = Some((Instant::now(), fresh.clone()));
        }
        fresh
    }
}

/// Returns `true` when update checks are explicitly disabled via `CIPANION_NO_UPDATE_CHECK`.
pub fn is_update_check_disabled() -> bool {
    std::env::var("CIPANION_NO_UPDATE_CHECK")
        .ok()
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Parses a semver string (`v0.3.4`, `0.3.10-rc1`, etc.) into `(major, minor, patch)`.
pub fn parse_semver_triplet(raw: &str) -> Option<(u64, u64, u64)> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let core = trimmed.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    Some((major, minor, patch))
}

/// Strictly validates an exact `MAJOR.MINOR.PATCH` version string (safe for env/URL interpolation).
pub fn sanitize_strict_version(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let parts: Vec<&str> = trimmed.split('.').collect();
    if parts.len() != 3 {
        return None;
    }
    for p in &parts {
        if p.is_empty() || p.len() > 6 || !p.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
    }
    Some(format!("{}.{}.{}", parts[0], parts[1], parts[2]))
}

/// Compares two semantic version strings (`"0.3.4"` vs `"0.3.10"`).
pub fn compare_semver(a: &str, b: &str) -> Ordering {
    match (parse_semver_triplet(a), parse_semver_triplet(b)) {
        (Some(va), Some(vb)) => va.cmp(&vb),
        _ => a.trim().cmp(b.trim()),
    }
}

/// Returns `true` strictly when `latest` is a newer semver release than `current`.
pub fn is_newer_version(current: &str, latest: &str) -> bool {
    compare_semver(latest, current) == Ordering::Greater
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn curl_fetch_text(url: &str, timeout_secs: u32) -> Result<String> {
    let curl_bin = if cfg!(target_os = "windows") {
        "curl.exe"
    } else {
        "curl"
    };
    let timeout_str = timeout_secs.to_string();
    let out = Command::new(curl_bin)
        .args([
            "-fsSL",
            "--max-time",
            &timeout_str,
            "--connect-timeout",
            "4",
            "-H",
            "Accept: application/json",
            "-H",
            &format!("User-Agent: Cipanion/{CURRENT_VERSION}"),
            url,
        ])
        .output()
        .map_err(|e| RuntimeError::Http(format!("failed to invoke {curl_bin}: {e}")))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(RuntimeError::Http(format!(
            "HTTP fetch failed for {url}: {}",
            stderr.trim()
        )));
    }
    String::from_utf8(out.stdout)
        .map_err(|e| RuntimeError::Http(format!("non-UTF8 response from {url}: {e}")))
}

/// Parses `https://tapirusdb.com/cipanion/version.json` into [`UpdateInfo`].
pub fn parse_official_feed_json(raw_json: &str, current_version: &str) -> Result<UpdateInfo> {
    let val = parse_json(raw_json)?;
    let latest_raw = val
        .get("latest_version")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| RuntimeError::Http("missing latest_version in version feed".to_owned()))?;
    let latest_version = sanitize_strict_version(latest_raw).ok_or_else(|| {
        RuntimeError::Http(format!("invalid latest_version format: `{latest_raw}`"))
    })?;
    let min_pwa = val
        .get("min_pwa_engine_version")
        .and_then(JsonValue::as_str)
        .and_then(sanitize_strict_version)
        .unwrap_or_else(|| "0.3.4".to_owned());
    let released_at = val
        .get("released_at")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_owned();
    let release_url = val
        .get("release_url")
        .and_then(JsonValue::as_str)
        .filter(|s| s.starts_with("https://"))
        .map(str::to_owned)
        .unwrap_or_else(|| {
            format!("https://github.com/tapiruslab/cipanion/releases/tag/v{latest_version}")
        });
    let download_page = val
        .get("download_page")
        .and_then(JsonValue::as_str)
        .filter(|s| s.starts_with("https://"))
        .unwrap_or(OFFICIAL_DOWNLOAD_PAGE)
        .to_owned();
    let notes_en = val
        .get("notes_en")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_owned();
    let notes_bm = val
        .get("notes_bm")
        .and_then(JsonValue::as_str)
        .unwrap_or(&notes_en)
        .to_owned();

    let update_available = is_newer_version(current_version, &latest_version);
    Ok(UpdateInfo {
        current_version: current_version.to_owned(),
        latest_version,
        min_pwa_engine_version: min_pwa,
        update_available,
        released_at,
        release_url,
        download_page,
        notes_en,
        notes_bm,
        checked_at_unix: unix_now_secs(),
        source: "tapirusdb".to_owned(),
        error: None,
    })
}

/// Parses GitHub's `/repos/tapiruslab/cipanion/releases/latest` payload as a fallback.
pub fn parse_github_release_json(raw_json: &str, current_version: &str) -> Result<UpdateInfo> {
    let val = parse_json(raw_json)?;
    let tag = val
        .get("tag_name")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| RuntimeError::Http("missing tag_name in GitHub release".to_owned()))?;
    let latest_version = sanitize_strict_version(tag)
        .ok_or_else(|| RuntimeError::Http(format!("invalid GitHub tag_name `{tag}`")))?;
    let released_at = val
        .get("published_at")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .chars()
        .take(10)
        .collect::<String>();
    let release_url = val
        .get("html_url")
        .and_then(JsonValue::as_str)
        .filter(|s| s.starts_with("https://"))
        .map(str::to_owned)
        .unwrap_or_else(|| {
            format!("https://github.com/tapiruslab/cipanion/releases/tag/v{latest_version}")
        });
    let summary = val
        .get("name")
        .and_then(JsonValue::as_str)
        .unwrap_or("New Cipanion release available.")
        .to_owned();
    let update_available = is_newer_version(current_version, &latest_version);
    Ok(UpdateInfo {
        current_version: current_version.to_owned(),
        latest_version,
        min_pwa_engine_version: "0.3.4".to_owned(),
        update_available,
        released_at,
        release_url,
        download_page: OFFICIAL_DOWNLOAD_PAGE.to_owned(),
        notes_en: summary.clone(),
        notes_bm: summary,
        checked_at_unix: unix_now_secs(),
        source: "github".to_owned(),
        error: None,
    })
}

/// Performs a live update check against the official feed (with GitHub fallback).
pub fn check_for_updates_live() -> UpdateInfo {
    let now = unix_now_secs();
    if is_update_check_disabled() {
        return UpdateInfo {
            current_version: CURRENT_VERSION.to_owned(),
            latest_version: CURRENT_VERSION.to_owned(),
            min_pwa_engine_version: "0.3.4".to_owned(),
            update_available: false,
            released_at: String::new(),
            release_url: format!(
                "https://github.com/tapiruslab/cipanion/releases/tag/v{CURRENT_VERSION}"
            ),
            download_page: OFFICIAL_DOWNLOAD_PAGE.to_owned(),
            notes_en: String::new(),
            notes_bm: String::new(),
            checked_at_unix: now,
            source: "disabled".to_owned(),
            error: None,
        };
    }

    let feed_url = std::env::var("CIPANION_UPDATE_FEED_URL")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| s.starts_with("https://") || s.starts_with("http://127.0.0.1"))
        .unwrap_or_else(|| DEFAULT_UPDATE_FEED_URL.to_owned());

    let mut last_err = match curl_fetch_text(&feed_url, 6)
        .and_then(|raw| parse_official_feed_json(&raw, CURRENT_VERSION))
    {
        Ok(info) => return info,
        Err(e) => e.to_string(),
    };

    if feed_url == DEFAULT_UPDATE_FEED_URL {
        match curl_fetch_text(GITHUB_LATEST_RELEASE_URL, 6)
            .and_then(|raw| parse_github_release_json(&raw, CURRENT_VERSION))
        {
            Ok(info) => return info,
            Err(e) => last_err = format!("{last_err}; fallback failed: {e}"),
        }
    }

    UpdateInfo {
        current_version: CURRENT_VERSION.to_owned(),
        latest_version: CURRENT_VERSION.to_owned(),
        min_pwa_engine_version: "0.3.4".to_owned(),
        update_available: false,
        released_at: String::new(),
        release_url: format!(
            "https://github.com/tapiruslab/cipanion/releases/tag/v{CURRENT_VERSION}"
        ),
        download_page: OFFICIAL_DOWNLOAD_PAGE.to_owned(),
        notes_en: String::new(),
        notes_bm: String::new(),
        checked_at_unix: now,
        source: "offline".to_owned(),
        error: Some(last_err),
    }
}

/// Serializes [`UpdateInfo`] to clean JSON (zero external crates).
pub fn format_update_info_json(info: &UpdateInfo) -> String {
    let err_json = match &info.error {
        Some(e) => json_string(e),
        None => "null".to_owned(),
    };
    format!(
        r#"{{"current_version":{},"latest_version":{},"min_pwa_engine_version":{},"update_available":{},"released_at":{},"release_url":{},"download_page":{},"notes_en":{},"notes_bm":{},"checked_at_unix":{},"source":{},"self_update_supported":true,"error":{err_json}}}"#,
        json_string(&info.current_version),
        json_string(&info.latest_version),
        json_string(&info.min_pwa_engine_version),
        info.update_available,
        json_string(&info.released_at),
        json_string(&info.release_url),
        json_string(&info.download_page),
        json_string(&info.notes_en),
        json_string(&info.notes_bm),
        info.checked_at_unix,
        json_string(&info.source),
    )
}

/// Launches the official SHA-256-verified self-updater.
///
/// - When `detached` is `true` (used by HTTP `POST /api/system/update`), spawns a background
///   updater that waits briefly so the HTTP response flushes cleanly, stops the locked binary,
///   runs the official installer (`install.ps1` / `install.sh`), and optionally relaunches UI.
/// - When `detached` is `false` (used by CLI `cipanion update`), streams installer output
///   directly to the terminal (using a detached helper on Windows only if the running executable
///   resides inside the target install folder and would otherwise be file-locked).
pub fn trigger_self_update(
    target_version: Option<&str>,
    restart_ui: bool,
    detached: bool,
) -> Result<SelfUpdateReport> {
    let version = match target_version {
        Some(raw) => sanitize_strict_version(raw).ok_or_else(|| {
            RuntimeError::Http(format!(
                "invalid target version `{raw}` (expected MAJOR.MINOR.PATCH)"
            ))
        })?,
        None => {
            let info = check_for_updates_live();
            sanitize_strict_version(&info.latest_version).ok_or_else(|| {
                RuntimeError::Http("unable to resolve latest version for self-update".to_owned())
            })?
        }
    };

    #[cfg(target_os = "windows")]
    {
        let pid = std::process::id();
        let script_path = std::env::temp_dir().join(format!("cipanion-self-update-{pid}.ps1"));
        let relaunch_line = if restart_ui {
            r#"
$cipExe = Join-Path $installDir "cipanion.exe"
if (Test-Path -LiteralPath $cipExe) {
    Start-Process -FilePath $cipExe -ArgumentList "ui","--app" -WindowStyle Hidden
}
"#
        } else {
            ""
        };
        let wait_and_stop = if detached {
            format!(
                r#"Start-Sleep -Milliseconds 1200
try {{ Stop-Process -Id {pid} -Force -ErrorAction SilentlyContinue }} catch {{}}
Start-Sleep -Milliseconds 500
"#
            )
        } else {
            String::new()
        };

        let ps_script = format!(
            r#"$ErrorActionPreference = "Stop"
{wait_and_stop}$installDir = if ($env:CIPANION_INSTALL_DIR) {{ $env:CIPANION_INSTALL_DIR }} else {{ Join-Path $env:LOCALAPPDATA "Cipanion" }}
$env:CIPANION_VERSION = "{version}"
$installerPath = Join-Path $env:TEMP "cipanion-install-{pid}.ps1"
try {{
    & curl.exe -fsSL --retry 3 "{OFFICIAL_INSTALL_PS1}" -o $installerPath
    if ($LASTEXITCODE -ne 0) {{ throw "Failed to download install.ps1" }}
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $installerPath
    if ($LASTEXITCODE -ne 0) {{ throw "Installer exited with code $LASTEXITCODE" }}
{relaunch_line}}} finally {{
    Remove-Item -LiteralPath $installerPath -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue
}}
"#
        );

        std::fs::write(&script_path, ps_script).map_err(|e| {
            RuntimeError::Http(format!("failed to stage self-update script: {e}"))
        })?;

        let mut cmd = Command::new("powershell.exe");
        cmd.args([
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-WindowStyle",
            if detached { "Hidden" } else { "Normal" },
            "-File",
        ])
        .arg(&script_path);

        if detached {
            cmd.stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| RuntimeError::Http(format!("failed to launch updater: {e}")))?;
            Ok(SelfUpdateReport {
                started: true,
                from_version: CURRENT_VERSION.to_owned(),
                to_version: version.clone(),
                detached: true,
                message: format!(
                    "Updating Cipanion from v{CURRENT_VERSION} to v{version} (SHA-256 verified). Studio will restart automatically."
                ),
            })
        } else {
            // Check if the currently running binary is inside %LOCALAPPDATA%\Cipanion (locked on Windows).
            let current_exe = std::env::current_exe().ok();
            let local_app = std::env::var("LOCALAPPDATA").ok().map(|p| {
                std::path::PathBuf::from(p)
                    .join("Cipanion")
                    .to_string_lossy()
                    .to_ascii_lowercase()
            });
            let is_locked_in_place = match (current_exe, local_app) {
                (Some(exe), Some(dir)) => exe
                    .to_string_lossy()
                    .to_ascii_lowercase()
                    .starts_with(&dir),
                _ => false,
            };
            if is_locked_in_place {
                // Spawn detached helper so this CLI process exits immediately and unlocks cipanion.exe
                let unlocked_script = format!(
                    r#"$ErrorActionPreference = "Stop"
Start-Sleep -Milliseconds 800
$env:CIPANION_VERSION = "{version}"
$installerPath = Join-Path $env:TEMP "cipanion-install-{pid}.ps1"
try {{
    & curl.exe -fsSL --retry 3 "{OFFICIAL_INSTALL_PS1}" -o $installerPath
    if ($LASTEXITCODE -ne 0) {{ throw "Failed to download install.ps1" }}
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $installerPath
}} finally {{
    Remove-Item -LiteralPath $installerPath -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue
}}
"#
                );
                let _ = std::fs::write(&script_path, unlocked_script);
                Command::new("powershell.exe")
                    .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
                    .arg(&script_path)
                    .spawn()
                    .map_err(|e| RuntimeError::Http(format!("failed to launch updater: {e}")))?;
                return Ok(SelfUpdateReport {
                    started: true,
                    from_version: CURRENT_VERSION.to_owned(),
                    to_version: version.clone(),
                    detached: true,
                    message: format!(
                        "Installer launched in a helper window to update Cipanion v{CURRENT_VERSION} -> v{version}."
                    ),
                });
            }

            let status = cmd
                .status()
                .map_err(|e| RuntimeError::Http(format!("failed to execute updater: {e}")))?;
            if !status.success() {
                return Err(RuntimeError::Http(format!(
                    "updater exited with status {status}"
                )));
            }
            Ok(SelfUpdateReport {
                started: true,
                from_version: CURRENT_VERSION.to_owned(),
                to_version: version.clone(),
                detached: false,
                message: format!("Updated Cipanion successfully to v{version}."),
            })
        }
    }

    #[cfg(not(target_os = "windows"))]
    {
        let restart_cmd = if restart_ui {
            " && (cipanion ui --app >/dev/null 2>&1 &)"
        } else {
            ""
        };
        let sleep_prefix = if detached { "sleep 1 && " } else { "" };
        let shell_cmd = format!(
            "{sleep_prefix}curl -fsSL '{OFFICIAL_INSTALL_SH}' | CIPANION_VERSION='{version}' sh{restart_cmd}"
        );
        let mut cmd = Command::new("sh");
        cmd.args(["-c", &shell_cmd]);
        if detached {
            cmd.stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| RuntimeError::Http(format!("failed to launch updater: {e}")))?;
            Ok(SelfUpdateReport {
                started: true,
                from_version: CURRENT_VERSION.to_owned(),
                to_version: version.clone(),
                detached: true,
                message: format!(
                    "Updating Cipanion from v{CURRENT_VERSION} to v{version} (SHA-256 verified)."
                ),
            })
        } else {
            let status = cmd
                .status()
                .map_err(|e| RuntimeError::Http(format!("failed to execute updater: {e}")))?;
            if !status.success() {
                return Err(RuntimeError::Http(format!(
                    "updater exited with status {status}"
                )));
            }
            Ok(SelfUpdateReport {
                started: true,
                from_version: CURRENT_VERSION.to_owned(),
                to_version: version.clone(),
                detached: false,
                message: format!("Updated Cipanion successfully to v{version}."),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_comparison_handles_multi_digit_and_v_prefixes() {
        assert!(is_newer_version("0.3.3", "0.3.4"));
        assert!(is_newer_version("v0.3.9", "v0.3.10"));
        assert!(is_newer_version("0.3.4", "1.0.0"));
        assert!(!is_newer_version("0.3.4", "0.3.4"));
        assert!(!is_newer_version("0.3.5", "0.3.4"));
        assert_eq!(compare_semver("v0.3.4", "0.3.4"), Ordering::Equal);
    }

    #[test]
    fn validates_strict_version_strings_against_injection() {
        assert_eq!(sanitize_strict_version("v0.3.5"), Some("0.3.5".to_owned()));
        assert_eq!(sanitize_strict_version("1.12.0"), Some("1.12.0".to_owned()));
        assert_eq!(sanitize_strict_version("0.3.5; rm -rf /"), None);
        assert_eq!(sanitize_strict_version("0.3.5\" && calc"), None);
        assert_eq!(sanitize_strict_version("0.3"), None);
        assert_eq!(sanitize_strict_version(""), None);
    }

    #[test]
    fn parses_official_version_feed_json_and_detects_newer_version() {
        let payload = r#"{
          "latest_version": "0.3.5",
          "min_pwa_engine_version": "0.3.4",
          "released_at": "2026-12-03",
          "release_url": "https://github.com/tapiruslab/cipanion/releases/tag/v0.3.5",
          "download_page": "https://tapirusdb.com/cipanion",
          "notes_en": "Auto-update notifications & 1-click self-updater.",
          "notes_bm": "Notifikasi kemas kini automatik & 1-klik self-updater."
        }"#;
        let info = parse_official_feed_json(payload, "0.3.4").expect("valid feed");
        assert!(info.update_available);
        assert_eq!(info.current_version, "0.3.4");
        assert_eq!(info.latest_version, "0.3.5");
        assert_eq!(info.source, "tapirusdb");
        assert!(info.notes_bm.contains("Notifikasi"));

        let same = parse_official_feed_json(payload, "0.3.5").expect("valid feed");
        assert!(!same.update_available);

        let json_out = format_update_info_json(&info);
        assert!(json_out.contains("\"update_available\":true"));
        assert!(json_out.contains("\"self_update_supported\":true"));
    }

    #[test]
    fn parses_github_release_fallback_json() {
        let payload = r#"{
          "tag_name": "v0.4.0",
          "name": "Cipanion v0.4.0",
          "html_url": "https://github.com/tapiruslab/cipanion/releases/tag/v0.4.0",
          "published_at": "2026-12-10T08:00:00Z"
        }"#;
        let info = parse_github_release_json(payload, "0.3.4").expect("valid gh release");
        assert!(info.update_available);
        assert_eq!(info.latest_version, "0.4.0");
        assert_eq!(info.released_at, "2026-12-10");
        assert_eq!(info.source, "github");
    }
}
