//! Native cross-platform desktop window for **Cipanion Studio**.
//!
//! Embeds the pure-Rust `cipanion-runtime` inference server in-process and renders the Studio UI
//! inside a frameless native OS window using system WebViews:
//! - Windows: Win32 + Microsoft WebView2 (built into Windows 10/11)
//! - macOS: Cocoa + WKWebView
//! - Linux: GTK + WebKitGTK

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod memory;
mod projects;

use std::env;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use cipanion_runtime::{
    CipanionRuntime, RuntimeConfig, RuntimeProfile, ServerConfig, StudioMemoryBackend,
    StudioProjectRagBackend, json_string, serve_on_listener_optional_with_backends,
};
use memory::TapirusStudioMemory;
use projects::TapirusProjectRagStore;
use tao::dpi::{LogicalSize, Size};
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder};
use tao::window::{Icon, ResizeDirection, WindowBuilder};
use wry::{WebContext, WebViewBuilder};

#[derive(Debug)]
enum UserEvent {
    Minimize,
    ToggleMaximize,
    Close,
    DragWindow,
    ResizeWindow(ResizeDirection),
    PickGgufFile,
    PickedGgufFile(String),
    PickProjectFolder,
    PickedProjectFolder(String),
}

fn main() {
    let (model_arg, profile) = parse_launch_args();

    // Bind local inference server (prefer standard 11434, fall back to an ephemeral port if busy).
    let (listener, port) = bind_local_port(11434);
    let url = format!("http://127.0.0.1:{port}/?desktop=1");

    let initial_runtime = model_arg.and_then(|path| {
        let cfg = RuntimeConfig::for_profile(profile);
        CipanionRuntime::open(&path, cfg).ok()
    });

    let runtime_slot = Arc::new(Mutex::new(initial_runtime));
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_srv = Arc::clone(&shutdown);
    let srv_cfg = ServerConfig {
        host: "127.0.0.1".to_owned(),
        port,
        ..ServerConfig::default()
    };

    let memory_backend: Option<Arc<dyn StudioMemoryBackend>> = TapirusStudioMemory::open_default()
        .ok()
        .map(|m| Arc::new(m) as Arc<dyn StudioMemoryBackend>);
    let rag_backend: Option<Arc<dyn StudioProjectRagBackend>> =
        TapirusProjectRagStore::open_default()
            .ok()
            .map(|r| Arc::new(r) as Arc<dyn StudioProjectRagBackend>);

    // Pre-warm TapirusDB hybrid BM25/Vector indices asynchronously at startup so the user's
    // very first RAG or Memory query runs instantaneously without cold-load latency.
    if rag_backend.is_some() || memory_backend.is_some() {
        let warm_rag = rag_backend.clone();
        let warm_mem = memory_backend.clone();
        thread::spawn(move || {
            if let Some(ref mem) = warm_mem {
                let _ = mem.recall("warmup", 1);
            }
            if let Some(ref rag) = warm_rag
                && let Ok(projects) = rag.list_projects()
                && let Some(first) = projects.first()
            {
                let _ = rag.query_project(&first.id, "warmup", 1, None);
            }
        });
    }

    let server_handle = thread::spawn(move || {
        let _ = serve_on_listener_optional_with_backends(
            listener,
            runtime_slot,
            profile,
            srv_cfg,
            shutdown_srv,
            memory_backend,
            rag_backend,
        );
    });

    let event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    let mut wb = WindowBuilder::new()
        .with_title("Cipanion Studio")
        .with_inner_size(Size::Logical(LogicalSize::new(1280.0, 820.0)))
        .with_min_inner_size(Size::Logical(LogicalSize::new(820.0, 560.0)))
        .with_decorations(false)
        .with_resizable(true);

    if let Some(icon) = build_app_icon() {
        wb = wb.with_window_icon(Some(icon));
    }

    let window = wb.build(&event_loop).expect("failed to create desktop window");

    let ipc_proxy = proxy.clone();
    let init_script = r#"
        window.__CIPANION_DESKTOP__ = true;
        window.__cipanionDesktopCmd = function(cmd) {
            if (window.ipc && typeof window.ipc.postMessage === "function") {
                window.ipc.postMessage(cmd);
            }
        };
    "#;

    let webview_dir = webview_data_dir();
    let _ = std::fs::create_dir_all(&webview_dir);
    let mut web_context = WebContext::new(Some(webview_dir));

    let webview_builder = WebViewBuilder::with_web_context(&mut web_context)
        .with_url(&url)
        .with_initialization_script(init_script)
        .with_ipc_handler(move |req| {
            let msg = req.body().as_str();
            match msg {
                "minimize" => {
                    let _ = ipc_proxy.send_event(UserEvent::Minimize);
                }
                "maximize" => {
                    let _ = ipc_proxy.send_event(UserEvent::ToggleMaximize);
                }
                "close" => {
                    let _ = ipc_proxy.send_event(UserEvent::Close);
                }
                "drag" => {
                    let _ = ipc_proxy.send_event(UserEvent::DragWindow);
                }
                "pick_gguf" => {
                    let _ = ipc_proxy.send_event(UserEvent::PickGgufFile);
                }
                "pick_project_folder" => {
                    let _ = ipc_proxy.send_event(UserEvent::PickProjectFolder);
                }
                s if s.starts_with("resize:") => {
                    if let Some(dir) = parse_resize_dir(&s[7..]) {
                        let _ = ipc_proxy.send_event(UserEvent::ResizeWindow(dir));
                    }
                }
                _ => {}
            }
        });

    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let webview = webview_builder
        .build(&window)
        .expect("failed to initialize native WebView");

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let webview = {
        use tao::platform::unix::WindowExtUnix;
        use wry::WebViewBuilderExtUnix;
        let vbox = window
            .default_vbox()
            .expect("GTK default vbox unavailable");
        webview_builder
            .build_gtk(vbox)
            .expect("failed to initialize WebKitGTK WebView")
    };

    let _server_handle = server_handle;
    let _web_context = web_context;
    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;

        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                shutdown.store(true, Ordering::Relaxed);
                *control_flow = ControlFlow::Exit;
            }
            Event::UserEvent(user_ev) => match user_ev {
                UserEvent::Minimize => {
                    window.set_minimized(true);
                }
                UserEvent::ToggleMaximize => {
                    window.set_maximized(!window.is_maximized());
                }
                UserEvent::Close => {
                    shutdown.store(true, Ordering::Relaxed);
                    *control_flow = ControlFlow::Exit;
                }
                UserEvent::DragWindow => {
                    let _ = window.drag_window();
                }
                UserEvent::ResizeWindow(dir) => {
                    let _ = window.drag_resize_window(dir);
                }
                UserEvent::PickGgufFile => {
                    let p = proxy.clone();
                    thread::spawn(move || {
                        let picked = rfd::FileDialog::new()
                            .set_title("Select Local GGUF Model")
                            .add_filter("GGUF Model", &["gguf"])
                            .pick_file();
                        if let Some(path) = picked {
                            let _ = p.send_event(UserEvent::PickedGgufFile(
                                path.to_string_lossy().into_owned(),
                            ));
                        }
                    });
                }
                UserEvent::PickedGgufFile(path_str) => {
                    let js = format!(
                        "window.__onDesktopPickedGguf && window.__onDesktopPickedGguf({});",
                        json_string(&path_str)
                    );
                    let _ = webview.evaluate_script(&js);
                }
                UserEvent::PickProjectFolder => {
                    let p = proxy.clone();
                    thread::spawn(move || {
                        let picked = rfd::FileDialog::new()
                            .set_title("Select Project Grounding Folder")
                            .pick_folder();
                        if let Some(path) = picked {
                            let _ = p.send_event(UserEvent::PickedProjectFolder(
                                path.to_string_lossy().into_owned(),
                            ));
                        }
                    });
                }
                UserEvent::PickedProjectFolder(path_str) => {
                    let js = format!(
                        "window.__onDesktopPickedProjectFolder && window.__onDesktopPickedProjectFolder({});",
                        json_string(&path_str)
                    );
                    let _ = webview.evaluate_script(&js);
                }
            },
            _ => {}
        }
    });
}

fn parse_launch_args() -> (Option<PathBuf>, RuntimeProfile) {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut model_arg: Option<PathBuf> = None;
    let mut profile = RuntimeProfile::Balanced;
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--profile"
            && let Some(p) = args.get(i + 1).and_then(|s| RuntimeProfile::parse(s))
        {
            profile = p;
            i += 2;
            continue;
        }
        if !args[i].starts_with("--") && model_arg.is_none() {
            let p = PathBuf::from(&args[i]);
            if p.is_file() {
                model_arg = Some(p);
            }
        }
        i += 1;
    }
    (model_arg, profile)
}

fn bind_local_port(preferred: u16) -> (TcpListener, u16) {
    if let Ok(l) = TcpListener::bind(("127.0.0.1", preferred)) {
        return (l, preferred);
    }
    let l = TcpListener::bind(("127.0.0.1", 0)).expect("failed to bind local loopback port");
    let port = l.local_addr().map_or(preferred, |a| a.port());
    (l, port)
}

fn webview_data_dir() -> PathBuf {
    if let Some(local) = env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local).join("Cipanion").join("WebView2");
    }
    if let Some(home) = env::var_os("USERPROFILE").or_else(|| env::var_os("HOME")) {
        return PathBuf::from(home).join(".cipanion").join("webview2");
    }
    env::temp_dir().join("cipanion-webview2")
}

fn parse_resize_dir(s: &str) -> Option<ResizeDirection> {
    match s {
        "n" => Some(ResizeDirection::North),
        "s" => Some(ResizeDirection::South),
        "e" => Some(ResizeDirection::East),
        "w" => Some(ResizeDirection::West),
        "ne" => Some(ResizeDirection::NorthEast),
        "nw" => Some(ResizeDirection::NorthWest),
        "se" => Some(ResizeDirection::SouthEast),
        "sw" => Some(ResizeDirection::SouthWest),
        _ => None,
    }
}

/// Generates a crisp 32x32 RGBA Cipanion app icon (indigo-to-violet rounded square with bold 'C').
fn build_app_icon() -> Option<Icon> {
    const W: usize = 32;
    const H: usize = 32;
    let mut rgba = vec![0u8; W * H * 4];
    for y in 0..H {
        for x in 0..W {
            let fx = x as f32 + 0.5;
            let fy = y as f32 + 0.5;
            // Rounded-rect SDF (half-size 15, corner radius 7)
            let dx = (fx - 16.0).abs() - 8.0;
            let dy = (fy - 16.0).abs() - 8.0;
            let dist = (dx.max(0.0).hypot(dy.max(0.0))) + dx.max(dy).min(0.0) - 7.0;
            if dist > 0.5 {
                continue;
            }
            let alpha = ((0.5 - dist).clamp(0.0, 1.0) * 255.0) as u8;
            let t = ((fx + fy) / 64.0).clamp(0.0, 1.0);
            let mut r = (99.0 * (1.0 - t) + 139.0 * t) as u8;
            let mut g = (102.0 * (1.0 - t) + 92.0 * t) as u8;
            let mut b = (241.0 * (1.0 - t) + 246.0 * t) as u8;

            // Bold white 'C' ring centered at (16, 16), inner r=4.8, outer r=8.8, open on right.
            let rx = fx - 16.0;
            let ry = fy - 16.0;
            let rad = rx.hypot(ry);
            let in_ring = (4.7..=8.8).contains(&rad);
            let in_gap = rx > 2.2 && ry.abs() < 3.8;
            if in_ring && !in_gap {
                r = 255;
                g = 255;
                b = 255;
            }
            let idx = (y * W + x) * 4;
            rgba[idx] = r;
            rgba[idx + 1] = g;
            rgba[idx + 2] = b;
            rgba[idx + 3] = alpha;
        }
    }
    Icon::from_rgba(rgba, W as u32, H as u32).ok()
}
