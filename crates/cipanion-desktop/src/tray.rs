//! Zero-dependency native System Tray daemon host for Cipanion Studio.
//!
//! On Windows, uses Win32 `Shell_NotifyIconW` + `CreatePopupMenu` directly via `user32`/`shell32`
//! so closing the Studio window keeps the local `11434` inference server running silently in the
//! system tray (with 1-click *Open Studio*, *Unload Models / Free VRAM*, and *Quit* actions).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayAction {
    ShowWindow,
    UnloadAll,
    Quit,
}

#[cfg(target_os = "windows")]
mod win_tray {
    use super::TrayAction;
    use std::ffi::c_void;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicIsize, Ordering};
    use std::thread;

    type Hwnd = isize;
    type Hinstance = isize;
    type Hicon = isize;
    type Hmenu = isize;
    type Wparam = usize;
    type Lparam = isize;
    type Lresult = isize;

    const WM_DESTROY: u32 = 0x0002;
    const WM_CLOSE: u32 = 0x0010;
    const WM_COMMAND: u32 = 0x0111;
    const WM_USER: u32 = 0x0400;
    const WM_TRAY_CALLBACK: u32 = WM_USER + 42;
    const WM_LBUTTONUP: u32 = 0x0202;
    const WM_LBUTTONDBLCLK: u32 = 0x0203;
    const WM_RBUTTONUP: u32 = 0x0205;
    const WM_CONTEXTMENU: u32 = 0x007B;

    const NIM_ADD: u32 = 0x0000_0000;
    const NIM_DELETE: u32 = 0x0000_0002;
    const NIF_MESSAGE: u32 = 0x0000_0001;
    const NIF_ICON: u32 = 0x0000_0002;
    const NIF_TIP: u32 = 0x0000_0004;

    const MF_STRING: u32 = 0x0000_0000;
    const MF_SEPARATOR: u32 = 0x0000_0800;
    const TPM_RIGHTALIGN: u32 = 0x0008;
    const TPM_BOTTOMALIGN: u32 = 0x0020;

    const IMAGE_ICON: u32 = 1;
    const LR_DEFAULTSIZE: u32 = 0x0000_0040;
    const IDI_APPLICATION: *const u16 = 32512 as *const u16;
    const HWND_MESSAGE: Hwnd = -3;

    const CMD_SHOW: usize = 1001;
    const CMD_UNLOAD: usize = 1002;
    const CMD_QUIT: usize = 1003;

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Msg {
        hwnd: Hwnd,
        message: u32,
        w_param: Wparam,
        l_param: Lparam,
        time: u32,
        pt: Point,
        l_private: u32,
    }

    #[repr(C)]
    struct WndClassW {
        style: u32,
        lpfn_wnd_proc: unsafe extern "system" fn(Hwnd, u32, Wparam, Lparam) -> Lresult,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: Hinstance,
        h_icon: Hicon,
        h_cursor: isize,
        hbr_background: isize,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
    }

    #[repr(C)]
    struct NotifyIconDataW {
        cb_size: u32,
        h_wnd: Hwnd,
        u_id: u32,
        u_flags: u32,
        u_callback_message: u32,
        h_icon: Hicon,
        sz_tip: [u16; 128],
        dw_state: u32,
        dw_state_mask: u32,
        sz_info: [u16; 256],
        u_version_or_timeout: u32,
        sz_info_title: [u16; 64],
        dw_info_flags: u32,
        guid_item: [u8; 16],
        h_balloon_icon: Hicon,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> Hinstance;
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterClassW(lp_wnd_class: *const WndClassW) -> u16;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: Hwnd,
            h_menu: Hmenu,
            h_instance: Hinstance,
            lp_param: *mut c_void,
        ) -> Hwnd;
        fn DefWindowProcW(h_wnd: Hwnd, msg: u32, w_param: Wparam, l_param: Lparam) -> Lresult;
        fn GetMessageW(lp_msg: *mut Msg, h_wnd: Hwnd, min: u32, max: u32) -> i32;
        fn TranslateMessage(lp_msg: *const Msg) -> i32;
        fn DispatchMessageW(lp_msg: *const Msg) -> Lresult;
        fn PostMessageW(h_wnd: Hwnd, msg: u32, w_param: Wparam, l_param: Lparam) -> i32;
        fn PostQuitMessage(n_exit_code: i32);
        fn DestroyWindow(h_wnd: Hwnd) -> i32;
        fn LoadImageW(
            h_inst: Hinstance,
            name: *const u16,
            ty: u32,
            cx: i32,
            cy: i32,
            fu_load: u32,
        ) -> Hicon;
        fn LoadIconW(h_inst: Hinstance, name: *const u16) -> Hicon;
        fn CreatePopupMenu() -> Hmenu;
        fn AppendMenuW(h_menu: Hmenu, u_flags: u32, u_id_new_item: usize, lp_new_item: *const u16)
            -> i32;
        fn TrackPopupMenu(
            h_menu: Hmenu,
            u_flags: u32,
            x: i32,
            y: i32,
            n_reserved: i32,
            h_wnd: Hwnd,
            prc_rect: *const c_void,
        ) -> i32;
        fn DestroyMenu(h_menu: Hmenu) -> i32;
        fn GetCursorPos(lp_point: *mut Point) -> i32;
        fn SetForegroundWindow(h_wnd: Hwnd) -> i32;
    }

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn Shell_NotifyIconW(dw_message: u32, lp_data: *mut NotifyIconDataW) -> i32;
    }

    type TrayCallback = Box<dyn Fn(TrayAction) + Send + Sync + 'static>;
    static CALLBACK: OnceLock<TrayCallback> = OnceLock::new();
    static TRAY_HWND: AtomicIsize = AtomicIsize::new(0);

    fn wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe extern "system" fn tray_wnd_proc(
        hwnd: Hwnd,
        msg: u32,
        w_param: Wparam,
        l_param: Lparam,
    ) -> Lresult {
        unsafe {
            match msg {
                WM_TRAY_CALLBACK => {
                    let ev = (l_param as u32) & 0xFFFF;
                    if ev == WM_LBUTTONUP || ev == WM_LBUTTONDBLCLK {
                        if let Some(cb) = CALLBACK.get() {
                            cb(TrayAction::ShowWindow);
                        }
                        return 0;
                    }
                    if ev == WM_RBUTTONUP || ev == WM_CONTEXTMENU {
                        let menu = CreatePopupMenu();
                        if menu != 0 {
                            let s_open = wide_nul("Open Cipanion Studio");
                            let s_unload = wide_nul("Unload Models (Free VRAM)");
                            let s_quit = wide_nul("Quit Cipanion");
                            AppendMenuW(menu, MF_STRING, CMD_SHOW, s_open.as_ptr());
                            AppendMenuW(menu, MF_STRING, CMD_UNLOAD, s_unload.as_ptr());
                            AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
                            AppendMenuW(menu, MF_STRING, CMD_QUIT, s_quit.as_ptr());
                            let mut pt = Point { x: 0, y: 0 };
                            GetCursorPos(&mut pt);
                            SetForegroundWindow(hwnd);
                            TrackPopupMenu(
                                menu,
                                TPM_RIGHTALIGN | TPM_BOTTOMALIGN,
                                pt.x,
                                pt.y,
                                0,
                                hwnd,
                                std::ptr::null(),
                            );
                            DestroyMenu(menu);
                        }
                        return 0;
                    }
                }
                WM_COMMAND => {
                    let cmd = w_param & 0xFFFF;
                    if let Some(cb) = CALLBACK.get() {
                        match cmd {
                            CMD_SHOW => cb(TrayAction::ShowWindow),
                            CMD_UNLOAD => cb(TrayAction::UnloadAll),
                            CMD_QUIT => cb(TrayAction::Quit),
                            _ => {}
                        }
                    }
                    return 0;
                }
                WM_CLOSE => {
                    let mut nid: NotifyIconDataW = std::mem::zeroed();
                    nid.cb_size = std::mem::size_of::<NotifyIconDataW>() as u32;
                    nid.h_wnd = hwnd;
                    nid.u_id = 1;
                    Shell_NotifyIconW(NIM_DELETE, &mut nid);
                    DestroyWindow(hwnd);
                    return 0;
                }
                WM_DESTROY => {
                    PostQuitMessage(0);
                    return 0;
                }
                _ => {}
            }
            DefWindowProcW(hwnd, msg, w_param, l_param)
        }
    }

    pub struct TrayHandle {
        hwnd: Hwnd,
    }

    impl TrayHandle {
        pub fn shutdown(&self) {
            if self.hwnd != 0 {
                unsafe {
                    PostMessageW(self.hwnd, WM_CLOSE, 0, 0);
                }
            }
        }
    }

    impl Drop for TrayHandle {
        fn drop(&mut self) {
            self.shutdown();
        }
    }

    pub fn spawn_tray<F>(port: u16, on_action: F) -> Option<TrayHandle>
    where
        F: Fn(TrayAction) + Send + Sync + 'static,
    {
        let _ = CALLBACK.set(Box::new(on_action));
        let (tx, rx) = std::sync::mpsc::channel::<Hwnd>();
        let tooltip = format!("Cipanion Studio • Local AI Gateway (127.0.0.1:{port})");

        thread::spawn(move || unsafe {
            let h_inst = GetModuleHandleW(std::ptr::null());
            let class_name = wide_nul("CipanionTrayMessageWindow");
            let wc = WndClassW {
                style: 0,
                lpfn_wnd_proc: tray_wnd_proc,
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: h_inst,
                h_icon: 0,
                h_cursor: 0,
                hbr_background: 0,
                lpsz_menu_name: std::ptr::null(),
                lpsz_class_name: class_name.as_ptr(),
            };
            RegisterClassW(&wc);

            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                class_name.as_ptr(),
                0,
                0,
                0,
                0,
                0,
                HWND_MESSAGE,
                0,
                h_inst,
                std::ptr::null_mut(),
            );
            if hwnd == 0 {
                let _ = tx.send(0);
                return;
            }
            TRAY_HWND.store(hwnd, Ordering::Relaxed);

            // Prefer the embedded app icon resource (#1 from cipanion.rc), falling back to OS icon.
            let res_icon_1: *const u16 = std::ptr::without_provenance(1);
            let mut h_icon = LoadImageW(h_inst, res_icon_1, IMAGE_ICON, 16, 16, LR_DEFAULTSIZE);
            if h_icon == 0 {
                h_icon = LoadIconW(0, IDI_APPLICATION);
            }

            let mut nid: NotifyIconDataW = std::mem::zeroed();
            nid.cb_size = std::mem::size_of::<NotifyIconDataW>() as u32;
            nid.h_wnd = hwnd;
            nid.u_id = 1;
            nid.u_flags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
            nid.u_callback_message = WM_TRAY_CALLBACK;
            nid.h_icon = h_icon;
            for (dst, ch) in nid.sz_tip.iter_mut().take(127).zip(tooltip.encode_utf16()) {
                *dst = ch;
            }
            if Shell_NotifyIconW(NIM_ADD, &mut nid) == 0 {
                DestroyWindow(hwnd);
                let _ = tx.send(0);
                return;
            }
            let _ = tx.send(hwnd);

            let mut msg: Msg = std::mem::zeroed();
            while GetMessageW(&mut msg, 0, 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            Shell_NotifyIconW(NIM_DELETE, &mut nid);
        });

        let hwnd = rx.recv().ok()?;
        if hwnd == 0 {
            None
        } else {
            Some(TrayHandle { hwnd })
        }
    }
}

#[cfg(target_os = "windows")]
pub use win_tray::spawn_tray;

#[cfg(not(target_os = "windows"))]
pub struct TrayHandle;

#[cfg(not(target_os = "windows"))]
impl TrayHandle {
    pub fn shutdown(&self) {}
}

#[cfg(not(target_os = "windows"))]
pub fn spawn_tray<F>(_port: u16, _on_action: F) -> Option<TrayHandle>
where
    F: Fn(TrayAction) + Send + Sync + 'static,
{
    None
}
