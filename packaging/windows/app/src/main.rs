//! Mantissa.exe: Mantissa for Windows as an app (what the Start menu's "Mantissa" runs).
//!
//! Its window opens at once, on its own page (splash/: "Starting…"), and it starts Mantissa beside it:
//! START-MANTISSA.bat (mantissa_app.py, then mantissa.py and the server) with no window of its own - a console nobody
//! sees (CREATE_NO_WINDOW), which every program it starts (Python, the engine, curl, pip) shares, so none opens one -
//! its output in mantissa-output.log.  The first time, the setup runs in this window: mantissa.py serves its page
//! (tools/setup_web.py: the PC check, the questions as buttons, the downloads' progress) and names it in the note
//! MANTISSA_APP_READY names, as the server does once it listens (serve/server.py, app_note); the window shows the page
//! the note names: with no model loaded yet, the server's Models page, where the model and its engine settings are
//! chosen and Load loads it.
//!
//! * Closing the window stops Mantissa: the server (or the setup) is asked to stop (POST /api/app/quit, with this
//!   start's MANTISSA_APP_TOKEN) - the request in progress answers, the engine ends - and the app ends with it.
//!   With Settings > Connect your tools' Keep running in the background on (the server's note .mantissa-app-options.json,
//!   {"background": true}) the window only hides once the server's page shows: Mantissa keeps serving phones and apps,
//!   and an icon by the clock opens the window again (a click, or Open Mantissa) or stops it (Quit Mantissa).
//! * `Mantissa.exe --background` (Start with Windows, the Run key the server writes): the window starts hidden, with
//!   that icon.
//! * Mantissa stops on its own with an error: the window says why, with the end of its output, Try again and the log.
//! * 77: the setup failed and Try again was pressed on its page: it starts again.
//! * Started again while it runs: its window comes to the front (tauri-plugin-single-instance).
//! * The dashboard's update: the server ends for it, mantissa_app.py starts the installer (silent, once every program of
//!   this folder has ended) and ends with 75; the window says so and closes, and the installer opens Mantissa.exe again.
//! * 78: another Mantissa (START-MANTISSA.bat in a console, or one left running by a Mantissa.exe ended from Task
//!   Manager before 2.0.0) holds the folder: this one starts once it has ended, and Close the other Mantissa ends it.
//! * Mantissa runs in a job that ends with this app: Mantissa.exe ended from Task Manager ("End task") ends Mantissa,
//!   its server and its engine too, instead of leaving them holding the folder and the GPU's memory.
//! * Links to other sites open in the browser.
//! * `Mantissa.exe --self-test <url>`: the window loads <url>, its storage is written and read, and the app ends with 0
//!   (the release workflow's check that WebView2 shows Mantissa's page), its notifications allowed over a saved block.
//!
//! * `Mantissa.exe --start <script>`: that script in place of START-MANTISSA.bat, its folder in place of this one (the
//!   notes, the window's place): a checkout's START-UI-DEV.bat, the app with the mock engine, while the GPU is busy.
//!   It runs beside an installed Mantissa (no single instance).
//!
//! Built in a checkout (packaging\windows\app\target\release), it runs the checkout's own START-MANTISSA.bat.
//!
//! The other arguments go to START-MANTISSA.bat (`Mantissa.exe --setup` starts with the setup; in the window it is
//! Settings > About > Set up again).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tauri::webview::{DownloadEvent, NewWindowResponse, PageLoadEvent, PermissionKind, PermissionResponse};
use tauri::{AppHandle, Manager, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder, WindowEvent};

const WINDOW: &str = "main";
static DOWNLOADS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new()); // the files the page saved, by the id its toast has
static HANDLE: OnceLock<AppHandle> = OnceLock::new();
const READY: &str = ".mantissa-app-ready.json"; // the server's (or the setup's) note: {"url", "pid"}, {"state": ...}
const OUTPUT: &str = "mantissa-output.log"; // what Mantissa prints (no console shows it); the one before: .prev.log
const OUTPUT_PREV: &str = "mantissa-output.prev.log";
const SETUP_LOG: &str = "mantissa-setup.log";
const PLACE: &str = ".mantissa-window.json"; // the window's place and size, from the last time
const OPTIONS: &str = ".mantissa-app-options.json"; // the server's (serve/server.py, set_app_option): {"background"}
const TRAY: &str = "mantissa";
const UPDATE_EXIT: i64 = 75; // mantissa_app.py: the update's installer runs, Mantissa opens again after it
const RETRY_EXIT: i64 = 77; // tools/setup_web.py: the setup failed, and Try again was pressed on its page
const BUSY_EXIT: i64 = 78; // mantissa_app.py: another Mantissa holds this folder
const HOLDER: &str = ".mantissa-app.pid"; // mantissa_app.py: the process that holds the folder (mantissa-app.lock)
const STOP_LONGEST_S: u64 = 200; // a stop's longest wait (mantissa.py waits 150 s for the server): then ended
const SLOW_S: u64 = 8; // no page yet after this long: the splash shows the last line Mantissa printed
const TAIL_LINES: usize = 18; // the lines of its output a failure shows

#[derive(Default)]
struct State {
    pid: u32,
    process: isize, // the backend's process handle (cmd.exe running START-MANTISSA.bat), 0 when none runs
    page: Option<Url>, // the page the window shows: the setup's, then the server's
    status: Status,
    quitting: bool,
    again: bool, // started again while stopping: it starts once the stop is done
    retry: bool, // Try again on the splash, after a failure
    failure: Option<(String, String)>, // what the note said when Mantissa stopped (why, what to do)
    started: Option<Instant>,
    setup: bool, // the page shown is the setup's (closing it never hides it: the setup stops)
}

/// The splash's lines (splash/splash.js): what happens, a detail, still (no spinner), the end of Mantissa's output and
/// whether Try again shows (a failure).
#[derive(Default, Clone)]
struct Status {
    line: String,
    detail: String,
    still: bool,
    tail: String,
    failed: bool,
    busy: bool, // another Mantissa holds the folder: Close the other Mantissa shows
}

struct App {
    root: PathBuf,
    start: PathBuf, // START-MANTISSA.bat (or --start's script)
    token: String,
    args: Vec<String>,
    hidden: bool, // --background: the window starts hidden, the icon by the clock shows
    s: Mutex<State>,
}

static APP: OnceLock<Arc<App>> = OnceLock::new();
static T0: OnceLock<Instant> = OnceLock::new();

/// What the app did, for a report (mantissa-app.log beside the notes; started again with each start).
fn log(what: &str) {
    let Some(a) = APP.get() else { return };
    let t = T0.get_or_init(Instant::now).elapsed().as_secs_f32();
    let line = format!("{t:8.1} s  {what}\n");
    let p = a.root.join("mantissa-app.log");
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
        let _ = f.write_all(line.as_bytes());
    }
}

fn app() -> &'static Arc<App> {
    APP.get().expect("started")
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let self_test = argv.iter().position(|a| a == "--self-test").map(|i| argv.get(i + 1).cloned().unwrap_or_default());
    let other = argv.iter().position(|a| a == "--start").and_then(|i| argv.get(i + 1)).map(|p| {
        let p = PathBuf::from(p);
        std::path::absolute(&p).unwrap_or(p) // (not canonicalize: cmd.exe takes no \\?\ path)
    });
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    // (beside the exe when installed; built in a checkout - packaging\windows\app\target\release - the checkout's own)
    let start = other.clone().unwrap_or_else(|| {
        exe_dir
            .ancestors()
            .take(6)
            .map(|d| d.join("START-MANTISSA.bat"))
            .find(|b| b.is_file())
            .unwrap_or_else(|| exe_dir.join("START-MANTISSA.bat"))
    });
    let root = start.parent().map(Path::to_path_buf).unwrap_or(exe_dir);
    let mut skip = false;
    let args = argv
        .iter()
        .filter(|a| {
            let s = skip || *a == "--start" || *a == "--self-test" || *a == "--background";
            skip = *a == "--start" || *a == "--self-test";
            !s && plain_arg(a)
        })
        .cloned()
        .collect();
    let _ = T0.set(Instant::now());
    let _ = std::fs::remove_file(root.join("mantissa-app.log"));
    let hidden = self_test.is_none() && argv.iter().any(|a| a == "--background");
    let _ = APP.set(Arc::new(App { root, start, token: token(), args, hidden, s: Mutex::new(State::default()) }));
    log(&format!("Mantissa.exe {}: starts {}", env!("CARGO_PKG_VERSION"), app().start.display()));
    sys::app_id(&app().root);

    let mut builder = tauri::Builder::default();
    if self_test.is_none() && other.is_none() {
        builder = builder.plugin(tauri_plugin_single_instance::init(|h, _argv, _cwd| started_again(h)));
    }
    let test = self_test.clone();
    let built = builder
        .setup(move |a| {
            let _ = HANDLE.set(a.handle().clone());
            let w = window(a.handle(), test.is_some())?;
            match &test {
                Some(url) => self_test_start(&w, url),
                None => {
                    let h = a.handle().clone();
                    std::thread::spawn(move || run_backend(h));
                    let h = a.handle().clone();
                    std::thread::spawn(move || watch(h));
                }
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("Mantissa's window");
    built.run(|_, e| {
        if let tauri::RunEvent::Exit = e {
            log("the window's loop ended");
        }
    });
}

/// An argument for START-MANTISSA.bat: the Start menu's (--setup ...); nothing cmd.exe would read as its own.
fn plain_arg(a: &str) -> bool {
    !a.is_empty() && !a.chars().any(|c| "\"&|<>^%!\r\n".contains(c)) && !a.starts_with("http")
}

/// This start's secret for /api/app/quit: only this app stops the server that way.
fn token() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let mut out = String::new();
    for n in 0..2u64 {
        let mut h = RandomState::new().build_hasher(); // (its keys come from the OS's random numbers)
        h.write_u64(n);
        h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
        h.write_u32(std::process::id());
        out += &format!("{:016x}", h.finish());
    }
    out
}

// ------------------------------------------------------------------------------------------------ the window

fn window(h: &AppHandle, test: bool) -> tauri::Result<WebviewWindow> {
    let w = WebviewWindowBuilder::new(h, WINDOW, WebviewUrl::App("index.html".into()))
        .title("Mantissa")
        .inner_size(1180.0, 820.0)
        .min_inner_size(420.0, 520.0)
        .background_color(tauri::window::Color(0x0f, 0x0f, 0x0f, 255))
        .visible(false)
        .initialization_script("window.__mantissaNotifyUrl = 'http://tauri.localhost/action/notify';")
        .on_navigation(allowed)
        .on_new_window(|url, _| {
            outside(&url);
            NewWindowResponse::Deny
        })
        // A file the page saves (a code block's Download, a chat exported): WebView2 writes it to Downloads, and its
        // own bubble for it was easy to miss - the Download arrow seemed to do nothing.  The page says it instead, in a
        // toast with Show in folder (window.mantissaApp in serve/web/app.js; its button is a link to /action/, below);
        // a handler of our own also hides WebView2's bubble.  Several in a row are allowed without WebView2's "wants to
        // download multiple files" question: the window shows only Mantissa's own pages (allowed), and a Block there
        // would stop every later download without a word.
        .on_download(|wv, e| {
            if let DownloadEvent::Finished { path: Some(p), success: true, .. } = e {
                log(&format!("downloaded {}", p.display()));
                let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                let id = {
                    let mut d = DOWNLOADS.lock().unwrap();
                    d.push(p);
                    d.len() - 1
                };
                let show = format!("http://tauri.localhost/action/show-download?id={id}");   // (action(): splash's origin)
                let _ = wv.eval(format!("window.mantissaApp && window.mantissaApp.downloaded({}, {})", json!(name), json!(show)));
            }
            true
        })
        .on_permission_request(|_, kind| match kind {
            PermissionKind::AutomaticDownloads => PermissionResponse::Allow,
            _ => PermissionResponse::Default,
        })
        .zoom_hotkeys_enabled(true)
        // Files dragged in from Explorer: Tauri's own drop handler took them before the page, so the chat's drop
        // (serve/web/chat-view.js) never saw them.  Without it WebView2 hands them to the page, like a browser.
        .disable_drag_drop_handler()
        .on_document_title_changed(|w, title| {
            self_test_seen(&title);
            let t = title.trim();
            let _ = w.set_title(if t.is_empty() || t.starts_with("http") { "Mantissa" } else { t });
        })
        .on_page_load(|w, p| {
            if p.event() == PageLoadEvent::Finished && splash(p.url()) {
                let st = app().s.lock().unwrap().status.clone();
                show_status(&w, &st);
            }
        })
        .build()?;
    if !test {
        place(&w);
    }
    if !test && app().hidden {
        log("started in the background (--background): the window stays hidden");
        tray(h);
    } else {
        let _ = w.show();
        let _ = w.set_focus();
    }
    w.on_window_event({
        let w = w.clone();
        let h = h.clone();
        move |e| {
            if let WindowEvent::CloseRequested { api, .. } = e {
                if keeps_running() {
                    api.prevent_close();
                    keep_place(&w);
                    let _ = w.hide();
                    tray(&h);
                    log("the window closed: Mantissa keeps running in the background");
                } else if APP.get().map(|a| a.s.lock().unwrap().process != 0).unwrap_or(false) {
                    api.prevent_close();
                    keep_place(&w);
                    let _ = w.hide();
                    std::thread::spawn(stop);
                } else {
                    keep_place(&w);
                }
            }
        }
    });
    Ok(w)
}

/// The window's close hides it instead (Keep running in the background): the server's page shows, nothing stops.
fn keeps_running() -> bool {
    let Some(a) = APP.get() else { return false };
    {
        let s = a.s.lock().unwrap();
        if s.process == 0 || s.quitting || s.page.is_none() || s.setup {
            return false;
        }
    }
    std::fs::read_to_string(a.root.join(OPTIONS))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.get("background").and_then(Value::as_bool))
        .unwrap_or(false)
}

/// The icon by the clock while Mantissa runs in the background (made once, kept until the app ends): a click opens
/// the window, its menu opens it or quits Mantissa.
fn tray(h: &AppHandle) {
    use tauri::menu::{Menu, MenuItem};
    use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
    if h.tray_by_id(TRAY).is_some() {
        return;
    }
    let made = (|| -> tauri::Result<()> {
        let open = MenuItem::with_id(h, "open", "Open Mantissa", true, None::<&str>)?;
        let quit = MenuItem::with_id(h, "quit", "Quit Mantissa", true, None::<&str>)?;
        let menu = Menu::with_items(h, &[&open, &quit])?;
        let mut b = TrayIconBuilder::with_id(TRAY)
            .tooltip("Mantissa is running in the background")
            .menu(&menu)
            .show_menu_on_left_click(false)
            .on_menu_event(|h, e| match e.id().as_ref() {
                "open" => front(h),
                "quit" => quit_all(h),
                _ => {}
            })
            .on_tray_icon_event(|t, e| {
                if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = e {
                    front(t.app_handle());
                }
            });
        if let Some(icon) = h.default_window_icon() {
            b = b.icon(icon.clone());
        }
        b.build(h)?;
        Ok(())
    })();
    if let Err(e) = made {
        log(&format!("no icon by the clock: {e}"));
    }
}

/// Quit Mantissa (the icon's menu): Mantissa stops as when the window closes, and the app ends with it.
fn quit_all(h: &AppHandle) {
    log("Quit Mantissa (the icon by the clock)");
    if app().s.lock().unwrap().process != 0 {
        std::thread::spawn(stop);
    } else {
        let h = h.clone();
        std::thread::spawn(move || end(&h));
    }
}

fn splash(u: &Url) -> bool {
    matches!(u.scheme(), "tauri") || u.host_str() == Some("tauri.localhost")
}

/// The splash's buttons are links to /action/<what> on its own origin: done here, never loaded.
fn action(u: &Url) -> bool {
    if !splash(u) || !u.path().starts_with("/action/") {
        return false;
    }
    let a = app();
    match u.path() {
        "/action/retry" => a.s.lock().unwrap().retry = true,
        "/action/log" => {
            let out = a.root.join(OUTPUT);
            sys::open(&out.to_string_lossy());
        }
        "/action/setup-log" => sys::open(&a.root.join(SETUP_LOG).to_string_lossy()),
        "/action/show-download" => {
            // (the page's Show in folder, after a download: the id the toast was given, never a path from the page)
            let id = u.query_pairs().find(|(k, _)| k == "id").and_then(|(_, v)| v.parse::<usize>().ok());
            if let Some(p) = id.and_then(|i| DOWNLOADS.lock().unwrap().get(i).cloned()) {
                sys::show_file(&p);
            }
        }
        "/action/notify" => {
            // (serve/web/notify.js: native Windows toast under Rccrd12.Mantissa instead of WebView2's 127.0.0.1:8080)
            if let Some(h) = HANDLE.get() {
                let (mut title, mut body, mut tag) = (String::new(), String::new(), String::new());
                for (k, v) in u.query_pairs() {
                    match k.as_ref() {
                        "title" => title = v.into_owned(),
                        "body" => body = v.into_owned(),
                        "tag" => tag = v.into_owned(),
                        _ => {}
                    }
                }
                if !title.is_empty() {
                    let h = h.clone();
                    let h_run = h.clone();
                    let _ = h.run_on_main_thread(move || sys::notify(&h_run, &title, &body, &tag));
                }
            }
        }
        "/action/end-other" => {
            if let Some(pid) = holder(&a.root) {
                log(&format!("Close the other Mantissa: pid {pid} ended"));
                sys::end_tree(pid);
            }
        }
        _ => {}
    }
    true
}

fn local(u: &Url) -> bool {
    matches!(u.scheme(), "http" | "https") && matches!(u.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"))
}

/// What the window may show: its own page, the server's (on this PC), blank pages; any other site opens in the browser.
fn allowed(u: &Url) -> bool {
    if action(u) {
        return false;
    }
    if splash(u) || local(u) || matches!(u.scheme(), "about" | "blob" | "data") {
        return true;
    }
    outside(u);
    false
}

fn outside(u: &Url) {
    if matches!(u.scheme(), "http" | "https" | "mailto") {
        sys::open(u.as_str()); // (one of the server's own pages too, asked for in a new window: the window keeps the chat)
    }
}

/// The splash's lines (splash/splash.js), kept for when it shows again.
fn status(h: &AppHandle, line: &str, detail: &str, still: bool) {
    set_status(h, Status { line: line.into(), detail: detail.into(), still, ..Default::default() });
}

fn set_status(h: &AppHandle, st: Status) {
    app().s.lock().unwrap().status = st.clone();
    if let Some(w) = h.get_webview_window(WINDOW) {
        show_status(&w, &st);
    }
}

fn show_status(w: &WebviewWindow, st: &Status) {
    if w.url().map(|u| splash(&u)).unwrap_or(false) {
        let _ = w.eval(format!(
            "window.mantissaStatus && window.mantissaStatus({}, {}, {}, {}, {}, {})",
            json!(st.line),
            json!(st.detail),
            st.still,
            json!(st.tail),
            st.failed,
            st.busy
        ));
    }
}

/// The end of what Mantissa printed (mantissa-output.log): its last `n` lines that say something.
fn output_tail(n: usize) -> String {
    let Ok(mut f) = std::fs::File::open(app().root.join(OUTPUT)) else { return String::new() };
    use std::io::{Seek, SeekFrom};
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let _ = f.seek(SeekFrom::Start(len.saturating_sub(16 * 1024)));
    let mut b = Vec::new();
    let _ = f.read_to_end(&mut b);
    let text = String::from_utf8_lossy(&b);
    let lines: Vec<&str> = text
        .split(['\n', '\r'])
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty())
        .collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

/// Mantissa stopped with an error: the splash says why (the note's words, when it left some), with the end of its
/// output, Try again and the log; the window stays until it is closed or Try again is pressed.
fn show_failure(h: &AppHandle, rc: Option<i64>) {
    let failure = app().s.lock().unwrap().failure.clone();
    let (line, detail) = match failure {
        Some((why, hint)) => ("Mantissa stopped".to_string(), cap(&[why, hint].iter().filter(|x| !x.is_empty()).cloned().collect::<Vec<_>>().join(". "))),
        None => (
            "Mantissa stopped".to_string(),
            match rc {
                Some(rc) => format!("It ended with exit code {rc} before its page could open. The end of what it printed is below."),
                None => "It did not start. The end of what it printed is below.".to_string(),
            },
        ),
    };
    splash_again(h);
    set_status(h, Status { line, detail, still: true, tail: output_tail(TAIL_LINES), failed: true, busy: false });
    front(h);
}

fn cap(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

fn splash_again(h: &AppHandle) {
    if let Some(w) = h.get_webview_window(WINDOW) {
        if !w.url().map(|u| splash(&u)).unwrap_or(true) {
            if let Ok(u) = Url::parse(if cfg!(windows) { "http://tauri.localhost/index.html" } else { "tauri://localhost/index.html" }) {
                let _ = w.navigate(u);
            }
        }
        app().s.lock().unwrap().page = None;
    }
}

fn front(h: &AppHandle) {
    if let Some(w) = h.get_webview_window(WINDOW) {
        let _ = w.show();
        let _ = w.unminimize();
        let _ = w.set_focus();
    }
}

/// Mantissa.exe started again: this window to the front - and, while it stops, Mantissa starts again after.
fn started_again(h: &AppHandle) {
    let again = {
        let mut s = app().s.lock().unwrap();
        if s.quitting {
            s.again = true;
        }
        s.again
    };
    if again {
        splash_again(h);
        status(h, "Mantissa is stopping…", "It starts again as soon as it has stopped.", false);
    }
    front(h);
}

/// Where the window was, and its size (in this folder, kept by updates): used again when it fits on a screen now.
fn place(w: &WebviewWindow) {
    let Ok(text) = std::fs::read_to_string(app().root.join(PLACE)) else { return };
    let Ok(v) = serde_json::from_str::<Value>(&text) else { return };
    let num = |k: &str| v.get(k).and_then(Value::as_i64);
    let (Some(x), Some(y), Some(wd), Some(ht)) = (num("x"), num("y"), num("width"), num("height")) else { return };
    if wd < 300 || ht < 300 || wd > 20000 || ht > 20000 {
        return;
    }
    let fits = w.available_monitors().unwrap_or_default().iter().any(|m| {
        let (p, s) = (m.position(), m.size());
        // (its title bar on that screen: the window can be moved from there)
        x + 80 < p.x as i64 + s.width as i64 && x + wd > p.x as i64 + 80 && y >= p.y as i64 - 8 && y + 40 < p.y as i64 + s.height as i64
    });
    if fits {
        let _ = w.set_position(tauri::PhysicalPosition::new(x as i32, y as i32));
        let _ = w.set_size(tauri::PhysicalSize::new(wd as u32, ht as u32));
    }
    if v.get("maximized").and_then(Value::as_bool).unwrap_or(false) {
        let _ = w.maximize();
    }
}

fn keep_place(w: &WebviewWindow) {
    let maximized = w.is_maximized().unwrap_or(false);
    if w.is_minimized().unwrap_or(false) {
        return;
    }
    let old: Value = std::fs::read_to_string(app().root.join(PLACE))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(json!({}));
    let v = match (maximized, w.outer_position(), w.inner_size()) {
        (false, Ok(p), Ok(s)) => json!({"x": p.x, "y": p.y, "width": s.width, "height": s.height, "maximized": false}),
        (true, _, _) if old.get("width").is_some() => {
            let mut o = old.clone();
            o["maximized"] = json!(true);
            o
        }
        _ => return,
    };
    let _ = std::fs::write(app().root.join(PLACE), v.to_string());
}

// ------------------------------------------------------------------------------------------------ Mantissa itself

/// START-MANTISSA.bat with no window (its output in mantissa-output.log), until it ends - and what its end means.
fn run_backend(h: AppHandle) {
    loop {
        let a = app();
        let bat = a.start.clone();
        let _ = std::fs::remove_file(a.root.join(READY));
        let _ = std::fs::rename(a.root.join(OUTPUT), a.root.join(OUTPUT_PREV)); // (the last start's, for a report)
        status(&h, "Starting Mantissa…", "", false);
        let out = a.root.join(OUTPUT);
        let spawned = sys::spawn(&bat, &a.args, &a.root, &out, &[
            ("MANTISSA_APP", "1".into()),
            ("MANTISSA_APP_TOKEN", a.token.clone()),
            ("MANTISSA_APP_READY", a.root.join(READY).to_string_lossy().into_owned()),
            ("MANTISSA_APP_OUTPUT", out.to_string_lossy().into_owned()),
            ("MANTISSA_OPEN", "0".into()),
            // (this Mantissa.exe hides in the background when asked to: the server offers it; and where it is, for
            //  Start with Windows)
            ("MANTISSA_APP_BACKGROUND", "1".into()),
            ("MANTISSA_APP_EXE", std::env::current_exe().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()),
            // (an app: it opens, then the model is chosen on the Models page - mantissa_app.py says the same; a
            //  checkout's START-MANTISSA.bat runs mantissa.py without it)
            ("MANTISSA_START_UNLOADED", std::env::var("MANTISSA_START_UNLOADED").unwrap_or_else(|_| "1".into())),
            // (its output goes to a file: as it comes, and in UTF-8 whatever the PC's code page)
            ("PYTHONUNBUFFERED", "1".into()),
            ("PYTHONIOENCODING", "utf-8".into()),
        ]);
        let (pid, process) = match spawned {
            Ok(x) => {
                log(&format!("started, pid {}", x.0));
                x
            }
            Err(e) => {
                log(&format!("could not start {}: {e}", bat.display()));
                splash_again(&h);
                set_status(&h, Status {
                    line: "Mantissa did not start".into(),
                    detail: format!("{} could not be started: {e}. Install Mantissa again with Mantissa-Setup.exe.", bat.display()),
                    still: true,
                    ..Default::default()
                });
                return;
            }
        };
        {
            let mut s = a.s.lock().unwrap();
            s.pid = pid;
            s.process = process;
            s.failure = None;
            s.retry = false;
            s.started = Some(Instant::now());
        }
        let rc = sys::wait(process);
        log(&format!("ended with {rc}"));
        let (quitting, again) = {
            let mut s = a.s.lock().unwrap();
            s.process = 0;
            s.page = None;
            let r = (s.quitting, s.again);
            s.quitting = false;
            s.again = false;
            r
        };
        let _ = std::fs::remove_file(a.root.join(READY));
        if again {
            splash_again(&h);
            front(&h);
            continue;
        }
        if quitting {
            log("Mantissa stopped: the app ends");
            end(&h);
            return;
        }
        match rc {
            UPDATE_EXIT => {
                sys::outlive(); // (the installer, if it could not leave the job, outlives this app)
                splash_again(&h);
                front(&h);
                status(&h, "Updating Mantissa…", "The new version installs by itself and opens in a minute or two.", false);
                std::thread::sleep(Duration::from_secs(3));
                end(&h); // (the installer waits for every program of this folder to end, this one too)
                return;
            }
            BUSY_EXIT => {
                splash_again(&h);
                let other = holder(&a.root).is_some();
                set_status(&h, Status {
                    line: "Mantissa is already running".into(),
                    detail: if other {
                        "Another Mantissa runs from this folder, maybe with no window (one ended from Task Manager leaves it running). This one starts as soon as that one has ended, or close it here."
                    } else {
                        "This one starts as soon as the other one has ended."
                    }
                    .into(),
                    busy: other,
                    ..Default::default()
                });
                std::thread::sleep(Duration::from_secs(2));
                continue;
            }
            RETRY_EXIT => {
                log("the setup starts again (Try again)");
                splash_again(&h);
                continue;
            }
            0 => {
                end(&h); // (Mantissa stopped: a failure read and closed on the setup's page ends with 0 too)
                return;
            }
            _ => {
                // (no console shows what went wrong: the window does, until it is closed or Try again is pressed)
                log("Mantissa stopped with an error: the window says why");
                show_failure(&h, Some(rc));
                loop {
                    std::thread::sleep(Duration::from_millis(250));
                    let mut s = a.s.lock().unwrap();
                    if s.retry {
                        s.retry = false;
                        break;
                    }
                }
                log("Try again");
                splash_again(&h);
                continue;
            }
        }
    }
}

/// The process that holds this folder (mantissa_app.py's note): its pid while it runs this folder's own Python
/// (python\python.exe here), None otherwise - a pid the note names may since be another program's.
fn holder(root: &Path) -> Option<u32> {
    let pid: u32 = std::fs::read_to_string(root.join(HOLDER)).ok()?.trim().parse().ok()?;
    let exe = sys::image(pid)?;
    let own = std::fs::canonicalize(root).ok()?;
    let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
    exe.starts_with(&own).then_some(pid)
}

/// The app's end, Mantissa having ended.  Tauri's exit, and the process's own a moment later: the end asked from
/// this thread, with the window hidden, did not always reach the window's loop (the workflow's end-to-end test waited
/// for it in vain, now and then), and nothing is left to save by then.
fn end(h: &AppHandle) {
    h.exit(0);
    std::thread::sleep(Duration::from_secs(3));
    log("the window's loop did not end: the app ends anyway");
    std::process::exit(0);
}

/// The window's close: the server asked to stop (its request in progress answers, the engine ends); before the server
/// listens - the setup, a model loading - Mantissa is ended at once.
fn stop() {
    let a = app();
    let (pid, page) = {
        let mut s = a.s.lock().unwrap();
        if s.quitting || s.process == 0 {
            return;
        }
        s.quitting = true;
        (s.pid, s.page.clone())
    };
    let answer = page.as_ref().and_then(|u| http(u, "POST", "/api/app/quit", Some(&a.token)));
    log(&format!("the window closed: the server asked to stop ({answer:?})"));
    if answer != Some(200) {
        sys::end_tree(pid);
        return;
    }
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(STOP_LONGEST_S) {
        let s = a.s.lock().unwrap();
        if s.process == 0 || s.pid != pid {
            return;
        }
        drop(s);
        std::thread::sleep(Duration::from_millis(250));
    }
    log("the stop took too long: ended");
    sys::end_tree(pid);
}

/// The note, read every half second: the page it names shown (the setup's, then the server's; again when its address
/// changes); while there is none, what Mantissa does now on the splash; a failure it names, on the splash.
fn watch(h: AppHandle) {
    let a = app();
    let mut setup_said = false;
    let mut failed_seen = false;
    let mut said = String::new();
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let (process, page, quitting, started) = {
            let s = a.s.lock().unwrap();
            (s.process, s.page.clone(), s.quitting, s.started)
        };
        if process == 0 || quitting {
            setup_said = false;
            failed_seen = false;
            said.clear();
            continue;
        }
        let note: Value = std::fs::read_to_string(a.root.join(READY))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or(Value::Null);
        let url = note.get("url").and_then(Value::as_str).and_then(|u| Url::parse(u).ok()).filter(local);
        let state = note.get("state").and_then(Value::as_str).unwrap_or("");
        // (mantissa.py stopped before a page came - a model's file missing, a failed check: setup.fail says why; the
        //  splash shows it once the process has ended, with the end of its output)
        if state == "failed" {
            if !failed_seen {
                failed_seen = true;
                let why = note.get("why").and_then(Value::as_str).unwrap_or("").to_string();
                let hint = note.get("hint").and_then(Value::as_str).unwrap_or("").to_string();
                log(&format!("Mantissa stopped: {why}"));
                a.s.lock().unwrap().failure = Some((why, hint));
                status(&h, "Mantissa is stopping…", "", false);
            }
            continue;
        }
        failed_seen = false;
        if state == "setup" && url.is_none() && !setup_said {
            setup_said = true;
            status(&h, "Setting Mantissa up…", "Checking this PC.", false);
        }
        a.s.lock().unwrap().setup = state == "setup";
        if let Some(u) = url {
            let same = page.as_ref().map(|p| p == &u || (p.origin() == u.origin() && state != "setup")).unwrap_or(false);
            if !same {
                if let Some(w) = h.get_webview_window(WINDOW) {
                    if state != "setup" {
                        // (Settings' Tell me when an answer is ready; the setup's page sends none)
                        sys::notifications(&w, &u, true);
                    }
                    log(&format!("{}: {}", if state == "setup" { "the setup's page" } else { "the server listens" }, u.as_str().split('?').next().unwrap_or("")));
                    if w.navigate(u.clone()).is_ok() {
                        a.s.lock().unwrap().page = Some(u.clone());
                        if page.is_some() {
                            front(&h); // (the setup is done: the chat comes to the front, ready)
                        }
                    }
                }
            }
            continue;
        }
        // no page yet, a while after the start (an update's first start, a model checked): the last line it printed
        if page.is_none() && started.map(|t| t.elapsed() > Duration::from_secs(SLOW_S)).unwrap_or(false) {
            let last = output_tail(1);
            let last: String = last.chars().take(160).collect();
            if !last.is_empty() && last != said {
                said = last.clone();
                let line = if setup_said { "Setting Mantissa up…" } else { "Starting Mantissa…" };
                status(&h, line, &last, false);
            }
        }
    }
}

/// One plain HTTP/1.1 request to the server on this PC: its status, None when it does not answer.
fn http(base: &Url, method: &str, path: &str, token: Option<&str>) -> Option<u16> {
    let host = base.host_str()?.trim_matches(|c| c == '[' || c == ']').to_string();
    let port = base.port_or_known_default()?;
    let addr: SocketAddr = (host.as_str(), port).to_socket_addrs().ok()?.next()?;
    let mut c = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).ok()?;
    c.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    c.set_write_timeout(Some(Duration::from_secs(2))).ok()?;
    let extra = token.map(|t| format!("X-Mantissa-App: {t}\r\n")).unwrap_or_default();
    let body = if method == "POST" { "{}" } else { "" };
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\n{extra}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    c.write_all(req.as_bytes()).ok()?;
    // the whole answer read (Connection: close: until the server closes): a socket closed with part of it unread is
    // reset on Windows, and the server's write of the rest failed - /api/app/quit then never stopped it
    let mut answer = Vec::new();
    let mut chunk = [0u8; 4096];
    while answer.len() < 1 << 20 {
        match c.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => answer.extend_from_slice(&chunk[..n]),
        }
    }
    let line = String::from_utf8_lossy(&answer[..answer.len().min(64)]).into_owned();
    line.split_whitespace().nth(1)?.parse().ok()
}

// ------------------------------------------------------------------------------------------------ --self-test

static TEST_URL: OnceLock<Url> = OnceLock::new();

/// --self-test <url>: the window loads the page, writes and reads its storage, then names the result in the page's title
/// (self_test_seen: 0 when it all worked).  Its notifications are blocked first, then allowed as at every start: the page
/// must see them allowed.  No result within 60 s: 1.
fn self_test_start(w: &WebviewWindow, url: &str) {
    let Ok(u) = Url::parse(url) else {
        eprintln!("--self-test: not an address: {url}");
        std::process::exit(2);
    };
    let _ = TEST_URL.set(u.clone());
    let w2 = w.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(500));
        sys::notifications(&w2, &u, false);
        std::thread::sleep(Duration::from_millis(500));
        sys::notifications(&w2, &u, true);
        let _ = w2.navigate(u.clone());
        let t = Instant::now();
        loop {
            std::thread::sleep(Duration::from_millis(500));
            if w2.url().map(|cur| cur.origin() == u.origin()).unwrap_or(false) {
                let _ = w2.eval(
                    "try{localStorage.setItem('mantissa-self-test','1');var ok=localStorage.getItem('mantissa-self-test')==='1';\
                     if(Notification.permission==='granted')\
                     document.title='mantissa-'+(ok?'ok':'nostorage')+' '+navigator.userAgent}catch(e){document.title='mantissa-error '+e}",
                );
            }
            if t.elapsed() > Duration::from_secs(60) {
                eprintln!("--self-test: the page did not load, or its notifications stayed blocked, within 60 s");
                std::process::exit(1);
            }
        }
    });
}

fn self_test_seen(title: &str) {
    if TEST_URL.get().is_none() {
        return;
    }
    if let Some(rest) = title.strip_prefix("mantissa-") {
        let ok = rest.starts_with("ok ");
        println!("self-test: {rest}");
        let _ = std::fs::write(app().root.join("mantissa-self-test.txt"), rest);
        std::process::exit(if ok { 0 } else { 1 });
    }
}

// ------------------------------------------------------------------------------------------------ Windows

#[cfg(windows)]
mod sys {
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::process::CommandExt;
    use std::path::Path;
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_BREAKAWAY_OK, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows::Win32::System::Registry::{
        RegCloseKey, RegCreateKeyExW, RegSetValueExW, HKEY, HKEY_CURRENT_USER, KEY_WRITE, REG_OPTION_NON_VOLATILE,
        REG_SZ,
    };
    use windows::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, QueryFullProcessImageNameW, WaitForSingleObject, CREATE_NO_WINDOW, INFINITE,
        PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::UI::Shell::{SetCurrentProcessExplicitAppUserModelID, ShellExecuteW};
    use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

    const AUMID: &str = "Rccrd12.Mantissa";

    fn wide(s: &std::ffi::OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    fn reg_sz(key: HKEY, name: &str, value: &std::ffi::OsStr) {
        let n = wide(std::ffi::OsStr::new(name));
        let v = wide(value);
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
        unsafe {
            let _ = RegSetValueExW(key, PCWSTR(n.as_ptr()), None, REG_SZ, Some(bytes));
        }
    }

    /// The Start menu shortcut's AppUserModelID (mantissa.iss): the taskbar button is the shortcut's, and pins it;
    /// HKCU\Software\Classes\AppUserModelId\Rccrd12.Mantissa gives Windows Toast notifications the app's name and icon
    /// even when run outside an installed shortcut.
    pub fn app_id(root: &Path) {
        let id = wide(std::ffi::OsStr::new(AUMID));
        unsafe {
            let _ = SetCurrentProcessExplicitAppUserModelID(PCWSTR(id.as_ptr()));
        }
        let sub = wide(std::ffi::OsStr::new(&format!("Software\\Classes\\AppUserModelId\\{AUMID}")));
        let mut key = HKEY::default();
        let ok = unsafe {
            RegCreateKeyExW(
                HKEY_CURRENT_USER,
                PCWSTR(sub.as_ptr()),
                None,
                PCWSTR::null(),
                REG_OPTION_NON_VOLATILE,
                KEY_WRITE,
                None,
                &mut key,
                None,
            )
            .is_ok()
        };
        if ok {
            reg_sz(key, "DisplayName", std::ffi::OsStr::new("Mantissa"));
            let icon = [root.join("serve").join("web").join("icon-192.png"), root.join("mantissa.ico")]
                .into_iter()
                .find(|p| p.is_file());
            if let Some(p) = icon {
                reg_sz(key, "IconUri", p.as_os_str());
            }
            unsafe {
                let _ = RegCloseKey(key);
            }
        }
    }

    fn xml_escape(s: &str, max_chars: usize) -> String {
        let mut out = String::with_capacity(s.len().min(max_chars * 2));
        for ch in s.chars().take(max_chars) {
            match ch {
                '&' => out.push_str("&amp;"),
                '<' => out.push_str("&lt;"),
                '>' => out.push_str("&gt;"),
                '"' => out.push_str("&quot;"),
                '\'' => out.push_str("&apos;"),
                c if c < ' ' && c != '\n' && c != '\t' => {}
                c => out.push(c),
            }
        }
        out
    }

    fn toast_tag(tag: &str) -> String {
        // Windows ToastNotification.Tag allows up to 64 characters.
        let clean: String = tag.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').collect();
        if !clean.is_empty() && clean.len() <= 64 {
            return clean;
        }
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut h = DefaultHasher::new();
        tag.hash(&mut h);
        format!("c{:016x}", h.finish())
    }

    /// Native Windows toast under Rccrd12.Mantissa: shows Mantissa's name and icon in the header (no 127.0.0.1:8080
    /// web origin), replaces older notifications of the same chat, and brings the window to the front on click.
    pub fn notify(h: &tauri::AppHandle, title: &str, body: &str, tag: &str) {
        use std::sync::{Mutex, OnceLock};
        use tauri::Manager;
        use windows::core::{IInspectable, Ref, HSTRING};
        use windows::Data::Xml::Dom::XmlDocument;
        use windows::Foundation::TypedEventHandler;
        use windows::UI::Notifications::{ToastNotification, ToastNotificationManager};

        static ACTIVE: OnceLock<Mutex<Vec<(String, ToastNotification)>>> = OnceLock::new();

        let body_xml = if body.is_empty() {
            String::new()
        } else {
            format!("<text>{}</text>", xml_escape(body, 400))
        };
        let xml = format!(
            "<toast><visual><binding template=\"ToastGeneric\"><text>{}</text>{}</binding></visual></toast>",
            xml_escape(title, 200),
            body_xml,
        );
        let run = || -> windows::core::Result<()> {
            let doc = XmlDocument::new()?;
            doc.LoadXml(&HSTRING::from(xml))?;
            let toast = ToastNotification::CreateToastNotification(&doc)?;
            let key = if tag.is_empty() { String::new() } else { toast_tag(tag) };
            if !key.is_empty() {
                toast.SetTag(&HSTRING::from(&key))?;
                toast.SetGroup(&HSTRING::from("chat"))?;
            }
            let h2 = h.clone();
            let raw_tag = tag.to_string();
            let _ = toast.Activated(&TypedEventHandler::<ToastNotification, IInspectable>::new(
                move |_sender: Ref<ToastNotification>, _args: Ref<IInspectable>| {
                    let h3 = h2.clone();
                    let tag3 = raw_tag.clone();
                    let _ = h2.run_on_main_thread(move || {
                        super::front(&h3);
                        if let Some(w) = h3.get_webview_window(super::WINDOW) {
                            let js = format!(
                                "window.mantissaApp && window.mantissaApp.notifyClicked({})",
                                serde_json::json!(tag3)
                            );
                            let _ = w.eval(js);
                        }
                    });
                    Ok(())
                },
            ));
            let notifier = ToastNotificationManager::CreateToastNotifierWithId(&HSTRING::from(AUMID))?;
            notifier.Show(&toast)?;
            // Keep the ToastNotification COM wrapper alive so the Activated handler fires when clicked later.
            let mut list = ACTIVE.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap();
            if !key.is_empty() {
                list.retain(|(k, _)| k != &key);
            }
            list.push((key, toast));
            if list.len() > 16 {
                let extra = list.len() - 16;
                list.drain(0..extra);
            }
            Ok(())
        };
        if let Err(e) = run() {
            super::log(&format!("native notification failed: {e}"));
        }
    }

    /// Notifications allowed (or blocked: the self-test) for `page`'s address, in the window's profile.  WebView2 asked,
    /// and kept a Block for good: the window has no address bar to undo it from.  Set at every start, so it goes over a
    /// Block already saved; whether Mantissa sends any is its own switch (serve/web/notify.js, off by default).
    pub fn notifications(w: &tauri::WebviewWindow, page: &tauri::Url, on: bool) {
        use webview2_com::Microsoft::Web::WebView2::Win32::{
            ICoreWebView2Profile4, ICoreWebView2_13, COREWEBVIEW2_PERMISSION_KIND_NOTIFICATIONS,
            COREWEBVIEW2_PERMISSION_STATE_ALLOW, COREWEBVIEW2_PERMISSION_STATE_DENY,
        };
        use webview2_com::SetPermissionStateCompletedHandler;
        use windows::core::{Interface, HSTRING};
        let origin = HSTRING::from(page.origin().ascii_serialization());
        let state = if on { COREWEBVIEW2_PERMISSION_STATE_ALLOW } else { COREWEBVIEW2_PERMISSION_STATE_DENY };
        let said = |r: windows::core::Result<()>| {
            if let Err(e) = r {
                super::log(&format!("the page's notifications could not be allowed: {e}"));
            }
        };
        let asked = w.with_webview(move |v| {
            let set = || unsafe {
                let profile = v.controller().CoreWebView2()?.cast::<ICoreWebView2_13>()?.Profile()?;
                let done = SetPermissionStateCompletedHandler::create(Box::new(move |r| {
                    said(r);
                    Ok(())
                }));
                profile.cast::<ICoreWebView2Profile4>()?.SetPermissionState(
                    COREWEBVIEW2_PERMISSION_KIND_NOTIFICATIONS,
                    &origin,
                    state,
                    &done,
                )
            };
            said(set());
        });
        if let Err(e) = asked {
            super::log(&format!("the page's notifications could not be allowed: {e}"));
        }
    }

    /// The job Mantissa runs in (this app's only, its handle held until the app ends): when the app ends - closed, or
    /// ended from Task Manager - Windows ends every process in it (KILL_ON_JOB_CLOSE).  BREAKAWAY_OK: the update's
    /// installer leaves it (mantissa_app.py starts it with CREATE_BREAKAWAY_FROM_JOB).  None when Windows refuses one.
    fn job() -> Option<HANDLE> {
        static JOB: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let raw = (*JOB.get_or_init(|| unsafe {
            let job = CreateJobObjectW(None, PCWSTR::null()).ok()?;
            if set_limits(job, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.0 | JOB_OBJECT_LIMIT_BREAKAWAY_OK.0) {
                Some(job.0 as usize)
            } else {
                let _ = CloseHandle(job);
                None
            }
        }))?;
        Some(HANDLE(raw as *mut std::ffi::c_void))
    }

    unsafe fn set_limits(job: HANDLE, flags: u32) -> bool {
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags.0 = flags;
        SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &limits as *const _ as *const std::ffi::c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
        .is_ok()
    }

    /// What runs in the job outlives this app from now on (the update: the installer, should it still be in the job).
    pub fn outlive() {
        if let Some(job) = job() {
            unsafe {
                let _ = set_limits(job, JOB_OBJECT_LIMIT_BREAKAWAY_OK.0);
            }
        }
    }

    /// The program a process runs (its full path), None when it is gone or not readable.
    pub fn image(pid: u32) -> Option<std::path::PathBuf> {
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
            let mut buf = vec![0u16; 1024];
            let mut n = buf.len() as u32;
            let ok = QueryFullProcessImageNameW(h, PROCESS_NAME_WIN32, windows::core::PWSTR(buf.as_mut_ptr()), &mut n).is_ok();
            let mut code = 0u32;
            let alive = GetExitCodeProcess(h, &mut code).is_ok() && code == 259; // (STILL_ACTIVE)
            let _ = CloseHandle(h);
            (ok && alive).then(|| std::path::PathBuf::from(String::from_utf16_lossy(&buf[..n as usize])))
        }
    }

    /// `cmd.exe /d /c ""<bat>" args"` with no window (CREATE_NO_WINDOW: a console nobody sees, which the programs it
    /// starts share, so none of them opens one), its output into `out` and nothing to read: (pid, process handle).
    pub fn spawn(bat: &Path, args: &[String], cwd: &Path, out: &Path, env: &[(&str, String)]) -> Result<(u32, isize), String> {
        use std::os::windows::io::IntoRawHandle;
        if !bat.is_file() {
            return Err("it is missing".into());
        }
        let comspec = std::env::var("ComSpec").unwrap_or_else(|_| "cmd.exe".into());
        let mut line = format!("/d /c \"\"{}\"", bat.display());
        for a in args {
            line.push_str(&format!(" \"{a}\""));
        }
        line.push('"');
        let log = std::fs::File::create(out).map_err(|e| format!("{}: {e}", out.display()))?;
        let err = log.try_clone().map_err(|e| e.to_string())?;
        let mut c = std::process::Command::new(comspec);
        c.raw_arg(line)
            .current_dir(cwd)
            .stdin(std::process::Stdio::null())
            .stdout(log)
            .stderr(err)
            .creation_flags(CREATE_NO_WINDOW.0);
        for (k, v) in env {
            c.env(k, v);
        }
        let child = c.spawn().map_err(|e| e.to_string())?;
        // (in the job before cmd.exe has read its script: what it starts - Python, the server, the engine - is in it too)
        use std::os::windows::io::AsRawHandle;
        let in_job = job().map(|j| unsafe { AssignProcessToJobObject(j, HANDLE(child.as_raw_handle())).is_ok() }).unwrap_or(false);
        if !in_job {
            super::log("not in the app's job: Mantissa.exe ended from Task Manager would leave Mantissa running");
        }
        let pid = child.id();
        Ok((pid, child.into_raw_handle() as isize))
    }

    /// Its exit code once it has ended (the handle closed).
    pub fn wait(process: isize) -> i64 {
        let h = HANDLE(process as *mut _);
        let mut code = 1u32;
        unsafe {
            WaitForSingleObject(h, INFINITE);
            let _ = GetExitCodeProcess(h, &mut code);
            let _ = CloseHandle(h);
        }
        code as i64
    }

    /// Mantissa ended at once, with everything it started (the engine too).
    pub fn end_tree(pid: u32) {
        let _ = std::process::Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(0x0800_0000) // (CREATE_NO_WINDOW)
            .status();
    }

    /// A file shown selected in its folder (Explorer).
    pub fn show_file(p: &Path) {
        let _ = std::process::Command::new("explorer.exe").raw_arg(format!("/select,\"{}\"", p.display())).spawn();
    }

    /// A link in the default browser (or mail app).
    pub fn open(url: &str) {
        let verb = wide(std::ffi::OsStr::new("open"));
        let file = wide(std::ffi::OsStr::new(url));
        unsafe {
            ShellExecuteW(None, PCWSTR(verb.as_ptr()), PCWSTR(file.as_ptr()), PCWSTR::null(), PCWSTR::null(), SW_SHOWNORMAL);
        }
    }
}

/// (Mantissa.exe is for Windows: elsewhere it builds, and says so)
#[cfg(not(windows))]
mod sys {
    use std::path::Path;
    pub fn app_id(_root: &Path) {}
    pub fn notify(_h: &tauri::AppHandle, _title: &str, _body: &str, _tag: &str) {}
    pub fn notifications(_w: &tauri::WebviewWindow, _page: &tauri::Url, _on: bool) {}
    pub fn spawn(_bat: &Path, _args: &[String], _cwd: &Path, _out: &Path, _env: &[(&str, String)]) -> Result<(u32, isize), String> {
        Err("Mantissa.exe runs on Windows".into())
    }
    pub fn wait(_process: isize) -> i64 {
        1
    }
    pub fn end_tree(_pid: u32) {}
    pub fn open(_url: &str) {}
    pub fn show_file(_p: &Path) {}
    pub fn outlive() {}
    pub fn image(_pid: u32) -> Option<std::path::PathBuf> {
        None
    }
}
