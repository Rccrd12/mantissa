//! Mantissa.exe: Mantissa for Windows as an app (what the Start menu's "Mantissa" runs).
//!
//! Its window opens at once, on its own page (splash/: "Starting…"), and it starts Mantissa beside it:
//! START-MANTISSA.bat (mantissa_app.py, then mantissa.py and the server) in a console of its own, minimized - the
//! console holds the setup the first time, and the server's log after.  The server, once it listens, writes its address
//! to the note MANTISSA_APP_READY names (serve/server.py, app_note), and the window shows its page: with no model loaded
//! yet, the Models page, where the model and its engine settings are chosen and Load loads it.
//!
//! * Closing the window stops Mantissa: the server is asked to stop (POST /api/app/quit, with this start's
//!   MANTISSA_APP_TOKEN) - the request in progress answers, the engine ends - and the app ends with it.  Closing the
//!   console stops it too.
//! * Started again while it runs: its window comes to the front (tauri-plugin-single-instance).
//! * The dashboard's update: the server ends for it, mantissa_app.py starts the installer (silent, once every program of
//!   this folder has ended) and ends with 75; the window says so and closes, and the installer opens Mantissa.exe again.
//! * 78: another Mantissa (START-MANTISSA.bat in a console) holds the folder: this one starts once it has ended.
//! * Links to other sites open in the browser.
//! * `Mantissa.exe --self-test <url>`: the window loads <url>, its storage is written and read, and the app ends with 0
//!   (the release workflow's check that WebView2 shows Mantissa's page).
//!
//! * `Mantissa.exe --start <script>`: that script in place of START-MANTISSA.bat, its folder in place of this one (the
//!   notes, the window's place): a checkout's START-UI-DEV.bat, the app with the mock engine, while the GPU is busy.
//!   It runs beside an installed Mantissa (no single instance).
//!
//! Built in a checkout (packaging\windows\app\target\release), it runs the checkout's own START-MANTISSA.bat.
//!
//! The other arguments go to START-MANTISSA.bat (the Start menu's "Mantissa - set up again" is `Mantissa.exe --setup`).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tauri::webview::{NewWindowResponse, PageLoadEvent};
use tauri::{AppHandle, Manager, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder, WindowEvent};

const WINDOW: &str = "main";
const READY: &str = ".mantissa-app-ready.json"; // the server's note: {"url", "pid"} or {"state": "setup" | "restarting"}
const PLACE: &str = ".mantissa-window.json"; // the window's place and size, from the last time
const UPDATE_EXIT: i64 = 75; // mantissa_app.py: the update's installer runs, Mantissa opens again after it
const BUSY_EXIT: i64 = 78; // mantissa_app.py: another Mantissa holds this folder
const QUIET_S: u64 = 6; // the server silent this long (not a restart): its console comes back, it says why
const RESTART_LONGEST_S: u64 = 900; // a restart (a switch loads a model) silent longer than this: the console too
const STOP_LONGEST_S: u64 = 200;
const SLOW_S: u64 = 20; // no server yet after this long: the splash points at the console // a stop's longest wait (mantissa.py waits 150 s for the server): then ended

#[derive(Default)]
struct State {
    pid: u32,
    process: isize, // the backend's process handle (cmd.exe running START-MANTISSA.bat), 0 when none runs
    console: isize, // its console window
    shown: bool,    // the console brought back by this app (so it minimizes it again)
    page: Option<Url>, // the server's page the window shows
    status: (String, String, bool),
    quitting: bool,
    again: bool, // started again while stopping: it starts once the stop is done
    started: Option<Instant>,
}

struct App {
    root: PathBuf,
    start: PathBuf, // START-MANTISSA.bat (or --start's script)
    token: String,
    args: Vec<String>,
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
            let s = skip || *a == "--start" || *a == "--self-test";
            skip = *a == "--start" || *a == "--self-test";
            !s && plain_arg(a)
        })
        .cloned()
        .collect();
    let _ = T0.set(Instant::now());
    let _ = std::fs::remove_file(root.join("mantissa-app.log"));
    let _ = APP.set(Arc::new(App { root, start, token: token(), args, s: Mutex::new(State::default()) }));
    log(&format!("Mantissa.exe {}: starts {}", env!("CARGO_PKG_VERSION"), app().start.display()));
    sys::app_id();

    let mut builder = tauri::Builder::default();
    if self_test.is_none() && other.is_none() {
        builder = builder.plugin(tauri_plugin_single_instance::init(|h, _argv, _cwd| started_again(h)));
    }
    let test = self_test.clone();
    let built = builder
        .setup(move |a| {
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
        .background_color(tauri::window::Color(0x17, 0x18, 0x1b, 255))
        .visible(false)
        .on_navigation(allowed)
        .on_new_window(|url, _| {
            outside(&url);
            NewWindowResponse::Deny
        })
        .zoom_hotkeys_enabled(true)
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
    let _ = w.show();
    let _ = w.set_focus();
    w.on_window_event({
        let w = w.clone();
        move |e| {
            if let WindowEvent::CloseRequested { api, .. } = e {
                if APP.get().map(|a| a.s.lock().unwrap().process != 0).unwrap_or(false) {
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

fn splash(u: &Url) -> bool {
    matches!(u.scheme(), "tauri") || u.host_str() == Some("tauri.localhost")
}

fn local(u: &Url) -> bool {
    matches!(u.scheme(), "http" | "https") && matches!(u.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"))
}

/// What the window may show: its own page, the server's (on this PC), blank pages; any other site opens in the browser.
fn allowed(u: &Url) -> bool {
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
    let st = (line.to_string(), detail.to_string(), still);
    app().s.lock().unwrap().status = st.clone();
    if let Some(w) = h.get_webview_window(WINDOW) {
        show_status(&w, &st);
    }
}

fn show_status(w: &WebviewWindow, st: &(String, String, bool)) {
    if w.url().map(|u| splash(&u)).unwrap_or(false) {
        let _ = w.eval(format!(
            "window.mantissaStatus && window.mantissaStatus({}, {}, {})",
            json!(st.0),
            json!(st.1),
            st.2
        ));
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

/// START-MANTISSA.bat in a console of its own, minimized, until it ends - and what its end means.
fn run_backend(h: AppHandle) {
    loop {
        let a = app();
        let bat = a.start.clone();
        let _ = std::fs::remove_file(a.root.join(READY));
        status(&h, "Starting Mantissa…", "", false);
        let spawned = sys::spawn(&bat, &a.args, &a.root, &[
            ("MANTISSA_APP", "1".into()),
            ("MANTISSA_APP_TOKEN", a.token.clone()),
            ("MANTISSA_APP_READY", a.root.join(READY).to_string_lossy().into_owned()),
            ("MANTISSA_OPEN", "0".into()),
            // (an app: it opens, then the model is chosen on the Models page - mantissa_app.py says the same; a
            //  checkout's START-MANTISSA.bat runs mantissa.py without it)
            ("MANTISSA_START_UNLOADED", std::env::var("MANTISSA_START_UNLOADED").unwrap_or_else(|_| "1".into())),
        ]);
        let (pid, process) = match spawned {
            Ok(x) => {
                log(&format!("started, pid {}", x.0));
                x
            }
            Err(e) => {
                log(&format!("could not start {}: {e}", bat.display()));
                status(&h, "Mantissa did not start", &format!("{} could not be started: {e}. Install Mantissa again with Mantissa-Setup.exe.", bat.display()), true);
                return;
            }
        };
        {
            let mut s = a.s.lock().unwrap();
            s.pid = pid;
            s.process = process;
            s.console = 0;
            s.shown = false;
            s.started = Some(Instant::now());
        }
        // its console window (to minimize it, and to bring it back when the server goes silent)
        for _ in 0..50 {
            if let Some(c) = sys::console_of(pid) {
                log("its console found");
                a.s.lock().unwrap().console = c;
                break;
            }
            if !sys::running(process) {
                break;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        let rc = sys::wait(process);
        log(&format!("ended with {rc}"));
        let (quitting, again) = {
            let mut s = a.s.lock().unwrap();
            s.process = 0;
            s.console = 0;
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
                splash_again(&h);
                front(&h);
                status(&h, "Updating Mantissa…", "The new version installs by itself and opens in a minute or two.", false);
                std::thread::sleep(Duration::from_secs(3));
                end(&h); // (the installer waits for every program of this folder to end, this one too)
                return;
            }
            BUSY_EXIT => {
                splash_again(&h);
                status(&h, "Mantissa is already running in another window", "This one starts as soon as that one has ended (close its console).", false);
                std::thread::sleep(Duration::from_secs(2));
                continue;
            }
            _ => {
                end(&h); // (the console closed, or Mantissa stopped: a failure was shown there, and waited for a key)
                return;
            }
        }
    }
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

/// The server's note, read every half second: its page shown when it listens (again, if its address changed); the setup's
/// console in front; the console back when the server goes silent, minimized again when it answers.
fn watch(h: AppHandle) {
    let a = app();
    let mut quiet_since: Option<Instant> = None;
    let mut restarting_since: Option<Instant> = None;
    let mut asked: Option<Instant> = None;
    let mut setup_shown = false;
    let mut slow_said = false;
    let mut failed_shown = false;
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let (process, console, page, quitting, started) = {
            let s = a.s.lock().unwrap();
            (s.process, s.console, s.page.clone(), s.quitting, s.started)
        };
        if process == 0 || quitting {
            quiet_since = None;
            restarting_since = None;
            setup_shown = false;
            slow_said = false;
            failed_shown = false;
            continue;
        }
        let note: Value = std::fs::read_to_string(a.root.join(READY))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or(Value::Null);
        let url = note.get("url").and_then(Value::as_str).and_then(|u| Url::parse(u).ok()).filter(local);
        let state = note.get("state").and_then(Value::as_str).unwrap_or("");
        if state == "setup" && !setup_shown && console != 0 {
            log("the setup runs in the console");
            setup_shown = true;
            sys::show(console, true);
            status(&h, "Setting Mantissa up", "In its console window: the PC check, the context, the model.", false);
        }
        // (no server yet after a while - the engine compiled again after an update, a model checked: its console says)
        if page.is_none() && url.is_none() && !setup_shown && !slow_said
            && started.map(|t| t.elapsed() > Duration::from_secs(SLOW_S)).unwrap_or(false)
        {
            slow_said = true;
            status(&h, "Starting Mantissa…", "Taking a while: its console, in the taskbar, shows what it is doing.", false);
        }
        // (mantissa.py stopped before a server came - a model's file missing, a failed check: setup.fail says so)
        if state == "failed" && !failed_shown {
            failed_shown = true;
            let why = note.get("why").and_then(Value::as_str).unwrap_or("");
            let hint = note.get("hint").and_then(Value::as_str).unwrap_or("");
            log(&format!("Mantissa stopped: {why}"));
            splash_again(&h);
            status(&h, "Mantissa stopped", &format!("{why}. {hint}. Its console, in front now, says more; close it to end."), true);
            sys::show(console, true);
            quiet_since = None;
            continue;
        }
        if state != "failed" {
            failed_shown = false;
        }
        restarting_since = if state == "restarting" { restarting_since.or(Some(Instant::now())) } else { None };
        if let Some(u) = url {
            let same = page.as_ref().map(|p| p.origin() == u.origin()).unwrap_or(false);
            if !same {
                if let Some(w) = h.get_webview_window(WINDOW) {
                    log(&format!("the server listens: {u}"));
                    if w.navigate(u.clone()).is_ok() {
                        let mut s = a.s.lock().unwrap();
                        s.page = Some(u.clone());
                        if setup_shown || s.shown {
                            s.shown = false;
                            drop(s);
                            sys::show(console, false);
                            front(&h);
                        } else if console != 0 {
                            drop(s);
                            sys::show(console, false); // (minimized already; started by hand it may not be)
                        }
                        setup_shown = false;
                    }
                }
                quiet_since = None;
                continue;
            }
        }
        // the page shows the server's: is it still there?
        let Some(p) = page else { continue };
        if asked.map(|t| t.elapsed() < Duration::from_secs(2)).unwrap_or(false) {
            continue;
        }
        asked = Some(Instant::now());
        if http(&p, "GET", "/health", None) == Some(200) {
            quiet_since = None;
            let mut s = a.s.lock().unwrap();
            if s.shown {
                s.shown = false;
                drop(s);
                sys::show(console, false);
            }
            continue;
        }
        let since = *quiet_since.get_or_insert_with(Instant::now);
        let long = match restarting_since {
            Some(r) => r.elapsed() > Duration::from_secs(RESTART_LONGEST_S),
            None => since.elapsed() > Duration::from_secs(QUIET_S),
        };
        let mut s = a.s.lock().unwrap();
        if long && !s.shown && console != 0 {
            log("the server does not answer: its console shown");
            s.shown = true;
            drop(s);
            sys::show(console, true);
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
/// (self_test_seen: 0 when it all worked).  No result within 60 s: 1.
fn self_test_start(w: &WebviewWindow, url: &str) {
    let Ok(u) = Url::parse(url) else {
        eprintln!("--self-test: not an address: {url}");
        std::process::exit(2);
    };
    let _ = TEST_URL.set(u.clone());
    let w2 = w.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(500));
        let _ = w2.navigate(u.clone());
        let t = Instant::now();
        loop {
            std::thread::sleep(Duration::from_millis(500));
            if w2.url().map(|cur| cur.origin() == u.origin()).unwrap_or(false) {
                let _ = w2.eval(
                    "try{localStorage.setItem('mantissa-self-test','1');var ok=localStorage.getItem('mantissa-self-test')==='1';\
                     document.title='mantissa-'+(ok?'ok':'nostorage')+' '+navigator.userAgent}catch(e){document.title='mantissa-error '+e}",
                );
            }
            if t.elapsed() > Duration::from_secs(60) {
                eprintln!("--self-test: the page did not load within 60 s");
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
    use windows::core::{PCWSTR, PWSTR};
    use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND, WAIT_OBJECT_0};
    use windows::Win32::System::Console::{AttachConsole, FreeConsole, GetConsoleWindow};
    use windows::Win32::System::Threading::{
        CreateProcessW, GetExitCodeProcess, WaitForSingleObject, CREATE_NEW_CONSOLE, CREATE_UNICODE_ENVIRONMENT, INFINITE,
        PROCESS_INFORMATION, STARTF_USESHOWWINDOW, STARTUPINFOW,
    };
    use windows::Win32::UI::Shell::{SetCurrentProcessExplicitAppUserModelID, ShellExecuteW};
    use windows::Win32::UI::WindowsAndMessaging::{
        IsWindow, SetForegroundWindow, ShowWindow, SW_RESTORE, SW_SHOWMINNOACTIVE, SW_SHOWNORMAL,
    };

    fn wide(s: &std::ffi::OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    /// The Start menu shortcut's AppUserModelID (mantissa.iss): the taskbar button is the shortcut's, and pins it.
    pub fn app_id() {
        let id = wide(std::ffi::OsStr::new("Rccrd12.Mantissa"));
        unsafe {
            let _ = SetCurrentProcessExplicitAppUserModelID(PCWSTR(id.as_ptr()));
        }
    }

    /// `cmd.exe /d /c ""<bat>" args"` in a new console, minimized and not activated: (pid, process handle).
    pub fn spawn(bat: &Path, args: &[String], cwd: &Path, env: &[(&str, String)]) -> Result<(u32, isize), String> {
        if !bat.is_file() {
            return Err("it is missing".into());
        }
        for (k, v) in env {
            // (inherited by the child: this process reads none of them)
            std::env::set_var(k, v);
        }
        let comspec = std::env::var("ComSpec").unwrap_or_else(|_| "cmd.exe".into());
        let mut line = format!("\"{}\" /d /c \"\"{}\"", comspec, bat.display());
        for a in args {
            line.push_str(&format!(" \"{a}\""));
        }
        line.push('"');
        let mut cmd: Vec<u16> = line.encode_utf16().chain(std::iter::once(0)).collect();
        let dir = wide(cwd.as_os_str());
        let si = STARTUPINFOW {
            cb: std::mem::size_of::<STARTUPINFOW>() as u32,
            dwFlags: STARTF_USESHOWWINDOW,
            wShowWindow: SW_SHOWMINNOACTIVE.0 as u16,
            ..Default::default()
        };
        let mut pi = PROCESS_INFORMATION::default();
        unsafe {
            CreateProcessW(
                PCWSTR::null(),
                Some(PWSTR(cmd.as_mut_ptr())),
                None,
                None,
                false,
                CREATE_NEW_CONSOLE | CREATE_UNICODE_ENVIRONMENT,
                None,
                PCWSTR(dir.as_ptr()),
                &si,
                &mut pi,
            )
            .map_err(|e| e.message().to_string())?;
            let _ = CloseHandle(pi.hThread);
        }
        Ok((pi.dwProcessId, pi.hProcess.0 as isize))
    }

    pub fn running(process: isize) -> bool {
        unsafe { WaitForSingleObject(HANDLE(process as *mut _), 0) != WAIT_OBJECT_0 }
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

    /// The console window of process `pid` (attached to for a moment).
    pub fn console_of(pid: u32) -> Option<isize> {
        unsafe {
            let _ = FreeConsole();
            AttachConsole(pid).ok()?;
            let w = GetConsoleWindow();
            let _ = FreeConsole();
            (!w.0.is_null()).then_some(w.0 as isize)
        }
    }

    /// The console in front (`front`), or minimized.
    pub fn show(console: isize, front: bool) {
        let w = HWND(console as *mut _);
        unsafe {
            if console == 0 || !IsWindow(Some(w)).as_bool() {
                return;
            }
            if front {
                let _ = ShowWindow(w, SW_RESTORE);
                let _ = SetForegroundWindow(w);
            } else {
                let _ = ShowWindow(w, SW_SHOWMINNOACTIVE);
            }
        }
    }

    /// Mantissa ended at once, with everything it started (the engine too).
    pub fn end_tree(pid: u32) {
        let _ = std::process::Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(0x0800_0000) // (CREATE_NO_WINDOW)
            .status();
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
    pub fn app_id() {}
    pub fn spawn(_bat: &Path, _args: &[String], _cwd: &Path, _env: &[(&str, String)]) -> Result<(u32, isize), String> {
        Err("Mantissa.exe runs on Windows".into())
    }
    pub fn running(_process: isize) -> bool {
        false
    }
    pub fn wait(_process: isize) -> i64 {
        1
    }
    pub fn console_of(_pid: u32) -> Option<isize> {
        None
    }
    pub fn show(_console: isize, _front: bool) {}
    pub fn end_tree(_pid: u32) {}
    pub fn open(_url: &str) {}
}
