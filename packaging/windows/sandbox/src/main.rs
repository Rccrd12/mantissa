// mantissa-sandbox.exe: runs one command a model asked for, in the Windows sandbox (sandbox.rs), for Mantissa's server
// (serve/sandbox.py), which starts it once per command.
//
//   mantissa-sandbox check     prints {"available": true} or {"available": false, "why": "…"}
//   mantissa-sandbox run       reads a request (JSON) on stdin, prints the result (JSON) on stdout
//   mantissa-sandbox live      the Preview's Run (serve/preview.py): the request on stdin's first line, then what
//                              follows on stdin goes to the command as it comes (what the user types); what the
//                              command prints comes out as it comes, one JSON line each {"out": "…"}, then the
//                              result's line {"done": true, "code": …, "ms": …, "timed_out": …, "not_started": …}
//
// The request:
//   command      one line, as typed in cmd.exe (&& and | work); at most MAX_COMMAND characters
//   folder       the chat's folder: the command starts there and may read and write it
//   temp         its temporary folder (TEMP, TMP), writable too; emptied by the caller
//   read         folders it may read and run: the runtimes (Python, Node) the caller found
//   path_first   folders put before PATH (where those runtimes' programs are)
//   env          variables set on top of the few the helper passes on (never keys or tokens)
//   internet     true: the internetClient capability; false: none, and proxies pointed nowhere
//   timeout_s    stopped after this, with everything it started
//   memory_mb    all its programs together, at most (0: no limit)
//   processes    programs at once, at most (0: no limit)
//   max_output   bytes of what it printed kept, stdout then stderr
//
// The result: {"code": 0 | null, "output": "…", "ms": 1234, "timed_out": false, "not_started": null | "why"}.
// The helper itself exits 0 whenever it could answer, whatever the command did; 2 for a request it can't read.

mod sandbox;

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// The longest command a model may give.
const MAX_COMMAND: usize = 4_000;
/// What is kept of what a command printed, unless the request says less.
const MAX_OUTPUT: usize = 64 * 1024;
/// The longest a command may run, whatever the request says.
const MAX_TIMEOUT: u64 = 3_600;

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Request {
    command: String,
    folder: PathBuf,
    temp: Option<PathBuf>,
    #[serde(default)]
    read: Vec<PathBuf>,
    #[serde(default)]
    path_first: Vec<PathBuf>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    internet: bool,
    #[serde(default = "default_timeout")]
    timeout_s: u64,
    #[serde(default)]
    memory_mb: u64,
    #[serde(default)]
    processes: u32,
    max_output: Option<usize>,
}

fn default_timeout() -> u64 {
    120
}

#[derive(Serialize, Debug, Default, PartialEq)]
struct Ran {
    code: Option<i32>,
    output: String,
    ms: u64,
    timed_out: bool,
    not_started: Option<String>,
}

impl Ran {
    fn failed(why: impl Into<String>) -> Ran {
        Ran { not_started: Some(why.into()), ..Default::default() }
    }
}

/// A command as given: one line, not empty, not too long. Err: why not, for the model.
fn checked_command(command: &str) -> Result<&str, String> {
    let command = command.trim();
    if command.is_empty() {
        return Err("Give the command to run.".into());
    }
    if command.len() > MAX_COMMAND {
        return Err(format!(
            "The command is too long ({} characters, {MAX_COMMAND} at most): write a script in your folder and run that.",
            command.len()
        ));
    }
    if command.contains(['\n', '\r', '\0']) {
        return Err("Give one line: cmd.exe runs only the first of several. Join commands with &&, or write a script in your folder and run that.".into());
    }
    Ok(command)
}

/// cmd.exe's line for `command`: no AutoRun (/d), the command as it is between the outer quotes (/s), the console's
/// code page set to UTF-8 first, so what its own commands print (dir, type) reads as text.  chcp's own line isn't sent
/// to `>nul`: the NUL device is closed to the AppContainer ("Access is denied"), so `without_chcp` takes it off.
fn cmd_line(command: &str) -> String {
    format!("/d /s /c \"chcp 65001 & {command}\"")
}

/// What the command printed without chcp's first line ("Active code page: 65001", in the language of Windows).
fn without_chcp(stdout: &str) -> &str {
    match stdout.split_once('\n') {
        Some((first, rest)) if first.trim_end().ends_with("65001") => rest,
        None if stdout.trim_end().ends_with("65001") => "",
        _ => stdout,
    }
}

/// The variables the command gets on top of the few passed on: the request's, then the helper's own (a request can't
/// undo them): TEMP and TMP in its temporary folder, UTF-8 for Python, PATH with the runtimes first, and with no
/// internet every proxy pointed at a port nothing listens on (the sandbox holds it anyway).
fn command_env(req: &Request, temp: &Path) -> Vec<(String, String)> {
    let text = |p: &Path| p.to_string_lossy().to_string();
    let mut env: Vec<(String, String)> = req.env.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let path_now = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).unwrap_or_default();
    let path = std::env::join_paths(req.path_first.iter().cloned().chain(path_now))
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    env.extend([
        ("PATH".to_string(), path),
        ("TEMP".to_string(), text(temp)),
        ("TMP".to_string(), text(temp)),
        ("PYTHONIOENCODING".to_string(), "utf-8".to_string()),
        ("PYTHONUTF8".to_string(), "1".to_string()),
        ("PIP_NO_CACHE_DIR".to_string(), "1".to_string()),
        ("PIP_DISABLE_PIP_VERSION_CHECK".to_string(), "1".to_string()),
        ("npm_config_cache".to_string(), text(&temp.join("npm"))),
    ]);
    if !req.internet {
        for var in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"] {
            env.push((var.to_string(), "http://127.0.0.1:9".to_string()));
        }
        env.push(("NO_PROXY".to_string(), String::new()));
    }
    env
}

/// The request's command started in the sandbox (its stdin, stdout and stderr still the child's), or why not.
fn start(req: &Request) -> Result<sandbox::Contained, Ran> {
    let command = checked_command(&req.command).map_err(Ran::failed)?;
    if !req.folder.is_absolute() || !req.folder.is_dir() {
        return Err(Ran::failed(format!("The chat's folder {} isn't there.", req.folder.display())));
    }
    let temp = req.temp.clone().unwrap_or_else(|| req.folder.join(".tmp"));
    if let Err(e) = std::fs::create_dir_all(&temp) {
        return Err(Ran::failed(format!("The command's temporary folder couldn't be made: {e}")));
    }
    let windows = std::env::var_os("SystemRoot").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
    let cmd = windows.join("System32").join("cmd.exe");
    let env = command_env(req, &temp);
    let line = cmd_line(command);
    let write = [req.folder.clone(), temp.clone()];
    let launch = sandbox::Launch {
        exe: &cmd,
        args: &[],
        cwd: &req.folder,
        env: &env,
        read: &req.read,
        write: &write,
        network: req.internet,
        line: Some(&line),
        memory: req.memory_mb.saturating_mul(1024 * 1024),
        processes: req.processes,
    };
    sandbox::spawn(&launch).map_err(|e| Ran::failed(format!("The command couldn't start in the Windows sandbox: {e}")))
}

/// Runs the request in the sandbox. Blocking.
fn run(req: &Request) -> Ran {
    let started = Instant::now();
    let mut child = match start(req) {
        Ok(c) => c,
        Err(ran) => return ran,
    };
    drop(child.stdin.take());
    let cap = req.max_output.unwrap_or(MAX_OUTPUT).min(MAX_OUTPUT * 16);
    let out = read_all(child.stdout.take(), cap);
    let err = read_all(child.stderr.take(), cap);
    let limit = Duration::from_secs(req.timeout_s.clamp(1, MAX_TIMEOUT));
    let running = Instant::now();
    let code = loop {
        match child.try_wait() {
            Ok(Some(code)) => break Some(code),
            Ok(None) if running.elapsed() < limit => std::thread::sleep(Duration::from_millis(40)),
            _ => break None,
        }
    };
    // Whatever it left running ends with it (its job).
    child.kill();
    let deadline = Instant::now() + Duration::from_secs(2);
    let stdout = collect(out, deadline);
    let stderr = collect(err, deadline);
    let mut output = [without_chcp(&stdout).trim_end(), stderr.trim_end()].into_iter().filter(|p| !p.is_empty()).collect::<Vec<_>>().join("\n");
    if output.len() > cap {
        let mut end = cap;
        while !output.is_char_boundary(end) {
            end -= 1;
        }
        output.truncate(end);
    }
    Ran { code, output, ms: started.elapsed().as_millis() as u64, timed_out: code.is_none(), not_started: None }
}

/// What `live` keeps of what a command printed, at most: past it, the rest is read and dropped.
const LIVE_OUTPUT: usize = 4 * 1024 * 1024;

/// Bytes as text, a character split between two reads kept for the next (`held`): what comes out is always whole.
fn whole_text(held: &mut Vec<u8>, chunk: &[u8]) -> String {
    held.extend_from_slice(chunk);
    let upto = match std::str::from_utf8(held) {
        Ok(_) => held.len(),
        Err(e) if e.error_len().is_none() => e.valid_up_to(), // (an unfinished character at the end: kept)
        Err(_) => held.len(),
    };
    let text = String::from_utf8_lossy(&held[..upto]).to_string();
    held.drain(..upto);
    text
}

/// Stdout's first line, chcp's "Active code page: 65001", held back until it is whole, then dropped (`without_chcp`).
struct FirstLine {
    pending: Option<String>,
}

impl FirstLine {
    fn pass(&mut self, text: String) -> String {
        let Some(mut first) = self.pending.take() else { return text };
        first.push_str(&text);
        if first.contains('\n') {
            without_chcp(&first).to_string()
        } else {
            self.pending = Some(first);
            String::new()
        }
    }
}

/// The Preview's Run: the request started, the user's typing (`input`, what is left of stdin) sent on to it as it
/// comes, and what it prints written to `out` as it comes, one JSON line each.
fn live(req: &Request, input: impl Read + Send + 'static, out: &mut impl Write) -> Ran {
    let started = Instant::now();
    let mut child = match start(req) {
        Ok(c) => c,
        Err(ran) => return ran,
    };
    if let Some(mut to_child) = child.stdin.take() {
        let mut input = input;
        std::thread::spawn(move || {
            let mut chunk = [0u8; 4096];
            loop {
                match input.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if to_child.write_all(&chunk[..n]).and_then(|_| to_child.flush()).is_err() {
                            break;
                        }
                    }
                }
            }
        });
    }
    let (tx, rx) = std::sync::mpsc::channel::<(bool, Vec<u8>)>();
    let mut readers = 0;
    for (is_out, pipe) in [(true, child.stdout.take()), (false, child.stderr.take())] {
        let Some(mut pipe) = pipe else { continue };
        let tx = tx.clone();
        readers += 1;
        std::thread::spawn(move || {
            let mut chunk = [0u8; 8192];
            loop {
                match pipe.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        if tx.send((is_out, chunk[..n].to_vec())).is_err() {
                            break;
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
            let _ = tx.send((is_out, Vec::new())); // (this pipe ended)
        });
    }
    drop(tx);
    let (mut held_out, mut held_err) = (Vec::new(), Vec::new());
    let mut first = FirstLine { pending: Some(String::new()) };
    let mut sent = 0usize;
    let mut emit = |text: String, out: &mut dyn Write| {
        if text.is_empty() || sent >= LIVE_OUTPUT {
            return;
        }
        sent += text.len();
        let _ = writeln!(out, "{}", serde_json::json!({ "out": text }));
        let _ = out.flush();
    };
    let limit = Duration::from_secs(req.timeout_s.clamp(1, MAX_TIMEOUT));
    let mut code = None;
    let mut ended: Option<Instant> = None; // the command ended: its pipes are read a little longer, then let go
    loop {
        match rx.recv_timeout(Duration::from_millis(40)) {
            Ok((_, bytes)) if bytes.is_empty() => readers -= 1,
            Ok((true, bytes)) => {
                let text = whole_text(&mut held_out, &bytes);
                let text = first.pass(text);
                emit(text, out);
            }
            Ok((false, bytes)) => {
                let text = whole_text(&mut held_err, &bytes);
                emit(text, out);
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                readers = 0;
                std::thread::sleep(Duration::from_millis(40));
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
        }
        match ended {
            None => match child.try_wait() {
                Ok(Some(c)) => {
                    code = Some(c);
                    ended = Some(Instant::now());
                    child.kill(); // (whatever it left running ends with it: its job)
                }
                Ok(None) if started.elapsed() < limit => {}
                _ => {
                    ended = Some(Instant::now());
                    child.kill();
                }
            },
            Some(at) if readers == 0 || at.elapsed() > Duration::from_secs(2) => break,
            Some(_) => {}
        }
    }
    // a prompt with no line end, a first line that never ended: still shown
    if let Some(rest) = first.pending.take() {
        emit(without_chcp(&rest).to_string(), out);
    }
    emit(String::from_utf8_lossy(&held_out).to_string(), out);
    emit(String::from_utf8_lossy(&held_err).to_string(), out);
    Ran { code, output: String::new(), ms: started.elapsed().as_millis() as u64, timed_out: code.is_none(), not_started: None }
}

/// `live`'s last line: how it ended.
fn done_line(ran: &Ran) -> serde_json::Value {
    serde_json::json!({"done": true, "code": ran.code, "ms": ran.ms, "timed_out": ran.timed_out,
                       "not_started": ran.not_started})
}

type Reading = (Arc<Mutex<Vec<u8>>>, std::sync::mpsc::Receiver<()>);

/// Reads a pipe to its end on a thread of its own, keeping `cap` bytes (the rest is read and dropped, so the command
/// never stalls on a full pipe).
fn read_all(r: Option<std::fs::File>, cap: usize) -> Reading {
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let buf = Arc::new(Mutex::new(Vec::new()));
    let held = buf.clone();
    std::thread::spawn(move || {
        if let Some(mut r) = r {
            let mut chunk = [0u8; 8192];
            loop {
                match r.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        let mut held = held.lock().unwrap_or_else(|e| e.into_inner());
                        let room = cap.saturating_sub(held.len());
                        held.extend_from_slice(&chunk[..n.min(room)]);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
        }
        let _ = tx.send(());
    });
    (buf, rx)
}

/// What a pipe gave, once it ended or the deadline passed (a program the command started may hold its end open).
fn collect((buf, rx): Reading, deadline: Instant) -> String {
    let _ = rx.recv_timeout(deadline.saturating_duration_since(Instant::now()));
    let held = buf.lock().unwrap_or_else(|e| e.into_inner());
    String::from_utf8_lossy(&held).to_string()
}

fn check() -> serde_json::Value {
    if sandbox::available() {
        serde_json::json!({"available": true})
    } else if cfg!(windows) {
        serde_json::json!({"available": false, "why": "Windows didn't let Mantissa make its sandbox."})
    } else {
        serde_json::json!({"available": false, "why": "The sandbox is only on Windows."})
    }
}

fn main() {
    let arg = std::env::args().nth(1).unwrap_or_default();
    let answer = match arg.as_str() {
        "check" => check(),
        "run" => {
            let mut text = String::new();
            if std::io::stdin().read_to_string(&mut text).is_err() {
                eprintln!("mantissa-sandbox: the request isn't text");
                std::process::exit(2);
            }
            let req: Request = match serde_json::from_str(&text) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("mantissa-sandbox: the request can't be read: {e}");
                    std::process::exit(2);
                }
            };
            serde_json::to_value(run(&req)).unwrap_or_default()
        }
        "live" => {
            // the request is stdin's first line, read a byte at a time so nothing after it is taken from the command
            let mut stdin = std::io::stdin();
            let mut line = Vec::new();
            let mut b = [0u8; 1];
            while let Ok(1) = stdin.read(&mut b) {
                if b[0] == b'\n' {
                    break;
                }
                line.push(b[0]);
            }
            let req: Request = match serde_json::from_slice(&line) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("mantissa-sandbox: the request can't be read: {e}");
                    std::process::exit(2);
                }
            };
            let mut out = std::io::stdout();
            let ran = live(&req, stdin, &mut out);
            done_line(&ran)
        }
        "--version" => serde_json::json!({"version": env!("CARGO_PKG_VERSION")}),
        _ => {
            eprintln!("usage: mantissa-sandbox check | run | live (a JSON request on stdin)");
            std::process::exit(2);
        }
    };
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{answer}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(json: &str) -> Request {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn a_command_is_one_short_line() {
        assert_eq!(checked_command("  npm test "), Ok("npm test"));
        assert!(checked_command("").is_err());
        assert!(checked_command("echo a\necho b").unwrap_err().contains("one line"));
        assert!(checked_command(&"x".repeat(MAX_COMMAND + 1)).unwrap_err().contains("too long"));
    }

    #[test]
    fn cmd_runs_it_whole_in_utf8() {
        assert_eq!(cmd_line("npm test && echo \"ok\""), "/d /s /c \"chcp 65001 & npm test && echo \"ok\"\"");
        assert_eq!(without_chcp("Active code page: 65001\r\nok\r\n"), "ok\r\n");
        assert_eq!(without_chcp("Tabella codici attiva: 65001\r\n"), "");
        assert_eq!(without_chcp("Tabella codici attiva: 65001"), "");
        assert_eq!(without_chcp("ok\r\n"), "ok\r\n");
    }

    #[test]
    fn requests_read_with_their_defaults() {
        let r = request(r#"{"command": "echo hi", "folder": "C:\\chat"}"#);
        assert_eq!(r.timeout_s, 120);
        assert!(!r.internet);
        assert!(r.read.is_empty() && r.env.is_empty());
        assert!(serde_json::from_str::<Request>(r#"{"command": "x", "folder": "C:\\c", "network": true}"#).is_err());
    }

    #[test]
    fn no_internet_points_proxies_nowhere_and_the_helper_has_the_last_word() {
        let r = request(r#"{"command": "x", "folder": "C:\\c", "env": {"TEMP": "C:\\elsewhere", "MY_VAR": "1"}}"#);
        let env = command_env(&r, Path::new("C:\\t"));
        let last = |name: &str| env.iter().rev().find(|(k, _)| k == name).map(|(_, v)| v.clone());
        assert_eq!(last("TEMP").as_deref(), Some("C:\\t"));
        assert_eq!(last("MY_VAR").as_deref(), Some("1"));
        assert_eq!(last("HTTPS_PROXY").as_deref(), Some("http://127.0.0.1:9"));
        let r = request(r#"{"command": "x", "folder": "C:\\c", "internet": true}"#);
        assert!(command_env(&r, Path::new("C:\\t")).iter().all(|(k, _)| k != "HTTPS_PROXY"));
    }

    #[test]
    fn a_bad_command_never_starts() {
        let r = request(r#"{"command": "", "folder": "/"}"#);
        assert_eq!(run(&r).not_started.as_deref(), Some("Give the command to run."));
        let r = request(r#"{"command": "echo hi", "folder": "relative"}"#);
        assert!(run(&r).not_started.unwrap().contains("isn't there"));
    }

    #[test]
    fn live_text_is_whole_characters() {
        let mut held = Vec::new();
        let e = "è".as_bytes();
        assert_eq!(whole_text(&mut held, &[b'a', e[0]]), "a");
        assert_eq!(whole_text(&mut held, &[e[1], b'b']), "èb");
        assert!(held.is_empty());
        let mut first = FirstLine { pending: Some(String::new()) };
        assert_eq!(first.pass("Active code ".into()), "");
        assert_eq!(first.pass("page: 65001\r\nCiao".into()), "Ciao");
        assert_eq!(first.pass(" mondo".into()), " mondo");
        let mut first = FirstLine { pending: Some(String::new()) };
        assert_eq!(first.pass("Il tuo numero:\n".into()), "Il tuo numero:\n");
    }

    #[test]
    fn live_says_why_it_never_started() {
        let r = request(r#"{"command": "", "folder": "/"}"#);
        let mut out = Vec::new();
        let ran = live(&r, std::io::empty(), &mut out);
        assert_eq!(done_line(&ran)["not_started"], "Give the command to run.");
        assert!(out.is_empty());
    }

    #[test]
    fn off_windows_it_says_so() {
        if cfg!(windows) {
            return;
        }
        assert_eq!(check()["available"], false);
        let dir = std::env::temp_dir();
        let r = Request {
            command: "echo hi".into(),
            folder: dir.clone(),
            temp: Some(dir.join("mantissa-sandbox-test-tmp")),
            read: vec![],
            path_first: vec![],
            env: BTreeMap::new(),
            internet: false,
            timeout_s: 5,
            memory_mb: 0,
            processes: 0,
            max_output: None,
        };
        assert!(run(&r).not_started.unwrap().contains("only on Windows"));
        let _ = std::fs::remove_dir_all(dir.join("mantissa-sandbox-test-tmp"));
    }
}

/// What starts in the sandbox on this Windows, step by step (the sandbox workflow runs it, `-- --ignored`): each line
/// adds one thing to the launch before it, so the first that fails names what Windows refuses.
#[cfg(all(test, windows))]
mod probe {
    use super::*;

    #[test]
    #[ignore]
    fn what_starts() {
        let dir = std::env::temp_dir().join("mantissa-sandbox-probe");
        let _ = std::fs::create_dir_all(&dir);
        let cmd = PathBuf::from(std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into())).join("System32\\cmd.exe");
        let req: Request = serde_json::from_value(serde_json::json!({"command": "echo ok", "folder": dir})).unwrap();
        let env = command_env(&req, &dir);
        let line = "/d /s /c \"echo ok\"".to_string();
        let python = std::process::Command::new("python").args(["-c", "import sys; print(sys.base_prefix)"]).output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
        let read = if python.is_empty() { vec![] } else { vec![PathBuf::from(python)] };
        let none: Vec<PathBuf> = vec![];
        let read2: Vec<PathBuf> = read.iter().chain(read.iter()).cloned().collect();
        let chcp = cmd_line("echo ok");
        let write = vec![dir.clone()];
        let steps: Vec<(&str, sandbox::Launch)> = vec![
            ("bare", sandbox::Launch { exe: &cmd, args: &[], cwd: &dir, env: &[], read: &none, write: &none, network: false, line: Some(&line), memory: 0, processes: 0 }),
            ("+ write", sandbox::Launch { exe: &cmd, args: &[], cwd: &dir, env: &[], read: &none, write: &write, network: false, line: Some(&line), memory: 0, processes: 0 }),
            ("+ limits", sandbox::Launch { exe: &cmd, args: &[], cwd: &dir, env: &[], read: &none, write: &write, network: false, line: Some(&line), memory: 1 << 32, processes: 64 }),
            ("+ env", sandbox::Launch { exe: &cmd, args: &[], cwd: &dir, env: &env, read: &none, write: &write, network: false, line: Some(&line), memory: 1 << 32, processes: 64 }),
            ("+ read", sandbox::Launch { exe: &cmd, args: &[], cwd: &dir, env: &env, read: &read, write: &write, network: false, line: Some(&line), memory: 1 << 32, processes: 64 }),
            ("+ read twice", sandbox::Launch { exe: &cmd, args: &[], cwd: &dir, env: &env, read: &read2, write: &write, network: false, line: Some(&line), memory: 1 << 32, processes: 64 }),
            ("+ chcp", sandbox::Launch { exe: &cmd, args: &[], cwd: &dir, env: &env, read: &read, write: &write, network: false, line: Some(&chcp), memory: 1 << 32, processes: 64 }),
            ("+ internet", sandbox::Launch { exe: &cmd, args: &[], cwd: &dir, env: &env, read: &read, write: &write, network: true, line: Some(&line), memory: 1 << 32, processes: 64 }),
        ];
        // then the server's own request (MANTISSA_PROBE_REQUEST, serve.sandbox.request_for), whole and less one field
        if let Ok(text) = std::env::var("MANTISSA_PROBE_REQUEST") {
            let full: serde_json::Value = serde_json::from_str(&text).unwrap();
            println!("PROBE request: {full}");
            for drop in ["", "read", "path_first", "env", "temp", "memory_mb", "processes"] {
                let mut v = full.clone();
                if !drop.is_empty() {
                    v.as_object_mut().unwrap().remove(drop);
                }
                let r: Request = serde_json::from_value(v).unwrap();
                println!("PROBE request less {drop:?}: {:?}", run(&r));
            }
        }
        for (name, launch) in steps {
            match sandbox::spawn(&launch) {
                Ok(mut c) => {
                    let mut out = String::new();
                    if let Some(mut o) = c.stdout.take() {
                        let _ = std::thread::spawn(move || { let mut s = String::new(); let _ = o.read_to_string(&mut s); s })
                            .join().map(|s| out = s);
                    }
                    c.kill();
                    println!("PROBE {name}: started, printed {:?}", out.trim());
                }
                Err(e) => println!("PROBE {name}: {e}"),
            }
        }
    }
}
