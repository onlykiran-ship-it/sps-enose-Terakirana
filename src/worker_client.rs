//! Persistent asynchronous stdin/stdout Python worker client with non-blocking startup.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use crate::protocol::{WorkerRequest, WorkerResponse};

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    Connected { python_exe: String },
    Disconnected(String),
    Response(WorkerResponse),
}

#[derive(Debug, Clone)]
pub struct WorkerPaths {
    pub project_root: PathBuf,
    pub python_exe: PathBuf,
    pub python_src: PathBuf,
}

/// Locate project root, config.toml, .venv Python executable, and python source dir.
pub fn resolve_worker_paths() -> WorkerPaths {
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.clone());
        if let Some(p) = cwd.parent() {
            candidates.push(p.to_path_buf());
        }
        if let Some(p) = cwd.parent().and_then(|x| x.parent()) {
            candidates.push(p.to_path_buf());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(Path::to_path_buf);
        for _ in 0..5 {
            if let Some(dir) = cur {
                candidates.push(dir.clone());
                cur = dir.parent().map(Path::to_path_buf);
            }
        }
    }
    candidates.push(PathBuf::from("C:/ENose_Signal_Lab_2026"));

    let project_root = candidates
        .into_iter()
        .find(|d| d.join("config.toml").exists() && d.join("python").exists())
        .unwrap_or_else(|| PathBuf::from("C:/ENose_Signal_Lab_2026"));

    let mut python_exe = project_root.join(".venv").join("Scripts").join("python.exe");
    if let Ok(cfg_text) = std::fs::read_to_string(project_root.join("config.toml")) {
        if let Ok(val) = cfg_text.parse::<toml::Value>() {
            if let Some(p) = val
                .get("paths")
                .and_then(|t| t.get("python_executable"))
                .and_then(|v| v.as_str())
            {
                let pb = PathBuf::from(p);
                if pb.exists() {
                    python_exe = pb;
                }
            }
        }
    }
    if !python_exe.exists() {
        python_exe = PathBuf::from("python");
    }

    let python_src = project_root.join("python");
    WorkerPaths {
        project_root,
        python_exe,
        python_src,
    }
}

pub struct PythonWorkerClient {
    tx_req: Sender<WorkerRequest>,
    rx_evt: Receiver<WorkerEvent>,
    next_request_id: u64,
}

impl PythonWorkerClient {
    /// Spawn background worker thread immediately without blocking the GUI thread.
    pub fn spawn_async(ctx: egui::Context) -> Self {
        let (tx_req, rx_req) = mpsc::channel::<WorkerRequest>();
        let (tx_evt, rx_evt) = mpsc::channel::<WorkerEvent>();

        thread::spawn(move || {
            worker_thread_main(rx_req, tx_evt, ctx);
        });

        Self {
            tx_req,
            rx_evt,
            next_request_id: 1,
        }
    }

    pub fn send(&mut self, dataset_generation: u64, command: &str, params: serde_json::Value) -> u64 {
        let request_id = self.next_request_id;
        self.next_request_id += 1;
        let req = WorkerRequest {
            request_id,
            dataset_generation,
            command: command.to_string(),
            params,
        };
        let _ = self.tx_req.send(req);
        request_id
    }

    pub fn try_recv(&self) -> Option<WorkerEvent> {
        self.rx_evt.try_recv().ok()
    }
}

impl Drop for PythonWorkerClient {
    fn drop(&mut self) {
        let _ = self.tx_req.send(WorkerRequest {
            request_id: self.next_request_id,
            dataset_generation: u64::MAX,
            command: "shutdown".to_string(),
            params: serde_json::json!({}),
        });
    }
}

fn spawn_python_process(paths: &WorkerPaths) -> std::io::Result<Child> {
    let mut cmd = Command::new(&paths.python_exe);
    cmd.arg("-u")
        .arg("-m")
        .arg("enose_lab.worker")
        .current_dir(&paths.project_root)
        .env("PYTHONPATH", &paths.python_src)
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd.spawn()
}

fn worker_thread_main(rx_req: Receiver<WorkerRequest>, tx_evt: Sender<WorkerEvent>, ctx: egui::Context) {
    let paths = resolve_worker_paths();
    let mut child = match spawn_python_process(&paths) {
        Ok(c) => c,
        Err(e) => {
            let _ = tx_evt.send(WorkerEvent::Disconnected(format!(
                "Gagal menjalankan Python worker ({}): {}",
                paths.python_exe.display(),
                e
            )));
            ctx.request_repaint();
            return;
        }
    };

    let Some(mut stdin) = child.stdin.take() else {
        let _ = tx_evt.send(WorkerEvent::Disconnected("stdin worker tidak tersedia".into()));
        ctx.request_repaint();
        return;
    };
    let Some(stdout) = child.stdout.take() else {
        let _ = tx_evt.send(WorkerEvent::Disconnected("stdout worker tidak tersedia".into()));
        ctx.request_repaint();
        return;
    };

    let _ = tx_evt.send(WorkerEvent::Connected {
        python_exe: paths.python_exe.display().to_string(),
    });
    ctx.request_repaint();

    // Dedicated stdout reader thread so requests and responses never deadlock
    let tx_evt_reader = tx_evt.clone();
    let ctx_reader = ctx.clone();
    thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line_res in reader.lines() {
            match line_res {
                Ok(line) if !line.trim().is_empty() => {
                    match serde_json::from_str::<WorkerResponse>(&line) {
                        Ok(resp) => {
                            let _ = tx_evt_reader.send(WorkerEvent::Response(resp));
                            ctx_reader.request_repaint();
                        }
                        Err(e) => {
                            let _ = tx_evt_reader.send(WorkerEvent::Disconnected(format!(
                                "JSON parse error dari worker: {}",
                                e
                            )));
                            ctx_reader.request_repaint();
                        }
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    let _ = tx_evt_reader.send(WorkerEvent::Disconnected(format!("Pipe stdout terputus: {}", e)));
                    ctx_reader.request_repaint();
                    break;
                }
            }
        }
    });

    while let Ok(req) = rx_req.recv() {
        let is_shutdown = req.command == "shutdown";
        if let Ok(line) = serde_json::to_string(&req) {
            if writeln!(stdin, "{}", line).is_err() || stdin.flush().is_err() {
                let _ = tx_evt.send(WorkerEvent::Disconnected("Gagal menulis ke stdin Python worker".into()));
                ctx.request_repaint();
                break;
            }
        }
        if is_shutdown {
            break;
        }
    }

    let _ = child.wait();
}
