//! Service de plate solving de Multicam.
//!
//! Garde un index Skyshot ouvert (projeté en mémoire) et répond sur un socket Unix :
//! une requête JSON par connexion, une réponse JSON. Lancé par systemd à la
//! première connexion (activation par socket, `minicam-platesolve.socket`), il
//! s'arrête après `MINICAM_PLATESOLVE_IDLE_S` secondes sans requête : rien
//! n'occupe la mémoire quand le solving ne sert pas.
//!
//! Requête : {"image": "/dev/shm/…fits", "scale_arcsec": 3.8, "ra": 10.7,
//!            "dec": 41.2, "deadline_ms": 4000, "min_fov": 0.2, "max_fov": 15,
//!            "wide": false}   (wide : fisheye/allsky, projections ARC et panoramiques)
//! (seul "image" est obligatoire ; FITS, PNG, JPEG ou TIFF.)
//! Réponse : {"ok": true, "status": "solved", "ra": …, "dec": …, …} ou
//!           {"ok": false, "error": "…"}.
//!
//! Variables : MINICAM_PLATESOLVE_INDEX (dossier de l'index), MINICAM_PLATESOLVE_SOCKET
//! (chemin si lancé hors systemd), MINICAM_PLATESOLVE_IDLE_S (300 par défaut).

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};
use skyshot::{Engine, hints::SolveHint, solve::SolveConfig};
use std::{
    io::{BufRead, BufReader, Write},
    os::{
        fd::FromRawFd,
        unix::net::{UnixListener, UnixStream},
    },
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    image: String,
    scale_arcsec: Option<f64>,
    ra: Option<f64>,
    dec: Option<f64>,
    deadline_ms: Option<f64>,
    min_fov: Option<f64>,
    max_fov: Option<f64>,
    /// Grand champ (fisheye, allsky) : projections ARC, STG et panoramiques permises.
    #[serde(default)]
    wide: bool,
}

fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Socket transmis par systemd (LISTEN_FDS, premier descripteur = 3), sinon socket créé ici.
fn listener() -> Result<UnixListener> {
    let ours = std::env::var("LISTEN_PID")
        .ok()
        .and_then(|p| p.parse::<u32>().ok())
        == Some(std::process::id());
    if ours && std::env::var("LISTEN_FDS").ok().as_deref() == Some("1") {
        // SAFETY : systemd nous confie le descripteur 3, ouvert et en écoute.
        return Ok(unsafe { UnixListener::from_raw_fd(3) });
    }
    let path = std::env::var("MINICAM_PLATESOLVE_SOCKET")
        .context("ni socket systemd ni MINICAM_PLATESOLVE_SOCKET")?;
    let _ = std::fs::remove_file(&path);
    Ok(UnixListener::bind(&path)?)
}

fn solve(engine: &Engine, req: &Request) -> Result<Value> {
    let mut cfg = SolveConfig::default();
    if let Some(d) = req.deadline_ms {
        cfg.deadline_ms = d.clamp(100.0, 60_000.0);
    }
    if let Some(v) = req.min_fov {
        cfg.min_fov_deg = v;
    }
    if let Some(v) = req.max_fov {
        cfg.max_fov_deg = v;
    }
    if req.wide {
        cfg.allow_arc = true;
        cfg.allow_panorama = true;
    }
    let position = match (req.ra, req.dec) {
        (Some(ra), Some(dec)) => Some([ra, dec]),
        _ => None,
    };
    if position.is_some() || req.scale_arcsec.is_some() {
        cfg.hint = SolveHint {
            position,
            scale_arcsec: req.scale_arcsec,
        }
        .sanitized();
    }
    let t0 = Instant::now();
    let out = engine.solve_path(&req.image, &cfg)?;
    let s = &out.solution;
    let mut r = json!({
        "ok": true,
        "status": s.status,
        "width": s.width,
        "height": s.height,
        "n_stars": out.n_stars,
        "timings": out.timings,
        "service_ms": t0.elapsed().as_secs_f64() * 1e3,
    });
    if s.status == "solved" {
        let m = r.as_object_mut().unwrap();
        m.insert("ra".into(), json!(s.ra));
        m.insert("dec".into(), json!(s.dec));
        m.insert("scale_arcsec".into(), json!(s.scale_arcsec));
        m.insert("rotation_deg".into(), json!(s.rotation_deg));
        m.insert("parity".into(), json!(s.parity));
        m.insert("fov_width_deg".into(), json!(s.fov_width_deg));
        m.insert(
            "fov_height_deg".into(),
            json!(s.fov_width_deg * s.height as f64 / s.width.max(1) as f64),
        );
        m.insert("n_matches".into(), json!(s.n_matches));
        m.insert("rms_px".into(), json!(s.rms_px));
        m.insert("log_odds".into(), json!(s.log_odds));
        m.insert("wcs".into(), serde_json::to_value(&s.wcs)?);
        // en-tête FITS complet (projection, SIP) : lisible par astropy.wcs
        if let Some(w) = &s.wcs {
            m.insert("fits_header".into(), json!(w.fits_header()));
        }
    }
    Ok(r)
}

fn handle(engine: &Engine, stream: UnixStream) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut line = String::new();
    BufReader::new(&stream).read_line(&mut line)?;
    if line.len() > 64 * 1024 {
        bail!("requête trop longue");
    }
    let reply = match serde_json::from_str::<Request>(&line) {
        Ok(req) => solve(engine, &req).unwrap_or_else(|e| json!({"ok": false, "error": format!("{e:#}")})),
        Err(e) => json!({"ok": false, "error": format!("requête invalide : {e}")}),
    };
    let mut w = &stream;
    w.write_all(serde_json::to_string(&reply)?.as_bytes())?;
    w.write_all(b"\n")?;
    Ok(())
}

fn main() -> Result<()> {
    let index = std::env::var("MINICAM_PLATESOLVE_INDEX")
        .unwrap_or_else(|_| "/var/lib/minicam/skyshot/index".into());
    let idle_s: u64 = std::env::var("MINICAM_PLATESOLVE_IDLE_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300);
    let t0 = Instant::now();
    let engine = Engine::open(&index).with_context(|| format!("index illisible : {index}"))?;
    eprintln!(
        "index {index} ouvert en {:.0} ms, arrêt après {idle_s} s sans requête",
        t0.elapsed().as_secs_f64() * 1e3
    );
    let listener = listener()?;

    // Arrêt sur inactivité : systemd relancera le service à la prochaine connexion.
    let last = Arc::new(AtomicU64::new(now_s()));
    let busy = Arc::new(AtomicBool::new(false));
    {
        let (last, busy) = (last.clone(), busy.clone());
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(5));
            if !busy.load(Ordering::SeqCst) && now_s().saturating_sub(last.load(Ordering::SeqCst)) >= idle_s {
                eprintln!("inactif depuis {idle_s} s : arrêt");
                std::process::exit(0);
            }
        });
    }

    // Une requête à la fois : le solving utilise déjà tous les cœurs (rayon).
    for stream in listener.incoming() {
        let stream = match stream {
            Ok(s) => s,
            Err(e) => {
                eprintln!("accept : {e}");
                continue;
            }
        };
        busy.store(true, Ordering::SeqCst);
        if let Err(e) = handle(&engine, stream) {
            eprintln!("requête : {e:#}");
        }
        last.store(now_s(), Ordering::SeqCst);
        busy.store(false, Ordering::SeqCst);
    }
    Ok(())
}
