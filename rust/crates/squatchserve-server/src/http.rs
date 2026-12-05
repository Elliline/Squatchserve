//! The HTTP side: tiny_http in, `api::App` out.
//!
//! Each connection is handled on its own thread, up to `MAX_CONNECTIONS` at
//! once (more get 503). Request bodies are read up to the App's limit and no
//! further. Streaming responses are sent chunked as the engine produces them.

use crate::api::{App, Body, Request, Response};
use std::io::{Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

pub const MAX_CONNECTIONS: usize = 64;

fn header(name: &str, value: &str) -> tiny_http::Header {
    tiny_http::Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("static header")
}

fn send(req: tiny_http::Request, resp: Response) {
    let status = tiny_http::StatusCode(resp.status);
    let ct = header("Content-Type", resp.content_type);
    let nosniff = header("X-Content-Type-Options", "nosniff");
    let r = match resp.body {
        Body::Full(b) => {
            let len = b.len();
            req.respond(tiny_http::Response::new(status, vec![ct, nosniff], std::io::Cursor::new(b), Some(len), None))
        }
        Body::Stream(rx) => {
            // tiny_http buffers bodies of unknown length 8 KB at a time, which
            // would hold back streamed tokens. Write the response ourselves and
            // flush after every piece.
            let http11 = { let v = req.http_version(); (v.0, v.1) >= (1, 1) };
            let reason = match resp.status { 200 => "OK", _ => "Response" };
            let mut w = req.into_writer();
            let mut head = format!(
                "HTTP/1.{} {} {reason}\r\nContent-Type: {}\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n",
                if http11 { 1 } else { 0 },
                resp.status,
                resp.content_type
            );
            if http11 {
                head.push_str("Transfer-Encoding: chunked\r\n");
            }
            head.push_str("\r\n");
            let mut ok = w.write_all(head.as_bytes()).and_then(|_| w.flush()).is_ok();
            for piece in rx.iter() {
                if !ok {
                    break; // the client went away: dropping rx tells the sender
                }
                if piece.is_empty() {
                    continue;
                }
                let res = if http11 {
                    w.write_all(format!("{:x}\r\n", piece.len()).as_bytes())
                        .and_then(|_| w.write_all(&piece))
                        .and_then(|_| w.write_all(b"\r\n"))
                } else {
                    w.write_all(&piece)
                };
                ok = res.and_then(|_| w.flush()).is_ok();
            }
            if ok && http11 {
                let _ = w.write_all(b"0\r\n\r\n").and_then(|_| w.flush());
            }
            Ok(())
        }
    };
    let _ = r; // the client may have gone away; nothing to do
}

pub fn serve(app: Arc<App>, host: &str, port: u16) -> Result<(), String> {
    let addr = if host.contains(':') && !host.starts_with('[') { format!("[{host}]:{port}") } else { format!("{host}:{port}") };
    let server = tiny_http::Server::http(&addr).map_err(|e| format!("can't listen on {addr}: {e}"))?;
    app.log.info(&format!("SquatchServe (Rust) listening on http://{addr}"));
    let active = Arc::new(AtomicUsize::new(0));
    for mut req in server.incoming_requests() {
        if active.load(Ordering::SeqCst) >= MAX_CONNECTIONS {
            let _ = req.respond(tiny_http::Response::from_string("busy").with_status_code(503));
            continue;
        }
        active.fetch_add(1, Ordering::SeqCst);
        let app = app.clone();
        let active2 = active.clone();
        let spawned = std::thread::Builder::new().name("squatchserve-http".into()).spawn(move || {
            // give the slot back however this thread ends
            struct Slot(Arc<AtomicUsize>);
            impl Drop for Slot {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::SeqCst);
                }
            }
            let _slot = Slot(active2);
            let limit = app.limits.max_body;
            let method = req.method().as_str().to_uppercase();
            let url = req.url().to_string();
            let path = url.split('?').next().unwrap_or("").to_string();
            let headers: Vec<(String, String)> = req.headers().iter().map(|h| (h.field.as_str().as_str().to_string(), h.value.as_str().to_string())).collect();
            let mut body = Vec::new();
            let too_big = {
                let r = req.as_reader();
                let mut limited = r.take(limit as u64 + 1);
                limited.read_to_end(&mut body).is_err() || body.len() > limit
            };
            let resp = if too_big {
                Response::detail(413, &format!("request body too large or unreadable (limit {limit} bytes)"))
            } else {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| app.handle(Request { method, path, headers, body })))
                    .unwrap_or_else(|_| Response::detail(500, "internal error"))
            };
            send(req, resp);
        });
        if spawned.is_err() {
            active.fetch_sub(1, Ordering::SeqCst);
        }
    }
    Ok(())
}
