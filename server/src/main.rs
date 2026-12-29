//! The local server. Only programs on this computer can reach it.
//!
//! ```sh
//! cargo run --release --bin server -- network.trix:500
//! ```

use tiny_http::{Header, Method, Response, Server};
use trix_bots::arena::Player;
use trix_server::Game;

const USAGE: &str = "\
Usage: server <player> [port]

The player is simple, search:500, network.trix or network.trix:500. The port is 8000 unless you
say another one. README.md has the requests that it understands.";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (name, port) = match &args[..] {
        [name] if !name.starts_with('-') => (name, 8000),
        [name, port] => (name, port.parse().unwrap_or_else(|_| stop(USAGE))),
        _ => stop(USAGE),
    };
    let Player::Thinker { guide, deals } = Player::new(name).unwrap_or_else(|error| stop(&error))
    else {
        stop("this player gives no advice. Take simple, search:500 or the file of a network");
    };
    let server = Server::http(("127.0.0.1", port))
        .unwrap_or_else(|error| stop(&format!("port {port} cannot be used: {error}")));
    println!("Listening on http://{}. Stop it with Ctrl+C.", server.server_addr());

    let mut game = Game::new(guide, deals);
    for mut request in server.incoming_requests() {
        let mut body = String::new();
        let path = request.url().to_string();
        let answer = match (request.as_reader().read_to_string(&mut body), request.method()) {
            (Err(error), _) => Err(error.to_string()),
            (_, Method::Get) if path != "/" => Err(format!("send {path} with POST")),
            _ => game.answer(&path, &body),
        };
        let (status, answer) = match answer {
            Ok(answer) => (200, answer),
            Err(error) => (400, serde_json::json!({ "error": error })),
        };
        println!("{path} {}\n  -> {answer}", body.trim());
        let kind = Header::from_bytes("Content-Type", "application/json").expect("it is valid");
        let response = Response::from_string(answer.to_string() + "\n").with_header(kind);
        // The other program may have gone in the meantime.
        let _ = request.respond(response.with_status_code(status));
    }
}

fn stop(reason: &str) -> ! {
    eprintln!("{reason}");
    std::process::exit(2);
}
