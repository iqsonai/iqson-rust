//! Tests against a small stand-in server.
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::thread;

use iqson::{Chat, Client, Error, Message};
use serde_json::{json, Value};

fn server() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut first = String::new();
                reader.read_line(&mut first).unwrap();
                let path = first.split_whitespace().nth(1).unwrap_or("").to_string();
                let (mut length, mut auth) = (0usize, String::new());
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    let line = line.trim().to_string();
                    if line.is_empty() {
                        break;
                    }
                    let lower = line.to_lowercase();
                    if let Some(v) = lower.strip_prefix("content-length:") {
                        length = v.trim().parse().unwrap();
                    }
                    if lower.starts_with("authorization:") {
                        auth = line[14..].trim().to_string();
                    }
                }
                let mut raw = vec![0u8; length];
                reader.read_exact(&mut raw).unwrap();
                let body: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
                let (status, kind, text) = answer(&path, &auth, &body);
                let head = format!("HTTP/1.1 {status} X\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", text.len());
                stream.write_all(head.as_bytes()).unwrap();
                stream.write_all(text.as_bytes()).unwrap();
            });
        }
    });
    address
}

fn answer(path: &str, auth: &str, body: &Value) -> (u16, &'static str, String) {
    let json_type = "application/json";
    if auth != "Bearer good-key" {
        return (401, json_type, json!({"error": {"message": "This API key is not valid.", "code": "invalid_api_key"}}).to_string());
    }
    match path {
        "/models" => (200, json_type, json!({"data": [
            {"id": "m-one", "name": "Model One", "tools": true, "pricing": {"input": 1.5, "output": 3, "currency": "USD"}},
            {"id": "m-two", "name": "Model Two"}
        ]}).to_string()),
        "/wallet" => (200, json_type, json!({"balance": "12.50", "currency": "USD", "depositUrl": "https://iqson.ai/wallet"}).to_string()),
        "/chat/completions" => {
            let model = body["model"].as_str().unwrap_or("");
            if model == "missing" {
                return (404, json_type, json!({"error": {"message": "Unknown model.", "code": "model_not_found"}}).to_string());
            }
            if model == "poor" {
                return (402, json_type, json!({"error": {"message": "Not enough balance.", "code": "insufficient_balance"}}).to_string());
            }
            let messages = body["messages"].as_array().unwrap();
            let text = format!("echo:{}|n={}|t={}", messages.last().unwrap()["content"].as_str().unwrap(), messages.len(), body.get("temperature").map(|t| t.to_string()).unwrap_or("-".into()));
            if body["stream"] == true {
                let mut out = String::new();
                for piece in text.as_bytes().chunks(4) {
                    out += &format!("data: {}\n\n", json!({"choices": [{"delta": {"content": String::from_utf8_lossy(piece)}}]}));
                }
                if model == "breaks" {
                    out += &format!("data: {}\n\n", json!({"error": {"message": "Model stopped.", "code": "model_error"}}));
                }
                out += "data: [DONE]\n\n";
                return (200, "text/event-stream", out);
            }
            (200, json_type, json!({"model": model, "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}).to_string())
        }
        _ => (404, json_type, json!({"error": {"message": "Not found."}}).to_string()),
    }
}

fn client() -> Client {
    Client::new("good-key").unwrap().with_base_url(server())
}

#[test]
fn lists_models() {
    let models = client().models().unwrap();
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].id, "m-one");
    assert!(models[0].tools);
    assert_eq!(models[0].price_in, Some(1.5));
    assert_eq!(models[0].currency.as_deref(), Some("USD"));
    assert_eq!(models[1].name, "Model Two");
    assert_eq!(models[1].price_in, None);
}

#[test]
fn ask_uses_the_first_model() {
    let answer = client().ask("hello").unwrap();
    assert_eq!(answer.model, "m-one");
    assert_eq!(answer.text, "echo:hello|n=1|t=-");
    assert_eq!((answer.tokens_in, answer.tokens_out), (7, 3));
    assert_eq!(answer.finish_reason.as_deref(), Some("stop"));
}

#[test]
fn chat_sends_settings_and_conversation() {
    let c = client();
    let answer = c.chat(Chat::prompt("hi").system("Be brief.").model("m-two").temperature(0.2)).unwrap();
    assert_eq!(answer.model, "m-two");
    assert_eq!(answer.text, "echo:hi|n=2|t=0.2");
    let answer = c.chat(Chat::new([Message::user("a"), Message::assistant("b"), Message::user("c")])).unwrap();
    assert_eq!(answer.text, "echo:c|n=3|t=-");
}

#[test]
fn default_model_can_be_set() {
    let answer = client().with_model("m-two").ask("x").unwrap();
    assert_eq!(answer.model, "m-two");
}

#[test]
fn streams_in_pieces() {
    let pieces: Vec<String> = client().stream("streamed answer").unwrap().map(Result::unwrap).collect();
    assert!(pieces.len() > 1);
    assert_eq!(pieces.concat(), "echo:streamed answer|n=1|t=-");
    assert_eq!(client().stream("again").unwrap().text().unwrap(), "echo:again|n=1|t=-");
}

#[test]
fn reads_wallet() {
    let wallet = client().wallet().unwrap();
    assert_eq!(wallet.balance, "12.50");
    assert_eq!(wallet.currency.as_deref(), Some("USD"));
    assert_eq!(wallet.deposit_url.as_deref(), Some("https://iqson.ai/wallet"));
}

#[test]
fn errors() {
    let c = client();
    let bad = Client::new("bad").unwrap().with_base_url(server());
    let e = bad.models().unwrap_err();
    assert!(e.is_authentication());
    assert_eq!(e.to_string(), "This API key is not valid. (HTTP 401, invalid_api_key)");
    assert!(c.chat(Chat::prompt("x").model("missing")).unwrap_err().is_not_found());
    assert!(c.chat(Chat::prompt("x").model("poor")).unwrap_err().is_insufficient_balance());
    assert!(c.chat_stream(Chat::prompt("x").model("missing")).unwrap_err().is_not_found());
    let last = c.chat_stream(Chat::prompt("x").model("breaks")).unwrap().last().unwrap();
    assert!(matches!(last, Err(Error::Api { status: 502, .. })));
    assert!(matches!(Client::new("  "), Err(Error::MissingApiKey)));
    let gone = Client::new("k").unwrap().with_base_url("http://127.0.0.1:1");
    assert!(matches!(gone.models(), Err(Error::Connection(_))));
}
