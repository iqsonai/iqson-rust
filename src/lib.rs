//! Client for the [IQ Son API](https://iqson.ai/developer).
//!
//! ```no_run
//! let iqson = iqson::Client::new("iq-...")?;
//! let answer = iqson.ask("Why is the sky blue?")?;
//! println!("{}", answer.text);
//! # Ok::<(), iqson::Error>(())
//! ```
//!
//! Streaming:
//!
//! ```no_run
//! # let iqson = iqson::Client::from_env()?;
//! for piece in iqson.stream("Write a short poem about the sea.")? {
//!     print!("{}", piece?);
//! }
//! # Ok::<(), iqson::Error>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::fmt;
use std::io::{BufRead, BufReader, Read};
use std::sync::Mutex;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Address of the API.
pub const DEFAULT_BASE_URL: &str = "https://iqson.ai/api/v1";
const VERSION: &str = env!("CARGO_PKG_VERSION");

/// What can go wrong.
#[derive(Debug)]
pub enum Error {
    /// No API key was given and none was found.
    MissingApiKey,
    /// The API could not be reached (network problem, timeout).
    Connection(String),
    /// The API answered with an error status.
    Api {
        /// HTTP status.
        status: u16,
        /// Error code of the API, such as `invalid_api_key`.
        code: Option<String>,
        /// What went wrong, in words.
        message: String,
    },
    /// The answer of the API could not be read.
    Decode(String),
}

impl Error {
    /// HTTP status, when the API answered with an error.
    pub fn status(&self) -> Option<u16> {
        match self {
            Error::Api { status, .. } => Some(*status),
            _ => None,
        }
    }
    /// 401 or 403: the key is wrong or not allowed.
    pub fn is_authentication(&self) -> bool {
        matches!(self.status(), Some(401 | 403))
    }
    /// 402: the wallet does not hold enough for this request.
    pub fn is_insufficient_balance(&self) -> bool {
        self.status() == Some(402)
    }
    /// 404: unknown model.
    pub fn is_not_found(&self) -> bool {
        self.status() == Some(404)
    }
    /// 429: too many requests.
    pub fn is_rate_limit(&self) -> bool {
        self.status() == Some(429)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::MissingApiKey => write!(f, "no IQ Son API key: pass one or set IQSON_API_KEY (create a key at https://iqson.ai/developer)"),
            Error::Connection(m) => write!(f, "could not reach IQ Son: {m}"),
            Error::Api { status, code, message } => match code {
                Some(code) => write!(f, "{message} (HTTP {status}, {code})"),
                None => write!(f, "{message} (HTTP {status})"),
            },
            Error::Decode(m) => write!(f, "could not read the answer of IQ Son: {m}"),
        }
    }
}

impl std::error::Error for Error {}

/// One message of a conversation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Message {
    /// `system`, `user`, `assistant` or `tool`.
    pub role: String,
    /// The text.
    pub content: String,
}

impl Message {
    /// A message with any role.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self { role: role.into(), content: content.into() }
    }
    /// Instructions for the model.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }
    /// What the person says.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }
    /// What the model said earlier.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }
}

/// A chat request: the conversation and its settings.
#[derive(Debug, Clone, Default)]
pub struct Chat {
    messages: Vec<Message>,
    model: Option<String>,
    extra: Map<String, Value>,
}

impl Chat {
    /// A request with these messages.
    pub fn new(messages: impl IntoIterator<Item = Message>) -> Self {
        Self { messages: messages.into_iter().collect(), ..Self::default() }
    }
    /// A request with one question.
    pub fn prompt(prompt: impl Into<String>) -> Self {
        Self::new([Message::user(prompt)])
    }
    /// Puts instructions before the conversation.
    pub fn system(mut self, instructions: impl Into<String>) -> Self {
        self.messages.insert(0, Message::system(instructions));
        self
    }
    /// The model to use. Without it, the client's default model.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
    /// Sampling temperature.
    pub fn temperature(self, value: f64) -> Self {
        self.set("temperature", value)
    }
    /// Longest answer, in tokens.
    pub fn max_tokens(self, value: u32) -> Self {
        self.set("max_tokens", value)
    }
    /// Any other field of the chat completions format, such as `tools` or `response_format`.
    pub fn set(mut self, field: impl Into<String>, value: impl Into<Value>) -> Self {
        self.extra.insert(field.into(), value.into());
        self
    }
}

/// One answer of a model.
#[derive(Debug, Clone)]
pub struct Answer {
    /// The text of the answer.
    pub text: String,
    /// The model that answered.
    pub model: String,
    /// Tokens of the request.
    pub tokens_in: u64,
    /// Tokens of the answer.
    pub tokens_out: u64,
    /// Why the answer ended, such as `stop`.
    pub finish_reason: Option<String>,
    /// Functions the model wants to call.
    pub tool_calls: Vec<Value>,
    /// The whole response as the API sent it.
    pub raw: Value,
}

/// One model the key can use.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    /// Id to pass as the model.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Whether the model can call functions.
    pub tools: bool,
    /// Price of the request tokens.
    pub price_in: Option<f64>,
    /// Price of the answer tokens.
    pub price_out: Option<f64>,
    /// Currency of the prices.
    pub currency: Option<String>,
}

/// The wallet of the account the key belongs to.
#[derive(Debug, Clone)]
pub struct Wallet {
    /// Balance, as the API writes it.
    pub balance: String,
    /// Currency of the balance.
    pub currency: Option<String>,
    /// Page where the wallet can be topped up.
    pub deposit_url: Option<String>,
    /// The whole response as the API sent it.
    pub raw: Value,
}

/// Client for the IQ Son API.
pub struct Client {
    api_key: String,
    base_url: String,
    agent: ureq::Agent,
    model: Mutex<Option<String>>,
}

impl fmt::Debug for Client {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Client").field("base_url", &self.base_url).finish_non_exhaustive()
    }
}

impl Client {
    /// A client with this API key. Create a key at <https://iqson.ai/developer>.
    pub fn new(api_key: impl Into<String>) -> Result<Self, Error> {
        let api_key = api_key.into().trim().to_string();
        if api_key.is_empty() {
            return Err(Error::MissingApiKey);
        }
        let base_url = std::env::var("IQSON_API_BASE").ok().filter(|v| !v.trim().is_empty()).unwrap_or_else(|| DEFAULT_BASE_URL.to_string());
        Ok(Self {
            api_key,
            base_url: base_url.trim_end_matches('/').to_string(),
            agent: agent(Duration::from_secs(180)),
            model: Mutex::new(None),
        })
    }

    /// A client whose key comes from the `IQSON_API_KEY` environment variable,
    /// or from the key saved by the IQ Son command line tool (`~/.iqson/config.json`).
    pub fn from_env() -> Result<Self, Error> {
        let key = std::env::var("IQSON_API_KEY").ok().filter(|v| !v.trim().is_empty()).or_else(saved_key).ok_or(Error::MissingApiKey)?;
        Self::new(key)
    }

    /// Uses another address for the API.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    /// The model used when a request names none.
    pub fn with_model(self, model: impl Into<String>) -> Self {
        *self.model.lock().unwrap() = Some(model.into());
        self
    }

    /// How long a request may take.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.agent = agent(timeout);
        self
    }

    /// Asks one question.
    pub fn ask(&self, prompt: impl Into<String>) -> Result<Answer, Error> {
        self.chat(Chat::prompt(prompt))
    }

    /// Sends a conversation and returns the answer.
    pub fn chat(&self, chat: Chat) -> Result<Answer, Error> {
        let body = self.body(chat, false)?;
        let raw: Value = self.send(self.request("POST", "/chat/completions"), Some(body))?.into_json().map_err(|e| Error::Decode(e.to_string()))?;
        let choice = &raw["choices"][0];
        Ok(Answer {
            text: text_of(&choice["message"]["content"]),
            model: raw["model"].as_str().unwrap_or_default().to_string(),
            tokens_in: raw["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
            tokens_out: raw["usage"]["completion_tokens"].as_u64().unwrap_or(0),
            finish_reason: choice["finish_reason"].as_str().map(str::to_string),
            tool_calls: choice["message"]["tool_calls"].as_array().cloned().unwrap_or_default(),
            raw,
        })
    }

    /// Asks one question and returns the answer piece by piece.
    pub fn stream(&self, prompt: impl Into<String>) -> Result<Stream, Error> {
        self.chat_stream(Chat::prompt(prompt))
    }

    /// Sends a conversation and returns the answer piece by piece.
    pub fn chat_stream(&self, chat: Chat) -> Result<Stream, Error> {
        let body = self.body(chat, true)?;
        let response = self.send(self.request("POST", "/chat/completions"), Some(body))?;
        Ok(Stream { lines: BufReader::new(response.into_reader()), done: false })
    }

    /// The models this key can use.
    pub fn models(&self) -> Result<Vec<Model>, Error> {
        let raw: Value = self.send(self.request("GET", "/models"), None)?.into_json().map_err(|e| Error::Decode(e.to_string()))?;
        let rows = raw["data"].as_array().cloned().unwrap_or_default();
        Ok(rows
            .iter()
            .filter_map(|row| {
                let id = row["id"].as_str()?.to_string();
                Some(Model {
                    name: row["name"].as_str().unwrap_or(&id).to_string(),
                    id,
                    tools: row["tools"].as_bool().unwrap_or(false),
                    price_in: row["pricing"]["input"].as_f64(),
                    price_out: row["pricing"]["output"].as_f64(),
                    currency: row["pricing"]["currency"].as_str().map(str::to_string),
                })
            })
            .collect())
    }

    /// The wallet balance of the account.
    pub fn wallet(&self) -> Result<Wallet, Error> {
        let raw: Value = self.send(self.request("GET", "/wallet"), None)?.into_json().map_err(|e| Error::Decode(e.to_string()))?;
        Ok(Wallet {
            balance: match &raw["balance"] {
                Value::String(s) => s.clone(),
                Value::Null => "0".to_string(),
                other => other.to_string(),
            },
            currency: raw["currency"].as_str().map(str::to_string),
            deposit_url: raw["depositUrl"].as_str().map(str::to_string),
            raw,
        })
    }

    fn body(&self, chat: Chat, stream: bool) -> Result<Value, Error> {
        let model = match chat.model {
            Some(model) => model,
            None => self.default_model()?,
        };
        let mut body = chat.extra;
        body.insert("model".into(), Value::String(model));
        body.insert("messages".into(), serde_json::to_value(&chat.messages).map_err(|e| Error::Decode(e.to_string()))?);
        if stream {
            body.insert("stream".into(), Value::Bool(true));
        } else {
            body.remove("stream");
        }
        Ok(Value::Object(body))
    }

    fn default_model(&self) -> Result<String, Error> {
        if let Some(model) = self.model.lock().unwrap().clone() {
            return Ok(model);
        }
        let first = self.models()?.into_iter().next().ok_or_else(|| Error::Decode("this key has no model to use".into()))?;
        *self.model.lock().unwrap() = Some(first.id.clone());
        Ok(first.id)
    }

    fn request(&self, method: &str, path: &str) -> ureq::Request {
        self.agent
            .request(method, &format!("{}{}", self.base_url, path))
            .set("Authorization", &format!("Bearer {}", self.api_key))
            .set("Accept", "application/json")
            .set("User-Agent", &format!("iqson-rust/{VERSION}"))
            .set("X-IQSon-Client-Info", &format!("rust/{VERSION}"))
    }

    fn send(&self, request: ureq::Request, body: Option<Value>) -> Result<ureq::Response, Error> {
        let result = match body {
            Some(body) => request.send_json(body),
            None => request.call(),
        };
        match result {
            Ok(response) => Ok(response),
            Err(ureq::Error::Status(status, response)) => {
                let body: Value = response.into_json().unwrap_or(Value::Null);
                Err(Error::Api {
                    status,
                    code: body["error"]["code"].as_str().map(str::to_string),
                    message: body["error"]["message"].as_str().map(str::to_string).unwrap_or_else(|| format!("IQ Son answered with status {status}")),
                })
            }
            Err(ureq::Error::Transport(e)) => Err(Error::Connection(e.to_string())),
        }
    }
}

/// The pieces of an answer, as they arrive. Each item is a piece of text or the error that ended the answer.
pub struct Stream {
    lines: BufReader<Box<dyn Read + Send + Sync + 'static>>,
    done: bool,
}

impl fmt::Debug for Stream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Stream").field("done", &self.done).finish()
    }
}

impl Stream {
    /// Reads the whole answer into one string.
    pub fn text(self) -> Result<String, Error> {
        let mut text = String::new();
        for piece in self {
            text.push_str(&piece?);
        }
        Ok(text)
    }
}

impl Iterator for Stream {
    type Item = Result<String, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        while !self.done {
            let mut line = String::new();
            match self.lines.read_line(&mut line) {
                Ok(0) => self.done = true,
                Ok(_) => {
                    let Some(payload) = line.trim().strip_prefix("data:").map(str::trim) else { continue };
                    if payload == "[DONE]" {
                        self.done = true;
                        break;
                    }
                    let Ok(event) = serde_json::from_str::<Value>(payload) else { continue };
                    if !event["error"].is_null() {
                        self.done = true;
                        return Some(Err(Error::Api {
                            status: 502,
                            code: event["error"]["code"].as_str().map(str::to_string),
                            message: event["error"]["message"].as_str().unwrap_or("the answer stopped with an error").to_string(),
                        }));
                    }
                    if let Some(piece) = event["choices"][0]["delta"]["content"].as_str() {
                        if !piece.is_empty() {
                            return Some(Ok(piece.to_string()));
                        }
                    }
                }
                Err(e) => {
                    self.done = true;
                    return Some(Err(Error::Connection(e.to_string())));
                }
            }
        }
        None
    }
}

fn agent(timeout: Duration) -> ureq::Agent {
    ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(20)).timeout(timeout).build()
}

fn text_of(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect(),
        _ => String::new(),
    }
}

fn saved_key() -> Option<String> {
    let home = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).ok()?;
    let text = std::fs::read_to_string(std::path::Path::new(&home).join(".iqson").join("config.json")).ok()?;
    let config: Value = serde_json::from_str(&text).ok()?;
    config["apiKey"].as_str().map(|k| k.trim().to_string()).filter(|k| !k.is_empty())
}
