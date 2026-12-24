# IQ Son for Rust

Rust client for the [IQ Son API](https://iqson.ai/developer): ask AI models, stream the answer piece by piece, list the models and read your wallet balance.

[![crates.io](https://img.shields.io/crates/v/iqson.svg)](https://crates.io/crates/iqson)
[![docs.rs](https://docs.rs/iqson/badge.svg)](https://docs.rs/iqson)

## Install

```sh
cargo add iqson
```

## Use

Create an API key at <https://iqson.ai/developer>.

```rust
fn main() -> Result<(), iqson::Error> {
    let client = iqson::Client::new("iq-...")?;
    let answer = client.ask("Why is the sky blue?")?;
    println!("{}", answer.text);
    Ok(())
}
```

`iqson::Client::from_env()` reads the key from the `IQSON_API_KEY` environment variable, then from the key saved by the IQ Son command line tool (`~/.iqson/config.json`).

The client is blocking. In async code, call it inside `tokio::task::spawn_blocking`.

### Streaming

```rust
use std::io::Write;

for piece in client.stream("Write a short poem about the sea.")? {
    print!("{}", piece?);
    std::io::stdout().flush().ok();
}
```

### Instructions, model and other settings

```rust
use iqson::Chat;

let answer = client.chat(
    Chat::prompt("Summarise this text: ...")
        .system("Answer in one sentence.")
        .model("iq-son-nova")
        .temperature(0.3)
        .max_tokens(300),
)?;
println!("{} used {} + {} tokens", answer.model, answer.tokens_in, answer.tokens_out);
```

`Chat::set` takes any other field of the chat completions format, such as `tools` and `response_format`. Tool calls of the model are in `answer.tool_calls`, the full response in `answer.raw`.

### A whole conversation

```rust
use iqson::{Chat, Message};

let answer = client.chat(Chat::new([
    Message::user("My name is Sara."),
    Message::assistant("Nice to meet you, Sara."),
    Message::user("What is my name?"),
]))?;
```

### Models and wallet

```rust
for model in client.models()? {
    println!("{} {}", model.id, model.name);
}

let wallet = client.wallet()?;
println!("{} {:?}", wallet.balance, wallet.currency);
```

When no model is given, the first model of `models()` is used.

## Errors

Every call returns `Result<_, iqson::Error>`.

```rust
match client.ask("Hello") {
    Ok(answer) => println!("{}", answer.text),
    Err(e) if e.is_insufficient_balance() => eprintln!("Top up your wallet at https://iqson.ai"),
    Err(e) if e.is_authentication() => eprintln!("The key is wrong"),
    Err(e) if e.is_not_found() => eprintln!("Unknown model"),
    Err(e) if e.is_rate_limit() => eprintln!("Too many requests"),
    Err(e) => eprintln!("{e}"),
}
```

## Options

```rust
use std::time::Duration;

let client = iqson::Client::new("iq-...")?
    .with_model("iq-son-nova")
    .with_timeout(Duration::from_secs(60));
```

## Example

```sh
IQSON_API_KEY=iq-... cargo run --example ask -- "Why is the sky blue?"
```

## Related

- Python: [`pip install iqson`](https://pypi.org/project/iqson/)
- MCP server: [`iqson-mcp`](https://www.npmjs.com/package/iqson-mcp)
- API docs: <https://iqson.ai/developer>

MIT License.
