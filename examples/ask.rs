//! cargo run --example ask -- "Why is the sky blue?"
use std::io::Write;

fn main() -> Result<(), iqson::Error> {
    let question = std::env::args().nth(1).unwrap_or_else(|| "Say hello in one short sentence.".to_string());
    let client = iqson::Client::from_env()?;
    for piece in client.stream(question)? {
        print!("{}", piece?);
        std::io::stdout().flush().ok();
    }
    println!();
    Ok(())
}
