//! Verify the frozen replay text using the router's locked Rust tokenizer.
use serde_json::{json, Value};
use std::{fs::File, io::{BufRead, BufReader, Write}};
use tokenizers::Tokenizer;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(args.len(), 4, "TRACE_JSONL TOKENIZER_JSON REPORT_JSON");
    let tokenizer = Tokenizer::from_file(&args[2]).unwrap();
    let mut requests = 0;
    let mut input_tokens = 0;
    for line in BufReader::new(File::open(&args[1]).unwrap()).lines() {
        let row: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let expected: Vec<u32> = serde_json::from_value(row["input_tokens"].clone()).unwrap();
        let actual = tokenizer.encode(row["text"].as_str().unwrap(), false).unwrap();
        assert_eq!(actual.get_ids(), expected, "source_index={}", row["source_index"]);
        input_tokens += expected.len();
        requests += 1;
    }
    let result = json!({"passed":true,"requests":requests,"input_tokens":input_tokens,
        "trace":args[1],"tokenizer":args[2],
        "scope":"exact frozen texts through locked Rust tokenizers; no inference"});
    let mut report = File::create_new(&args[3]).unwrap();
    writeln!(report,"{result}").unwrap();
    println!("{result}");
}
