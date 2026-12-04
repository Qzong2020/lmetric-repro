//! Freeze author-sampled blocks once; validate every reconstructed prompt.
use request_sim::token_sampler::TokenSampler;
use serde_json::{json, Value};
use std::{collections::HashMap, fs::File, io::{BufRead, BufReader, BufWriter, Write}, path::Path};
use tokenizers::Tokenizer;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(args.len(), 5, "TRACE TOKENIZER_DIR OUTPUT_DIR BLOCK_SIZE");
    let size: usize = args[4].parse().unwrap();
    let out=Path::new(&args[3]);
    std::fs::create_dir(out).unwrap();
    let tokenizer=Tokenizer::from_file(Path::new(&args[2]).join("tokenizer.json")).unwrap();
    let sampler=TokenSampler::new(tokenizer.clone(),Path::new(&args[2]).join("tokenizer_config.json").to_string_lossy().into(),2,16,size);
    let mut blocks: HashMap<u64, Vec<u32>>=HashMap::new();
    let mut reverse: HashMap<Vec<u32>, u64>=HashMap::new();
    let mut cache_prefixes: HashMap<Vec<u32>,u64>=HashMap::new();
    let mut block_output=BufWriter::new(File::create(out.join("blocks.jsonl")).unwrap());
    let mut count=0usize;
    let mut input_tokens=0usize;
    for (index,line) in BufReader::new(File::open(&args[1]).unwrap()).lines().enumerate() {
        let row:Value=serde_json::from_str(&line.unwrap()).unwrap();
        let length=row["input_length"].as_u64().unwrap() as usize;
        let hashes=row["hash_ids"].as_array().unwrap();
        assert_eq!(hashes.len(),length.div_ceil(size));
        let mut ids=Vec::with_capacity(length);
        for (position,hash) in hashes.iter().enumerate() {
            let hash=hash.as_u64().unwrap();
            let n=std::cmp::min(size,length-position*size);
            if let Some(known)=blocks.get(&hash) {
                assert_eq!(known.len(),n,"same anonymous hash with different lengths at {index}");
                ids.extend_from_slice(known);
            } else {
                let text=sampler.gen_string(n);
                let tokens=tokenizer.encode(text.clone(),false).unwrap().get_ids().to_vec();
                assert_eq!(tokens.len(),n);
                // Complete source blocks must map injectively. Partial blocks
                // shorter than the engine block do not establish cache hits.
                if n==size {
                    assert!(reverse.insert(tokens.clone(),hash).is_none(),"distinct source hashes aliased");
                }
                if size==512 && n>=128 {
                    assert!(cache_prefixes.insert(tokens[..128].to_vec(),hash).is_none(),"false 128-token cache prefix");
                }
                let canonical=tokenizer.decode(&tokens,false).unwrap();
                assert_eq!(tokenizer.encode(canonical.clone(),false).unwrap().get_ids(),tokens.as_slice());
                writeln!(block_output,"{}",json!({"hash_id":hash,"tokens":tokens,"text":canonical})).unwrap();
                ids.extend_from_slice(&tokens);
                blocks.insert(hash,tokens);
            }
        }
        assert_eq!(ids.len(),length);
        let text=tokenizer.decode(&ids,false).unwrap();
        assert_eq!(tokenizer.encode(text,false).unwrap().get_ids(),ids.as_slice(),"prompt roundtrip at {index}");
        input_tokens+=length;
        count+=1;
        if count%1000==0 {println!("{}",json!({"checked_requests":count,"blocks":blocks.len()}));}
    }
    block_output.flush().unwrap();
    let summary=json!({"passed":true,"checked_requests":count,"input_tokens":input_tokens,
        "unique_blocks":blocks.len(),"source_block_size":size,"engine_block_size":128,
        "tokenizer":args[2],"trace":args[1],"method":"author TokenSampler, frozen once, all prompts roundtrip checked; injective full blocks"});
    std::fs::write(out.join("summary.json"),serde_json::to_vec_pretty(&summary).unwrap()).unwrap();
    println!("{summary}");
}
