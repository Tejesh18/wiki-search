//! wiki-search in the browser.
//!
//! The tokenizer is the same file the full engine uses (`../../src/tokenize.rs`),
//! so a query is tokenized exactly as in the 2.68M-passage benchmark. BM25 uses
//! the same Anserini defaults (k1 = 0.9, b = 0.4), scored term-at-a-time over an
//! in-memory inverted index. Dense search is exact (every passage scored) over
//! int8-quantized bge-small vectors: on a 15k slice that's a few milliseconds,
//! so an approximate index like HNSW isn't needed here.

#[path = "../../../src/tokenize.rs"]
mod tokenize;

use std::collections::HashMap;

use serde::Deserialize;
use tokenize::Tokenizer;
use wasm_bindgen::prelude::*;

const K1: f32 = 0.9;
const B: f32 = 0.4;

#[derive(Deserialize)]
struct Passage {
    t: String,
    x: String,
}

#[wasm_bindgen]
pub struct Engine {
    tok: Tokenizer,
    postings: HashMap<String, Vec<(u32, u16)>>, // term -> (doc, term frequency)
    doc_len: Vec<u32>,
    avg_len: f32,
    vectors: Vec<i8>,
    dim: usize,
}

#[wasm_bindgen]
impl Engine {
    /// Build the inverted index from the passages JSON ([{t: title, x: text}, ...]).
    #[wasm_bindgen(constructor)]
    pub fn new(passages_json: &str) -> Result<Engine, JsValue> {
        let passages: Vec<Passage> =
            serde_json::from_str(passages_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let tok = Tokenizer::new();
        let mut postings: HashMap<String, Vec<(u32, u16)>> = HashMap::new();
        let mut doc_len = Vec::with_capacity(passages.len());
        let mut buf = Vec::new();
        let mut counts: HashMap<String, u16> = HashMap::new();
        for (d, p) in passages.iter().enumerate() {
            tok.tokens(&format!("{} {}", p.t, p.x), &mut buf);
            doc_len.push(buf.len() as u32);
            counts.clear();
            for t in buf.drain(..) {
                *counts.entry(t).or_default() += 1;
            }
            for (t, tf) in counts.drain() {
                postings.entry(t).or_default().push((d as u32, tf));
            }
        }
        let avg_len = doc_len.iter().map(|&l| l as f32).sum::<f32>() / doc_len.len().max(1) as f32;
        Ok(Engine { tok, postings, doc_len, avg_len, vectors: Vec::new(), dim: 0 })
    }

    pub fn num_docs(&self) -> usize {
        self.doc_len.len()
    }

    pub fn num_terms(&self) -> usize {
        self.postings.len()
    }

    /// BM25 top-k. Returns [doc0, score0, doc1, score1, ...] as a flat array.
    pub fn bm25(&self, query: &str, k: usize) -> Vec<f32> {
        let mut terms = Vec::new();
        self.tok.tokens(query, &mut terms);
        terms.sort();
        terms.dedup();
        let n = self.doc_len.len() as f32;
        let mut scores = vec![0f32; self.doc_len.len()];
        for t in &terms {
            if let Some(list) = self.postings.get(t) {
                let df = list.len() as f32;
                let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
                for &(d, tf) in list {
                    let tf = tf as f32;
                    let norm = K1 * (1.0 - B + B * self.doc_len[d as usize] as f32 / self.avg_len);
                    scores[d as usize] += idf * tf * (K1 + 1.0) / (tf + norm);
                }
            }
        }
        top_k(&scores, k)
    }

    /// Load int8 passage vectors (row-major, `dim` per passage).
    pub fn set_vectors(&mut self, bytes: &[u8], dim: usize) {
        self.vectors = bytes.iter().map(|&b| b as i8).collect();
        self.dim = dim;
    }

    /// Exact dense top-k for a normalized query vector (cosine = dot product).
    pub fn dense(&self, query: &[f32], k: usize) -> Vec<f32> {
        let n = if self.dim == 0 { 0 } else { self.vectors.len() / self.dim };
        let mut scores = vec![0f32; n];
        for (d, s) in scores.iter_mut().enumerate() {
            let row = &self.vectors[d * self.dim..(d + 1) * self.dim];
            *s = row.iter().zip(query).map(|(&v, &q)| v as f32 * q).sum::<f32>() / 127.0;
        }
        top_k(&scores, k)
    }
}

fn top_k(scores: &[f32], k: usize) -> Vec<f32> {
    let mut idx: Vec<usize> = (0..scores.len()).filter(|&i| scores[i] > 0.0).collect();
    idx.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    idx.truncate(k);
    idx.into_iter().flat_map(|i| [i as f32, scores[i]]).collect()
}
