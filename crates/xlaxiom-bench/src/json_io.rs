// SPDX-License-Identifier: Apache-2.0

//! Strict zero-dependency JSON codec for `xlaxiom.bench.v1` benchmark reports.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::{BenchmarkSuiteReport, WorkloadRecord, BENCH_BACKEND, BENCH_SCHEMA_VERSION};

#[derive(Debug, Clone)]
enum JsonVal {
    Num(f64),
    Str(String),
    Array(Vec<JsonVal>),
    Object(BTreeMap<String, JsonVal>),
}

/// Serializes `report` to deterministic human-readable JSON using strict LF (`\n`) endings.
#[must_use]
pub fn to_pretty_json(report: &BenchmarkSuiteReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{{");
    let _ = writeln!(
        out,
        "  \"schema_version\": \"{}\",",
        escape_str(&report.schema_version)
    );
    let _ = writeln!(out, "  \"backend\": \"{}\",", escape_str(&report.backend));
    let _ = writeln!(out, "  \"measurements\": {},", report.measurements);
    let _ = writeln!(out, "  \"workloads\": [");
    for (idx, w) in report.workloads.iter().enumerate() {
        let _ = writeln!(out, "    {{");
        let _ = writeln!(out, "      \"name\": \"{}\",", escape_str(&w.name));
        let _ = writeln!(
            out,
            "      \"schema_version\": \"{}\",",
            escape_str(&w.schema_version)
        );
        let _ = writeln!(out, "      \"backend\": \"{}\",", escape_str(&w.backend));
        let _ = writeln!(
            out,
            "      \"workload_sha256\": \"{}\",",
            escape_str(&w.workload_sha256)
        );
        let _ = writeln!(out, "      \"measurements\": {},", w.measurements);
        let _ = writeln!(out, "      \"median_ms\": {:.6},", w.median_ms);
        let _ = writeln!(out, "      \"p95_ms\": {:.6},", w.p95_ms);
        let _ = writeln!(out, "      \"ops_per_sec\": {:.6},", w.ops_per_sec);
        let _ = writeln!(out, "      \"peak_sram_bytes\": {},", w.peak_sram_bytes);
        let _ = writeln!(out, "      \"sram_budget_bytes\": {},", w.sram_budget_bytes);
        let _ = writeln!(
            out,
            "      \"heap_allocations_in_sram_path\": {}",
            w.heap_allocations_in_sram_path
        );
        if idx + 1 < report.workloads.len() {
            let _ = writeln!(out, "    }},");
        } else {
            let _ = writeln!(out, "    }}");
        }
    }
    let _ = writeln!(out, "  ]");
    let _ = writeln!(out, "}}");
    out
}

/// Parses an `xlaxiom.bench.v1` JSON report strictly, rejecting malformed syntax, duplicate keys,
/// non-finite floats, or missing required fields.
pub fn parse_report_json(input: &str) -> Result<BenchmarkSuiteReport, String> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let root = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!("trailing JSON bytes at offset {}", parser.pos));
    }
    let obj = expect_obj(root, "root")?;
    let schema_version = expect_str(&obj, "schema_version")?;
    if schema_version != BENCH_SCHEMA_VERSION {
        return Err(format!(
            "unsupported schema_version {schema_version:?}; expected {BENCH_SCHEMA_VERSION:?}"
        ));
    }
    let backend = expect_str(&obj, "backend")?;
    if backend != BENCH_BACKEND {
        return Err(format!(
            "unsupported backend {backend:?}; expected {BENCH_BACKEND:?}"
        ));
    }
    let measurements = expect_usize(&obj, "measurements")?;
    let arr = expect_arr(&obj, "workloads")?;
    let mut workloads = Vec::with_capacity(arr.len());
    for (i, item) in arr.into_iter().enumerate() {
        let wobj = expect_obj(item, &format!("workloads[{i}]"))?;
        workloads.push(WorkloadRecord {
            name: expect_str(&wobj, "name")?,
            schema_version: expect_str(&wobj, "schema_version")?,
            backend: expect_str(&wobj, "backend")?,
            workload_sha256: expect_str(&wobj, "workload_sha256")?,
            measurements: expect_usize(&wobj, "measurements")?,
            median_ms: expect_pos_f64(&wobj, "median_ms")?,
            p95_ms: expect_pos_f64(&wobj, "p95_ms")?,
            ops_per_sec: expect_pos_f64(&wobj, "ops_per_sec")?,
            peak_sram_bytes: expect_usize(&wobj, "peak_sram_bytes")?,
            sram_budget_bytes: expect_usize(&wobj, "sram_budget_bytes")?,
            heap_allocations_in_sram_path: expect_usize(&wobj, "heap_allocations_in_sram_path")?,
        });
    }

    Ok(BenchmarkSuiteReport {
        schema_version,
        backend,
        measurements,
        workloads,
    })
}

fn escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn expect_obj(val: JsonVal, ctx: &str) -> Result<BTreeMap<String, JsonVal>, String> {
    match val {
        JsonVal::Object(m) => Ok(m),
        _ => Err(format!("{ctx}: expected JSON object")),
    }
}

fn expect_arr(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<Vec<JsonVal>, String> {
    match obj.get(key) {
        Some(JsonVal::Array(v)) => Ok(v.clone()),
        Some(_) => Err(format!("{key}: expected array")),
        None => Err(format!("missing field {key:?}")),
    }
}

fn expect_str(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<String, String> {
    match obj.get(key) {
        Some(JsonVal::Str(s)) => Ok(s.clone()),
        Some(_) => Err(format!("{key}: expected string")),
        None => Err(format!("missing field {key:?}")),
    }
}

fn expect_usize(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<usize, String> {
    match obj.get(key) {
        Some(JsonVal::Num(n))
            if n.is_finite() && *n >= 0.0 && *n <= usize::MAX as f64 && n.fract() == 0.0 =>
        {
            usize::try_from(*n as u128).map_err(|_| format!("{key}: integer out of usize range"))
        }
        Some(_) => Err(format!("{key}: expected non-negative integer")),
        None => Err(format!("missing field {key:?}")),
    }
}

fn expect_pos_f64(obj: &BTreeMap<String, JsonVal>, key: &str) -> Result<f64, String> {
    match obj.get(key) {
        Some(JsonVal::Num(n)) if n.is_finite() && *n > 0.0 => Ok(*n),
        Some(_) => Err(format!("{key}: expected positive finite number")),
        None => Err(format!("missing field {key:?}")),
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            if matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonVal, String> {
        if depth > 32 {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err("unexpected end of JSON".to_string());
        };
        match b {
            b'"' => self.parse_string().map(JsonVal::Str),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_number().map(JsonVal::Num),
            other => Err(format!(
                "unexpected byte '{}' at offset {}",
                other as char, self.pos
            )),
        }
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 number".to_string())?;
        let val = s
            .parse::<f64>()
            .map_err(|_| format!("invalid JSON number {s:?}"))?;
        if !val.is_finite() {
            return Err(format!("non-finite JSON number {s:?}"));
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return Err("unterminated escape".to_string());
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    _ => return Err(format!("unsupported escape \\{}", esc as char)),
                }
            } else {
                let s = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| "invalid UTF-8 in string".to_string())?;
                let ch = s.chars().next().ok_or("unexpected EOF")?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Array(items));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            if map.insert(key.clone(), val).is_some() {
                return Err(format!("duplicate JSON key {key:?}"));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Object(map));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }
}
