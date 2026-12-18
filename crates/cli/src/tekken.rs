//! Mistral's Tekken tokenizer (`tekken.json`): byte-level BPE over tiktoken ranks, with the special
//! tokens in front of the vocabulary (id = rank + number of special tokens).
//!
//! Text is split into pieces by the file's pre-tokenizer pattern, then each piece is merged pair by
//! pair, always the lowest-ranked pair first (leftmost on ties). Plain text never produces a special
//! id: `[INST]` written in a message is the three pieces `[`, `INST`, `]`.
//!
//! The pre-tokenizer is not a general regex engine: it is the pattern of the v15 file written out as
//! code with the same backtracking order, which keeps it linear on long runs (a 100K-digit number, a
//! long whitespace run) and fast enough for million-token prompts. [`Tekken::load`] refuses a file
//! whose pattern differs. Character classes come from regex-syntax's Unicode tables, as the regex
//! engine behind tiktoken uses them.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};

/// The pre-tokenizer pattern [`Tekken`] implements (the one of tekken.json v13 and later).
pub const PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// FxHash-style hasher for the byte-string → rank table (the keys are vocabulary bytes, not
/// attacker-chosen in a way that matters for a lookup-only table).
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x51_7c_c1_b7_27_22_0a_95;
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            h = (h.rotate_left(5) ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(K);
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut b = [0u8; 8];
            b[..rest.len()].copy_from_slice(rest);
            h = (h.rotate_left(5) ^ u64::from_le_bytes(b) ^ ((rest.len() as u64) << 59)).wrapping_mul(K);
        }
        self.0 = h;
    }
    fn write_usize(&mut self, n: usize) {
        self.0 = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

type Ranks = HashMap<Vec<u8>, u32, BuildHasherDefault<FxHasher>>;

/// Character-class bits of the pre-tokenizer.
const UPPER: u8 = 1; // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
const LOWER: u8 = 2; // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
const LETTER: u8 = 4; // \p{L}
const NUM: u8 = 8; // \p{N}
const SPACE: u8 = 16; // \s (White_Space)

/// One special token of the file.
#[derive(Clone, Debug)]
pub struct Special {
    pub text: String,
    /// Control tokens are never shown; `[THINK]` / `[/THINK]` are not control tokens.
    pub control: bool,
}

/// Image settings of the file (`image`): patch size, longest side, spatial merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageConfig {
    pub patch: u32,
    pub max_size: u32,
    pub merge: u32,
}

pub struct Tekken {
    /// Vocabulary bytes by rank (ranks 0..n_vocab).
    vocab: Vec<Box<[u8]>>,
    ranks: Ranks,
    specials: Vec<Special>,
    special_ids: HashMap<String, u32>,
    /// Class bits per code point (0..=0x10FFFF).
    classes: Vec<u8>,
    pub version: String,
    pub image: Option<ImageConfig>,
    /// The file's `model_settings_builder` (raw JSON), if any.
    pub model_settings: Option<serde_json::Value>,
}

#[derive(serde::Deserialize)]
struct FileConfig {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
    version: String,
}

#[derive(serde::Deserialize)]
struct FileVocab<'a> {
    rank: usize,
    #[serde(borrow)]
    token_bytes: std::borrow::Cow<'a, str>,
}

#[derive(serde::Deserialize)]
struct FileSpecial {
    rank: usize,
    token_str: String,
    is_control: bool,
}

#[derive(serde::Deserialize)]
struct FileImage {
    image_patch_size: u32,
    max_image_size: u32,
    #[serde(default = "one")]
    spatial_merge_size: u32,
}

fn one() -> u32 {
    1
}

#[derive(serde::Deserialize)]
struct File<'a> {
    config: FileConfig,
    #[serde(borrow)]
    vocab: Vec<FileVocab<'a>>,
    special_tokens: Option<Vec<FileSpecial>>,
    image: Option<FileImage>,
    model_settings_builder: Option<serde_json::Value>,
}

/// The code points of a one-class pattern such as `\p{Lu}`, from regex-syntax's Unicode tables.
fn class_ranges(pattern: &str) -> Result<Vec<(u32, u32)>> {
    use regex_syntax::hir::{Class, HirKind};
    let hir = regex_syntax::ParserBuilder::new()
        .build()
        .parse(pattern)
        .map_err(|e| anyhow!("{pattern}: {e}"))?;
    match hir.kind() {
        HirKind::Class(Class::Unicode(c)) => Ok(c.ranges().iter().map(|r| (r.start() as u32, r.end() as u32)).collect()),
        _ => bail!("{pattern} is not a Unicode class"),
    }
}

fn class_table() -> Result<Vec<u8>> {
    let mut t = vec![0u8; 0x11_0000];
    for (pattern, bit) in [
        (r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", UPPER),
        (r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]", LOWER),
        (r"\p{L}", LETTER),
        (r"\p{N}", NUM),
        (r"\s", SPACE),
    ] {
        for (a, b) in class_ranges(pattern)? {
            for c in a..=b {
                t[c as usize] |= bit;
            }
        }
    }
    Ok(t)
}

impl Tekken {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_slice(&bytes).with_context(|| format!("loading {}", path.display()))
    }

    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        use base64::Engine;
        let file: File = serde_json::from_slice(bytes)?;
        let cfg = &file.config;
        ensure!(
            cfg.pattern == PATTERN,
            "unsupported pre-tokenizer pattern (this tokenizer implements the tekken v13+ pattern only)"
        );
        let n_special = cfg.default_num_special_tokens;
        let n_vocab = cfg
            .default_vocab_size
            .checked_sub(n_special)
            .ok_or_else(|| anyhow!("vocab size below the special token count"))?;
        ensure!(n_vocab <= file.vocab.len(), "vocab has {} entries, config wants {n_vocab}", file.vocab.len());
        let b64 = base64::engine::general_purpose::STANDARD;
        let mut vocab = Vec::with_capacity(n_vocab);
        let mut ranks = Ranks::with_capacity_and_hasher(n_vocab, Default::default());
        for (i, v) in file.vocab.iter().take(n_vocab).enumerate() {
            ensure!(v.rank == i, "vocab entry {i} has rank {}", v.rank);
            let b = b64.decode(v.token_bytes.as_bytes()).with_context(|| format!("token {i} bytes"))?;
            ensure!(i >= 256 || b == [i as u8], "rank {i} is not byte {i}");
            ensure!(ranks.insert(b.clone(), i as u32).is_none(), "duplicate token bytes at rank {i}");
            vocab.push(b.into_boxed_slice());
        }
        let given = file
            .special_tokens
            .ok_or_else(|| anyhow!("no special_tokens (only v7+ files with explicit special tokens are supported)"))?;
        ensure!(given.len() <= n_special, "more special tokens than default_num_special_tokens");
        let mut specials = Vec::with_capacity(n_special);
        for (i, s) in given.into_iter().enumerate() {
            ensure!(s.rank == i, "special token {i} has rank {}", s.rank);
            specials.push(Special { text: s.token_str, control: s.is_control });
        }
        for i in specials.len()..n_special {
            specials.push(Special { text: format!("<SPECIAL_{i}>"), control: true });
        }
        let special_ids: HashMap<String, u32> = specials.iter().enumerate().map(|(i, s)| (s.text.clone(), i as u32)).collect();
        ensure!(special_ids.len() == n_special, "special tokens are not unique");
        Ok(Self {
            vocab,
            ranks,
            specials,
            special_ids,
            classes: class_table()?,
            version: file.config.version,
            image: file.image.map(|i| ImageConfig { patch: i.image_patch_size, max_size: i.max_image_size, merge: i.spatial_merge_size }),
            model_settings: file.model_settings_builder,
        })
    }

    pub fn num_special(&self) -> u32 {
        self.specials.len() as u32
    }

    /// Total ids (special tokens and vocabulary).
    pub fn n_words(&self) -> u32 {
        (self.specials.len() + self.vocab.len()) as u32
    }

    pub fn specials(&self) -> &[Special] {
        &self.specials
    }

    pub fn is_special(&self, id: u32) -> bool {
        (id as usize) < self.specials.len()
    }

    /// The id of a special token by its text (`"[INST]"`).
    pub fn special(&self, text: &str) -> Result<u32> {
        self.special_ids.get(text).copied().ok_or_else(|| anyhow!("unknown special token {text}"))
    }

    pub fn bos(&self) -> u32 {
        self.special_ids["<s>"]
    }

    pub fn eos(&self) -> u32 {
        self.special_ids["</s>"]
    }

    #[inline]
    fn class(&self, c: char) -> u8 {
        self.classes[c as usize]
    }

    /// The byte offsets where the pre-tokenizer's pieces of `text` end, in order (the last is
    /// `text.len()`).
    pub fn piece_ends(&self, text: &str, out: &mut Vec<usize>) {
        let mut p = 0;
        while p < text.len() {
            p = self.next_pieces(text, p, out);
        }
    }

    /// Pre-tokenizer pieces of `text`.
    pub fn pieces<'t>(&self, text: &'t str) -> Vec<&'t str> {
        let mut ends = Vec::new();
        self.piece_ends(text, &mut ends);
        let mut start = 0;
        ends.iter()
            .map(|&e| {
                let s = &text[start..e];
                start = e;
                s
            })
            .collect()
    }

    /// Matches the pattern at byte `p` (a char boundary below `s.len()`), pushes the piece end(s)
    /// and returns the last. Alternatives are tried in the pattern's order; inside an alternative,
    /// in its backtracking order. A digit run is pushed as all its pieces at once.
    fn next_pieces(&self, s: &str, p: usize, out: &mut Vec<usize>) -> usize {
        let (c0, l0) = char_at(s, p);
        let f0 = self.class(c0);
        let prefix = c0 != '\r' && c0 != '\n' && f0 & (LETTER | NUM) == 0;
        // 1: [^\r\n\p{L}\p{N}]?[U]*[L]+
        if prefix && let Some(e) = self.upper_star_lower_plus(s, p + l0) {
            out.push(e);
            return e;
        }
        if let Some(e) = self.upper_star_lower_plus(s, p) {
            out.push(e);
            return e;
        }
        // 2: [^\r\n\p{L}\p{N}]?[U]+[L]*
        if prefix && let Some(e) = self.upper_plus_lower_star(s, p + l0) {
            out.push(e);
            return e;
        }
        if let Some(e) = self.upper_plus_lower_star(s, p) {
            out.push(e);
            return e;
        }
        // 3: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})): the run's leading n mod 3 digits (3 if divisible),
        // then threes; the lookahead holds at every one of those ends. (4, \p{N}{1,2}, never runs.)
        if f0 & NUM != 0 {
            let mut n = 0usize;
            let mut q = p;
            while q < s.len() {
                let (c, l) = char_at(s, q);
                if self.class(c) & NUM == 0 {
                    break;
                }
                n += 1;
                q += l;
            }
            let mut first = n % 3;
            if first == 0 {
                first = 3;
            }
            let (mut q, mut k) = (p, 0usize);
            while q < s.len() && k < n {
                q += char_at(s, q).1;
                k += 1;
                if k >= first && (k - first).is_multiple_of(3) {
                    out.push(q);
                }
            }
            return q;
        }
        // 5: ' '?[^\s\p{L}\p{N}]+[\r\n/]*
        let other = |c: char| self.class(c) & (SPACE | LETTER | NUM) == 0;
        let start = if c0 == ' ' && p + 1 < s.len() && other(char_at(s, p + 1).0) {
            Some(p + 1)
        } else if other(c0) {
            Some(p)
        } else {
            None
        };
        if let Some(mut q) = start {
            while q < s.len() {
                let (c, l) = char_at(s, q);
                if !other(c) {
                    break;
                }
                q += l;
            }
            while q < s.len() && matches!(s.as_bytes()[q], b'\r' | b'\n' | b'/') {
                q += 1;
            }
            out.push(q);
            return q;
        }
        // 6-8 need a whitespace run.
        debug_assert!(f0 & SPACE != 0);
        let mut q = p;
        let mut n = 0usize;
        let mut last_newline = None;
        let mut before_last = p;
        while q < s.len() {
            let (c, l) = char_at(s, q);
            if self.class(c) & SPACE == 0 {
                break;
            }
            if c == '\r' || c == '\n' {
                last_newline = Some(q + l);
            }
            before_last = q;
            n += 1;
            q += l;
        }
        // 6: \s*[\r\n]+ ends after the run's last newline.
        let e = if let Some(e) = last_newline {
            e
        } else if q == s.len() || n < 2 {
            // 7 (\s+(?!\S)) at the end of the text, or 8 (\s+).
            q
        } else {
            // 7: the run without its last character, so that it stays before the next piece.
            before_last
        };
        out.push(e);
        e
    }

    /// `[U]*[L]+` at `q`: the greedy U run, then backing off one character at a time until an L
    /// character starts the rest; the L run from there.
    fn upper_star_lower_plus(&self, s: &str, q: usize) -> Option<usize> {
        let mut e = q;
        while e < s.len() {
            let (c, l) = char_at(s, e);
            if self.class(c) & UPPER == 0 {
                break;
            }
            e += l;
        }
        let mut j = e;
        loop {
            if j < s.len() && self.class(char_at(s, j).0) & LOWER != 0 {
                return Some(self.run(s, j, LOWER));
            }
            if j == q {
                return None;
            }
            j = prev_boundary(s, j);
        }
    }

    /// `[U]+[L]*` at `q`.
    fn upper_plus_lower_star(&self, s: &str, q: usize) -> Option<usize> {
        let e = self.run(s, q, UPPER);
        (e > q).then(|| self.run(s, e, LOWER))
    }

    /// End of the run of characters with class bit `bit` starting at `q`.
    #[inline]
    fn run(&self, s: &str, mut q: usize, bit: u8) -> usize {
        while q < s.len() {
            let (c, l) = char_at(s, q);
            if self.class(c) & bit == 0 {
                break;
            }
            q += l;
        }
        q
    }

    #[inline]
    fn rank(&self, b: &[u8]) -> Option<u32> {
        self.ranks.get(b).copied()
    }

    /// BPE of one piece; pushes ids (rank + special count).
    fn encode_piece(&self, b: &[u8], out: &mut Vec<u32>) {
        let off = self.num_special();
        if let Some(r) = self.rank(b) {
            out.push(r + off);
            return;
        }
        if b.len() > 64 {
            return self.encode_piece_heap(b, out);
        }
        // Part boundaries, and the rank of merging part i with part i+1.
        let mut starts: Vec<usize> = (0..=b.len()).collect();
        let mut pair: Vec<u32> = (0..b.len() - 1).map(|i| self.rank(&b[i..i + 2]).unwrap_or(u32::MAX)).collect();
        loop {
            let (mut best, mut at) = (u32::MAX, 0);
            for (i, &r) in pair.iter().enumerate() {
                if r < best {
                    best = r;
                    at = i;
                }
            }
            if best == u32::MAX {
                break;
            }
            starts.remove(at + 1);
            pair.remove(at);
            if at < pair.len() {
                pair[at] = self.rank(&b[starts[at]..starts[at + 2]]).unwrap_or(u32::MAX);
            }
            if at > 0 {
                pair[at - 1] = self.rank(&b[starts[at - 1]..starts[at + 1]]).unwrap_or(u32::MAX);
            }
        }
        for w in starts.windows(2) {
            out.push(self.rank(&b[w[0]..w[1]]).expect("every byte is a token") + off);
        }
    }

    /// The same merges for long pieces with a heap (lowest rank, then leftmost), O(n log n).
    fn encode_piece_heap(&self, b: &[u8], out: &mut Vec<u32>) {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        let n = b.len();
        // Part i spans start[i]..start[next[i]]; parts are linked; n is the end sentinel.
        let start: Vec<usize> = (0..=n).collect();
        let mut next: Vec<usize> = (1..=n + 1).collect();
        let mut prev: Vec<usize> = (0..=n).map(|i| i.wrapping_sub(1)).collect();
        let mut alive = vec![true; n + 1];
        let mut cur = vec![u32::MAX; n];
        let mut heap = BinaryHeap::new();
        let pair_rank = |i: usize, next: &[usize]| -> u32 {
            let j = next[i];
            if j >= n {
                return u32::MAX;
            }
            self.rank(&b[start[i]..start[next[j]]]).unwrap_or(u32::MAX)
        };
        for (i, c) in cur.iter_mut().enumerate() {
            *c = pair_rank(i, &next);
            if *c != u32::MAX {
                heap.push(Reverse((*c, i)));
            }
        }
        while let Some(Reverse((r, i))) = heap.pop() {
            if !alive[i] || cur[i] != r {
                continue;
            }
            let j = next[i];
            alive[j] = false;
            next[i] = next[j];
            if next[j] <= n {
                prev[next[j]] = i;
            }
            cur[i] = pair_rank(i, &next);
            if cur[i] != u32::MAX {
                heap.push(Reverse((cur[i], i)));
            }
            let h = prev[i];
            if h != usize::MAX {
                cur[h] = pair_rank(h, &next);
                if cur[h] != u32::MAX {
                    heap.push(Reverse((cur[h], h)));
                }
            }
        }
        let off = self.num_special();
        let mut i = 0;
        while i < n {
            out.push(self.rank(&b[start[i]..start[next[i]]]).expect("every byte is a token") + off);
            i = next[i];
        }
    }

    /// Ids of plain text (no BOS/EOS; special-token spellings in the text are ordinary text).
    /// Texts over 1 MiB are merged on several threads after a single pre-tokenizer pass.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let threads = if text.len() >= 1 << 20 {
            std::thread::available_parallelism().map_or(1, |n| n.get()).min(16)
        } else {
            1
        };
        self.encode_threads(text, threads)
    }

    /// [`Tekken::encode`] merging pieces on `threads` threads.
    pub fn encode_threads(&self, text: &str, threads: usize) -> Vec<u32> {
        let mut ends = Vec::with_capacity(text.len() / 4 + 1);
        self.piece_ends(text, &mut ends);
        if threads <= 1 {
            let mut out = Vec::with_capacity(ends.len() + ends.len() / 4);
            let mut start = 0;
            for &e in &ends {
                self.encode_piece(&text.as_bytes()[start..e], &mut out);
                start = e;
            }
            return out;
        }
        let per = ends.len().div_ceil(threads);
        let parts: Vec<Vec<u32>> = std::thread::scope(|sc| {
            let handles: Vec<_> = ends
                .chunks(per)
                .enumerate()
                .map(|(k, chunk)| {
                    let mut start = if k == 0 { 0 } else { ends[k * per - 1] };
                    sc.spawn(move || {
                        let mut out = Vec::with_capacity(chunk.len() + chunk.len() / 4);
                        for &e in chunk {
                            self.encode_piece(&text.as_bytes()[start..e], &mut out);
                            start = e;
                        }
                        out
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("encode thread")).collect()
        });
        parts.concat()
    }

    /// Ids of text in which exact special-token spellings (`<s>`, `[INST]`, ...) are their special
    /// ids and the rest is plain text (raw prompts).
    pub fn encode_with_specials(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut plain = 0;
        let mut i = 0;
        let b = text.as_bytes();
        while i < b.len() {
            if matches!(b[i], b'<' | b'[') {
                let hit = self
                    .specials
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| text[i..].starts_with(s.text.as_str()))
                    .max_by_key(|(_, s)| s.text.len());
                if let Some((id, s)) = hit {
                    out.extend(self.encode(&text[plain..i]));
                    out.push(id as u32);
                    i += s.text.len();
                    plain = i;
                    continue;
                }
            }
            i += 1;
        }
        out.extend(self.encode(&text[plain..]));
        out
    }

    /// The bytes of `id`: vocabulary bytes, or for a special token its text when `keep_special`
    /// (else nothing).
    pub fn id_bytes(&self, id: u32, keep_special: bool) -> Result<&[u8]> {
        let n = self.num_special();
        if id < n {
            return Ok(if keep_special { self.specials[id as usize].text.as_bytes() } else { &[] });
        }
        self.vocab
            .get((id - n) as usize)
            .map(|b| &b[..])
            .ok_or_else(|| anyhow!("token id {id} outside the vocabulary ({})", self.n_words()))
    }

    /// Text of `ids`; invalid UTF-8 becomes U+FFFD (as Python's errors="replace").
    pub fn decode(&self, ids: &[u32], keep_special: bool) -> Result<String> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(self.id_bytes(id, keep_special)?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Incremental decoding for streaming: bytes of a character split across tokens are held back until
/// the character completes; invalid bytes become U+FFFD. Special tokens are skipped.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    /// Appends `id`'s bytes; returns the text completed so far.
    pub fn push(&mut self, tok: &Tekken, id: u32) -> Result<String> {
        self.pending.extend_from_slice(tok.id_bytes(id, false)?);
        Ok(self.take(false))
    }

    /// The text of the held-back bytes (U+FFFD for an incomplete character) at the end of a stream.
    pub fn finish(&mut self) -> String {
        self.take(true)
    }

    fn take(&mut self, all: bool) -> String {
        let keep = if all { 0 } else { incomplete_tail(&self.pending) };
        let cut = self.pending.len() - keep;
        let text = String::from_utf8_lossy(&self.pending[..cut]).into_owned();
        self.pending.drain(..cut);
        text
    }
}

/// Length of an incomplete character at the end of `b`: a lead byte within the last 3 bytes whose
/// continuation bytes so far are valid but too few (0 if there is none). Lossy decoding restarts at
/// a lead byte, so holding these bytes back gives the same text as decoding everything at once.
fn incomplete_tail(b: &[u8]) -> usize {
    let n = b.len();
    for back in 1..=n.min(3) {
        if b[n - back] & 0xC0 == 0x80 {
            continue;
        }
        return match std::str::from_utf8(&b[n - back..]) {
            Err(e) if e.valid_up_to() == 0 && e.error_len().is_none() => back,
            _ => 0,
        };
    }
    0
}

/// The character at byte `i` of `s` (a char boundary) and its UTF-8 length.
#[inline]
fn char_at(s: &str, i: usize) -> (char, usize) {
    let b = s.as_bytes();
    let c0 = b[i];
    if c0 < 0x80 {
        return (c0 as char, 1);
    }
    let c = s[i..].chars().next().expect("char boundary");
    (c, c.len_utf8())
}

/// The char boundary before byte `i` (> 0).
#[inline]
fn prev_boundary(s: &str, mut i: usize) -> usize {
    let b = s.as_bytes();
    i -= 1;
    while b[i] & 0xC0 == 0x80 {
        i -= 1;
    }
    i
}

/// Path of the tokenizer in a model directory.
pub fn tokenizer_path(model_dir: &Path) -> std::path::PathBuf {
    model_dir.join("tekken.json")
}
