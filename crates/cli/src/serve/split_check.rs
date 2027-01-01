//! Split-invariance check of a slot engine (QUENCH6K_SPLIT_CHECK=LEN[,LEN...] on `serve`: the server loads its
//! model, runs this and exits). Per prompt of LEN pseudo-random tokens: prefilled in the canonical chunks (one
//! chunk per call, as the scheduler prefills a prompt while others decode), then again in pieces cut inside the
//! chunks the way the scheduler cuts them ([`super::slots::cut`], several piece sizes, one of them random per
//! piece). The prompt's last logits, the state's checksums ([`SlotEngine::checksums`]) and QUENCH6K_SPLIT_CHECK_GEN
//! (default 16) greedy tokens after it must be the same. Engines without [`SlotEngine::chunk_invariant`] are cut
//! at multiples of 64 positions with no minimum (to see whether they could be).

use anyhow::{Result, ensure};
use quench6k_engine::session::GenParams;

use super::slots::{Pieces, SlotEngine, SlotSampler, Verdict, cut};

fn greedy() -> GenParams {
    GenParams {
        max_tokens: 0,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        presence_penalty: 0.0,
        repetition_penalty: 1.0,
        seed: 0,
        stop_tokens: Vec::new(),
        steering_strength: 0.0,
        adapter_scale: 0.0,
        boundaries: Vec::new(),
        capture: false,
        images: Vec::new(),
        progress: None,
        edits: None,
        record: None,
        fresh: false,
    }
}

/// A deterministic pseudo-random prompt of `len` token ids in 1000..21000.
fn prompt(seed: u64, len: usize) -> Vec<i32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            1000 + (x % 20000) as i32
        })
        .collect()
}

/// What a prefill in the calls `plan` gives: (calls, checksums, greedy tokens, seconds of the prefill).
fn run<E: SlotEngine>(e: &mut E, st: &mut E::State, sampler: &mut E::Sampler, prompt: &[i32], n_gen: usize, mut plan: impl FnMut(usize, usize) -> usize) -> Result<(usize, String, Vec<i32>, f64)> {
    let p = greedy();
    e.reset(st);
    e.reserve(st, prompt.len() + n_gen + 2 * e.max_step())?;
    let chunk = e.chunk();
    let (mut at, mut calls) = (0, 0);
    let t = std::time::Instant::now();
    let src = loop {
        let end = plan(at, ((at / chunk + 1) * chunk).min(prompt.len()));
        let last = end == prompt.len();
        // As the scheduler: a snapshot before the prompt's last call.
        if last && at > 0 {
            e.snapshot(st)?;
        }
        let src = e.prefill(st, &prompt[at..end], last)?;
        calls += 1;
        at = end;
        if last {
            break src;
        }
    };
    e.sync()?;
    let secs = t.elapsed().as_secs_f64();
    let sums = e.checksums(st, src)?;
    sampler.fetch(src, 1, &p)?;
    let mut out = vec![sampler.pick(0, &p, &[])];
    while out.len() < n_gen {
        let tok = *out.last().unwrap();
        let mut next = None;
        let r = e.step(&mut [&mut *st], &[&[tok]], &mut |_, src, _| {
            sampler.fetch(src, 1, &p)?;
            next = Some(sampler.pick(0, &p, &[]));
            Ok(Verdict { keep: 1, draft: None })
        });
        for x in r {
            x?;
        }
        out.push(next.unwrap());
    }
    Ok((calls, sums, out, secs))
}

/// Runs the check; true when every split gave the canonical bits.
pub(super) fn check<E: SlotEngine>(e: &mut E, lens: &[usize], context: usize) -> Result<bool> {
    let n_gen: usize = std::env::var("QUENCH6K_SPLIT_CHECK_GEN").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let pieces = e.chunk_invariant().unwrap_or(Pieces { granule: 64, min: 0 });
    let longest = lens.iter().copied().max().unwrap_or(0);
    ensure!(longest + n_gen + 64 <= context, "prompts of up to {longest} tokens in a context of {context}");
    let mut st = e.new_state(context)?;
    let mut sampler = e.new_sampler()?;
    eprintln!("split check: {} chunk {}, pieces {pieces:?} (engine says {:?})", e.name(), e.chunk(), e.chunk_invariant());
    let mut all = true;
    for (k, &len) in lens.iter().enumerate() {
        let prompt = prompt(k as u64 + 1, len);
        let (calls, want, toks, secs) = run(e, &mut st, &mut sampler, &prompt, n_gen, |_, end| end)?;
        eprintln!("split check: prompt {len}: canonical {calls} calls {secs:.2}s: {want}, tokens {toks:?}");
        // Piece sizes as the scheduler wants them (tokens per call), then one at random per call.
        let mut rng = 0x2545_f491_4f6c_dd1du64 ^ len as u64;
        for want_tokens in [1usize, 300, 1000, 2500, 0] {
            let (c, sums, got, s) = run(e, &mut st, &mut sampler, &prompt, n_gen, |at, end| {
                let w = if want_tokens > 0 {
                    want_tokens
                } else {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    1 + (rng % 3000) as usize
                };
                cut(at, end, w, pieces)
            })?;
            let same = sums == want && got == toks;
            all &= same;
            let label = if want_tokens > 0 { format!("{want_tokens:>5}") } else { "random".into() };
            eprintln!(
                "split check: prompt {len}: pieces of {label}: {c} calls {s:.2}s: {}{}",
                if same { "identical" } else { "DIFFERENT" },
                if same { String::new() } else { format!(" ({sums}, tokens {got:?})") }
            );
        }
    }
    eprintln!("split check: {}", if all { "all identical" } else { "DIFFERENCES" });
    Ok(all)
}
