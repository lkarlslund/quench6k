//! Eager forward pass of the text model over a chunk of new tokens for one sequence.

use anyhow::{Context, Result, ensure};
use quench6k_cuda::{DeviceBuffer, Event, PinnedBuffer, Stream, VmBuffer, kernels as k};

use crate::profile::Profiler;

/// Runs `$call` (a `Result<()>` expression) on stream `$s`, timed under `$name` when profiling.
macro_rules! op {
    ($prof:ident, $name:expr, $s:expr, $call:expr) => {{
        match $prof.as_deref_mut() {
            Some(p) => p.time($name, $s, || $call)?,
            None => $call?,
        }
        if dup($name) {
            $call?;
        }
    }};
}

/// Measurement: QUENCH6K_DUP=name launches that op twice (its marginal cost inside a graph; results
/// are wrong).
fn dup(name: &str) -> bool {
    static DUP: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    DUP.get_or_init(|| std::env::var("QUENCH6K_DUP").ok())
        .as_deref()
        == Some(name)
}

use crate::model::{Block, EOS, GDN_DIM, Hc, Linear, Model, Proj, S, VOCAB, dims, is_attention};

// Sizes both models share; the others are in `dims()`.
const QSA_KV: usize = 2;
const QSA_DIM: usize = 256;
const INDEX_DIM: usize = 128;
const TOP_GROUPS: usize = 512;
const PLE_HIST: usize = 9;

/// An attention cache, position-indexed up to the sequence's capacity. Its buffers are backed by
/// device memory only for the positions in use (see [`SequenceState::ensure_kv`]).
pub struct QsaCache {
    pub k: VmBuffer,
    pub v: VmBuffer,
    pub raw: VmBuffer,
    pub pooled: VmBuffer,
    /// K and V rows are FP8 E4M3 with a per-(position, KV head) scale (272 bytes) instead of BF16.
    pub fp8: bool,
}

impl QsaCache {
    /// (buffer, bytes per position) of each buffer (pooled: one row per 4 positions).
    fn parts(&mut self) -> [(&mut VmBuffer, f64); 4] {
        let kv = kv_row_bytes(self.fp8) as f64;
        [
            (&mut self.k, kv),
            (&mut self.v, kv),
            (&mut self.raw, (INDEX_DIM * 2) as f64),
            (&mut self.pooled, (INDEX_DIM * 2) as f64 / 4.0),
        ]
    }
}

/// Positions mapped past those a sequence needs, so kernels that read whole tiles stay inside mapped
/// memory, and growth in steps of at least this many positions.
pub const KV_MARGIN: usize = 4096;

/// KV cache format for sequences created from now on (false: BF16, true: FP8 E4M3 with scales).
pub static KV_FP8: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Bytes per position of one K or V cache.
pub fn kv_row_bytes(fp8: bool) -> usize {
    if fp8 {
        QSA_KV * (QSA_DIM + 16)
    } else {
        QSA_KV * QSA_DIM * 2
    }
}

pub struct GdnState {
    pub conv: DeviceBuffer,
    pub recurrent: DeviceBuffer,
}

/// Everything a sequence carries between steps (SPEC §13).
pub struct SequenceState {
    pub capacity: usize,
    pub tokens: Vec<i32>,
    pub pos3: DeviceBuffer,
    pub qsa: Vec<Option<QsaCache>>,
    pub gdn: Vec<Option<GdnState>>,
    pub ple_conv: DeviceBuffer,
    /// The MTP drafter's own attention cache, when drafting.
    pub mtp_qsa: Option<QsaCache>,
    /// Speculative decoding: recurrent state is committed one step behind (see `Spec`).
    pub spec: Option<Spec>,
    /// Device f32: strength of the model's steering pack for this sequence (0: unsteered).
    pub steer_strength: DeviceBuffer,
    /// Device f32: scale of the model's rank-1 adapter for this sequence (0: the base model).
    pub adapter_scale: DeviceBuffer,
    /// Image / video spans of the prompt, in order (their embeddings replace the placeholder tokens).
    pub mm: Vec<std::sync::Arc<MmSpan>>,
}

/// A run of placeholder tokens [start, start + len) whose embeddings come from the vision tower.
pub struct MmSpan {
    pub start: usize,
    /// Merger output, FP32 [rows, 2560]; this span's rows start at `row`.
    /// None for an image inside a restored prefix (its rows are never embedded again).
    pub emb: Option<std::sync::Arc<DeviceBuffer>>,
    pub row: usize,
    /// (t, h, w) offsets of each token from the span's base position.
    pub offsets: Vec<[i32; 3]>,
    /// Positions the span occupies in the text sequence (max(h, w) of the merged grid).
    pub advance: i32,
}

impl MmSpan {
    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }
}

/// Recurrent-state bookkeeping for speculative decoding. A verification step processes drafts that may
/// be rejected, so GDN and PLE-conv kernels record each token's raw inputs instead of committing; the
/// next step first replays the accepted prefix (`ctl` = {tokens to replay, record parity}) onto the
/// committed state. Records are double-buffered by parity.
pub struct Spec {
    pub ctl: DeviceBuffer,
    pub gdn_rec: Vec<Option<DeviceBuffer>>,
    pub ple_rec: DeviceBuffer,
    /// Host copy of the control word.
    pub replay: i32,
    pub parity: i32,
}

impl SequenceState {
    pub fn new(capacity: usize) -> Result<Self> {
        Self::with_mtp(capacity, false)
    }

    /// A sequence of up to `capacity` positions with its attention caches fully backed by memory.
    pub fn with_mtp(capacity: usize, mtp: bool) -> Result<Self> {
        let mut st = Self::growable(capacity, mtp)?;
        st.ensure_kv(st.capacity)?;
        Ok(st)
    }

    /// As [`with_mtp`](Self::with_mtp), with no attention-cache memory yet: [`ensure_kv`](Self::ensure_kv)
    /// backs the positions before they are used.
    pub fn growable(capacity: usize, mtp: bool) -> Result<Self> {
        let capacity = capacity.div_ceil(4) * 4;
        let fp8 = KV_FP8.load(std::sync::atomic::Ordering::Relaxed);
        let qsa_cache = || -> Result<QsaCache> {
            Ok(QsaCache {
                k: VmBuffer::reserve(capacity * kv_row_bytes(fp8))?,
                v: VmBuffer::reserve(capacity * kv_row_bytes(fp8))?,
                raw: VmBuffer::reserve(capacity * INDEX_DIM * 2)?,
                pooled: VmBuffer::reserve(capacity / 4 * INDEX_DIM * 2)?,
                fp8,
            })
        };
        let mut qsa = Vec::with_capacity(dims().layers);
        let mut gdn = Vec::with_capacity(dims().layers);
        for layer in 0..dims().layers {
            if is_attention(layer) {
                qsa.push(Some(qsa_cache()?));
                gdn.push(None);
            } else {
                qsa.push(None);
                gdn.push(Some(GdnState {
                    conv: DeviceBuffer::zeroed((3 * dims().gdn_conv() + k::gdn_conv_tickets()) * 4)?,
                    recurrent: DeviceBuffer::zeroed(dims().gdn_heads * GDN_DIM * GDN_DIM * 4)?,
                }));
            }
        }
        Ok(Self {
            capacity,
            tokens: Vec::new(),
            pos3: DeviceBuffer::new(capacity * 3 * 4)?,
            qsa,
            gdn,
            ple_conv: DeviceBuffer::zeroed(PLE_HIST * dims().h * 4)?,
            mtp_qsa: if mtp { Some(qsa_cache()?) } else { None },
            spec: if mtp {
                Some(Spec {
                    ctl: DeviceBuffer::zeroed(8)?,
                    gdn_rec: (0..dims().layers)
                        .map(|l| {
                            if is_attention(l) {
                                Ok(None)
                            } else {
                                DeviceBuffer::new(k::gdn_record_floats() * 4).map(Some)
                            }
                        })
                        .collect::<Result<_>>()?,
                    ple_rec: DeviceBuffer::new(k::ple_record_floats() * 4)?,
                    replay: 0,
                    parity: 0,
                })
            } else {
                None
            },
            steer_strength: DeviceBuffer::zeroed(4)?,
            adapter_scale: DeviceBuffer::zeroed(4)?,
            mm: Vec::new(),
        })
    }

    /// Empties the sequence for a new prompt: recurrent and convolution state zeroed, speculative
    /// bookkeeping cleared (attention caches are position-indexed and need nothing). Buffer addresses
    /// stay, so graphs captured for this state remain valid.
    pub fn reset(&mut self, s: &Stream) -> Result<()> {
        self.tokens.clear();
        self.mm.clear();
        for g in self.gdn.iter().flatten() {
            s.memset(g.conv.addr(), 0, g.conv.bytes())?;
            s.memset(g.recurrent.addr(), 0, g.recurrent.bytes())?;
        }
        s.memset(self.ple_conv.addr(), 0, self.ple_conv.bytes())?;
        if let Some(sp) = &mut self.spec {
            s.memset(sp.ctl.addr(), 0, sp.ctl.bytes())?;
            sp.replay = 0;
            sp.parity = 0;
        }
        s.synchronize()
    }

    /// Sets this sequence's steering strength (read on the device by every later step).
    pub fn set_steering_strength(&self, s: &Stream, strength: f32) -> Result<()> {
        s.upload(&self.steer_strength, &[strength])?;
        s.synchronize()
    }

    /// Sets this sequence's adapter scale (read on the device by every later step).
    pub fn set_adapter_scale(&self, s: &Stream, scale: f32) -> Result<()> {
        s.upload(&self.adapter_scale, &[scale])?;
        s.synchronize()
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Positions backed in every attention-cache buffer. Growth can fail between buffers, so their
    /// mapped lengths need not agree until a later successful ensure_kv.
    pub fn kv_positions(&self) -> usize {
        self.mtp_qsa
            .iter()
            .chain(self.qsa.iter().flatten())
            .map(|c| {
                (c.k.mapped() / kv_row_bytes(c.fp8))
                    .min(c.v.mapped() / kv_row_bytes(c.fp8))
                    .min(c.raw.mapped() / (INDEX_DIM * 2))
                    .min(c.pooled.mapped() * 4 / (INDEX_DIM * 2))
            })
            .min()
            .unwrap_or(self.capacity)
            .min(self.capacity)
    }

    /// Attention-cache bytes per position (all caches together).
    pub fn kv_bytes_per_position(&self) -> f64 {
        self.mtp_qsa
            .iter()
            .chain(self.qsa.iter().flatten())
            .map(|c| {
                (2 * kv_row_bytes(c.fp8) + INDEX_DIM * 2) as f64 + (INDEX_DIM * 2) as f64 / 4.0
            })
            .sum()
    }

    /// Device memory mapped for the attention caches.
    pub fn kv_bytes(&self) -> usize {
        self.mtp_qsa
            .iter()
            .chain(self.qsa.iter().flatten())
            .map(|c| c.k.mapped() + c.v.mapped() + c.raw.mapped() + c.pooled.mapped())
            .sum()
    }

    /// Backs positions [0, positions) of every attention cache with device memory (plus
    /// [`KV_MARGIN`]; at most the capacity). Fails with "out of memory" when the device is full; what
    /// was mapped stays mapped.
    pub fn ensure_kv(&mut self, positions: usize) -> Result<()> {
        if positions + KV_MARGIN / 2 <= self.kv_positions() || self.kv_positions() == self.capacity
        {
            return Ok(());
        }
        let want = (positions + KV_MARGIN).min(self.capacity);
        for (cache, c) in self
            .mtp_qsa
            .iter_mut()
            .chain(self.qsa.iter_mut().flatten())
            .enumerate()
        {
            for (name, (b, per)) in ["K", "V", "raw", "pooled"].into_iter().zip(c.parts()) {
                let bytes = (want as f64 * per).ceil() as usize;
                b.map_to(bytes).with_context(|| format!(
                    "KV cache {cache} {name} at {:#x}: {} mapped bytes, {bytes} required for {want} positions",
                    b.addr(), b.mapped()
                ))?;
            }
        }
        Ok(())
    }

    /// Releases attention-cache memory past position `positions` (plus [`KV_MARGIN`]). The device
    /// must be done with the sequence's earlier steps.
    pub fn trim_kv(&mut self, positions: usize) -> Result<()> {
        let keep = if positions == 0 {
            0
        } else {
            (positions + KV_MARGIN).min(self.capacity)
        };
        for c in self.mtp_qsa.iter_mut().chain(self.qsa.iter_mut().flatten()) {
            for (b, per) in c.parts() {
                b.unmap_to((keep as f64 * per).ceil() as usize)?;
            }
        }
        Ok(())
    }

    /// MRoPE position (t, h, w) of sequence index `p`: text tokens advance all three axes by one;
    /// a vision span occupies `advance` positions from its base, its tokens at base + their offsets.
    pub fn position(&self, p: usize) -> [i32; 3] {
        let mut delta = 0i32;
        for sp in &self.mm {
            if p < sp.start {
                break;
            }
            if p < sp.start + sp.len() {
                let base = sp.start as i32 + delta;
                let o = sp.offsets[p - sp.start];
                return [base + o[0], base + o[1], base + o[2]];
            }
            delta += sp.advance - sp.len() as i32;
        }
        let v = p as i32 + delta;
        [v, v, v]
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// Scratch buffers for steps of up to `max_tokens` tokens.
pub struct Workspace {
    pub max_tokens: usize,
    /// Activation capture for the next eager steps: the row at absolute position `pos` is recorded into
    /// `buf` (see `CaptureLayout`). Not for captured graphs.
    pub capture: Option<CaptureTarget>,
    /// Model edits for the next eager steps of one sequence (see [`crate::edits`]). Not for captured
    /// graphs or batched steps.
    pub edits: Option<std::sync::Arc<crate::edits::Edits>>,
    /// Atlas recording for the next eager steps of one sequence: the recorder and the corpus token of
    /// the sequence's position 0.
    pub record: Option<(std::sync::Arc<crate::atlas::Recorder>, usize)>,
    /// DFlash feature capture for the next steps (eager or captured into graphs); see [`crate::dflash::Taps`].
    pub taps: Option<crate::dflash::Taps>,
    /// DFlash drafter scratch, when the model has the drafter.
    pub dflash: Option<crate::dflash::Scratch>,
    score_cols: usize,
    /// BF16 copy of one INT8-group weight for large batches (see `DEQUANT_MIN_ROWS`); 0 elements without.
    dq: u64,
    dq_elems: usize,
    /// Decode-time L2 prefetch of the next layer's static weights (kbench variant `l2.prefetch` = MiB
    /// per layer): a side stream forked from the step, the fork / join events, and per layer the device
    /// list of (address, bytes) ranges with the running byte total of each prefix.
    side: Stream,
    fork: Event,
    join: Event,
    prefetch: Vec<(u64, Vec<u64>)>,
    /// Small batches run the shared expert's SwiGLU and down projection on this stream, beside the
    /// routing and the routed experts (kbench variant `moe.shared_side`, default 1).
    moe_side: Stream,
    moe_fork: Event,
    moe_join: Event,
    /// Static weight bytes per layer (the sums of the prefetch lists).
    pub layer_weight_bytes: Vec<u64>,
    bufs: Vec<DeviceBuffer>,
    pub h: u64,
    /// Output of a projection group, FP32 [T, <= PROJ_WIDTH].
    proj: u64,
    n: u64,
    low_bf: u64,
    up: u64,
    inj: u64,
    pub m: u64,
    y: u64,
    // GDN
    conv: u64,
    /// Chunked GDN recurrence scratch (prefill workspaces).
    gdn_chunks: u64,
    /// MXFP8 activations for the FP8 projections: codes [T, D] then scale bytes [T, D / 32].
    xq: u64,
    xq_bytes: usize,
    beta: u64,
    g: u64,
    o: u64,
    o_bf: u64,
    // QSA
    q: u64,
    iq: u64,
    scores: u64,
    sel: u64,
    att: u64,
    // MoE
    top_i: u64,
    top_w: u64,
    counts: u64,
    cursor: u64,
    offsets: u64,
    tile_expert: u64,
    tile_row: u64,
    num_tiles: u64,
    pair_row: u64,
    xs: u64,
    eg: u64,
    eu: u64,
    act: u64,
    yd: u64,
    sact: u64,
    sh: u64,
    // PLE
    kp: u64,
    pv: u64,
    gv: u64,
    xn: u64,
    /// Final mixer output, BF16 [T, D].
    pub out: u64,
    partial: u64,
    active: u64,
    num_active: u64,
    row_token: u64,
    att_part: u64,
    hc_r: u64,
    /// MTP: normalized embedding rows (BF16 [T, 2560]) and an all-ones [T, 4] used to add a row to every stream.
    e_bf: u64,
    ones: u64,
    /// MTP step block (start, tokens, positions; StepLayout without PLE rows) and its pinned staging,
    /// and the MTP input rows (FP32 [T, 10240]).
    pub(crate) mtp_step: u64,
    mtp_step_host: PinnedBuffer,
    pub mtp_hin: u64,
    inj2: u64,
    hc_scratch: u64,
    /// Device copy of the step block, and its pinned host staging.
    step: u64,
    step_host: PinnedBuffer,
}

impl Workspace {
    /// As [`new`](Self::new), with the BF16 weight buffer when `max_tokens` reaches `DEQUANT_MIN_ROWS`.
    pub fn for_model(model: &Model, max_tokens: usize, capacity: usize) -> Result<Self> {
        let mut ws = Self::new(max_tokens, capacity)?;
        for layer in &model.layers {
            let ranges = layer_weight_ranges(layer);
            let flat: Vec<u64> = ranges.iter().flat_map(|&(a, b)| [a, b]).collect();
            let b = DeviceBuffer::new(flat.len() * 8)?;
            Stream::new()?.upload(&b, &flat)?;
            let mut total = 0;
            let prefix = ranges.iter().map(|&(_, n)| {
                total += n;
                total
            });
            let prefix: Vec<u64> = prefix.collect();
            ws.layer_weight_bytes
                .push(prefix.last().copied().unwrap_or(0));
            ws.prefetch.push((b.addr(), prefix));
            ws.bufs.push(b);
        }
        if model.dflash.is_some() {
            ws.dflash = Some(crate::dflash::Scratch::new()?);
        }
        let elems = model.max_int8g_elems();
        if max_tokens >= DEQUANT_MIN_ROWS
            && elems > 0
            && std::env::var("QUENCH6K_DEQUANT_GEMM").as_deref() != Ok("0")
        {
            eprintln!(
                "BF16 weight buffer for prefill GEMMs: {} MiB",
                (elems * 2) >> 20
            );
            let b = DeviceBuffer::new(elems * 2)?;
            ws.dq = b.addr();
            ws.dq_elems = elems;
            ws.bufs.push(b);
        }
        Ok(ws)
    }

    pub fn new(max_tokens: usize, capacity: usize) -> Result<Self> {
        let t = max_tokens;
        let pairs = t * dims().top_k;
        let max_tiles = pairs.div_ceil(k::moe_tile_rows()) + dims().experts;
        let score_cols = (capacity / 4).max(TOP_GROUPS).div_ceil(64) * 64;
        let mut bufs = Vec::new();
        let mut alloc = |bytes: usize| -> Result<u64> {
            let b = DeviceBuffer::new(bytes)?;
            let a = b.addr();
            bufs.push(b);
            Ok(a)
        };
        Self {
            max_tokens,
            capture: None,
            edits: None,
            record: None,
            taps: None,
            dflash: None,
            score_cols,
            h: alloc(t * dims().h * 4)?,
            proj: alloc(t * dims().proj_width() * 4)?,
            n: alloc(t * dims().h * 2)?,
            low_bf: alloc(t * dims().hc_rank * 2)?,
            up: alloc(t * dims().h * 4)?,
            inj: alloc(t * S * 4)?,
            m: alloc(t * dims().d * 2)?,
            y: alloc(t * dims().d * 4)?,
            conv: alloc(t * dims().gdn_conv() * 4)?,
            beta: alloc(t * dims().gdn_heads * 4)?,
            g: alloc(t * dims().gdn_heads * 4)?,
            gdn_chunks: alloc(if t >= 64 {
                k::gdn_chunk_scratch_floats(t).max(k::gdn_tc_scratch_floats(t)) * 4
            } else {
                4
            })?,
            o: alloc(t * dims().gdn_z() * 4)?,
            o_bf: alloc(t * dims().gdn_z() * 2)?,
            q: alloc(t * dims().qsa_heads * QSA_DIM * 4)?,
            iq: alloc(t * 4 * INDEX_DIM * 4)?,
            scores: alloc(t * score_cols * 4)?,
            sel: alloc(t * TOP_GROUPS * 4)?,
            att: alloc(t * dims().qsa_heads * QSA_DIM * 2)?,
            top_i: alloc(pairs * 4)?,
            top_w: alloc(pairs * 4)?,
            counts: alloc(dims().experts * 4)?,
            cursor: alloc(dims().experts * 4)?,
            offsets: alloc((dims().experts + 1) * 4)?,
            tile_expert: alloc(max_tiles * 4)?,
            tile_row: alloc(max_tiles * 4)?,
            num_tiles: alloc(4)?,
            pair_row: alloc(pairs * 4)?,
            xs: alloc(pairs * dims().d * 2)?,
            eg: alloc(pairs * dims().expert_width * 4)?,
            eu: alloc(pairs * dims().expert_width * 4)?,
            act: alloc(pairs * dims().expert_width * 2)?,
            yd: alloc(pairs * dims().d * 4)?,
            sact: alloc(t * dims().expert_width * 2)?,
            sh: alloc(t * dims().d * 4)?,
            kp: alloc(t * dims().h * 4)?,
            pv: alloc(t * dims().d * 4)?,
            gv: alloc(t * dims().h * 4)?,
            xn: alloc(t * dims().h * 4)?,
            out: alloc(t * dims().d * 2)?,
            partial: alloc(PARTIAL_FLOATS * 4)?,
            xq: alloc((t * mx8_max_k()).div_ceil(256) * 256 + t * mx8_max_k() / 32)?,
            xq_bytes: t * mx8_max_k(),
            // The active-expert list, then the chained small-batch MoE counters at 256 .. 512 (moe.cu CHAIN_AT).
            active: alloc(dims().experts.max(512) * 4)?,
            num_active: alloc(4)?,
            row_token: alloc(k::moe_small_tokens() * dims().top_k * 4)?,
            hc_r: alloc(t * S * 4)?,
            e_bf: alloc(t * dims().d * 2)?,
            ones: alloc(t * S * 4)?,
            mtp_step: alloc(StepLayout::new(t).ple)?,
            mtp_step_host: PinnedBuffer::new(StepLayout::new(t).ple)?,
            mtp_hin: alloc(t * dims().h * 4)?,
            inj2: alloc(t * S * 4)?,
            hc_scratch: alloc(k::hc_small_scratch_floats(16) * 4)?,
            att_part: alloc(k::qsa_split_floats(k::gemv_max_m()) * 4)?,
            step: alloc(StepLayout::new(t).bytes)?,
            step_host: PinnedBuffer::new(StepLayout::new(t).bytes)?,
            dq: 0,
            dq_elems: 0,
            side: Stream::new()?,
            fork: Event::new()?,
            join: Event::new()?,
            prefetch: Vec::new(),
            moe_side: Stream::new()?,
            moe_fork: Event::new()?,
            moe_join: Event::new()?,
            layer_weight_bytes: Vec::new(),
            bufs,
        }
        .init()
    }

    pub fn bytes(&self) -> usize {
        self.bufs.iter().map(|b| b.bytes()).sum()
    }

    fn init(self) -> Result<Self> {
        let s = Stream::new()?;
        s.upload_to(self.ones, &vec![1f32; self.max_tokens * S])?;
        // The small HyperConnection's finishing ticket starts at zero.
        s.memset(self.hc_scratch, 0, k::hc_small_scratch_floats(16) * 4)?;
        s.synchronize()?;
        Ok(self)
    }

    fn max_tiles(&self) -> usize {
        (self.max_tokens * dims().top_k).div_ceil(k::moe_tile_rows()) + dims().experts
    }
}

/// SMs on the target GPU; skinny GEMMs aim for at least two CTAs per SM.
const TARGET_CTAS: usize = 2 * 188;
pub(crate) const PARTIAL_FLOATS: usize = 1 << 22;

/// y[t, n] = x[t, k] · Wᵀ with row strides `ldx`/`ldy`: skinny GEMM for decode-sized `t`, tensor-core
/// GEMM otherwise.
/// [`linear_ld`] for other modules' projections (BF16 activations, FP32 output).
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_rows(
    s: &Stream,
    partial: u64,
    x: u64,
    ldx: usize,
    w: &Linear,
    y: u64,
    ldy: usize,
    t: usize,
) -> Result<()> {
    linear_ld(s, partial, x, ldx, w, y, ldy, t)
}

#[allow(clippy::too_many_arguments)]
fn linear_ld(
    s: &Stream,
    partial: u64,
    x: u64,
    ldx: usize,
    w: &Linear,
    y: u64,
    ldy: usize,
    t: usize,
) -> Result<()> {
    // A few rows over 16 (MTP catch-up projects 4 stream rows per token) stay on the GEMV path in
    // 16-row slices; each row's arithmetic is the same either way.
    if t > k::gemv_max_m() && t <= 4 * k::gemv_max_m() {
        let m = k::gemv_max_m();
        for r0 in (0..t).step_by(m) {
            linear_ld(
                s,
                partial,
                x + (r0 * ldx * 2) as u64,
                ldx,
                w,
                y + (r0 * ldy * 4) as u64,
                ldy,
                m.min(t - r0),
            )?;
        }
        return Ok(());
    }
    if t > k::gemv_max_m() && std::env::var_os("QUENCH6K_FAKE_MXFP8").is_some() && w.k % 32 == 0 {
        k::fake_mxfp8(s, x, t, w.k, ldx)?;
    }
    if t <= k::gemv_max_m() {
        // Split K only when even one row per warp leaves fewer CTAs than SMs.
        let ctas = w.n.div_ceil(8);
        let splits = if ctas >= TARGET_CTAS / 2 {
            1
        } else {
            (TARGET_CTAS / 2)
                .div_ceil(ctas)
                .clamp(1, w.k.div_ceil(512))
                .min(PARTIAL_FLOATS / (t * w.n))
                .max(1)
        };
        k::gemv(
            s, t, x, ldx, w.fmt, w.addr, w.scale, y, ldy, partial, w.n, w.k, splits, 1.0, false,
        )
    } else {
        // Grids smaller than the GPU (short prefills) split K: the largest split up to two CTAs per SM
        // that divides K into 32-multiples and fits the partial buffer.
        let ctas = w.n.div_ceil(128) * t.div_ceil(128);
        if ctas < SMS
            && w.k >= 1024
            && matches!(w.fmt, k::WeightFormat::Bf16 | k::WeightFormat::Int8Group)
        {
            let splits = (2..=(2 * SMS / ctas).min(16))
                .rev()
                .find(|&sp| w.k % (32 * sp) == 0 && t * w.n * sp <= PARTIAL_FLOATS)
                .unwrap_or(1);
            if splits > 1 {
                return k::gemm_f32_split(
                    s, x, ldx, w.fmt, w.addr, w.k, w.scale, y, ldy, t, w.n, w.k, 1.0, false,
                    partial, splits,
                );
            }
        }
        k::gemm_f32(
            s, x, ldx, w.fmt, w.addr, w.k, w.scale, y, ldy, t, w.n, w.k, 1.0, false,
        )
    }
}

const SMS: usize = 188;

/// The largest K of a projection that may be MXFP8 (checkpoints that store the attention and GDN output
/// projections in it): the size of the workspace's quantized-activation buffer per row.
fn mx8_max_k() -> usize {
    dims().d.max(dims().gdn_z()).max(dims().qsa_heads * QSA_DIM)
}

fn linear(s: &Stream, ws: &Workspace, x: u64, w: &Linear, y: u64, t: usize) -> Result<()> {
    linear_ws(s, ws, x, w.k, w, y, w.n, t)
}

/// As [`linear_ld`], with MXFP8 weights on prefill-sized batches: the activations are quantized to MXFP8
/// in the workspace and multiplied on the FP8 tensor cores.
#[allow(clippy::too_many_arguments)]
fn linear_ws(
    s: &Stream,
    ws: &Workspace,
    x: u64,
    ldx: usize,
    w: &Linear,
    y: u64,
    ldy: usize,
    t: usize,
) -> Result<()> {
    if w.fmt == k::WeightFormat::Mxfp8 && t > 4 * k::gemv_max_m() {
        ensure!(
            t * w.k <= ws.xq_bytes,
            "MXFP8 activation buffer holds {} bytes",
            ws.xq_bytes
        );
        let scales = ws.xq + (t * w.k).div_ceil(256) as u64 * 256;
        k::mxfp8_rows(s, x, t, w.k, ldx, ws.xq, scales)?;
        return k::gemm_mx8(s, ws.xq, scales, w.addr, w.scale, y, ldy, t, w.n, w.k);
    }
    if let Some(bf) = dequantized(s, ws, w, t)? {
        return linear_ld(s, ws.partial, x, ldx, &bf, y, ldy, t);
    }
    linear_ld(s, ws.partial, x, ldx, w, y, ldy, t)
}

/// Batches of at least this many rows multiply INT8-group weights as BF16: the weight is expanded once
/// into the workspace (memory-bound, a few percent of the GEMM) and the BF16 GEMM, which stages its
/// tiles with cp.async instead of converting them, runs about 25% faster. Results are identical.
pub const DEQUANT_MIN_ROWS: usize = 2048;

/// The BF16 workspace copy of `w` for a batch of `t` rows, when that path applies.
fn dequantized(s: &Stream, ws: &Workspace, w: &Linear, t: usize) -> Result<Option<Linear>> {
    if w.fmt != k::WeightFormat::Int8Group || t < DEQUANT_MIN_ROWS || w.n * w.k > ws.dq_elems {
        return Ok(None);
    }
    k::dequant_int8_groups(s, w.addr, w.scale, w.n, w.k, ws.dq)?;
    Ok(Some(Linear {
        fmt: k::WeightFormat::Bf16,
        addr: ws.dq,
        scale: 0,
        n: w.n,
        k: w.k,
    }))
}

/// Computes every member of `proj` for `t` rows of `x` into `out` ([t, proj.n], FP32).
fn project(s: &Stream, ws: &Workspace, x: u64, proj: &Proj, out: u64, t: usize) -> Result<()> {
    let runs = if proj.fused.is_empty() {
        &proj.parts
    } else {
        &proj.fused
    };
    for (w, col) in runs {
        linear_ws(s, ws, x, w.k, w, out + (*col * 4) as u64, proj.n, t)?;
    }
    Ok(())
}

/// Mixes the residual through a HyperConnection: writes the BF16 block input to `out` and, when the HC
/// injects, the injection weights to `ws.inj`.
/// `pending`: the previous block's output, still to be added to the residual with the injection
/// weights in `ws.inj` (fused with the norm).
fn hyper_connection(
    s: &Stream,
    ws: &Workspace,
    hc: &Hc,
    t: usize,
    pending: Option<u64>,
    moe: Option<(u64, usize)>,
    out: u64,
    mut prof: Option<&mut Profiler>,
) -> Result<()> {
    let inj = if hc.injects { ws.inj } else { 0 };
    {
        match (pending, moe) {
            (_, Some((sg, ld))) => op!(
                prof,
                "hc moe+combine+norm",
                s,
                k::hc_moe_combine_norm(
                    s,
                    ws.h,
                    ws.yd,
                    ws.pair_row,
                    ws.top_w,
                    sg,
                    ld,
                    ws.sh,
                    ws.inj,
                    ws.n,
                    t
                )
            ),
            (Some(y), None) => op!(
                prof,
                "hc combine+norm",
                s,
                k::hc_combine_norm(s, ws.h, y, ws.inj, ws.n, t)
            ),
            (None, None) => op!(prof, "hc norm", s, k::grouped_rmsnorm(s, ws.h, 0, ws.n, t)),
        }
        if t > k::gemv_max_m() && fake_set("hc") {
            k::fake_mxfp8(s, ws.n, t, dims().h, dims().h)?;
        }
        op!(
            prof,
            "hc down",
            s,
            project(s, ws, ws.n, &hc.down, ws.proj, t)
        );
        op!(
            prof,
            "hc act",
            s,
            k::hc_act(s, ws.proj, hc.down.n, ws.low_bf, inj, t)
        );
        if t > k::gemv_max_m() && fake_set("hc") {
            k::fake_mxfp8(s, ws.low_bf, t, hc.up.k, hc.up.k)?;
        }
        if t > 4 * k::gemv_max_m() && std::env::var_os("QUENCH6K_HC_UNFUSED").is_none() {
            let up = dequantized(s, ws, &hc.up, t)?.unwrap_or(hc.up);
            op!(
                prof,
                "hc up+mix",
                s,
                k::gemm_hc_up_mix(
                    s, ws.low_bf, up.fmt, up.addr, up.scale, ws.n, hc.norm, out, t, up.k
                )
            );
        } else {
            op!(prof, "hc up", s, linear(s, ws, ws.low_bf, &hc.up, ws.up, t));
            op!(
                prof,
                "hc mix",
                s,
                k::hc_mix(s, ws.up, ws.n, hc.norm, out, t)
            );
        }
    }
    Ok(())
}

/// Small-batch HyperConnection: one cooperative kernel. `pending` is the previous block's output and
/// injection weights, applied to the residual first; the new injection weights go to `inj_out`.
#[allow(clippy::too_many_arguments)]
fn hyper_connection_small(
    s: &Stream,
    ws: &Workspace,
    hc: &Hc,
    t: usize,
    pending: Option<(u64, u64)>,
    inj_out: u64,
    out: u64,
) -> Result<()> {
    let weight = |l: &Linear| (l.fmt, l.addr, l.scale);
    let down = weight(&hc.down.parts[0].0);
    let inject = hc.injects.then(|| weight(&hc.down.parts[1].0));
    let (y, inj_prev) = pending.unwrap_or((0, ws.inj));
    // Larger batches in slices of the kernel's 16 rows (rows are independent).
    let m = k::gemv_max_m();
    for r0 in (0..t).step_by(m) {
        let at = |base: u64, row_bytes: usize| {
            if base == 0 {
                0
            } else {
                base + (r0 * row_bytes) as u64
            }
        };
        k::hc_small(
            s,
            at(ws.h, dims().h * 4),
            m.min(t - r0),
            at(y, dims().d * 4),
            at(inj_prev, S * 4),
            down,
            inject,
            weight(&hc.up),
            hc.norm,
            ws.hc_scratch,
            ws.low_bf,
            ws.hc_r,
            at(inj_out, S * 4),
            at(out, dims().d * 2),
        )?;
    }
    Ok(())
}

/// PLE row indices of the token at position `p` given the full token history (SPEC §8.1).
/// Faults the PLE rows of `tokens[from..]` into the page cache from `threads` threads, in order (blocks
/// of 64 positions), until done or `stop` is set. Run alongside a prefill, it turns the host gather's
/// page faults (the table is larger than RAM) into parallel reads ahead of the GPU.
pub fn warm_ple(
    model: &Model,
    tokens: &[i32],
    from: usize,
    threads: usize,
    stop: &std::sync::atomic::AtomicBool,
) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let Some(ple) = model.layers[1].ple.as_ref() else {
        return;
    };
    const BLOCK: usize = 64;
    let next = AtomicUsize::new(from);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut sink = 0u8;
                loop {
                    let p0 = next.fetch_add(BLOCK, Ordering::Relaxed);
                    if p0 >= tokens.len() || stop.load(Ordering::Relaxed) {
                        break;
                    }
                    for p in p0..(p0 + BLOCK).min(tokens.len()) {
                        for r in ple_rows(tokens, p, &ple.multipliers, &ple.sizes, &ple.offsets) {
                            sink ^= model.ple_table.touch(r);
                        }
                    }
                }
                std::hint::black_box(sink);
            });
        }
    });
}

pub fn ple_rows(
    tokens: &[i32],
    p: usize,
    mult: &[i64; 3],
    sizes: &[i64; 16],
    offsets: &[i64; 16],
) -> [usize; 16] {
    let s0 = tokens[p] as i64;
    let s1 = if p >= 1 && tokens[p - 1] != EOS {
        tokens[p - 1]
    } else {
        EOS
    } as i64;
    let s2 = if p >= 2 && tokens[p - 1] != EOS && tokens[p - 2] != EOS {
        tokens[p - 2]
    } else {
        EOS
    } as i64;
    let bigram = s0.wrapping_mul(mult[0]) ^ s1.wrapping_mul(mult[1]);
    let trigram = bigram ^ s2.wrapping_mul(mult[2]);
    std::array::from_fn(|j| {
        let x = if j < 8 { bigram } else { trigram };
        (x.rem_euclid(sizes[j]) + offsets[j]) as usize
    })
}

/// Where to record activations: the token at absolute position `pos`, into `buf`
/// ([`CaptureLayout::bytes`] per layer, one per layer).
#[derive(Clone, Copy, Debug)]
pub struct CaptureTarget {
    pub pos: usize,
    pub buf: u64,
}

/// Per-layer record of an activation capture (byte offsets; D hidden size, E experts, K routed per token,
/// W expert width): the pre-mix lane state (F32 [4, D], before the attention-input HyperConnection), the
/// mixed block input (BF16 [D]), the attention or GDN block output (F32 [D]), the MoE output (F32 [D]),
/// the router logits (F32 [E]) and the routed experts (I32 [K]) with their weights (F32 [K]). Then, for
/// inspection: the injection weights of the block and MoE outputs (F32 [4] each) and, in single-token
/// steps only, each routed expert's output (F32 [K, D], before its routing weight) and activations
/// (BF16 [K, W]), and the shared expert's gate and up projections and gate logit (F32 [W], [W], [1]).
pub struct CaptureLayout;

impl CaptureLayout {
    pub fn premix() -> usize {
        0
    }
    pub fn mix() -> usize {
        Self::premix() + dims().h * 4
    }
    pub fn block() -> usize {
        Self::mix() + dims().d * 2
    }
    pub fn moe() -> usize {
        Self::block() + dims().d * 4
    }
    pub fn router() -> usize {
        Self::moe() + dims().d * 4
    }
    pub fn top_i() -> usize {
        Self::router() + dims().experts * 4
    }
    pub fn top_w() -> usize {
        Self::top_i() + dims().top_k * 4
    }
    pub fn inj_attn() -> usize {
        Self::top_w() + dims().top_k * 4
    }
    pub fn inj_mlp() -> usize {
        Self::inj_attn() + S * 4
    }
    pub fn yd() -> usize {
        Self::inj_mlp() + S * 4
    }
    pub fn act() -> usize {
        Self::yd() + dims().top_k * dims().d * 4
    }
    pub fn shared() -> usize {
        Self::act() + dims().top_k * dims().expert_width * 2
    }
    pub fn bytes() -> usize {
        Self::shared() + (2 * dims().expert_width + 1) * 4
    }
}

/// Byte offsets inside the step block: [start: i32 | pad][tokens: i32 x max][pos3: i32 x 3 x max][PLE rows: BF16 x D x max].
/// The main step block holds the layout of the step's own token count `t` (so a small step transfers
/// only what it uses); it is allocated for the workspace's largest step. MTP step blocks use the
/// largest layout.
struct StepLayout {
    tokens: usize,
    pos: usize,
    ple: usize,
    bytes: usize,
}

/// Rows up to which batched steps take the small-batch (decoding) kernels.
pub const BATCH_SMALL_ROWS: usize = 32;

/// The most sequences a batched step takes (the step block's header holds each one's start).
pub const MAX_SEGMENTS: usize = 8;

impl StepLayout {
    fn new(max_tokens: usize) -> Self {
        let tokens = 4 * MAX_SEGMENTS;
        let pos = tokens + 4 * max_tokens;
        let ple = (pos + 12 * max_tokens).div_ceil(16) * 16;
        Self {
            tokens,
            pos,
            ple,
            bytes: ple + 2 * dims().d * max_tokens,
        }
    }

    /// Bytes to transfer for a step of `t` tokens.
    fn used(&self, t: usize) -> usize {
        self.ple + 2 * dims().d * t
    }
}

/// Fills the pinned step block for `new_tokens` (appending them to `state`): start position, token
/// IDs, positions, and the PLE rows gathered from the host table. Returns the bytes to transfer.
pub fn prepare(
    model: &Model,
    state: &mut SequenceState,
    ws: &mut Workspace,
    new_tokens: &[i32],
) -> Result<usize> {
    prepare_tokens(state, ws, new_tokens)?;
    prepare_ple(model, state, ws, new_tokens.len())
}

/// First half of [`prepare`]: start position, token IDs and positions (appends to `state`).
pub fn prepare_tokens(
    state: &mut SequenceState,
    ws: &mut Workspace,
    new_tokens: &[i32],
) -> Result<()> {
    let t = new_tokens.len();
    let start = state.len();
    ensure!(
        t > 0 && t <= ws.max_tokens,
        "step of {t} tokens exceeds the workspace ({})",
        ws.max_tokens
    );
    ensure!(
        start + t <= state.capacity,
        "sequence would exceed its capacity of {}",
        state.capacity
    );
    state.tokens.extend_from_slice(new_tokens);
    let layout = StepLayout::new(t);
    let block = ws.step_host.as_mut_slice();
    block[0..4].copy_from_slice(&(start as i32).to_le_bytes());
    for (j, tok) in new_tokens.iter().enumerate() {
        block[layout.tokens + 4 * j..layout.tokens + 4 * j + 4].copy_from_slice(&tok.to_le_bytes());
        let pos = state.position(start + j);
        for a in 0..3 {
            let o = layout.pos + 12 * j + 4 * a;
            block[o..o + 4].copy_from_slice(&pos[a].to_le_bytes());
        }
    }
    Ok(())
}

/// Second half of [`prepare`]: gathers the PLE rows of the last `t` tokens of `state`. Returns the bytes
/// of step block to transfer.
pub fn prepare_ple(
    model: &Model,
    state: &SequenceState,
    ws: &mut Workspace,
    t: usize,
) -> Result<usize> {
    let layout = StepLayout::new(t);
    let region = &mut ws.step_host.as_mut_slice()[layout.ple..layout.ple + 2 * dims().d * t];
    gather_ple(model, state, t, 0, region);
    Ok(layout.used(t))
}

/// Writes the PLE rows (BF16 [n, 2560]) of tokens j0 .. j0 + n of the last `t` tokens of `state` into
/// `out`. Large ranges (prefill chunks) gather on several threads, each a contiguous range of tokens.
fn gather_ple(model: &Model, state: &SequenceState, t: usize, j0: usize, out: &mut [u8]) {
    let start = state.len() - t;
    let ple = model.layers[1].ple.as_ref().expect("layer 1 has PLE");
    let gather = |j0: usize, out: &mut [u8]| {
        let n = out.len() / (2 * dims().d);
        let row_ids: Vec<[usize; 16]> = (j0..j0 + n)
            .map(|j| {
                ple_rows(
                    &state.tokens,
                    start + j,
                    &ple.multipliers,
                    &ple.sizes,
                    &ple.offsets,
                )
            })
            .collect();
        for ids in &row_ids {
            for &r in ids {
                model.ple_table.prefetch(r);
            }
        }
        let mut rows = Vec::with_capacity(dims().d);
        for (j, ids) in row_ids.iter().enumerate() {
            rows.clear();
            for &r in ids {
                model.ple_table.gather(r, &mut rows);
            }
            let o = 2 * dims().d * j;
            for (d, v) in rows.iter().enumerate() {
                out[o + 2 * d..o + 2 * d + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
    };
    const THREADS: usize = 16;
    let n = out.len() / (2 * dims().d);
    if n >= 256 {
        let per = n.div_ceil(THREADS);
        std::thread::scope(|sc| {
            for (i, part) in out.chunks_mut(2 * dims().d * per).enumerate() {
                let gather = &gather;
                sc.spawn(move || gather(j0 + i * per, part));
            }
        });
    } else {
        gather(j0, out);
    }
}

/// As [`prepare_ple`], uploading the rows on the side stream as they are gathered, in pieces of
/// `PIECE` tokens (the upload of a piece, at the PCIe link's 3.6 GB/s, overlaps the gather of the
/// next). The caller makes the main stream wait for `ws.join` before reading the rows.
fn upload_ple(model: &Model, state: &SequenceState, ws: &mut Workspace, t: usize) -> Result<()> {
    const PIECE: usize = 1024;
    let layout = StepLayout::new(t);
    let host = ws.step_host.as_mut_slice();
    for j0 in (0..t).step_by(PIECE) {
        let n = PIECE.min(t - j0);
        let (o, len) = (layout.ple + 2 * dims().d * j0, 2 * dims().d * n);
        gather_ple(model, state, t, j0, &mut host[o..o + len]);
        unsafe {
            ws.side
                .copy_h2d(ws.step + o as u64, host.as_ptr().add(o), len)?
        };
    }
    ws.join.record(&ws.side)
}

/// Prepares a batched decode step: token `tokens[b]` for sequence `states[b]` (at most
/// [`MAX_SEGMENTS`] sequences).
/// Writes each sequence's start at word b of the step block, then tokens, positions and PLE rows per row.
pub fn prepare_batch(
    model: &Model,
    states: &mut [&mut SequenceState],
    ws: &mut Workspace,
    tokens: &[i32],
) -> Result<usize> {
    let b = states.len();
    ensure!(
        (1..=MAX_SEGMENTS).contains(&b) && tokens.len() == b && b <= ws.max_tokens,
        "batch of {b} sequences"
    );
    let layout = StepLayout::new(b);
    let ple = model.layers[1].ple.as_ref().expect("layer 1 has PLE");
    let mut rows = Vec::with_capacity(dims().d);
    for (j, (st, &tok)) in states.iter_mut().zip(tokens).enumerate() {
        let p = st.len();
        ensure!(
            p < st.capacity,
            "sequence would exceed its capacity of {}",
            st.capacity
        );
        st.tokens.push(tok);
        let block = ws.step_host.as_mut_slice();
        block[4 * j..4 * j + 4].copy_from_slice(&(p as i32).to_le_bytes());
        block[layout.tokens + 4 * j..layout.tokens + 4 * j + 4].copy_from_slice(&tok.to_le_bytes());
        let pos = st.position(p);
        for a in 0..3 {
            let o = layout.pos + 12 * j + 4 * a;
            block[o..o + 4].copy_from_slice(&pos[a].to_le_bytes());
        }
        let ids = ple_rows(&st.tokens, p, &ple.multipliers, &ple.sizes, &ple.offsets);
        rows.clear();
        for &r in &ids {
            model.ple_table.gather(r, &mut rows);
        }
        let o = layout.ple + 2 * dims().d * j;
        for (d, v) in rows.iter().enumerate() {
            block[o + 2 * d..o + 2 * d + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
    Ok(layout.used(b))
}

/// Runs a step prepared by [`prepare_batch`] on the device (capturable): one token per sequence, the
/// weight-bound operations batched over the rows, stateful ones per sequence. `ws.out` row b holds
/// sequence b's final mixer output.
pub fn forward_batch(
    model: &Model,
    states: &[&SequenceState],
    ws: &Workspace,
    s: &Stream,
    bytes: usize,
) -> Result<()> {
    let segs: Vec<Seg> = states
        .iter()
        .map(|&state| Seg {
            state,
            rows: 1,
            defer: None,
        })
        .collect();
    forward_segments(model, &segs, ws, s, bytes, Part::Whole)
}

/// One sequence's rows in a batched step: `rows` consecutive tokens of `state`. `defer`: None runs the
/// recurrent layers without speculative bookkeeping (plain batched decode); Some(d) as
/// [`forward_part`]'s `defer` (needs `state.spec`).
#[derive(Clone, Copy)]
pub struct Seg<'a> {
    pub state: &'a SequenceState,
    pub rows: usize,
    pub defer: Option<bool>,
}

/// Row offset of each segment, and the total.
fn seg_rows(segs: &[Seg]) -> (Vec<usize>, usize) {
    let mut r = Vec::with_capacity(segs.len());
    let mut t = 0;
    for g in segs {
        r.push(t);
        t += g.rows;
    }
    (r, t)
}

/// Runs a batched step over segments (at most [`MAX_SEGMENTS`] sequences, capturable): the step block holds each
/// segment's start at word b and its rows' tokens, positions and PLE rows in segment order (see
/// [`prepare_segments`]). Weight-bound operations run over all rows, stateful ones per segment.
/// `part` splits the step around PLE as in [`forward_part`].
pub fn forward_segments(
    model: &Model,
    segs: &[Seg],
    ws: &Workspace,
    s: &Stream,
    bytes: usize,
    part: Part,
) -> Result<()> {
    let (offsets, t) = seg_rows(segs);
    ensure!(
        (1..=MAX_SEGMENTS).contains(&segs.len()) && t <= ws.max_tokens,
        "batch of {} segments, {t} rows",
        segs.len()
    );
    let layout = StepLayout::new(t);
    match part {
        Part::Whole => unsafe { s.copy_h2d(ws.step, ws.step_host.as_ptr(), bytes)? },
        Part::BeforePle => unsafe { s.copy_h2d(ws.step, ws.step_host.as_ptr(), layout.ple)? },
        Part::FromPle => unsafe {
            s.copy_h2d(
                ws.step + layout.ple as u64,
                ws.step_host.as_ptr().add(layout.ple),
                bytes - layout.ple,
            )?
        },
        Part::Staged => {}
    }
    let from_ple = matches!(part, Part::FromPle | Part::Staged);
    if !from_ple {
        for (b, (g, &r)) in segs.iter().zip(&offsets).enumerate() {
            k::store_positions(
                s,
                ws.step + (layout.pos + 12 * r) as u64,
                g.state.pos3.addr(),
                ws.step + 4 * b as u64,
                g.rows,
            )?;
        }
        k::embed(s, ws.step + layout.tokens as u64, t, model.embed, ws.h)?;
    }
    let steer = model.steering.as_ref().map(|p| {
        (
            p.directions.addr(),
            p.ranks.addr(),
            p.masks.addr(),
            p.norm_preserve,
            0,
        )
    });
    let ctx = LayerCtx {
        ws,
        s,
        t,
        small: t <= BATCH_SMALL_ROWS,
        start: ws.step,
        pos3: 0,
        capacity: segs[0].state.capacity,
        ple_rows: ws.step + layout.ple as u64,
        ple_state: 0,
        spec: None,
        steer,
        adapter: model.adapter.as_ref().map(|a| (a, 0)),
        batch: Some(segs),
        capture: None,
        edits: None,
        record: None,
        taps: ws.taps,
    };
    let mut carry = Carry::new(ws, from_ple);
    let layers = match part {
        Part::Whole => 0..model.layers.len(),
        Part::BeforePle => 0..1,
        Part::FromPle | Part::Staged => 1..model.layers.len(),
    };
    for i in layers {
        layer_forward(
            i,
            &model.layers[i],
            None,
            None,
            None,
            &ctx,
            &mut carry,
            None,
        )?;
    }
    if part == Part::BeforePle {
        carry.materialize(s, ws, t)?;
        return Ok(());
    }
    final_mixer(&model.final_hc, &ctx, &mut carry, None)
}

/// First half of [`prepare_segments`]: segment b's start at word b, then its tokens and positions
/// (appended to each state).
pub fn prepare_segments_tokens(
    states: &mut [&mut SequenceState],
    ws: &mut Workspace,
    tokens: &[&[i32]],
) -> Result<()> {
    let t: usize = tokens.iter().map(|x| x.len()).sum();
    ensure!(
        (1..=MAX_SEGMENTS).contains(&states.len())
            && tokens.len() == states.len()
            && t <= ws.max_tokens,
        "batch of {} segments, {t} rows",
        states.len()
    );
    let layout = StepLayout::new(t);
    let block = ws.step_host.as_mut_slice();
    let mut r = 0;
    for (b, (st, toks)) in states.iter_mut().zip(tokens).enumerate() {
        let p = st.len();
        ensure!(
            !toks.is_empty() && p + toks.len() <= st.capacity,
            "sequence would exceed its capacity of {}",
            st.capacity
        );
        st.tokens.extend_from_slice(toks);
        block[4 * b..4 * b + 4].copy_from_slice(&(p as i32).to_le_bytes());
        for (j, tok) in toks.iter().enumerate() {
            block[layout.tokens + 4 * (r + j)..layout.tokens + 4 * (r + j) + 4]
                .copy_from_slice(&tok.to_le_bytes());
            let pos = st.position(p + j);
            for a in 0..3 {
                let o = layout.pos + 12 * (r + j) + 4 * a;
                block[o..o + 4].copy_from_slice(&pos[a].to_le_bytes());
            }
        }
        r += toks.len();
    }
    Ok(())
}

/// Second half of [`prepare_segments`]: the PLE rows of each segment's last `rows[b]` tokens. Returns
/// the bytes of step block to transfer.
pub fn prepare_segments_ple(
    model: &Model,
    states: &[&SequenceState],
    ws: &mut Workspace,
    rows: &[usize],
) -> Result<usize> {
    let t: usize = rows.iter().sum();
    let layout = StepLayout::new(t);
    let mut r = 0;
    for (st, &n) in states.iter().zip(rows) {
        let o = layout.ple + 2 * dims().d * r;
        gather_ple(
            model,
            st,
            n,
            0,
            &mut ws.step_host.as_mut_slice()[o..o + 2 * dims().d * n],
        );
        r += n;
    }
    Ok(layout.used(t))
}

/// Bytes of step block for a batched step of `t` rows.
pub fn segments_bytes(t: usize) -> usize {
    StepLayout::new(t).used(t)
}

/// Commits a speculative sequence's deferred recurrent state (the accepted tokens of its last round,
/// recorded but not yet applied) so that it can continue with plain steps.
pub fn flush_spec(
    model: &Model,
    state: &mut SequenceState,
    ws: &Workspace,
    s: &Stream,
) -> Result<()> {
    let Some(sp) = state.spec.as_ref() else {
        return Ok(());
    };
    for (i, layer) in model.layers.iter().enumerate() {
        if let (Block::Gdn(g), Some(st), Some(rec)) =
            (&layer.block, state.gdn[i].as_ref(), sp.gdn_rec[i].as_ref())
        {
            let flush = k::Deferral {
                rec: rec.addr(),
                ctl: sp.ctl.addr(),
                defer: false,
            };
            k::gdn_fused_small(
                s,
                ws.proj,
                g.proj.n,
                0,
                g.conv,
                st.conv.addr(),
                st.recurrent.addr(),
                g.a_log,
                g.dt_bias,
                g.norm,
                g.proj.col(1),
                g.proj.col(2),
                g.proj.col(3),
                ws.o_bf,
                Some(flush),
            )?;
        }
        if let Some(ple) = &layer.ple {
            let flush = k::Deferral {
                rec: sp.ple_rec.addr(),
                ctl: sp.ctl.addr(),
                defer: false,
            };
            k::ple_conv(
                s,
                ws.gv,
                ws.xn,
                ple.conv,
                state.ple_conv.addr(),
                ws.h,
                0,
                Some(flush),
            )?;
        }
    }
    // Nothing left to replay.
    s.memset(sp.ctl.addr(), 0, 4)?;
    s.synchronize()?;
    if let Some(sp) = state.spec.as_mut() {
        sp.replay = 0;
    }
    Ok(())
}

/// A captured batched decode step for fixed sequences (their buffers are baked in): the step block
/// is prepared on the host with [`prepare_batch`], then one graph runs the forward pass and the
/// greedy argmax of every row into `out` (i32 per sequence).
pub struct BatchGraph {
    graph: quench6k_cuda::Graph,
    bytes: usize,
    rows: usize,
}

impl BatchGraph {
    pub fn capture(
        model: &Model,
        states: &[&SequenceState],
        ws: &Workspace,
        hw: &HeadWorkspace,
        s: &Stream,
        out: u64,
    ) -> Result<Self> {
        let bytes = StepLayout::new(states.len()).used(states.len());
        let graph = quench6k_cuda::Graph::capture(s, |s| {
            forward_batch(model, states, ws, s, bytes)?;
            head_argmax_into(model, hw, s, ws.out, states.len(), out)
        })?;
        Ok(Self {
            graph,
            bytes,
            rows: states.len(),
        })
    }

    /// One step: `tokens[b]` for `states[b]` (the captured sequences, in order); the next greedy tokens
    /// are in `out` after the stream synchronizes.
    pub fn step(
        &self,
        model: &Model,
        states: &mut [&mut SequenceState],
        ws: &mut Workspace,
        s: &Stream,
        tokens: &[i32],
    ) -> Result<()> {
        ensure!(
            states.len() == self.rows,
            "graph captured for {} sequences",
            self.rows
        );
        let bytes = prepare_batch(model, states, ws, tokens)?;
        ensure!(bytes == self.bytes, "step layout changed");
        self.graph.launch(s)
    }
}

/// Runs the step prepared by [`prepare`] (`t` tokens, `bytes` of step block) entirely on the device:
/// no host synchronization, so it can be captured into a CUDA graph. Afterwards `ws.out` holds the final
/// mixer output, BF16 [T, D].
pub fn forward_device(
    model: &Model,
    state: &SequenceState,
    ws: &Workspace,
    s: &Stream,
    t: usize,
    bytes: usize,
    prof: Option<&mut Profiler>,
) -> Result<()> {
    forward_part(model, state, ws, s, t, bytes, Part::Whole, false, prof)
}

/// A slice of a step: the whole step, or the part before PLE (the step header, embedding and layer 0,
/// which need only token IDs) and the rest (PLE rows, layers 1..48, final mixer).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Whole,
    BeforePle,
    FromPle,
    /// As FromPle, with the PLE rows already uploaded (see [`forward`]).
    Staged,
}

#[allow(clippy::too_many_arguments)]
/// With `defer` (speculative verification, needs `state.spec`), the recurrent layers record this step's
/// tokens instead of committing them; see [`Spec`].
pub fn forward_part(
    model: &Model,
    state: &SequenceState,
    ws: &Workspace,
    s: &Stream,
    t: usize,
    bytes: usize,
    part: Part,
    defer: bool,
    mut prof: Option<&mut Profiler>,
) -> Result<()> {
    let layout = StepLayout::new(t);
    match part {
        Part::Whole => unsafe { s.copy_h2d(ws.step, ws.step_host.as_ptr(), bytes)? },
        Part::BeforePle => unsafe { s.copy_h2d(ws.step, ws.step_host.as_ptr(), layout.ple)? },
        Part::FromPle => unsafe {
            s.copy_h2d(
                ws.step + layout.ple as u64,
                ws.step_host.as_ptr().add(layout.ple),
                bytes - layout.ple,
            )?
        },
        Part::Staged => {}
    }
    let from_ple = matches!(part, Part::FromPle | Part::Staged);
    let spec = state
        .spec
        .as_ref()
        .map(|sp| (sp.ctl.addr(), sp.ple_rec.addr(), defer));
    let steer = model.steering.as_ref().map(|p| {
        (
            p.directions.addr(),
            p.ranks.addr(),
            p.masks.addr(),
            p.norm_preserve,
            state.steer_strength.addr(),
        )
    });
    let first = state.len() - t;
    let capture = ws
        .capture
        .filter(|c| c.pos >= first && c.pos < first + t)
        .map(|c| (c.buf, c.pos - first));
    let ctx = LayerCtx {
        ws,
        s,
        t,
        small: t <= k::gemv_max_m(),
        start: ws.step,
        pos3: state.pos3.addr(),
        capacity: state.capacity,
        ple_rows: ws.step + layout.ple as u64,
        ple_state: state.ple_conv.addr(),
        spec,
        steer,
        adapter: model
            .adapter
            .as_ref()
            .map(|a| (a, state.adapter_scale.addr())),
        batch: None,
        capture,
        edits: ws.edits.as_deref(),
        record: ws.record.as_ref().map(|(r, base)| (&**r, base + first)),
        taps: ws.taps,
    };
    if !from_ple {
        op!(
            prof,
            "store_positions",
            s,
            k::store_positions(s, ws.step + layout.pos as u64, ctx.pos3, ctx.start, t)
        );
        op!(
            prof,
            "embed",
            s,
            k::embed(s, ws.step + layout.tokens as u64, t, model.embed, ws.h)
        );
        for sp in &state.mm {
            let (a, b) = (sp.start.max(first), (sp.start + sp.len()).min(first + t));
            if a < b {
                let emb = sp
                    .emb
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("image span at {} was not encoded", sp.start))?;
                k::embed_rows(
                    s,
                    emb.addr() + ((sp.row + a - sp.start) * dims().d * 4) as u64,
                    b - a,
                    ws.h + ((a - first) * dims().h * 4) as u64,
                )?;
            }
        }
    }
    // After layer 0 the deferred update is the MoE output in ws.y with weights in ws.inj.
    let mut carry = Carry::new(ws, from_ple);
    let layers = match part {
        Part::Whole => 0..model.layers.len(),
        Part::BeforePle => 0..1,
        Part::FromPle | Part::Staged => 1..model.layers.len(),
    };
    // Small batches (decode, verify rounds): optionally prefetch the next layer's static weights into L2
    // on a side stream while this layer runs (kbench variant l2.prefetch = MiB per layer, 0: off).
    let prefetch_mib = if t <= k::gemv_max_m() {
        quench6k_cuda::variants::get("l2.prefetch", 0)
    } else {
        0
    };
    let mut forked = false;
    for i in layers {
        if prefetch_mib > 0 && i + 1 < model.layers.len() && i + 1 < ws.prefetch.len() {
            let (list, prefix) = &ws.prefetch[i + 1];
            let n = prefix
                .iter()
                .take_while(|&&b| b <= (prefetch_mib as u64) << 20)
                .count();
            if n > 0 {
                ws.fork.record(s)?;
                ws.side.wait(&ws.fork)?;
                k::l2_prefetch(&ws.side, *list, n)?;
                forked = true;
            }
        }
        let rec = state
            .spec
            .as_ref()
            .and_then(|sp| sp.gdn_rec[i].as_ref().map(|b| b.addr()));
        layer_forward(
            i,
            &model.layers[i],
            state.gdn[i].as_ref(),
            rec,
            state.qsa[i].as_ref(),
            &ctx,
            &mut carry,
            prof.as_deref_mut(),
        )?;
    }
    if forked {
        ws.join.record(&ws.side)?;
        s.wait(&ws.join)?;
    }
    if part == Part::BeforePle {
        // The second part starts from ws.y.
        carry.materialize(s, ws, t)?;
        return Ok(());
    }
    final_mixer(&model.final_hc, &ctx, &mut carry, prof)
}

/// Device byte ranges of a layer's static weights (projections and their scales), in the order the
/// layer reads them; the routed experts depend on the token and are left out.
fn layer_weight_ranges(layer: &crate::model::Layer) -> Vec<(u64, u64)> {
    fn linear(v: &mut Vec<(u64, u64)>, l: &Linear) {
        let n = (l.n * l.k) as u64;
        match l.fmt {
            k::WeightFormat::Bf16 => v.push((l.addr, 2 * n)),
            k::WeightFormat::Int8Group => {
                v.extend([(l.addr, n), (l.scale, n / k::int8_group() as u64 * 4)])
            }
            k::WeightFormat::Mxfp8 => v.extend([(l.addr, n), (l.scale, n / 32)]),
            k::WeightFormat::Fp8Block => v.extend([
                (l.addr, n),
                (l.scale, (l.n.div_ceil(128) * (l.k / 128) * 4) as u64),
            ]),
        }
    }
    fn proj(v: &mut Vec<(u64, u64)>, p: &Proj) {
        let runs = if p.fused.is_empty() { &p.parts } else { &p.fused };
        runs.iter().for_each(|(l, _)| linear(v, l));
    }
    let mut v = Vec::new();
    proj(&mut v, &layer.attn_hc.down);
    linear(&mut v, &layer.attn_hc.up);
    match &layer.block {
        Block::Qsa(q) => {
            proj(&mut v, &q.proj);
            linear(&mut v, &q.o);
        }
        Block::Gdn(g) => {
            proj(&mut v, &g.proj);
            linear(&mut v, &g.out);
        }
    }
    proj(&mut v, &layer.mlp_hc.down);
    linear(&mut v, &layer.mlp_hc.up);
    proj(&mut v, &layer.moe.proj);
    linear(&mut v, &layer.moe.shared_down);
    v
}

/// What one step's layers share.
struct LayerCtx<'a> {
    ws: &'a Workspace,
    s: &'a Stream,
    t: usize,
    /// The step takes the small-batch kernels (HyperConnection and MoE in slices of at most 16 rows),
    /// whose arithmetic per row is that of decoding.
    small: bool,
    /// Device i32: position of the step's first token.
    start: u64,
    pos3: u64,
    capacity: usize,
    /// Gathered PLE rows (BF16 [t, 2560]) and the PLE conv state, for the layer that has PLE.
    ple_rows: u64,
    ple_state: u64,
    /// Speculative bookkeeping: control word, PLE records, and whether this step defers its commit.
    spec: Option<(u64, u64, bool)>,
    /// Steering: (directions, ranks, masks, norm_preserve, strength) when the model has a pack.
    steer: Option<(u64, u64, u64, bool, u64)>,
    /// The sequence's adapter scale (device f32) when the model has an adapter; batched steps read
    /// each segment's own.
    adapter: Option<(&'a crate::adapter::Adapter, u64)>,
    /// Batched decode: row b is the next token of sequence b (with its start position at
    /// `start + 4 b`); stateful operations run per sequence.
    batch: Option<&'a [Seg<'a>]>,
    /// Activation capture: (record buffer, row of this step).
    capture: Option<(u64, usize)>,
    edits: Option<&'a crate::edits::Edits>,
    /// Atlas recorder and the corpus token of the step's first row.
    record: Option<(&'a crate::atlas::Recorder, usize)>,
    /// DFlash feature capture.
    taps: Option<crate::dflash::Taps>,
}

/// Residual bookkeeping carried from layer to layer. Small batches defer each block's residual update to
/// the next HyperConnection kernel; `inj` and `inj_next` alternate so that kernel reads the previous
/// injection weights while writing its own.
struct Carry {
    pending: Option<u64>,
    /// The pending update is the MoE output still to be combined (BF16 expert outputs in ws.yd; the
    /// shared-expert gate column and its row stride): the next HyperConnection combines it with its
    /// norm, other readers materialize it into ws.y first.
    moe: Option<(u64, usize)>,
    inj: u64,
    inj_next: u64,
}

impl Carry {
    fn new(ws: &Workspace, after_layer0: bool) -> Self {
        Self {
            pending: if after_layer0 { Some(ws.y) } else { None },
            moe: None,
            inj: ws.inj,
            inj_next: ws.inj2,
        }
    }

    /// Turns a pending MoE combine into ws.y.
    fn materialize(&mut self, s: &Stream, ws: &Workspace, t: usize) -> Result<()> {
        if let Some((sg, ld)) = self.moe.take() {
            k::moe_combine_bf16(s, ws.yd, ws.pair_row, ws.top_w, sg, ld, ws.sh, ws.y, t)?;
            self.pending = Some(ws.y);
        }
        Ok(())
    }
}

/// The model's rank-1 adapter on layer `index`'s output projection (input `x` BF16 with row stride
/// `ldx`, output `ws.y`), with the sequence's scale (each segment's own in a batched step).
fn adapt(
    ctx: &LayerCtx,
    index: usize,
    x: u64,
    ldx: usize,
    t: usize,
    mut prof: Option<&mut Profiler>,
) -> Result<()> {
    let Some((adapter, scale)) = ctx.adapter else {
        return Ok(());
    };
    if adapter.projections.get(index).is_some_and(Option::is_some) {
        return adapt_output(ctx, index, t, prof);
    }
    let Some((a, b)) = adapter.layers.get(index).and_then(Option::as_ref) else {
        return Ok(());
    };
    let (s, ws) = (ctx.s, ctx.ws);
    match ctx.batch {
        None => op!(
            prof,
            "adapter",
            s,
            k::adapter_rank1(
                s,
                x,
                ldx,
                crate::adapter::K,
                t,
                ws.y,
                a.addr(),
                b.addr(),
                scale
            )
        ),
        Some(segs) => {
            let mut r = 0;
            for g in segs {
                op!(
                    prof,
                    "adapter",
                    s,
                    k::adapter_rank1(
                        s,
                        x + (r * ldx * 2) as u64,
                        ldx,
                        crate::adapter::K,
                        g.rows,
                        ws.y + (r * dims().d * 4) as u64,
                        a.addr(),
                        b.addr(),
                        g.state.adapter_scale.addr()
                    )
                );
                r += g.rows;
            }
        }
    }
    Ok(())
}

/// The model's projection adapter on layer `index`'s block output in `ws.y` (`y += s U (V^T y)`), with the
/// sequence's scale (each segment's own in a batched step).
fn adapt_output(ctx: &LayerCtx, index: usize, t: usize, mut prof: Option<&mut Profiler>) -> Result<()> {
    let Some((adapter, scale)) = ctx.adapter else {
        return Ok(());
    };
    let Some((u, v, r)) = adapter.projections.get(index).and_then(Option::as_ref) else {
        return Ok(());
    };
    let (s, ws) = (ctx.s, ctx.ws);
    // One launch for every row; a batched step gives each segment its sequence's scale.
    let segs: Vec<(usize, u64)> = match ctx.batch {
        None => vec![(t, scale)],
        Some(segs) => segs.iter().map(|g| (g.rows, g.state.adapter_scale.addr())).collect(),
    };
    op!(
        prof,
        "adapter",
        s,
        k::adapter_project(s, ws.y, u.addr(), v.addr(), *r, &segs)
    );
    Ok(())
}

fn final_mixer(
    hc: &Hc,
    ctx: &LayerCtx,
    carry: &mut Carry,
    mut prof: Option<&mut Profiler>,
) -> Result<()> {
    let (ws, s, t) = (ctx.ws, ctx.s, ctx.t);
    if ctx.small {
        op!(
            prof,
            "hc_small",
            s,
            hyper_connection_small(
                s,
                ws,
                hc,
                t,
                carry.pending.take().map(|y| (y, carry.inj)),
                carry.inj_next,
                ws.out
            )
        );
        Ok(())
    } else {
        hyper_connection(
            s,
            ws,
            hc,
            t,
            carry.pending.take(),
            carry.moe.take(),
            ws.out,
            prof,
        )
    }
}

/// The final mixer's gate pre-activations (F32 [4, 2560]) for the residual in row 0 of `ws.h` (after a
/// step): the mixer output is the mean over streams of sigmoid(u) x (1 + norm) times the stream's RMS
/// factor. Recomputed with the batch kernels (the decoding kernel keeps them on chip).
pub fn final_gates(model: &Model, ws: &Workspace, s: &Stream) -> Result<Vec<f32>> {
    let hc = &model.final_hc;
    k::grouped_rmsnorm(s, ws.h, 0, ws.n, 1)?;
    project(s, ws, ws.n, &hc.down, ws.proj, 1)?;
    k::hc_act(s, ws.proj, hc.down.n, ws.low_bf, 0, 1)?;
    linear(s, ws, ws.low_bf, &hc.up, ws.up, 1)?;
    s.download(ws.up, dims().h)
}

/// One decoder layer (SPEC §3) over the step's tokens, with the layer's own GDN or QSA state.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn layer_forward(
    index: usize,
    layer: &crate::model::Layer,
    gdn: Option<&GdnState>,
    gdn_rec: Option<u64>,
    qsa: Option<&QsaCache>,
    ctx: &LayerCtx,
    carry: &mut Carry,
    mut prof: Option<&mut Profiler>,
) -> Result<()> {
    let (ws, s, t, start, pos3) = (ctx.ws, ctx.s, ctx.t, ctx.start, ctx.pos3);
    let small = ctx.small;
    // DFlash features: the completed output of a tapped layer is this layer's residual input.
    if let Some(tp) = ctx.taps.filter(|tp| tp.rows > 0)
        && let Some(j) = crate::dflash::TAPS.iter().position(|&l| l + 1 == index)
    {
        carry.materialize(s, ws, t)?;
        if let Some(y) = carry.pending.take() {
            op!(
                prof,
                "hc_combine",
                s,
                k::hc_combine(s, ws.h, y, carry.inj, t)
            );
        }
        op!(
            prof,
            "dflash_tap",
            s,
            k::dflash_tap(s, ws.h + (tp.first * dims().h * 4) as u64, tp.rows, tp.buf, j)
        );
    }
    if let Some(ple) = &layer.ple {
        carry.materialize(s, ws, t)?;
        if let Some(y) = carry.pending.take() {
            op!(
                prof,
                "hc_combine",
                s,
                k::hc_combine(s, ws.h, y, carry.inj, t)
            );
        }
        op!(
            prof,
            "ple.key",
            s,
            linear(s, ws, ctx.ple_rows, &ple.key, ws.kp, t)
        );
        op!(
            prof,
            "ple.value",
            s,
            linear(s, ws, ctx.ple_rows, &ple.value, ws.pv, t)
        );
        op!(
            prof,
            "ple_gate",
            s,
            k::ple_gate(
                s,
                ws.kp,
                ws.h,
                ws.pv,
                ple.norm_key,
                ple.norm_query,
                ple.norm_conv,
                ws.gv,
                ws.xn,
                t
            )
        );
        let spec = ctx
            .spec
            .map(|(ctl, rec, defer)| k::Deferral { rec, ctl, defer });
        match ctx.batch {
            None => op!(
                prof,
                "ple_conv",
                s,
                k::ple_conv(s, ws.gv, ws.xn, ple.conv, ctx.ple_state, ws.h, t, spec)
            ),
            Some(segs) => {
                let mut r = 0;
                for g in segs {
                    let row = (r * dims().h * 4) as u64;
                    let spec = g.defer.map(|defer| {
                        let sp = g
                            .state
                            .spec
                            .as_ref()
                            .expect("deferred segment without speculative state");
                        k::Deferral {
                            rec: sp.ple_rec.addr(),
                            ctl: sp.ctl.addr(),
                            defer,
                        }
                    });
                    op!(
                        prof,
                        "ple_conv",
                        s,
                        k::ple_conv(
                            s,
                            ws.gv + row,
                            ws.xn + row,
                            ple.conv,
                            g.state.ple_conv.addr(),
                            ws.h + row,
                            g.rows,
                            spec
                        )
                    );
                    r += g.rows;
                }
            }
        }
    }

    // Steering at the attention-input pre-mix point: the pending block output is committed first
    // (the same FMA the HC kernels would apply), so a zero strength leaves every value unchanged.
    if let Some((dirs, ranks, masks, norm_preserve, strength)) =
        ctx.steer.filter(|_| index < dims().layers)
    {
        carry.materialize(s, ws, t)?;
        if let Some(y) = carry.pending.take() {
            op!(
                prof,
                "hc_combine",
                s,
                k::hc_combine(s, ws.h, y, carry.inj, t)
            );
        }
        match ctx.batch {
            None => op!(
                prof,
                "steer",
                s,
                k::steer(
                    s,
                    ws.h,
                    t,
                    dirs,
                    ranks,
                    masks,
                    norm_preserve,
                    strength,
                    index
                )
            ),
            Some(segs) => {
                let mut r = 0;
                for g in segs {
                    op!(
                        prof,
                        "steer",
                        s,
                        k::steer(
                            s,
                            ws.h + (r * dims().h * 4) as u64,
                            g.rows,
                            dirs,
                            ranks,
                            masks,
                            norm_preserve,
                            g.state.steer_strength.addr(),
                            index
                        )
                    );
                    r += g.rows;
                }
            }
        }
    }
    let rec = ctx
        .capture
        .filter(|_| index < dims().layers)
        .map(|(buf, row)| (buf + (index * CaptureLayout::bytes()) as u64, row));
    if let Some((buf, row)) = rec {
        carry.materialize(s, ws, t)?;
        if let Some(y) = carry.pending.take() {
            op!(
                prof,
                "hc_combine",
                s,
                k::hc_combine(s, ws.h, y, carry.inj, t)
            );
        }
        s.copy_d2d(
            buf + CaptureLayout::premix() as u64,
            ws.h + (row * dims().h * 4) as u64,
            dims().h * 4,
        )?;
    }
    if small {
        op!(
            prof,
            "hc_small",
            s,
            hyper_connection_small(
                s,
                ws,
                &layer.attn_hc,
                t,
                carry.pending.map(|y| (y, carry.inj)),
                carry.inj_next,
                ws.m
            )
        );
        std::mem::swap(&mut carry.inj, &mut carry.inj_next);
    } else {
        hyper_connection(
            s,
            ws,
            &layer.attn_hc,
            t,
            carry.pending.take(),
            carry.moe.take(),
            ws.m,
            prof.as_deref_mut(),
        )?;
    }
    if let Some((buf, row)) = rec {
        s.copy_d2d(
            buf + CaptureLayout::mix() as u64,
            ws.m + (row * dims().d * 2) as u64,
            dims().d * 2,
        )?;
        s.copy_d2d(
            buf + CaptureLayout::inj_attn() as u64,
            carry.inj + (row * S * 4) as u64,
            S * 4,
        )?;
    }
    match &layer.block {
        Block::Gdn(g) => {
            let st = || gdn.expect("GDN layer state");
            let (ld, x) = (g.proj.n, ws.proj);
            let col = |j: usize| x + (g.proj.col(j) * 4) as u64;
            if t > k::gemv_max_m() && fake_set("gdn") {
                k::fake_mxfp8(s, ws.m, t, dims().d, dims().d)?;
            }
            op!(prof, "gdn proj", s, project(s, ws, ws.m, &g.proj, x, t));
            let spec = match (ctx.spec, gdn_rec) {
                (Some((ctl, _, defer)), Some(rec)) => Some(k::Deferral { rec, ctl, defer }),
                _ => None,
            };
            if let Some(segs) = ctx.batch {
                let mut r = 0;
                for sgm in segs {
                    let sg = sgm.state.gdn[index].as_ref().expect("GDN layer state");
                    let (xr, yr) = (x + (r * ld * 4) as u64, ws.o_bf + (r * dims().gdn_z() * 2) as u64);
                    let spec = sgm.defer.map(|defer| {
                        let sp = sgm
                            .state
                            .spec
                            .as_ref()
                            .expect("deferred segment without speculative state");
                        k::Deferral {
                            rec: sp.gdn_rec[index]
                                .as_ref()
                                .expect("GDN record buffer")
                                .addr(),
                            ctl: sp.ctl.addr(),
                            defer,
                        }
                    });
                    op!(
                        prof,
                        "gdn_fused_small",
                        s,
                        k::gdn_fused_small(
                            s,
                            xr,
                            ld,
                            sgm.rows,
                            g.conv,
                            sg.conv.addr(),
                            sg.recurrent.addr(),
                            g.a_log,
                            g.dt_bias,
                            g.norm,
                            g.proj.col(1),
                            g.proj.col(2),
                            g.proj.col(3),
                            yr,
                            spec
                        )
                    );
                    r += sgm.rows;
                }
            } else if t <= k::gemv_max_m() {
                op!(
                    prof,
                    "gdn_fused_small",
                    s,
                    k::gdn_fused_small(
                        s,
                        x,
                        ld,
                        t,
                        g.conv,
                        st().conv.addr(),
                        st().recurrent.addr(),
                        g.a_log,
                        g.dt_bias,
                        g.norm,
                        g.proj.col(1),
                        g.proj.col(2),
                        g.proj.col(3),
                        ws.o_bf,
                        spec
                    )
                );
            } else {
                // The chunked prefill kernels work on committed state: replay any pending records first.
                if let Some(sp) = spec {
                    op!(
                        prof,
                        "gdn_flush",
                        s,
                        k::gdn_fused_small(
                            s,
                            x,
                            ld,
                            0,
                            g.conv,
                            st().conv.addr(),
                            st().recurrent.addr(),
                            g.a_log,
                            g.dt_bias,
                            g.norm,
                            g.proj.col(1),
                            g.proj.col(2),
                            g.proj.col(3),
                            ws.o_bf,
                            Some(k::Deferral { defer: false, ..sp })
                        )
                    );
                }
                op!(
                    prof,
                    "gdn_conv_prep",
                    s,
                    k::gdn_conv_prep(
                        s,
                        col(0),
                        ld,
                        ws.conv,
                        st().conv.addr(),
                        g.conv,
                        col(2),
                        col(3),
                        ld,
                        g.a_log,
                        g.dt_bias,
                        ws.beta,
                        ws.g,
                        t
                    )
                );
                if t >= 64 && gdn_tc() {
                    op!(
                        prof,
                        "gdn_chunked_tc",
                        s,
                        k::gdn_chunked_tc(
                            s,
                            ws.conv,
                            ws.beta,
                            ws.g,
                            st().recurrent.addr(),
                            ws.o,
                            t,
                            ws.gdn_chunks
                        )
                    );
                } else {
                    op!(
                        prof,
                        "gdn_recurrent",
                        s,
                        k::gdn_recurrent(
                            s,
                            ws.conv,
                            ws.beta,
                            ws.g,
                            st().recurrent.addr(),
                            ws.o,
                            t,
                            ws.gdn_chunks
                        )
                    );
                }
                op!(
                    prof,
                    "gdn_gated_norm",
                    s,
                    k::gdn_gated_norm(s, ws.o, col(1), ld, g.norm, ws.o_bf, t)
                );
            }
            op!(prof, "gdn out", s, linear(s, ws, ws.o_bf, &g.out, ws.y, t));
            adapt(ctx, index, ws.o_bf, dims().gdn_z(), t, prof.as_deref_mut())?;
        }
        Block::Qsa(q) => {
            let (ld, x) = (q.proj.n, ws.proj);
            let col = |j: usize| x + (q.proj.col(j) * 4) as u64;
            op!(prof, "qsa proj", s, project(s, ws, ws.m, &q.proj, x, t));
            if let Some(segs) = ctx.batch {
                let mut r = 0;
                for (b, g) in segs.iter().enumerate() {
                    let (sq, n) = (g.state, g.rows);
                    let c = sq.qsa[index].as_ref().expect("QSA layer cache");
                    let (row, start_b, pos3_b) =
                        ((r * ld * 4) as u64, start + 4 * b as u64, sq.pos3.addr());
                    let colr = |j: usize| col(j) + row;
                    let (qr, iqr) = (
                        ws.q + (r * dims().qsa_heads * QSA_DIM * 4) as u64,
                        ws.iq + (r * 4 * INDEX_DIM * 4) as u64,
                    );
                    let (scores, sel) = (
                        ws.scores + (r * ws.score_cols * 4) as u64,
                        ws.sel + (r * TOP_GROUPS * 4) as u64,
                    );
                    let att = ws.att + (r * dims().qsa_heads * QSA_DIM * 2) as u64;
                    op!(
                        prof,
                        "qsa_qkv_prep",
                        s,
                        k::qsa_qkv_prep(
                            s,
                            colr(0),
                            colr(1),
                            ld,
                            q.q_norm,
                            q.k_norm,
                            qr,
                            c.k.addr(),
                            c.v.addr(),
                            pos3_b,
                            start_b,
                            n,
                            c.fp8
                        )
                    );
                    op!(
                        prof,
                        "qsa_index_prep",
                        s,
                        k::qsa_index_prep(
                            s,
                            colr(3),
                            ld,
                            q.index_q_norm,
                            iqr,
                            c.raw.addr(),
                            pos3_b,
                            start_b,
                            n
                        )
                    );
                    op!(
                        prof,
                        "qsa_pool",
                        s,
                        k::qsa_pool(
                            s,
                            c.raw.addr(),
                            q.index_k_norm,
                            c.pooled.addr(),
                            pos3_b,
                            start_b,
                            n
                        )
                    );
                    if sq.capacity / 4 > TOP_GROUPS {
                        op!(
                            prof,
                            "qsa_index_scores",
                            s,
                            k::qsa_index_scores(
                                s,
                                iqr,
                                c.pooled.addr(),
                                scores,
                                ws.score_cols,
                                start_b,
                                n
                            )
                        );
                        op!(
                            prof,
                            "qsa_select",
                            s,
                            k::qsa_select(s, scores, n, ws.score_cols, start_b, sel)
                        );
                    }
                    op!(
                        prof,
                        "qsa_attention_split",
                        s,
                        k::qsa_attention_split(
                            s,
                            qr,
                            colr(0),
                            ld,
                            c.k.addr(),
                            c.v.addr(),
                            sel,
                            start_b,
                            n,
                            c.fp8,
                            ws.att_part,
                            att
                        )
                    );
                    r += n;
                }
                op!(prof, "qsa o", s, linear(s, ws, ws.att, &q.o, ws.y, t));
                adapt(
                    ctx,
                    index,
                    ws.att,
                    dims().qsa_heads * QSA_DIM,
                    t,
                    prof.as_deref_mut(),
                )?;
                return finish_layer(index, layer, ctx, carry, prof, None);
            }
            let c = qsa.expect("QSA layer cache");
            op!(
                prof,
                "qsa_qkv_prep",
                s,
                k::qsa_qkv_prep(
                    s,
                    col(0),
                    col(1),
                    ld,
                    q.q_norm,
                    q.k_norm,
                    ws.q,
                    c.k.addr(),
                    c.v.addr(),
                    pos3,
                    start,
                    t,
                    c.fp8
                )
            );
            op!(
                prof,
                "qsa_index_prep",
                s,
                k::qsa_index_prep(
                    s,
                    col(3),
                    ld,
                    q.index_q_norm,
                    ws.iq,
                    c.raw.addr(),
                    pos3,
                    start,
                    t
                )
            );
            op!(
                prof,
                "qsa_pool",
                s,
                k::qsa_pool(
                    s,
                    c.raw.addr(),
                    q.index_k_norm,
                    c.pooled.addr(),
                    pos3,
                    start,
                    t
                )
            );
            // Rows whose query sees at most 512 complete groups attend densely and skip selection.
            if ctx.capacity / 4 > TOP_GROUPS {
                op!(
                    prof,
                    "qsa_index_scores",
                    s,
                    k::qsa_index_scores(
                        s,
                        ws.iq,
                        c.pooled.addr(),
                        ws.scores,
                        ws.score_cols,
                        start,
                        t
                    )
                );
                op!(
                    prof,
                    "qsa_select",
                    s,
                    k::qsa_select(s, ws.scores, t, ws.score_cols, start, ws.sel)
                );
            }
            if t <= k::gemv_max_m() {
                op!(
                    prof,
                    "qsa_attention_split",
                    s,
                    k::qsa_attention_split(
                        s,
                        ws.q,
                        col(0),
                        ld,
                        c.k.addr(),
                        c.v.addr(),
                        ws.sel,
                        start,
                        t,
                        c.fp8,
                        ws.att_part,
                        ws.att
                    )
                );
            } else {
                op!(
                    prof,
                    "qsa_attention",
                    s,
                    k::qsa_attention(
                        s,
                        ws.q,
                        col(0),
                        ld,
                        c.k.addr(),
                        c.v.addr(),
                        ws.sel,
                        start,
                        t,
                        c.fp8,
                        ws.att
                    )
                );
            }
            op!(prof, "qsa o", s, linear(s, ws, ws.att, &q.o, ws.y, t));
            adapt(
                ctx,
                index,
                ws.att,
                dims().qsa_heads * QSA_DIM,
                t,
                prof.as_deref_mut(),
            )?;
        }
    }
    if let Some((buf, row)) = rec {
        s.copy_d2d(
            buf + CaptureLayout::block() as u64,
            ws.y + (row * dims().d * 4) as u64,
            dims().d * 4,
        )?;
    }
    finish_layer(index, layer, ctx, carry, prof, rec)
}

/// Prefill experts on the FP4 tensor cores (W4A4, activations quantized per row with least-error block
/// scales): the default (gate PASS); QUENCH6K_PREFILL_FP4=0 keeps BF16 activations.
/// Prefill GDN on the tensor cores (3xTF32; the default, QUENCH6K_GDN_TC=0 selects the CUDA-core kernels).
fn gdn_tc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUENCH6K_GDN_TC").map_or(true, |v| v != "0"))
}

/// Experiment: whether projection class `c` is fake-quantized to MXFP8 (QUENCH6K_FAKE_MXFP8_SET).
fn fake_set(c: &str) -> bool {
    std::env::var("QUENCH6K_FAKE_MXFP8_SET").is_ok_and(|v| v.split(',').any(|x| x == c))
}

pub fn fp4_prefill() -> bool {
    fp4_mode() != 0
}

/// 0: off, 1: gate/up and down on FP4, 2: gate/up only (down BF16 on fake-quantized input), 3: down
/// only, 4: gate/up only (down BF16).
fn fp4_mode() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("QUENCH6K_PREFILL_FP4")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    })
}

/// The second half of a layer: the MLP HyperConnection, the MoE block and its output.
fn finish_layer(
    index: usize,
    layer: &crate::model::Layer,
    ctx: &LayerCtx,
    carry: &mut Carry,
    mut prof: Option<&mut Profiler>,
    rec: Option<(u64, usize)>,
) -> Result<()> {
    let (ws, s, t) = (ctx.ws, ctx.s, ctx.t);
    let small = ctx.small;
    if small {
        op!(
            prof,
            "hc_small",
            s,
            hyper_connection_small(
                s,
                ws,
                &layer.mlp_hc,
                t,
                Some((ws.y, carry.inj)),
                carry.inj_next,
                ws.m
            )
        );
        std::mem::swap(&mut carry.inj, &mut carry.inj_next);
    } else {
        hyper_connection(
            s,
            ws,
            &layer.mlp_hc,
            t,
            Some(ws.y),
            None,
            ws.m,
            prof.as_deref_mut(),
        )?;
    }
    if let Some((buf, row)) = rec {
        s.copy_d2d(
            buf + CaptureLayout::inj_mlp() as u64,
            carry.inj + (row * S * 4) as u64,
            S * 4,
        )?;
    }
    let moe = &layer.moe;
    let (ld, x) = (moe.proj.n, ws.proj);
    let col = |j: usize| x + (moe.proj.col(j) * 4) as u64;
    op!(prof, "moe proj", s, project(s, ws, ws.m, &moe.proj, x, t));
    let edits = ctx.edits.and_then(|e| e.layer(index));
    if let Some(r) = edits.and_then(|e| e.router.as_ref()) {
        k::router_bias(s, col(0), ld, t, r.buf.addr(), r.n)?;
    }
    let routed_edits = edits.and_then(|e| e.routed.as_ref());
    let shared_edits = edits.and_then(|e| e.shared.as_ref());
    let record = ctx.record.filter(|_| index < dims().layers);
    // Routed activations of every (token, slot) pair (token-major, the first pair's token row `r0`
    // of the step): neuron edits on those routed to an edited expert, then atlas recording.
    let act_hook = |top_i: u64, pair_row: u64, pairs: usize, r0: usize| -> Result<()> {
        if let Some(r) = routed_edits {
            k::edit_act(s, ws.act, top_i, pair_row, pairs, r.buf.addr(), r.n)?;
        }
        if let Some((rec, token0)) = record {
            rec.routed(s, index, ws.act, top_i, pair_row, pairs, token0 + r0)?;
        }
        Ok(())
    };
    let routed_hook = routed_edits.is_some() || record.is_some();
    let shared_hook = shared_edits.is_some() || record.is_some();
    let tables = |p: &crate::model::ExpertProj| (p.weights, p.scales, p.scale2);
    // Small batches: the shared expert's SwiGLU and down projection depend only on the projection, so
    // they run on a side stream while the routing (one block) and the routed experts run.
    // Batched steps of up to BATCH_SMALL_ROWS rows route and run the experts in slices of the small
    // kernels' rows (each slice's expert outputs and pair indices at its own offsets).
    let small_moe = t <= k::moe_small_tokens() || ctx.small;
    let slice = k::moe_small_tokens();
    let side = t > 1
        && small_moe
        && !shared_hook
        && quench6k_cuda::variants::get("moe.shared_side", 1) != 0;
    // FP4 prefill: the routed experts' down projection is written in BF16 (QUENCH6K_YD_BF16=0: FP32).
    let yd_bf16 = !small_moe
        && matches!(fp4_mode(), 1 | 3)
        && std::env::var("QUENCH6K_YD_BF16").map_or(true, |v| v != "0");
    if t == 1 && routed_hook {
        k::moe_t1_gate_up(
            s,
            ws.m,
            col(0),
            tables(&moe.gate),
            tables(&moe.up),
            ws.top_i,
            ws.top_w,
            ws.pair_row,
            ws.act,
        )?;
        act_hook(ws.top_i, ws.pair_row, dims().top_k, 0)?;
        k::moe_t1_down(s, ws.act, tables(&moe.down), ws.top_i, ws.yd, col(0))?;
    } else if t == 1 {
        op!(
            prof,
            "experts t1",
            s,
            k::moe_experts_t1(
                s,
                ws.m,
                col(0),
                tables(&moe.gate),
                tables(&moe.up),
                tables(&moe.down),
                ws.top_i,
                ws.top_w,
                ws.pair_row,
                ws.act,
                ws.yd
            )
        );
    } else if small_moe {
        if side {
            ws.moe_fork.record(s)?;
            ws.moe_side.wait(&ws.moe_fork)?;
            let ss = &ws.moe_side;
            op!(
                prof,
                "shared swiglu",
                ss,
                k::swiglu(ss, col(1), col(2), ld, dims().expert_width, ws.sact, t)
            );
            op!(
                prof,
                "shared down",
                ss,
                linear(ss, ws, ws.sact, &moe.shared_down, ws.sh, t)
            );
            ws.moe_join.record(ss)?;
        }
        for r0 in (0..t).step_by(slice) {
            let ts = slice.min(t - r0);
            let max_active = (ts * dims().top_k).min(dims().experts);
            let pairs = (r0 * dims().top_k * 4) as u64;
            op!(
                prof,
                "moe_route_small",
                s,
                k::moe_route_small(
                    s,
                    col(0) + (r0 * ld * 4) as u64,
                    ld,
                    ts,
                    ws.top_i + pairs,
                    ws.top_w + pairs,
                    ws.offsets,
                    ws.pair_row + pairs,
                    ws.row_token,
                    ws.active,
                    ws.num_active
                )
            );
            op!(
                prof,
                "experts gate_up",
                s,
                k::moe_gate_up_small(
                    s,
                    ws.m + (r0 * dims().d * 2) as u64,
                    ws.row_token,
                    tables(&moe.gate),
                    tables(&moe.up),
                    ws.offsets,
                    ws.active,
                    ws.num_active,
                    max_active,
                    ts,
                    ws.act
                )
            );
            act_hook(ws.top_i + pairs, ws.pair_row + pairs, ts * dims().top_k, r0)?;
            op!(
                prof,
                "experts down",
                s,
                k::moe_down_small(
                    s,
                    ws.act,
                    tables(&moe.down),
                    ws.offsets,
                    ws.active,
                    ws.num_active,
                    max_active,
                    ts,
                    ws.yd + (r0 * dims().top_k * dims().d * 4) as u64
                )
            );
        }
    } else {
        op!(
            prof,
            "moe_route",
            s,
            k::moe_route(s, col(0), ld, t, ws.top_i, ws.top_w)
        );
        if std::env::var_os("QUENCH6K_CHECK_ROUTE").is_some() {
            let ti: Vec<i32> = s.download(ws.top_i, t * dims().top_k)?;
            if let Some(bad) = ti.iter().position(|&e| !(0..dims().experts as i32).contains(&e)) {
                let row = bad / dims().top_k;
                let lg: Vec<f32> = s.download(col(0) + (row * ld * 4) as u64, dims().experts)?;
                let nan = lg.iter().filter(|v| v.is_nan()).count();
                eprintln!(
                    "bad route: t {t}, row {row}, index {}, logits nan {nan}, first {:?}",
                    ti[bad],
                    &lg[..4]
                );
            }
        }
        let tile_rows = if fp4_prefill() && fp4_mode() != 3 {
            k::fp4_tile_rows()
        } else {
            k::moe_tile_rows()
        };
        op!(
            prof,
            "moe_plan",
            s,
            k::moe_plan(
                s,
                ws.top_i,
                t,
                ws.counts,
                ws.cursor,
                ws.offsets,
                ws.tile_expert,
                ws.tile_row,
                ws.num_tiles,
                ws.pair_row,
                tile_rows
            )
        );
        let tiles = ws
            .max_tiles()
            .min((t * dims().top_k).div_ceil(tile_rows) + dims().experts);
        let grouped = |proj: &crate::model::ExpertProj, x: u64, y: u64, n: usize, kk: usize| {
            k::moe_nvfp4_gemm(
                s,
                x,
                proj.weights,
                proj.scales,
                proj.scale2,
                ws.offsets,
                ws.tile_expert,
                ws.tile_row,
                ws.num_tiles,
                tiles,
                y,
                n,
                kk,
            )
        };
        let fake_fp4 = std::env::var_os("QUENCH6K_FAKE_FP4").is_some();
        if fp4_prefill() {
            // W4A4: quantize each token once (into yd, free until the down projection), gather the
            // quantized rows by expert (into xs), FP4 tensor-core GEMMs; the SwiGLU output is
            // quantized into eg (free once SwiGLU has read it).
            let pairs = t * dims().top_k;
            let mode = fp4_mode();
            if mode != 3 {
                op!(
                    prof,
                    "fp4 quant",
                    s,
                    k::fp4_quant_rows(s, ws.m, t, dims().d, ws.yd)
                );
                op!(
                    prof,
                    "fp4 gather",
                    s,
                    k::fp4_gather(s, ws.yd, t, dims().d, dims().top_k, ws.pair_row, ws.xs)
                );
                op!(
                    prof,
                    "experts gate_up",
                    s,
                    k::moe_fp4_gate_up(
                        s,
                        ws.xs,
                        pairs,
                        tables(&moe.gate),
                        tables(&moe.up),
                        ws.offsets,
                        ws.tile_expert,
                        ws.tile_row,
                        ws.num_tiles,
                        tiles,
                        ws.act,
                        dims().expert_width,
                        dims().d
                    )
                );
            } else {
                k::moe_gather(s, ws.m, ws.pair_row, t, ws.xs)?;
                k::fake_fp4_act(s, ws.xs, pairs, dims().d)?;
                grouped(&moe.gate, ws.xs, ws.eg, dims().expert_width, dims().d)?;
                grouped(&moe.up, ws.xs, ws.eu, dims().expert_width, dims().d)?;
            }
            if mode == 3 {
                op!(
                    prof,
                    "swiglu",
                    s,
                    k::swiglu(s, ws.eg, ws.eu, dims().expert_width, dims().expert_width, ws.act, pairs)
                );
            }
            act_hook(ws.top_i, ws.pair_row, pairs, 0)?;
            if mode == 1 || mode == 3 {
                op!(
                    prof,
                    "fp4 quant",
                    s,
                    k::fp4_quant_rows(s, ws.act, pairs, dims().expert_width, ws.eg)
                );
                let down = &moe.down;
                op!(
                    prof,
                    "experts down",
                    s,
                    k::moe_fp4_gemm_out(
                        s,
                        ws.eg,
                        pairs,
                        down.weights,
                        down.scales,
                        down.scale2,
                        ws.offsets,
                        ws.tile_expert,
                        ws.tile_row,
                        ws.num_tiles,
                        tiles,
                        ws.yd,
                        dims().d,
                        dims().expert_width,
                        yd_bf16
                    )
                );
            } else {
                if mode == 2 {
                    k::fake_fp4_act(s, ws.act, pairs, dims().expert_width)?;
                }
                op!(
                    prof,
                    "experts down",
                    s,
                    grouped(&moe.down, ws.act, ws.yd, dims().d, dims().expert_width)
                );
            }
        } else {
            op!(
                prof,
                "moe_gather",
                s,
                k::moe_gather(s, ws.m, ws.pair_row, t, ws.xs)
            );
            if fake_fp4 {
                k::fake_fp4_act(s, ws.xs, t * dims().top_k, dims().d)?;
            }
            op!(
                prof,
                "experts gate",
                s,
                grouped(&moe.gate, ws.xs, ws.eg, dims().expert_width, dims().d)
            );
            op!(
                prof,
                "experts up",
                s,
                grouped(&moe.up, ws.xs, ws.eu, dims().expert_width, dims().d)
            );
            op!(
                prof,
                "swiglu",
                s,
                k::swiglu(
                    s,
                    ws.eg,
                    ws.eu,
                    dims().expert_width,
                    dims().expert_width,
                    ws.act,
                    t * dims().top_k
                )
            );
            act_hook(ws.top_i, ws.pair_row, t * dims().top_k, 0)?;
            if fake_fp4 {
                k::fake_fp4_act(s, ws.act, t * dims().top_k, dims().expert_width)?;
            }
            op!(
                prof,
                "experts down",
                s,
                grouped(&moe.down, ws.act, ws.yd, dims().d, dims().expert_width)
            );
        }
    }
    // One token: the shared-expert tail (SwiGLU, down projection, combine) in one kernel. Larger
    // batches are faster as three kernels; the arithmetic is the same either way.
    if t == 1 && !shared_hook {
        let down = (
            moe.shared_down.fmt,
            moe.shared_down.addr,
            moe.shared_down.scale,
        );
        op!(
            prof,
            "moe_shared_combine",
            s,
            k::moe_shared_combine(
                s,
                x,
                ld,
                [moe.proj.col(1), moe.proj.col(2), moe.proj.col(3)],
                t,
                down,
                ws.yd,
                ws.pair_row,
                ws.top_w,
                ws.y
            )
        );
    } else {
        if side {
            s.wait(&ws.moe_join)?;
        } else {
            op!(
                prof,
                "shared swiglu",
                s,
                k::swiglu(s, col(1), col(2), ld, dims().expert_width, ws.sact, t)
            );
            if let Some(e) = shared_edits {
                k::edit_act(s, ws.sact, 0, 0, t, e.buf.addr(), e.n)?;
            }
            if let Some((rec, token0)) = record {
                rec.shared(s, index, ws.sact, t, token0)?;
            }
            op!(
                prof,
                "shared down",
                s,
                linear(s, ws, ws.sact, &moe.shared_down, ws.sh, t)
            );
        }
        if yd_bf16 && rec.is_none() {
            // Combined by the next HyperConnection's norm kernel (or materialized by another reader).
            carry.moe = Some((col(3), ld));
        } else if yd_bf16 {
            op!(
                prof,
                "moe_combine",
                s,
                k::moe_combine_bf16(s, ws.yd, ws.pair_row, ws.top_w, col(3), ld, ws.sh, ws.y, t)
            );
        } else {
            // Per slice of the small kernels (pair indices are relative to the slice's outputs).
            let step = if small_moe { slice } else { t };
            for r0 in (0..t).step_by(step) {
                let pairs = (r0 * dims().top_k * 4) as u64;
                op!(
                    prof,
                    "moe_combine",
                    s,
                    k::moe_combine(
                        s,
                        ws.yd + (r0 * dims().top_k * dims().d * 4) as u64,
                        ws.pair_row + pairs,
                        ws.top_w + pairs,
                        col(3) + (r0 * ld * 4) as u64,
                        ld,
                        ws.sh + (r0 * dims().d * 4) as u64,
                        ws.y + (r0 * dims().d * 4) as u64,
                        step.min(t - r0)
                    )
                );
            }
        }
    }
    // A projection adapter edits the MLP's output (routed and shared experts together) before it reaches the
    // residual: the deferred combine is materialized first (the same arithmetic as the fused kernel).
    if ctx
        .adapter
        .is_some_and(|(a, _)| a.projections.get(index).is_some_and(Option::is_some))
    {
        carry.materialize(s, ws, t)?;
        adapt_output(ctx, index, t, prof.as_deref_mut())?;
    }
    if let Some((buf, row)) = rec {
        s.copy_d2d(
            buf + CaptureLayout::moe() as u64,
            ws.y + (row * dims().d * 4) as u64,
            dims().d * 4,
        )?;
        s.copy_d2d(
            buf + CaptureLayout::router() as u64,
            col(0) + (row * ld * 4) as u64,
            dims().experts * 4,
        )?;
        s.copy_d2d(
            buf + CaptureLayout::top_i() as u64,
            ws.top_i + (row * dims().top_k * 4) as u64,
            dims().top_k * 4,
        )?;
        s.copy_d2d(
            buf + CaptureLayout::top_w() as u64,
            ws.top_w + (row * dims().top_k * 4) as u64,
            dims().top_k * 4,
        )?;
        if t == 1 {
            // Single-token steps keep the routed outputs and activations in routing-slot order.
            s.copy_d2d(buf + CaptureLayout::yd() as u64, ws.yd, dims().top_k * dims().d * 4)?;
            s.copy_d2d(
                buf + CaptureLayout::act() as u64,
                ws.act,
                dims().top_k * dims().expert_width * 2,
            )?;
            for (j, n) in [(1, dims().expert_width), (2, dims().expert_width), (3, 1)] {
                let at = [0, 0, dims().expert_width, 2 * dims().expert_width][j];
                s.copy_d2d(buf + (CaptureLayout::shared() + at * 4) as u64, col(j), n * 4)?;
            }
        }
    }
    // The block output is added to the residual by whatever reads it next (the next HyperConnection
    // fuses it with its norm).
    if carry.moe.is_none() {
        carry.pending = Some(ws.y);
    }
    Ok(())
}

/// Stages an MTP step: `tokens` at positions `start ..` (written to the position table by the step).
pub fn prepare_mtp(ws: &mut Workspace, start: usize, tokens: &[i32]) -> Result<()> {
    ensure!(
        !tokens.is_empty() && tokens.len() <= ws.max_tokens,
        "MTP step of {} tokens exceeds the workspace",
        tokens.len()
    );
    let layout = StepLayout::new(ws.max_tokens);
    let block = ws.mtp_step_host.as_mut_slice();
    block[0..4].copy_from_slice(&(start as i32).to_le_bytes());
    for (j, tok) in tokens.iter().enumerate() {
        block[layout.tokens + 4 * j..layout.tokens + 4 * j + 4].copy_from_slice(&tok.to_le_bytes());
        for a in 0..3 {
            let o = layout.pos + 12 * j + 4 * a;
            block[o..o + 4].copy_from_slice(&((start + j) as i32).to_le_bytes());
        }
    }
    Ok(())
}

/// Runs the MTP drafter (SPEC §10) over the `t` tokens staged by [`prepare_mtp`], paired with the
/// preceding hidden rows `hprev` (FP32 [t, 10240], each the pre-mixer residual of the position before
/// its token). Afterwards `ws.out` holds the MTP mixer output (BF16 [t, 2560]) and `ws.h` the MTP
/// pre-mixer residual, the `hprev` of the next draft step.
pub fn forward_mtp(
    model: &Model,
    state: &SequenceState,
    ws: &Workspace,
    s: &Stream,
    t: usize,
    hprev: u64,
    prof: Option<&mut Profiler>,
) -> Result<()> {
    let layout = StepLayout::new(ws.max_tokens);
    unsafe { s.copy_h2d(ws.mtp_step, ws.mtp_step_host.as_ptr(), layout.ple)? };
    forward_mtp_staged(model, state, ws, s, t, hprev, prof)
}

/// Offsets of the token IDs and positions inside a step block.
pub fn step_offsets(ws: &Workspace) -> (usize, usize) {
    let l = StepLayout::new(ws.max_tokens);
    (l.tokens, l.pos)
}

/// As [`forward_mtp`], with the MTP step block already on the device at `ws.mtp_step`.
pub fn forward_mtp_staged(
    model: &Model,
    state: &SequenceState,
    ws: &Workspace,
    s: &Stream,
    t: usize,
    hprev: u64,
    mut prof: Option<&mut Profiler>,
) -> Result<()> {
    let mtp = model.mtp.as_ref().expect("model loaded without MTP");
    let cache = state.mtp_qsa.as_ref().expect("sequence without MTP cache");
    let layout = StepLayout::new(ws.max_tokens);
    let start = ws.mtp_step;
    op!(
        prof,
        "store_positions",
        s,
        k::store_positions(
            s,
            ws.mtp_step + layout.pos as u64,
            state.pos3.addr(),
            start,
            t
        )
    );
    op!(
        prof,
        "mtp embed",
        s,
        k::embed(s, ws.mtp_step + layout.tokens as u64, t, model.embed, ws.h)
    );
    op!(
        prof,
        "mtp norm e",
        s,
        k::rmsnorm_rows(s, ws.h, dims().h, mtp.norm_embedding, ws.e_bf, t)
    );
    op!(
        prof,
        "mtp norm h",
        s,
        k::grouped_rmsnorm(s, hprev, mtp.norm_hidden, ws.n, t)
    );
    op!(
        prof,
        "mtp fc_e",
        s,
        linear(s, ws, ws.e_bf, &mtp.fc_embedding, ws.y, t)
    );
    // fc_hidden maps each of the 4 streams: rows of the [t, 4, 2560] input are the 4t stream slices.
    op!(
        prof,
        "mtp fc_h",
        s,
        linear_ws(s, ws, ws.n, dims().d, &mtp.fc_hidden, ws.h, dims().d, S * t)
    );
    op!(
        prof,
        "mtp combine",
        s,
        k::hc_combine(s, ws.h, ws.y, ws.ones, t)
    );
    let ctx = LayerCtx {
        ws,
        s,
        t,
        small: t <= k::gemv_max_m(),
        start,
        pos3: state.pos3.addr(),
        capacity: state.capacity,
        ple_rows: 0,
        ple_state: 0,
        spec: None,
        steer: None,
        adapter: None,
        batch: None,
        capture: None,
        edits: None,
        record: None,
        taps: None,
    };
    let mut carry = Carry::new(ws, false);
    layer_forward(
        dims().layers,
        &mtp.layer,
        None,
        None,
        Some(cache),
        &ctx,
        &mut carry,
        prof.as_deref_mut(),
    )?;
    final_mixer(&mtp.final_hc, &ctx, &mut carry, prof)
}

/// Eager step with per-op GPU timing collected into `prof`.
pub fn forward_profiled(
    model: &Model,
    state: &mut SequenceState,
    ws: &mut Workspace,
    s: &Stream,
    new_tokens: &[i32],
    prof: &mut Profiler,
) -> Result<()> {
    let bytes = prepare(model, state, ws, new_tokens)?;
    forward_device(model, state, ws, s, new_tokens.len(), bytes, Some(prof))?;
    s.synchronize()?;
    prof.collect()
}

/// Bytes of step block a step of `t` tokens transfers.
pub fn step_bytes(t: usize) -> usize {
    StepLayout::new(t).used(t)
}

/// Eager step: [`prepare`] then [`forward_device`].
/// The step is launched in two parts: token IDs, the embedding and layer 0 first, then (after the host
/// gathers the PLE rows, overlapping layer 0 on the GPU) the remaining layers. The PLE rows go up on the
/// side stream piece by piece as they are gathered (see [`upload_ple`]); the main stream waits for
/// them before layer 1, their first reader.
pub fn forward(
    model: &Model,
    state: &mut SequenceState,
    ws: &mut Workspace,
    s: &Stream,
    new_tokens: &[i32],
) -> Result<()> {
    let t = new_tokens.len();
    prepare_tokens(state, ws, new_tokens)?;
    forward_part(model, state, ws, s, t, 0, Part::BeforePle, false, None)?;
    upload_ple(model, state, ws, t)?;
    s.wait(&ws.join)?;
    forward_part(model, state, ws, s, t, 0, Part::Staged, false, None)?;
    // The pinned step block may be overwritten by the next prepare only after this step consumed it.
    s.synchronize()
}

/// A one-token decode step captured as a CUDA graph for a given sequence: forward pass, LM head and
/// greedy argmax, with the chosen token copied to pinned host memory.
///
/// The step is split into two graphs around PLE: the first (embedding, layer 0) is launched as soon as
/// the token is known, and the host gathers the token's PLE rows while it runs.
pub struct DecodeGraph {
    before_ple: quench6k_cuda::Graph,
    from_ple: quench6k_cuda::Graph,
    bytes: usize,
}

impl DecodeGraph {
    pub fn capture(
        model: &Model,
        state: &SequenceState,
        ws: &Workspace,
        hw: &HeadWorkspace,
        s: &Stream,
    ) -> Result<Self> {
        let bytes = StepLayout::new(1).used(1);
        let before_ple = quench6k_cuda::Graph::capture(s, |s| {
            forward_part(model, state, ws, s, 1, bytes, Part::BeforePle, false, None)
        })?;
        let from_ple = quench6k_cuda::Graph::capture(s, |s| {
            forward_part(model, state, ws, s, 1, bytes, Part::FromPle, false, None)?;
            head_argmax(model, hw, s, ws.out)
        })?;
        Ok(Self {
            before_ple,
            from_ple,
            bytes,
        })
    }

    /// Decodes `token` (appended to `state`) and returns the greedy next token.
    pub fn step(
        &self,
        model: &Model,
        state: &mut SequenceState,
        ws: &mut Workspace,
        hw: &HeadWorkspace,
        s: &Stream,
        token: i32,
    ) -> Result<i32> {
        self.step_timed(model, state, ws, hw, s, token, &mut [0.0; 2])
    }

    /// As [`step`](Self::step), adding host preparation and graph execution seconds to `times`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_timed(
        &self,
        model: &Model,
        state: &mut SequenceState,
        ws: &mut Workspace,
        hw: &HeadWorkspace,
        s: &Stream,
        token: i32,
        times: &mut [f64; 2],
    ) -> Result<i32> {
        let t0 = std::time::Instant::now();
        prepare_tokens(state, ws, &[token])?;
        self.before_ple.launch(s)?;
        let bytes = prepare_ple(model, state, ws, 1)?;
        debug_assert_eq!(bytes, self.bytes);
        let t1 = std::time::Instant::now();
        self.from_ple.launch(s)?;
        s.synchronize()?;
        times[0] += (t1 - t0).as_secs_f64();
        times[1] += t1.elapsed().as_secs_f64();
        Ok(i32::from_le_bytes(
            hw.token_host.as_slice()[..4].try_into().unwrap(),
        ))
    }
}

/// Greedy tokens of `rows` final hidden states (BF16 [rows, 2560]) written to the device i32s at `out`.
pub fn head_argmax_into(
    model: &Model,
    hw: &HeadWorkspace,
    s: &Stream,
    hidden: u64,
    rows: usize,
    out: u64,
) -> Result<()> {
    ensure!(rows <= hw.rows, "head workspace holds {} rows", hw.rows);
    linear_ld(
        s,
        hw.partial.addr(),
        hidden,
        dims().d,
        &model.lm_head,
        hw.logits.addr(),
        VOCAB,
        rows,
    )?;
    k::argmax(
        s,
        hw.logits.addr(),
        rows,
        VOCAB,
        VOCAB,
        hw.argmax.addr(),
        out,
    )
}

/// Greedy tokens of `rows` logits rows (VOCAB f32 each, at `logits`) written to the device i32s at
/// `out`, with `hw`'s argmax scratch.
pub fn argmax_into(
    hw: &HeadWorkspace,
    s: &Stream,
    logits: u64,
    rows: usize,
    out: u64,
) -> Result<()> {
    ensure!(rows <= hw.rows, "head workspace holds {} rows", hw.rows);
    k::argmax(s, logits, rows, VOCAB, VOCAB, hw.argmax.addr(), out)
}

/// Greedy draft token for one hidden state, written to `out`: a 1-bit sketch of the LM head shortlists
/// 8 candidates per 8192 rows and the drafter's NVFP4 head rescores them (the NVFP4 argmax whenever
/// it is shortlisted, which is nearly always).
/// `params` / `q`: sampled drafting (see [`k::draft_head_argmax`]), or 0 for greedy.
pub fn draft_head_argmax_into(
    model: &Model,
    hw: &HeadWorkspace,
    s: &Stream,
    hidden: u64,
    out: u64,
    params: u64,
    q: u64,
) -> Result<()> {
    let mtp = model.mtp.as_ref().expect("model loaded without MTP");
    k::draft_head_argmax(
        s,
        hidden,
        mtp.draft_sketch,
        mtp.draft_head,
        hw.logits.addr(),
        hw.pick.addr(),
        VOCAB,
        out,
        params,
        q,
    )
}

/// LM-head logits of `rows` consecutive hidden rows into the head workspace.
pub fn head_logits_rows(
    model: &Model,
    hw: &HeadWorkspace,
    s: &Stream,
    hidden: u64,
    rows: usize,
) -> Result<()> {
    ensure!(rows <= hw.rows, "head workspace holds {} rows", hw.rows);
    linear_ld(
        s,
        hw.partial.addr(),
        hidden,
        dims().d,
        &model.lm_head,
        hw.logits.addr(),
        VOCAB,
        rows,
    )
}

/// LM-head logits of one hidden row into the head workspace (row 0).
pub fn head_logits(model: &Model, hw: &HeadWorkspace, s: &Stream, hidden: u64) -> Result<()> {
    linear_ld(
        s,
        hw.partial.addr(),
        hidden,
        dims().d,
        &model.lm_head,
        hw.logits.addr(),
        VOCAB,
        1,
    )
}

/// Greedy next token for one hidden state: LM head, argmax, and a copy of the token to `hw.token_host`.
pub fn head_argmax(model: &Model, hw: &HeadWorkspace, s: &Stream, hidden: u64) -> Result<()> {
    linear_ld(
        s,
        hw.partial.addr(),
        hidden,
        dims().d,
        &model.lm_head,
        hw.logits.addr(),
        VOCAB,
        1,
    )?;
    k::argmax(
        s,
        hw.logits.addr(),
        1,
        VOCAB,
        VOCAB,
        hw.argmax.addr(),
        hw.top_ids.addr(),
    )?;
    unsafe { s.copy_d2h(hw.token_host.as_ptr(), hw.top_ids.addr(), 4) }
}

/// LM-head statistics for `rows` final hidden states at `hidden` (BF16 [rows, D]): log-sum-exp,
/// the logit of `targets[r]`, and the top-`top_k` (ids, logits) sorted by logit.
pub struct HeadStats {
    pub lse: Vec<f32>,
    pub target: Vec<f32>,
    pub top_ids: Vec<i32>,
    pub top_logits: Vec<f32>,
}

pub struct HeadWorkspace {
    rows: usize,
    partial: DeviceBuffer,
    argmax: DeviceBuffer,
    token_host: PinnedBuffer,
    logits: DeviceBuffer,
    targets: DeviceBuffer,
    lse: DeviceBuffer,
    target: DeviceBuffer,
    top_ids: DeviceBuffer,
    top_logits: DeviceBuffer,
    pick: DeviceBuffer,
}

impl HeadWorkspace {
    /// Device address of the logits ([rows, VOCAB] F32).
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn logits_addr(&self) -> u64 {
        self.logits.addr()
    }

    pub fn new(rows: usize, top_k: usize) -> Result<Self> {
        Ok(Self {
            rows,
            partial: DeviceBuffer::new(PARTIAL_FLOATS * 4)?,
            argmax: DeviceBuffer::new(k::argmax_scratch(rows, VOCAB))?,
            token_host: PinnedBuffer::new(4)?,
            logits: DeviceBuffer::new(rows * VOCAB * 4)?,
            targets: DeviceBuffer::new(rows * 4)?,
            lse: DeviceBuffer::new(rows * 4)?,
            target: DeviceBuffer::new(rows * 4)?,
            top_ids: DeviceBuffer::new(rows * top_k * 4)?,
            top_logits: DeviceBuffer::new(rows * top_k * 4)?,
            pick: DeviceBuffer::new(k::draft_pick_words(VOCAB) * 4)?,
        })
    }
}

pub fn head_stats(
    model: &Model,
    hw: &HeadWorkspace,
    s: &Stream,
    hidden: u64,
    targets: &[i32],
    top_k: usize,
) -> Result<HeadStats> {
    let mut out = HeadStats {
        lse: vec![],
        target: vec![],
        top_ids: vec![],
        top_logits: vec![],
    };
    for r0 in (0..targets.len()).step_by(hw.rows) {
        let n = hw.rows.min(targets.len() - r0);
        linear_ld(
            s,
            hw.partial.addr(),
            hidden + (r0 * dims().d * 2) as u64,
            dims().d,
            &model.lm_head,
            hw.logits.addr(),
            VOCAB,
            n,
        )?;
        s.upload_to(hw.targets.addr(), &targets[r0..r0 + n])?;
        k::row_lse(
            s,
            hw.logits.addr(),
            n,
            VOCAB,
            VOCAB,
            hw.targets.addr(),
            hw.lse.addr(),
            hw.target.addr(),
        )?;
        k::topk(
            s,
            hw.logits.addr(),
            n,
            VOCAB,
            VOCAB,
            top_k,
            false,
            hw.top_ids.addr(),
            hw.top_logits.addr(),
        )?;
        out.lse.extend(s.download::<f32>(hw.lse.addr(), n)?);
        out.target.extend(s.download::<f32>(hw.target.addr(), n)?);
        out.top_ids
            .extend(s.download::<i32>(hw.top_ids.addr(), n * top_k)?);
        out.top_logits
            .extend(s.download::<f32>(hw.top_logits.addr(), n * top_k)?);
    }
    Ok(out)
}

#[cfg(test)]
mod mapping_tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn kv_growth_repairs_short_value_cache_at_119k() -> Result<()> {
        quench6k_cuda::set_device(0)?;
        let mut state = SequenceState::growable(262144, true)?;
        state.qsa.clear();
        // Reproduce the mapping layout left when K grows from 62 to 64 MiB but V's
        // allocation fails. The index buffers still cover at least 122880 positions.
        let cap = state.capacity;
        let mut cache = QsaCache {
            k: VmBuffer::reserve(cap * kv_row_bytes(true))?,
            v: VmBuffer::reserve(cap * kv_row_bytes(true))?,
            raw: VmBuffer::reserve(cap * INDEX_DIM * 2)?,
            pooled: VmBuffer::reserve(cap / 4 * INDEX_DIM * 2)?,
            fp8: true,
        };
        cache.k.map_to(64 << 20)?;
        cache.v.map_to(62 << 20)?;
        cache.raw.map_to(30 << 20)?;
        cache.pooled.map_to(8 << 20)?;
        let backed = cache.v.mapped() / kv_row_bytes(true);
        state.mtp_qsa = Some(cache);
        // The old check returned early here, leaving V unbacked beyond position 119506.
        state.ensure_kv(119094)?;
        let cache = state.mtp_qsa.as_ref().unwrap();
        let write_pos = backed.max(119094);
        let stream = Stream::new()?;
        let qg = DeviceBuffer::zeroed(dims().qsa_heads * 2 * QSA_DIM * 4)?;
        let kv = DeviceBuffer::zeroed(2 * QSA_KV * QSA_DIM * 4)?;
        let norm = DeviceBuffer::zeroed(QSA_DIM * 2)?;
        let q = DeviceBuffer::new(dims().qsa_heads * QSA_DIM * 4)?;
        let start = DeviceBuffer::new(4)?;
        stream.upload(&start, &[write_pos as i32])?;
        stream.memset(state.pos3.addr() + (write_pos * 3 * 4) as u64, 0, 3 * 4)?;
        // Use the production kernel, including its FP8 scale writes, at the formerly unbacked row.
        k::qsa_qkv_prep(
            &stream,
            qg.addr(),
            kv.addr(),
            dims().qsa_heads * 2 * QSA_DIM,
            norm.addr(),
            norm.addr(),
            q.addr(),
            cache.k.addr(),
            cache.v.addr(),
            state.pos3.addr(),
            start.addr(),
            1,
            true,
        )?;
        stream.synchronize()
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn kv_growth_repairs_partially_mapped_value_cache() -> Result<()> {
        quench6k_cuda::set_device(0)?;
        for fp8 in [false, true] {
            let old = KV_FP8.swap(fp8, std::sync::atomic::Ordering::Relaxed);
            let state = SequenceState::growable(32768, true);
            KV_FP8.store(old, std::sync::atomic::Ordering::Relaxed);
            let mut state = state?;
            let stream = Stream::new()?;
            for positions in [1, state.capacity] {
                state.ensure_kv(positions)?;
                // Growth maps K before V. An allocation failure can leave V shorter than K,
                // while raw/pooled buffers already cover more positions due to page rounding.
                // Exercise both the drafter's and the target's cache, including full capacity.
                for target in [false, true] {
                    let cache = if target {
                        state.qsa.iter_mut().flatten().next().unwrap()
                    } else {
                        state.mtp_qsa.as_mut().unwrap()
                    };
                    cache.v.unmap_to(0)?;
                    assert_eq!(
                        state.kv_positions(),
                        0,
                        "unmapped V must prevent cache reuse"
                    );
                    state.ensure_kv(positions)?;
                    assert!(state.kv_positions() >= positions);
                    let cache = if target {
                        state.qsa.iter().flatten().next().unwrap()
                    } else {
                        state.mtp_qsa.as_ref().unwrap()
                    };
                    stream.memset(cache.v.addr(), 0, positions * kv_row_bytes(cache.fp8))?;
                    stream.synchronize()?;
                }
            }
        }
        Ok(())
    }
}
