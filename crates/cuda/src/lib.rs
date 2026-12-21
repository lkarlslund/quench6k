//! Minimal bindings to the CUDA runtime and to quench6k's kernels.
//!
//! quench6k links its own nvcc-built kernels against cudart, so the host side uses the same runtime
//! API and the device's primary context throughout.

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ptr::null_mut;

use anyhow::{Result, bail};

pub mod ffi {
    use super::*;

    pub type Error = c_int;
    pub type Stream = *mut c_void;
    pub type Event = *mut c_void;

    pub const SUCCESS: Error = 0;
    pub const MEMCPY_HOST_TO_DEVICE: c_int = 1;
    pub const MEMCPY_DEVICE_TO_HOST: c_int = 2;
    pub const MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
    pub const MEMCPY_DEFAULT: c_int = 4;
    pub const STREAM_NON_BLOCKING: c_uint = 1;
    pub const EVENT_DISABLE_TIMING: c_uint = 2;
    pub const HOST_ALLOC_PORTABLE: c_uint = 1;

    unsafe extern "C" {
        pub fn cudaGetErrorString(err: Error) -> *const c_char;
        pub fn cudaGetLastError() -> Error;
        pub fn quench6k_set_variant(key: *const c_char, value: c_int);
        pub fn quench6k_clear_variants();
        pub fn cudaSetDevice(device: c_int) -> Error;
        pub fn cudaDeviceSynchronize() -> Error;
        pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> Error;
        pub fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> Error;
        pub fn cudaFree(ptr: *mut c_void) -> Error;
        pub fn cudaHostAlloc(ptr: *mut *mut c_void, bytes: usize, flags: c_uint) -> Error;
        pub fn cudaFreeHost(ptr: *mut c_void) -> Error;
        pub fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            kind: c_int,
            stream: Stream,
        ) -> Error;
        pub fn cudaMemsetAsync(
            dst: *mut c_void,
            value: c_int,
            bytes: usize,
            stream: Stream,
        ) -> Error;
        pub fn cudaStreamCreateWithFlags(stream: *mut Stream, flags: c_uint) -> Error;
        pub fn cudaStreamCreateWithPriority(
            stream: *mut Stream,
            flags: c_uint,
            priority: c_int,
        ) -> Error;
        pub fn cudaDeviceGetStreamPriorityRange(least: *mut c_int, greatest: *mut c_int) -> Error;
        pub fn cudaStreamDestroy(stream: Stream) -> Error;
        pub fn cudaStreamSynchronize(stream: Stream) -> Error;
        pub fn cudaEventCreateWithFlags(event: *mut Event, flags: c_uint) -> Error;
        pub fn cudaEventDestroy(event: Event) -> Error;
        pub fn cudaEventRecord(event: Event, stream: Stream) -> Error;
        pub fn cudaEventSynchronize(event: Event) -> Error;
        pub fn cudaStreamWaitEvent(stream: Stream, event: Event, flags: c_uint) -> Error;
        pub fn quench6k_variant_get(key: *const c_char, fallback: c_int) -> c_int;
        pub fn quench6k_l2_prefetch(ranges: *const u64, n: c_int, stream: Stream) -> Error;
        pub fn quench6k_set_qwen_shape(shape: c_int) -> Error;
        pub fn quench6k_project_rows(
            y: *mut f32,
            y2: *const f32,
            ld: c_int,
            d: c_int,
            t: c_int,
            u: *const f32,
            v: *const f32,
            r: c_int,
            scales: *const *const f32,
            ends: *const c_int,
            n: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_project_rows_seq(
            y: *mut f32,
            y2: *const f32,
            ld: c_int,
            d: c_int,
            t: c_int,
            u: *const f32,
            v: *const f32,
            r: c_int,
            row_seq: *const c_int,
            seq_scale: *const f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_adapter_project(
            y: *mut f32,
            t: c_int,
            u: *const f32,
            v: *const f32,
            r: c_int,
            scales: *const *const f32,
            ends: *const c_int,
            n: c_int,
            stream: Stream,
        ) -> Error;
        pub fn cudaEventElapsedTime(ms: *mut f32, start: Event, end: Event) -> Error;

        pub fn cudaStreamBeginCapture(stream: Stream, mode: c_int) -> Error;
        pub fn cudaStreamEndCapture(stream: Stream, graph: *mut *mut c_void) -> Error;
        pub fn cudaGraphInstantiateWithFlags(
            exec: *mut *mut c_void,
            graph: *mut c_void,
            flags: u64,
        ) -> Error;
        pub fn cudaProfilerStart() -> Error;
        pub fn cudaProfilerStop() -> Error;
        pub fn cudaGraphLaunch(exec: *mut c_void, stream: Stream) -> Error;
        pub fn cudaGraphExecDestroy(exec: *mut c_void) -> Error;
        pub fn cudaGraphDestroy(graph: *mut c_void) -> Error;

        pub fn quench6k_checksum(
            data: *const c_void,
            bytes: usize,
            out: *mut u64,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gemm_bf16_f32(
            fmt: c_int,
            x: *const c_void,
            ldx: c_int,
            w: *const c_void,
            ldw: c_int,
            scale: *const f32,
            y: *mut f32,
            ldy: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            accumulate: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gemm_bf16_bf16(
            fmt: c_int,
            x: *const c_void,
            ldx: c_int,
            w: *const c_void,
            ldw: c_int,
            scale: *const f32,
            y: *mut c_void,
            ldy: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            accumulate: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gemm_bf16_batched(
            x: *const c_void,
            ldx: c_int,
            xs: usize,
            w: *const c_void,
            ldw: c_int,
            ws: usize,
            y: *mut c_void,
            ldy: c_int,
            ys: usize,
            m: c_int,
            n: c_int,
            k: c_int,
            batch: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_vit_layernorm(
            x: *const f32,
            t: c_int,
            d: c_int,
            w: *const c_void,
            b: *const c_void,
            out: *mut c_void,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_vit_bias_act(
            y: *const f32,
            t: c_int,
            n: c_int,
            bias: *const c_void,
            act: c_int,
            out: *mut c_void,
            ldo: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_vit_residual(
            h: *mut f32,
            y: *const f32,
            bias: *const c_void,
            extra: *const f32,
            t: c_int,
            n: c_int,
            assign: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_vit_qkv_rope(
            qkv: *const f32,
            bias: *const c_void,
            cos: *const f32,
            sin: *const f32,
            t: c_int,
            q: *mut f32,
            k: *mut f32,
            v: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_vit_attention(
            q: *const f32,
            k: *const f32,
            v: *const f32,
            t: c_int,
            seg: c_int,
            out: *mut c_void,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_to_bf16(x: *const f32, n: usize, out: *mut c_void, stream: Stream)
        -> Error;
        pub fn quench6k_embed_rows(
            emb: *const f32,
            rows: c_int,
            h: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_pad_cols(
            src: *const c_void,
            n: c_int,
            k: c_int,
            dst: *mut c_void,
            ldd: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gemv_max_m() -> c_int;
        pub fn quench6k_gemv_grouped(
            fmt: c_int,
            m: c_int,
            mg: c_int,
            r: c_int,
            x: *const c_void,
            ldx: c_int,
            w: *const c_void,
            scale: *const f32,
            y: *mut f32,
            ldy: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            accumulate: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gemv_seg(
            fmt: c_int,
            m: c_int,
            x0: *const c_void,
            x1: *const c_void,
            x2: *const c_void,
            ldx: c_int,
            w: *const c_void,
            scale: *const f32,
            y0: *mut f32,
            y1: *mut f32,
            y2: *mut f32,
            ldy0: c_int,
            ldy1: c_int,
            ldy2: c_int,
            end0: c_int,
            end1: c_int,
            segments: c_int,
            n: c_int,
            k: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gemv(
            fmt: c_int,
            m: c_int,
            x: *const c_void,
            ldx: c_int,
            w: *const c_void,
            scale: *const f32,
            y: *mut f32,
            ldy: c_int,
            partial: *mut f32,
            n: c_int,
            k: c_int,
            splits: c_int,
            alpha: f32,
            accumulate: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_fold_norm(
            w: *mut c_void,
            g: *const c_void,
            n: c_int,
            k: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_hc_small_scratch_floats(t: c_int) -> usize;
        pub fn quench6k_hc_small(
            fmt: c_int,
            h: *mut f32,
            t: c_int,
            y: *const f32,
            inj_prev: *const f32,
            wd: *const c_void,
            sd: *const f32,
            wi: *const c_void,
            si: *const f32,
            wu: *const c_void,
            su: *const f32,
            g: *const c_void,
            scratch: *mut f32,
            z: *mut c_void,
            r: *mut f32,
            inj: *mut f32,
            m: *mut c_void,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_int8_group() -> c_int;
        pub fn quench6k_dequant_int8_groups(
            q: *const c_void,
            scale: *const f32,
            n: c_int,
            k: c_int,
            out: *mut c_void,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_quantize_int8_groups(
            w: *const c_void,
            n: c_int,
            k: c_int,
            q: *mut c_void,
            scale: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_active(
            counts: *const i32,
            active: *mut i32,
            num_active: *mut i32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_topk(
            x: *const f32,
            rows: c_int,
            n: c_int,
            ld: usize,
            k: c_int,
            sort_by_index: c_int,
            out_idx: *mut i32,
            out_val: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_argmax_scratch(rows: c_int, n: c_int) -> usize;
        pub fn quench6k_argmax(
            x: *const f32,
            rows: c_int,
            n: c_int,
            ld: usize,
            scratch: *mut c_void,
            out: *mut i32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_row_lse(
            x: *const f32,
            rows: c_int,
            n: c_int,
            ld: usize,
            targets: *const i32,
            lse: *mut f32,
            target_logit: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_embed(
            tokens: *const i32,
            t: c_int,
            table: *const c_void,
            h: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_grouped_rmsnorm(
            h: *const f32,
            w: *const c_void,
            n: *mut c_void,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_rmsnorm_rows(
            x: *const f32,
            ldx: c_int,
            w: *const c_void,
            out: *mut c_void,
            rows: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_hc_inject(
            n: *const c_void,
            w: *const c_void,
            inj: *mut f32,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_hc_act(
            x: *const f32,
            ld: c_int,
            z: *mut c_void,
            inj: *mut f32,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_hc_mix(
            u: *const f32,
            n: *const c_void,
            g: *const c_void,
            m: *mut c_void,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_hc_combine(
            h: *mut f32,
            y: *const f32,
            inj: *const f32,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_f32_to_bf16(
            x: *const f32,
            y: *mut c_void,
            count: usize,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_add_f32(y: *mut f32, x: *const f32, count: usize, stream: Stream) -> Error;
        pub fn quench6k_gdn_conv(
            x: *const f32,
            ldx: c_int,
            out: *mut f32,
            state: *mut f32,
            w: *const c_void,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gdn_prep(
            qkv: *mut f32,
            a: *const f32,
            b: *const f32,
            ldab: c_int,
            a_log: *const c_void,
            dt_bias: *const c_void,
            beta: *mut f32,
            g: *mut f32,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gdn_recurrent(
            qkv: *const f32,
            beta: *const f32,
            g: *const f32,
            state: *mut f32,
            out: *mut f32,
            t: c_int,
            scratch: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gdn_chunk_scratch_floats(t: c_int) -> usize;
        pub fn quench6k_gdn_conv_tickets() -> usize;
        pub fn quench6k_gdn_fused_small(
            proj: *const f32,
            ld: c_int,
            t: c_int,
            conv_w: *const c_void,
            conv_state: *mut f32,
            state: *mut f32,
            a_log: *const c_void,
            dt_bias: *const c_void,
            norm_w: *const c_void,
            z_col: c_int,
            a_col: c_int,
            b_col: c_int,
            y: *mut c_void,
            rec: *mut f32,
            ctl: *const i32,
            defer: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gdn_record_floats() -> usize;
        pub fn quench6k_ple_record_floats() -> usize;
        pub fn quench6k_gdn_gated_norm(
            o: *const f32,
            z: *const f32,
            ldz: c_int,
            w: *const c_void,
            y: *mut c_void,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_qsa_qkv_prep(
            qg: *const f32,
            kv: *const f32,
            ld: c_int,
            q_norm: *const c_void,
            k_norm: *const c_void,
            q: *mut f32,
            kcache: *mut c_void,
            vcache: *mut c_void,
            pos3: *const i32,
            start: *const i32,
            t: c_int,
            fp8: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_qsa_index_prep(
            idx: *const f32,
            ld: c_int,
            q_ln: *const c_void,
            iq: *mut f32,
            raw: *mut c_void,
            pos3: *const i32,
            start: *const i32,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_qsa_pool(
            raw: *const c_void,
            k_ln: *const c_void,
            pooled: *mut c_void,
            pos3: *const i32,
            start: *const i32,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_qsa_index_scores(
            iq: *const f32,
            pooled: *const c_void,
            scores: *mut f32,
            ld: c_int,
            start: *const i32,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_qsa_select(
            scores: *const f32,
            t: c_int,
            ld: usize,
            start: *const i32,
            sel: *mut i32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_store_positions(
            src: *const i32,
            pos3: *mut i32,
            start: *const i32,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_qsa_attention(
            q: *const f32,
            qg: *const f32,
            ld: c_int,
            kcache: *const c_void,
            vcache: *const c_void,
            sel: *const i32,
            start: *const i32,
            t: c_int,
            fp8: c_int,
            out: *mut c_void,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_tile_rows() -> c_int;
        pub fn quench6k_moe_small_tokens() -> c_int;
        pub fn quench6k_moe_route_small(
            logits: *const f32,
            ld: c_int,
            t: c_int,
            top_i: *mut i32,
            top_w: *mut f32,
            offsets: *mut i32,
            pair_row: *mut i32,
            row_token: *mut i32,
            active: *mut i32,
            num_active: *mut i32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_gate_up_small(
            m: *const c_void,
            row_token: *const i32,
            gw: *const u64,
            gs: *const u64,
            g2: *const f32,
            uw: *const u64,
            us: *const u64,
            u2: *const f32,
            offsets: *const i32,
            active: *const i32,
            num_active: *const i32,
            max_active: c_int,
            t: c_int,
            act: *mut c_void,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_down_small(
            act: *const c_void,
            dw: *const u64,
            ds: *const u64,
            d2: *const f32,
            offsets: *const i32,
            active: *const i32,
            num_active: *const i32,
            max_active: c_int,
            t: c_int,
            yd: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_shared_combine(
            fmt: c_int,
            proj: *const f32,
            ld: c_int,
            gate_col: c_int,
            up_col: c_int,
            sg_col: c_int,
            t: c_int,
            w: *const c_void,
            scale: *const f32,
            yd: *const f32,
            pair_row: *const i32,
            top_w: *const f32,
            y: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_experts_t1(
            m: *const c_void,
            logits: *const f32,
            gw: *const u64,
            gs: *const u64,
            g2: *const f32,
            uw: *const u64,
            us: *const u64,
            u2: *const f32,
            dw: *const u64,
            ds: *const u64,
            d2: *const f32,
            top_i: *mut i32,
            top_w: *mut f32,
            pair_row: *mut i32,
            act: *mut c_void,
            yd: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_t1_gate_up(
            m: *const c_void,
            logits: *const f32,
            gw: *const u64,
            gs: *const u64,
            g2: *const f32,
            uw: *const u64,
            us: *const u64,
            u2: *const f32,
            top_i: *mut i32,
            top_w: *mut f32,
            pair_row: *mut i32,
            act: *mut c_void,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_t1_down(
            act: *const c_void,
            dw: *const u64,
            ds: *const u64,
            d2: *const f32,
            top_i: *const i32,
            yd: *mut f32,
            logits: *const f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_atlas_record(
            act: *const c_void,
            top_i: *const i32,
            pair_row: *const i32,
            pairs: c_int,
            token0: c_int,
            sum: *mut f32,
            top: *mut u64,
            counts: *mut u32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_nvfp4_columns(
            dw: *const u64,
            ds: *const u64,
            d2: *const f32,
            experts: *const i32,
            units: *const i32,
            count: c_int,
            out: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_edit_act(
            act: *mut c_void,
            top_i: *const i32,
            pair_row: *const i32,
            pairs: c_int,
            experts: *const i32,
            units: *const i32,
            scale: *const f32,
            add: *const f32,
            n: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_router_bias(
            logits: *mut f32,
            ld: c_int,
            t: c_int,
            experts: *const i32,
            bias: *const f32,
            n: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_nvfp4_column_dots(
            dw: *const u64,
            ds: *const u64,
            d2: *const f32,
            experts: *const i32,
            pairs: c_int,
            r: *const f32,
            out: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_quantize_nvfp4(
            w: *const c_void,
            count: c_int,
            n: c_int,
            k: c_int,
            codes: *mut c_void,
            scales: *mut c_void,
            scale2: *mut f32,
            amax: *mut u32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_spec_layout(field: c_int) -> c_int;
        pub fn quench6k_vm_granularity(out: *mut usize) -> c_int;
        pub fn quench6k_vm_reserve(bytes: usize, addr: *mut u64) -> c_int;
        pub fn quench6k_vm_free(addr: u64, bytes: usize) -> c_int;
        pub fn quench6k_vm_map(addr: u64, bytes: usize, handle: *mut u64) -> c_int;
        pub fn quench6k_vm_unmap(addr: u64, bytes: usize, handle: u64) -> c_int;
        pub fn quench6k_spec_mtp_header(
            rc: *const i32,
            hdr: *mut i32,
            tokens_off: c_int,
            pos_off: c_int,
            j: c_int,
            c: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_fake_mxfp8(
            x: *mut c_void,
            rows: c_int,
            cols: c_int,
            ld: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_fake_fp4_act(
            x: *mut c_void,
            rows: c_int,
            cols: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_fake_int(
            x: *mut c_void,
            rows: c_int,
            cols: c_int,
            group: c_int,
            bits: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_penalty_state_bytes() -> c_int;
        pub fn quench6k_penalty_mark(
            st: *mut c_void,
            flags: *mut u32,
            list: *mut i32,
            ids: *const i32,
            n: c_int,
            n_ptr: *const i32,
            bits: u32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_penalty_apply(
            logits: *mut f32,
            rows: c_int,
            ld: c_int,
            st: *const c_void,
            flags: *const u32,
            list: *const i32,
            rc: *const i32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_dflash_attention_floats() -> c_int;
        pub fn quench6k_dflash_tap(
            h: *const f32,
            rows: c_int,
            out: *mut c_void,
            tap: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_dflash_rmsnorm(
            x: *const f32,
            ldx: c_int,
            w: *const c_void,
            out: *mut c_void,
            ldo: c_int,
            rows: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_dflash_embed(
            hdr: *const i32,
            table: *const c_void,
            h: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_dflash_header(
            p: *const i32,
            x: *const i32,
            c: c_int,
            hdr: *mut i32,
            mask: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_dflash_conv(
            x: *const c_void,
            x_bf16: c_int,
            dyn_: *const f32,
            ld_dyn: c_int,
            base: *const c_void,
            y: *mut c_void,
            add: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_dflash_qkv(
            x: *const f32,
            ld: c_int,
            q_off: c_int,
            k_off: c_int,
            v_off: c_int,
            q_norm: *const c_void,
            k_norm: *const c_void,
            pos: *const i32,
            pos_add: c_int,
            rows: c_int,
            nq: c_int,
            q: *mut f32,
            kc: *mut c_void,
            vc: *mut c_void,
            ring: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_dflash_attention(
            q: *const f32,
            rk: *const c_void,
            rv: *const c_void,
            bk: *const c_void,
            bv: *const c_void,
            hdr: *const i32,
            part: *mut f32,
            att: *mut c_void,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_dflash_select(
            ids: *const i32,
            vals: *const f32,
            hp: *const f32,
            pred_cb: *const c_void,
            succ_cb: *const c_void,
            x: *const i32,
            drafts: *mut i32,
            qs: *mut c_void,
            params: *mut c_void,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_spec_accept(rc: *mut i32, ctl: *mut i32, n: c_int, stream: Stream)
        -> Error;
        pub fn quench6k_spec_sample_rows(
            ids: *const i32,
            vals: *const f32,
            k_list: c_int,
            n: c_int,
            rc: *mut i32,
            params: *mut c_void,
            qs: *const c_void,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_adapter_rank1(
            x: *const c_void,
            ldx: c_int,
            k: c_int,
            t: c_int,
            y: *mut f32,
            a: *const f32,
            b: *const f32,
            scale: *const f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_steer_max_rank() -> c_int;
        pub fn quench6k_steer(
            h: *mut f32,
            t: c_int,
            directions: *const f32,
            ranks: *const i32,
            masks: *const i32,
            norm_preserve: c_int,
            strength: *const f32,
            layer: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_draft_sketch_bytes(n: c_int) -> usize;
        pub fn quench6k_draft_slices(n: c_int) -> c_int;
        pub fn quench6k_build_draft_sketch(
            w: *const c_void,
            sketch: *mut c_void,
            n: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_draft_head_argmax(
            x: *const c_void,
            sketch: *const c_void,
            codes: *const c_void,
            scales: *const c_void,
            scale2: *const f32,
            ys: *mut f32,
            pick: *mut c_void,
            n: c_int,
            out: *mut i32,
            params: *mut c_void,
            q: *mut c_void,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_draft_picks() -> c_int;
        pub fn quench6k_nvfp4_dense_gemv(
            x: *const c_void,
            codes: *const c_void,
            scales: *const c_void,
            scale2: *const f32,
            y: *mut f32,
            n: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_qsa_split_floats(t: c_int) -> usize;
        pub fn quench6k_qsa_attention_split(
            q: *const f32,
            qg: *const f32,
            ld: c_int,
            kcache: *const c_void,
            vcache: *const c_void,
            sel: *const i32,
            start: *const i32,
            t: c_int,
            fp8: c_int,
            part: *mut f32,
            out: *mut c_void,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_route(
            logits: *const f32,
            ld: c_int,
            t: c_int,
            top_i: *mut i32,
            top_w: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_plan(
            top_i: *const i32,
            t: c_int,
            counts: *mut i32,
            cursor: *mut i32,
            offsets: *mut i32,
            tile_expert: *mut i32,
            tile_row: *mut i32,
            num_tiles: *mut i32,
            pair_row: *mut i32,
            tile_rows: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_gather(
            m: *const c_void,
            pair_row: *const i32,
            t: c_int,
            xs: *mut c_void,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_fp4_tile_rows() -> c_int;
        pub fn quench6k_hc_moe_combine_norm(
            h: *mut f32,
            yd: *const c_void,
            pair_row: *const i32,
            top_w: *const f32,
            sg: *const f32,
            ld_sg: c_int,
            sh: *const f32,
            inj: *const f32,
            n: *mut c_void,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gdn_conv_prep(
            x: *const f32,
            ldx: c_int,
            out: *mut f32,
            state: *mut f32,
            w: *const c_void,
            a: *const f32,
            b: *const f32,
            ldab: c_int,
            a_log: *const c_void,
            dt_bias: *const c_void,
            beta: *mut f32,
            g: *mut f32,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gemm_wide(
            x: *const c_void,
            ldx: c_int,
            w: *const c_void,
            ldw: c_int,
            scale: *const f32,
            y: *mut f32,
            ldy: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gemm_bf16_f32_split(
            fmt: c_int,
            x: *const c_void,
            ldx: c_int,
            w: *const c_void,
            ldw: c_int,
            scale: *const f32,
            y: *mut f32,
            ldy: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            accumulate: c_int,
            partial: *mut f32,
            splits: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_mxfp8_rows(
            x: *const c_void,
            rows: c_int,
            cols: c_int,
            ld: c_int,
            codes: *mut u8,
            scales: *mut u8,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gemm_mx8(
            a: *const u8,
            a_scales: *const u8,
            w: *const u8,
            w_scales: *const u8,
            y: *mut f32,
            ldy: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_fp4_gate_up(
            a: *const u8,
            a_scales: *const u8,
            a_rscale: *const f32,
            w_ptr: *const u64,
            s_ptr: *const u64,
            ws2: *const f32,
            u_ptr: *const u64,
            us_ptr: *const u64,
            us2: *const f32,
            offsets: *const i32,
            tile_expert: *const i32,
            tile_row: *const i32,
            num_tiles: *const i32,
            max_tiles: c_int,
            act: *mut c_void,
            n: c_int,
            k: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gdn_tc_scratch_floats(t: c_int) -> usize;
        pub fn quench6k_gdn_chunked_tc(
            qkv: *const f32,
            beta: *const f32,
            g: *const f32,
            state: *mut f32,
            out: *mut f32,
            t: c_int,
            scratch: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_hc_combine_norm(
            h: *mut f32,
            y: *const f32,
            inj: *const f32,
            n: *mut c_void,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_gemm_hc_up_mix(
            fmt: c_int,
            x: *const c_void,
            ldx: c_int,
            w: *const c_void,
            ldw: c_int,
            scale: *const f32,
            n: *const c_void,
            g: *const c_void,
            m: *mut c_void,
            rows: c_int,
            k: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_fp4_quant_rows(
            x: *const c_void,
            rows: c_int,
            k: c_int,
            codes: *mut u8,
            scales: *mut u8,
            rscale: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_fp4_quant_rows2(
            x: *const c_void,
            rows: c_int,
            k: c_int,
            codes: *mut u8,
            scales: *mut u8,
            rscale: *mut f32,
            codes2: *mut u8,
            scales2: *mut u8,
            codes3: *mut u8,
            scales3: *mut u8,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_fp4_gather2(
            codes: *const u8,
            scales: *const u8,
            rscale: *const f32,
            codes2: *const u8,
            scales2: *const u8,
            pair_row: *const i32,
            t: c_int,
            k: c_int,
            topk: c_int,
            gcodes: *mut u8,
            gscales: *mut u8,
            grscale: *mut f32,
            gcodes2: *mut u8,
            gscales2: *mut u8,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_fp4_gemm2(
            a: *const u8,
            a_scales: *const u8,
            a_rscale: *const f32,
            a2: *const u8,
            a2_scales: *const u8,
            a3: *const u8,
            a3_scales: *const u8,
            w_ptr: *const u64,
            s_ptr: *const u64,
            ws2: *const f32,
            offsets: *const i32,
            tile_expert: *const i32,
            tile_row: *const i32,
            num_tiles: *const i32,
            max_tiles: c_int,
            y: *mut f32,
            n: c_int,
            k: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_fp4_gather(
            codes: *const u8,
            scales: *const u8,
            rscale: *const f32,
            pair_row: *const i32,
            t: c_int,
            k: c_int,
            topk: c_int,
            gcodes: *mut u8,
            gscales: *mut u8,
            grscale: *mut f32,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_fp4_gemm(
            a: *const u8,
            a_scales: *const u8,
            a_rscale: *const f32,
            w_ptr: *const u64,
            s_ptr: *const u64,
            ws2: *const f32,
            offsets: *const i32,
            tile_expert: *const i32,
            tile_row: *const i32,
            num_tiles: *const i32,
            max_tiles: c_int,
            y: *mut c_void,
            n: c_int,
            k: c_int,
            out_bf16: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_combine_bf16(
            yd: *const c_void,
            pair_row: *const i32,
            top_w: *const f32,
            sg: *const f32,
            ld_sg: c_int,
            sh: *const f32,
            y: *mut f32,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_nvfp4_gemm(
            xs: *const c_void,
            w_ptr: *const u64,
            s_ptr: *const u64,
            ws2: *const f32,
            offsets: *const i32,
            tile_expert: *const i32,
            tile_row: *const i32,
            num_tiles: *const i32,
            max_tiles: c_int,
            y: *mut f32,
            n: c_int,
            k: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_swiglu(
            gate: *const f32,
            up: *const f32,
            ld: c_int,
            width: c_int,
            act: *mut c_void,
            count: usize,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_moe_combine(
            yd: *const f32,
            pair_row: *const i32,
            top_w: *const f32,
            sg: *const f32,
            ld_sg: c_int,
            sh: *const f32,
            y: *mut f32,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_ple_gate(
            kp: *const f32,
            h: *const f32,
            v: *const f32,
            wk: *const c_void,
            wq: *const c_void,
            wc: *const c_void,
            gv: *mut f32,
            xn: *mut f32,
            t: c_int,
            stream: Stream,
        ) -> Error;
        pub fn quench6k_ple_conv(
            gv: *const f32,
            xn: *const f32,
            w: *const c_void,
            state: *mut f32,
            h: *mut f32,
            t: c_int,
            rec: *mut f32,
            ctl: *const i32,
            defer: c_int,
            stream: Stream,
        ) -> Error;
    }
}

pub mod bf16;
pub mod flint;
pub mod hy4;
pub mod inkling;
pub mod kernels;
pub mod mistral5;
pub mod mistral5_vision;
pub mod muse;
pub mod muse_dflash;
pub mod muse_vision;
pub mod nemotron;

/// Runtime kernel variants (dev/KBENCH.md): tuning keys that kernel launchers read when they launch
/// (for CUDA graphs: at capture). Unset keys keep the engine's normal behaviour.
pub mod variants {
    /// Sets `key` (e.g. "gemv.warps") to `value` for launches from now on.
    pub fn set(key: &str, value: i32) {
        let k = std::ffi::CString::new(key).expect("variant key without NUL");
        unsafe { super::ffi::quench6k_set_variant(k.as_ptr(), value) }
    }

    /// Removes every key (including those from QUENCH6K_VARIANTS).
    pub fn clear() {
        unsafe { super::ffi::quench6k_clear_variants() }
    }

    /// The value of `key`, or `fallback` when it is not set.
    pub fn get(key: &str, fallback: i32) -> i32 {
        let k = std::ffi::CString::new(key).expect("variant key without NUL");
        unsafe { super::ffi::quench6k_variant_get(k.as_ptr(), fallback) }
    }
}

/// Converts a CUDA error code into a `Result`.
pub fn check(err: ffi::Error, what: &str) -> Result<()> {
    if err == ffi::SUCCESS {
        return Ok(());
    }
    // A failed runtime call also sets the thread's last error, which the next kernel launch would report
    // as its own (launches return cudaGetLastError()). Reported here, it is cleared; sticky errors stay.
    unsafe { ffi::cudaGetLastError() };
    let message = unsafe { CStr::from_ptr(ffi::cudaGetErrorString(err)) }.to_string_lossy();
    bail!("{what}: CUDA error {err}: {message}")
}

pub fn set_device(device: i32) -> Result<()> {
    check(unsafe { ffi::cudaSetDevice(device) }, "cudaSetDevice")
}

pub fn synchronize() -> Result<()> {
    check(
        unsafe { ffi::cudaDeviceSynchronize() },
        "cudaDeviceSynchronize",
    )
}

/// Brackets the region an external profiler (`ncu --profile-from-start off`) collects.
pub fn profiler_start() -> Result<()> {
    check(unsafe { ffi::cudaProfilerStart() }, "cudaProfilerStart")
}

pub fn profiler_stop() -> Result<()> {
    check(unsafe { ffi::cudaProfilerStop() }, "cudaProfilerStop")
}

/// Free and total device memory in bytes.
pub fn mem_info() -> Result<(usize, usize)> {
    let (mut free, mut total) = (0, 0);
    check(
        unsafe { ffi::cudaMemGetInfo(&mut free, &mut total) },
        "cudaMemGetInfo",
    )?;
    Ok((free, total))
}

/// Device memory held by this process's allocations ([`DeviceBuffer`]s and the mapped part of
/// [`VmBuffer`]s), by what they were allocated for. Memory the driver allocates on its own (the
/// context, modules, CUDA graphs) is not counted.
pub mod accounting {
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

    /// What an allocation is for: the kind current when it was made ([`scope`]).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    pub enum Kind {
        /// Everything else (workspaces, sequence states, caches).
        Other = 0,
        /// What a model load keeps: weights, drafters, vision towers, tables built at load.
        Weights = 1,
    }

    static BYTES: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
    static CURRENT: AtomicU8 = AtomicU8::new(Kind::Other as u8);

    pub(crate) fn current() -> Kind {
        match CURRENT.load(Ordering::Relaxed) {
            1 => Kind::Weights,
            _ => Kind::Other,
        }
    }

    pub(crate) fn add(kind: Kind, bytes: usize) {
        BYTES[kind as usize].fetch_add(bytes, Ordering::Relaxed);
    }

    pub(crate) fn sub(kind: Kind, bytes: usize) {
        BYTES[kind as usize].fetch_sub(bytes, Ordering::Relaxed);
    }

    /// Live bytes of `kind`.
    pub fn bytes(kind: Kind) -> usize {
        BYTES[kind as usize].load(Ordering::Relaxed)
    }

    /// Live bytes of every kind.
    pub fn total() -> usize {
        BYTES.iter().map(|b| b.load(Ordering::Relaxed)).sum()
    }

    /// Allocations made until the guard drops count as `kind` (process-wide: the loads it brackets may
    /// allocate on other threads).
    pub fn scope(kind: Kind) -> Scope {
        Scope(CURRENT.swap(kind as u8, Ordering::Relaxed))
    }

    pub struct Scope(u8);

    impl Drop for Scope {
        fn drop(&mut self) {
            CURRENT.store(self.0, Ordering::Relaxed);
        }
    }
}

/// An owned device allocation.
pub struct DeviceBuffer {
    ptr: *mut c_void,
    bytes: usize,
    kind: accounting::Kind,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn new(bytes: usize) -> Result<Self> {
        let mut ptr = null_mut();
        check(
            unsafe { ffi::cudaMalloc(&mut ptr, bytes.max(1)) },
            "cudaMalloc",
        )
        .map_err(|e| e.context(format!("allocating {bytes} device bytes")))?;
        let kind = accounting::current();
        accounting::add(kind, bytes);
        Ok(Self { ptr, bytes, kind })
    }

    /// Allocates and zero-fills.
    pub fn zeroed(bytes: usize) -> Result<Self> {
        let b = Self::new(bytes)?;
        check(
            unsafe { ffi::cudaMemsetAsync(b.ptr, 0, bytes, null_mut()) },
            "cudaMemset",
        )?;
        synchronize()?;
        Ok(b)
    }

    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn addr(&self) -> u64 {
        self.ptr as u64
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        unsafe { ffi::cudaFree(self.ptr) };
        accounting::sub(self.kind, self.bytes);
    }
}

/// A device buffer whose address range is reserved for its full size and backed by physical memory on
/// demand ([`map_to`](Self::map_to)), in chunks that [`unmap_to`](Self::unmap_to) releases again.
/// Addresses stay fixed, so CUDA graphs that use the buffer remain valid; only the mapped bytes may be
/// accessed.
pub struct VmBuffer {
    base: u64,
    bytes: usize,
    reserved: usize,
    /// Mapped chunks in address order: (offset, bytes, physical allocation).
    chunks: Vec<(usize, usize, u64)>,
    kind: accounting::Kind,
}

unsafe impl Send for VmBuffer {}
unsafe impl Sync for VmBuffer {}

/// Largest physical allocation a growable buffer maps at once (its release granularity).
const VM_PIECE: usize = 8 << 20;

/// Driver API result codes.
const CU_ERROR_OUT_OF_MEMORY: c_int = 2;

fn vm_check(r: c_int, what: &str) -> Result<()> {
    match r {
        0 => Ok(()),
        CU_ERROR_OUT_OF_MEMORY => bail!("{what}: out of memory"),
        r => bail!("{what}: CUDA driver error {r}"),
    }
}

/// Physical allocation granularity of growable buffers.
pub fn vm_granularity() -> Result<usize> {
    static G: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if let Some(&g) = G.get() {
        return Ok(g);
    }
    let mut g = 0;
    vm_check(
        unsafe { ffi::quench6k_vm_granularity(&mut g) },
        "cuMemGetAllocationGranularity",
    )?;
    Ok(*G.get_or_init(|| g.max(1)))
}

impl VmBuffer {
    /// Reserves addresses for `bytes`; nothing is mapped yet.
    pub fn reserve(bytes: usize) -> Result<Self> {
        let reserved = bytes.max(1).next_multiple_of(vm_granularity()?);
        let mut base = 0;
        vm_check(
            unsafe { ffi::quench6k_vm_reserve(reserved, &mut base) },
            "cuMemAddressReserve",
        )?;
        Ok(Self {
            base,
            bytes,
            reserved,
            chunks: Vec::new(),
            kind: accounting::current(),
        })
    }

    pub fn addr(&self) -> u64 {
        self.base
    }

    /// The buffer's full size (mapped or not).
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Bytes from the start that are backed by physical memory.
    pub fn mapped(&self) -> usize {
        self.chunks.last().map_or(0, |&(o, b, _)| o + b)
    }

    /// Backs at least the first `bytes` (up to the full size) with physical memory. Fails with an error
    /// containing "out of memory" when the device is full (what was mapped before stays mapped).
    pub fn map_to(&mut self, bytes: usize) -> Result<()> {
        let want = bytes
            .min(self.bytes)
            .next_multiple_of(vm_granularity()?)
            .min(self.reserved);
        let have = self.mapped();
        if want <= have {
            return Ok(());
        }
        // In pieces, so that unmap_to can release memory near the end again.
        let piece = VM_PIECE.next_multiple_of(vm_granularity()?);
        let mut at = have;
        while at < want {
            let bytes = piece.min(want - at);
            let mut handle = 0;
            vm_check(
                unsafe { ffi::quench6k_vm_map(self.base + at as u64, bytes, &mut handle) },
                "mapping device memory",
            )?;
            self.chunks.push((at, bytes, handle));
            accounting::add(self.kind, bytes);
            at += bytes;
        }
        Ok(())
    }

    /// Releases the chunks that lie entirely past the first `bytes`. The device must not be using
    /// them (synchronize first).
    pub fn unmap_to(&mut self, bytes: usize) -> Result<()> {
        while let Some(&(o, b, h)) = self.chunks.last() {
            if o < bytes {
                break;
            }
            vm_check(
                unsafe { ffi::quench6k_vm_unmap(self.base + o as u64, b, h) },
                "unmapping device memory",
            )?;
            self.chunks.pop();
            accounting::sub(self.kind, b);
        }
        Ok(())
    }
}

impl Drop for VmBuffer {
    fn drop(&mut self) {
        let _ = self.unmap_to(0);
        unsafe { ffi::quench6k_vm_free(self.base, self.reserved) };
    }
}

/// Page-locked host memory.
pub struct PinnedBuffer {
    ptr: *mut u8,
    bytes: usize,
}

unsafe impl Send for PinnedBuffer {}
// Shared access only exposes immutable slices. Mutation requires &mut self or an unsafe raw-pointer
// operation whose caller must enforce CUDA transfer lifetimes, just as for DeviceBuffer.
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    pub fn new(bytes: usize) -> Result<Self> {
        let mut ptr = null_mut();
        check(
            unsafe { ffi::cudaHostAlloc(&mut ptr, bytes, ffi::HOST_ALLOC_PORTABLE) },
            "cudaHostAlloc",
        )?;
        Ok(Self {
            ptr: ptr.cast(),
            bytes,
        })
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.bytes) }
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        unsafe { ffi::cudaFreeHost(self.ptr.cast()) };
    }
}

pub struct Stream(ffi::Stream);

unsafe impl Send for Stream {}

impl Stream {
    pub fn new() -> Result<Self> {
        let mut stream = null_mut();
        check(
            unsafe { ffi::cudaStreamCreateWithFlags(&mut stream, ffi::STREAM_NON_BLOCKING) },
            "cudaStreamCreate",
        )?;
        Ok(Self(stream))
    }

    /// A non-blocking stream of the device's greatest priority: the block scheduler starts pending blocks of
    /// its work before those of default-priority streams. CUDA graphs keep a captured kernel's priority only
    /// when captured with [`Graph::capture_prio`].
    pub fn high_priority() -> Result<Self> {
        let (mut least, mut greatest) = (0, 0);
        check(
            unsafe { ffi::cudaDeviceGetStreamPriorityRange(&mut least, &mut greatest) },
            "cudaDeviceGetStreamPriorityRange",
        )?;
        let mut stream = null_mut();
        check(
            unsafe {
                ffi::cudaStreamCreateWithPriority(&mut stream, ffi::STREAM_NON_BLOCKING, greatest)
            },
            "cudaStreamCreateWithPriority",
        )?;
        Ok(Self(stream))
    }

    pub fn raw(&self) -> ffi::Stream {
        self.0
    }

    /// Makes later work on this stream wait for `event` (recorded on another stream).
    pub fn wait(&self, event: &Event) -> Result<()> {
        check(
            unsafe { ffi::cudaStreamWaitEvent(self.0, event.0, 0) },
            "cudaStreamWaitEvent",
        )
    }

    pub fn synchronize(&self) -> Result<()> {
        check(
            unsafe { ffi::cudaStreamSynchronize(self.0) },
            "cudaStreamSynchronize",
        )
    }

    pub fn memset(&self, dst: u64, value: u8, bytes: usize) -> Result<()> {
        check(
            unsafe { ffi::cudaMemsetAsync(dst as *mut c_void, value as c_int, bytes, self.0) },
            "cudaMemsetAsync",
        )
    }

    /// Enqueues a host-to-device copy from pageable memory (synchronous with respect to `src`).
    pub fn upload_to<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        unsafe { self.copy_h2d(dst, src.as_ptr().cast(), std::mem::size_of_val(src))? };
        self.synchronize()
    }

    /// Enqueues a host-to-device copy. The caller keeps `src` alive and unmodified until the copy completes.
    pub unsafe fn copy_h2d(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        check(
            unsafe {
                ffi::cudaMemcpyAsync(
                    dst as *mut c_void,
                    src.cast(),
                    bytes,
                    ffi::MEMCPY_HOST_TO_DEVICE,
                    self.0,
                )
            },
            "cudaMemcpyAsync H2D",
        )
    }

    pub fn upload<T: Copy>(&self, dst: &DeviceBuffer, src: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(src);
        anyhow::ensure!(
            bytes <= dst.bytes(),
            "upload of {bytes} bytes into a {}-byte buffer",
            dst.bytes()
        );
        unsafe { self.copy_h2d(dst.addr(), src.as_ptr().cast(), bytes)? };
        self.synchronize()
    }

    pub fn download<T: Copy + Default>(&self, src: u64, count: usize) -> Result<Vec<T>> {
        let mut out = vec![T::default(); count];
        unsafe {
            self.copy_d2h(
                out.as_mut_ptr().cast(),
                src,
                count * std::mem::size_of::<T>(),
            )?
        };
        self.synchronize()?;
        Ok(out)
    }

    /// Enqueues a device-to-device copy.
    pub fn copy_d2d(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        check(
            unsafe {
                ffi::cudaMemcpyAsync(
                    dst as *mut c_void,
                    src as *const c_void,
                    bytes,
                    ffi::MEMCPY_DEVICE_TO_DEVICE,
                    self.0,
                )
            },
            "cudaMemcpyAsync D2D",
        )
    }

    /// Enqueues a device-to-host copy. The caller keeps `dst` alive until the copy completes.
    pub unsafe fn copy_d2h(&self, dst: *mut u8, src: u64, bytes: usize) -> Result<()> {
        check(
            unsafe {
                ffi::cudaMemcpyAsync(
                    dst.cast(),
                    src as *const c_void,
                    bytes,
                    ffi::MEMCPY_DEVICE_TO_HOST,
                    self.0,
                )
            },
            "cudaMemcpyAsync D2H",
        )
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { ffi::cudaStreamDestroy(self.0) };
    }
}

pub struct Event(ffi::Event);

unsafe impl Send for Event {}

impl Event {
    pub fn new() -> Result<Self> {
        let mut event = null_mut();
        check(
            unsafe { ffi::cudaEventCreateWithFlags(&mut event, ffi::EVENT_DISABLE_TIMING) },
            "cudaEventCreate",
        )?;
        Ok(Self(event))
    }

    pub fn record(&self, stream: &Stream) -> Result<()> {
        check(
            unsafe { ffi::cudaEventRecord(self.0, stream.raw()) },
            "cudaEventRecord",
        )
    }

    pub fn synchronize(&self) -> Result<()> {
        check(
            unsafe { ffi::cudaEventSynchronize(self.0) },
            "cudaEventSynchronize",
        )
    }
}

impl Event {
    /// An event that records timestamps.
    pub fn timing() -> Result<Self> {
        let mut event = null_mut();
        check(
            unsafe { ffi::cudaEventCreateWithFlags(&mut event, 0) },
            "cudaEventCreate",
        )?;
        Ok(Self(event))
    }

    /// Milliseconds between two recorded timing events.
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f32> {
        let mut ms = 0f32;
        check(
            unsafe { ffi::cudaEventElapsedTime(&mut ms, start.0, end.0) },
            "cudaEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        unsafe { ffi::cudaEventDestroy(self.0) };
    }
}

/// An instantiated CUDA graph captured from work enqueued on a stream.
pub struct Graph {
    graph: *mut c_void,
    exec: *mut c_void,
}

unsafe impl Send for Graph {}

impl Graph {
    /// Captures everything `body` enqueues on `stream` (which must not synchronize) into a graph.
    pub fn capture(stream: &Stream, body: impl FnOnce(&Stream) -> Result<()>) -> Result<Self> {
        Self::capture_flags(stream, 0, body)
    }

    /// [`Graph::capture`], the graph running each kernel at the priority of the stream it was captured on
    /// (see [`Stream::high_priority`]) instead of the priority of the stream it is launched into.
    pub fn capture_prio(stream: &Stream, body: impl FnOnce(&Stream) -> Result<()>) -> Result<Self> {
        const USE_NODE_PRIORITY: u64 = 8;
        Self::capture_flags(stream, USE_NODE_PRIORITY, body)
    }

    fn capture_flags(
        stream: &Stream,
        flags: u64,
        body: impl FnOnce(&Stream) -> Result<()>,
    ) -> Result<Self> {
        const THREAD_LOCAL: c_int = 1;
        check(
            unsafe { ffi::cudaStreamBeginCapture(stream.raw(), THREAD_LOCAL) },
            "cudaStreamBeginCapture",
        )?;
        let result = body(stream);
        let mut graph = null_mut();
        let end = check(
            unsafe { ffi::cudaStreamEndCapture(stream.raw(), &mut graph) },
            "cudaStreamEndCapture",
        );
        result?;
        end?;
        let mut exec = null_mut();
        if let Err(e) = check(
            unsafe { ffi::cudaGraphInstantiateWithFlags(&mut exec, graph, flags) },
            "cudaGraphInstantiate",
        ) {
            unsafe { ffi::cudaGraphDestroy(graph) };
            return Err(e);
        }
        Ok(Self { graph, exec })
    }

    pub fn launch(&self, stream: &Stream) -> Result<()> {
        check(
            unsafe { ffi::cudaGraphLaunch(self.exec, stream.raw()) },
            "cudaGraphLaunch",
        )
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            ffi::cudaGraphExecDestroy(self.exec);
            ffi::cudaGraphDestroy(self.graph);
        }
    }
}

/// Wrapping sum of the little-endian u32 words of `bytes` device bytes at `addr` (tail zero-padded).
pub fn device_checksum(addr: u64, bytes: usize, stream: &Stream) -> Result<u64> {
    let out = DeviceBuffer::new(8)?;
    check(
        unsafe {
            ffi::quench6k_checksum(addr as *const c_void, bytes, out.ptr().cast(), stream.raw())
        },
        "quench6k_checksum",
    )?;
    let mut sum = 0u64;
    unsafe { stream.copy_d2h((&mut sum as *mut u64).cast(), out.addr(), 8)? };
    stream.synchronize()?;
    Ok(sum)
}

/// Host twin of [`device_checksum`].
pub fn host_checksum(bytes: &[u8]) -> u64 {
    let mut chunks = bytes.chunks_exact(4);
    let mut sum = 0u64;
    for word in &mut chunks {
        sum = sum.wrapping_add(u32::from_le_bytes(word.try_into().unwrap()) as u64);
    }
    let mut tail = [0u8; 4];
    tail[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
    sum.wrapping_add(u32::from_le_bytes(tail) as u64)
}
