//! DFlash2 draft model. It guesses several tokens in one pass from hidden states
//! of the target, whose embeddings and output head it shares.

use breeze_models::SLIDING;
use breeze_models::muse_glimmer::config::MuseGlimmerConfig;
use breeze_models::muse_glimmer::weights::MuseMatrix;

use super::{
    Attention, Batch, GpuRunner, HeadLayout, KvCache, Pipelines, Projection, VERIFY_BATCH,
    bind_buffers, bind_heads, create_buffer, lane_pipeline, record_op, record_pass, record_rows,
    storage_usage, tiled_attention, uniform_buffer, upload_f32,
};
use crate::backend::BackendError;
use crate::generate::PREFILL_BATCH;
use crate::muse_draft::{
    DRAFT_KV_HEADS, DraftLayerWeights, DraftWeights, SELECTOR_RANK, SelectorWeights,
};
use breeze_msl::AttentionLayout;

const CAPTURE_SOURCE: &str = include_str!("../../shaders/capture.wgsl");
const BLOCK_CONV_SOURCE: &str = concat!(
    include_str!("../../shaders/batch.wgsl"),
    include_str!("../../shaders/block_conv.wgsl")
);

struct BlockConv {
    offsets: Projection,
    before: wgpu::BindGroup,
    after: wgpu::BindGroup,
}

struct DraftLayer {
    attention_norm: wgpu::BindGroup,
    attention_conv: BlockConv,
    qkv: Projection,
    cache: KvCache,
    qk: wgpu::BindGroup,
    attention: wgpu::BindGroup,
    o_proj: Projection,
    mlp_norm: wgpu::BindGroup,
    mlp_conv: BlockConv,
    gate_up: Projection,
    down: Projection,
}

pub(super) struct DraftGpu {
    capture: wgpu::ComputePipeline,
    conv: wgpu::ComputePipeline,
    attention: Attention,
    /// Stands for each token that a pass guesses.
    pub(super) mask_token: u32,
    /// Target layers whose inputs the model reads.
    captures: Vec<(usize, wgpu::BindGroup)>,
    features: Projection,
    feature_norm: wgpu::BindGroup,
    layers: Vec<DraftLayer>,
    final_norm: wgpu::BindGroup,
    selector: Projection,
    pub(super) selector_weights: SelectorWeights,
    pub(super) gates: wgpu::Buffer,
    num_heads: u32,
    /// Leading rows of the attention projection that hold keys and values.
    kv_rows: u32,
    /// Workgroups that cover the channels of one hidden state.
    hidden_groups: u32,
}

impl DraftGpu {
    pub(super) fn new(
        runner: &GpuRunner,
        config: &MuseGlimmerConfig,
        weights: DraftWeights,
        slots: usize,
    ) -> Result<Self, BackendError> {
        let (device, queue) = (&runner.device, &runner.queue);
        let (pipelines, shared) = (&runner.pipelines, &runner.shared);
        if !pipelines.native {
            return Err(BackendError::Budget(String::from(
                "a draft model on Metal requires a Q4_K Muse model",
            )));
        }
        let hidden = config.hidden_size();
        let head_dim = config.head_dim();
        let num_heads = config.num_attention_heads();
        let q_dim = num_heads * head_dim;
        let kv_dim = DRAFT_KV_HEADS * head_dim;
        let sources = weights.target_layers.len();
        let captured = sources * hidden;
        let storage =
            |floats: usize| create_buffer(device, queue, floats * 4, storage_usage(), &[]);
        let project = |matrices: &[&MuseMatrix], columns, input, output| {
            let buffers = [input, &shared.packed, output];
            Projection::new(device, queue, pipelines, matrices, columns, buffers)
        };
        let norm = |input, weight: &[f32], output| {
            let weight = upload_f32(device, queue, weight);
            let params = &shared.final_norm_params;
            let buffers = [input, &weight, input, output, params, &shared.batch];
            bind_buffers(device, &pipelines.norm_layout, &buffers)
        };

        let feature_rows = storage(captured * PREFILL_BATCH);
        let packed_features = storage(captured / 2 * PREFILL_BATCH);
        let captures = (0..sources).map(|index| {
            let params = [hidden, index, sources].map(|value| value as u32);
            let params = uniform_buffer(device, queue, &params);
            let buffers = [&shared.hidden0, &feature_rows, &params];
            bind_buffers(device, &pipelines.silu_layout, &buffers)
        });
        let offsets = storage(hidden / 4 * VERIFY_BATCH);
        let before = uniform_buffer(device, queue, &[hidden as u32, 0, 0]);
        let after = uniform_buffer(device, queue, &[hidden as u32, 1, 1]);
        let conv = |learned: &[f32], predict: &MuseMatrix, [input, residual, output]: [&_; 3]| {
            let learned = upload_f32(device, queue, learned);
            let normed = &shared.normed;
            let mix = |input, residual, output, params| {
                let buffers = [
                    input,
                    &learned,
                    residual,
                    &offsets,
                    output,
                    params,
                    &shared.batch,
                    &shared.tiles[SLIDING],
                ];
                bind_buffers(device, &pipelines.attn_layout, &buffers)
            };
            Ok::<_, BackendError>(BlockConv {
                offsets: project(&[predict], hidden, normed, &offsets)?,
                before: mix(normed, normed, &shared.pre_mlp, &before),
                after: mix(input, residual, output, &after),
            })
        };
        let stride = q_dim + 2 * kv_dim;
        let qkv = storage(stride * PREFILL_BATCH);
        let layer = |weights: &DraftLayerWeights| {
            let heads = HeadLayout {
                qkv: &qkv,
                stride,
                qk_weights: &upload_f32(device, queue, &weights.qk_norm),
                kv_heads: DRAFT_KV_HEADS,
                window: config.sliding_window().min(slots),
                slots,
                tiles: &shared.tiles[SLIDING],
                theta: config.layer_rope_theta()[0],
            };
            let (cache, [qk, attention]) =
                bind_heads(device, queue, pipelines, shared, config, &heads);
            Ok::<_, BackendError>(DraftLayer {
                attention_norm: norm(&shared.hidden0, &weights.attention_norm, &shared.normed),
                attention_conv: conv(
                    &weights.attention_conv,
                    &weights.attention_conv_offsets,
                    [&shared.projected, &shared.hidden0, &shared.hidden1],
                )?,
                qkv: project(
                    &[&weights.k_proj, &weights.v_proj, &weights.q_proj],
                    hidden,
                    &shared.pre_mlp,
                    &qkv,
                )?,
                cache,
                qk,
                attention,
                o_proj: project(
                    &[&weights.o_proj],
                    q_dim,
                    &shared.attention,
                    &shared.projected,
                )?,
                mlp_norm: norm(&shared.hidden1, &weights.mlp_norm, &shared.normed),
                mlp_conv: conv(
                    &weights.mlp_conv,
                    &weights.mlp_conv_offsets,
                    [&shared.down, &shared.hidden1, &shared.hidden0],
                )?,
                gate_up: project(
                    &[&weights.mlp_gate, &weights.mlp_up],
                    hidden,
                    &shared.pre_mlp,
                    &shared.gate_up,
                )?,
                down: project(
                    &[&weights.mlp_down],
                    config.intermediate_size(),
                    &shared.activated,
                    &shared.down,
                )?,
            })
        };
        let gates = create_buffer(
            device,
            queue,
            SELECTOR_RANK * VERIFY_BATCH * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_READ,
            &[],
        );
        let attention = AttentionLayout {
            f16_cache: pipelines.f16_cache,
            lanes: true,
            draft: true,
        };
        let pipeline = |source: &str, entry: &str, layout: &wgpu::BindGroupLayout| {
            lane_pipeline(device, true, source, entry, layout)
        };
        Ok(Self {
            capture: pipeline(CAPTURE_SOURCE, "capture", &pipelines.silu_layout)?,
            conv: pipeline(BLOCK_CONV_SOURCE, "block_conv", &pipelines.attn_layout)?,
            attention: tiled_attention(device, &pipelines.attn_layout, &attention),
            mask_token: weights.mask_token,
            captures: weights.target_layers.into_iter().zip(captures).collect(),
            features: Projection::new(
                device,
                queue,
                pipelines,
                &[&weights.features],
                captured,
                [&feature_rows, &packed_features, &shared.projected],
            )?,
            feature_norm: norm(&shared.projected, &weights.feature_norm, &shared.pre_mlp),
            layers: weights.layers.iter().map(layer).collect::<Result<_, _>>()?,
            final_norm: norm(&shared.hidden0, &weights.final_norm, &shared.normed),
            selector: project(&[&weights.selector.hidden], hidden, &shared.normed, &gates)?,
            selector_weights: weights.selector,
            gates,
            num_heads: num_heads as u32,
            kv_rows: 2 * kv_dim as u32,
            hidden_groups: (hidden as u32).div_ceil(4 * 256),
        })
    }

    pub(super) fn projections(&self) -> impl Iterator<Item = &Projection> {
        let layers = self.layers.iter().flat_map(|layer| {
            [
                &layer.attention_conv.offsets,
                &layer.qkv,
                &layer.o_proj,
                &layer.mlp_conv.offsets,
                &layer.gate_up,
                &layer.down,
            ]
        });
        layers.chain([&self.features, &self.selector])
    }

    pub(super) fn caches(&self) -> impl Iterator<Item = &KvCache> {
        self.layers.iter().map(|layer| &layer.cache)
    }

    /// Keeps the hidden states that enter a target layer.
    pub(super) fn record_capture(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        target_layer: usize,
        batch: u32,
    ) {
        for (_, bind) in self
            .captures
            .iter()
            .filter(|(layer, _)| *layer == target_layer)
        {
            record_pass(pass, &self.capture, bind, self.hidden_groups, batch);
        }
    }

    /// Turns the captured hidden states into keys and values for later drafts.
    pub(super) fn record_context(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        pipelines: &Pipelines,
        batch: &Batch,
    ) {
        let tokens = batch.tokens;
        record_op(pass, pipelines, &self.features, tokens);
        record_pass(pass, &pipelines.norm, &self.feature_norm, 1, tokens);
        let kv_heads = DRAFT_KV_HEADS as u32;
        for layer in &self.layers {
            record_rows(pass, pipelines, &layer.qkv, self.kv_rows, tokens);
            record_pass(pass, &pipelines.qk, &layer.qk, kv_heads, batch.rows());
        }
    }

    /// Runs the layers on one block for each text and leaves the hidden states ready for
    /// the output head.
    pub(super) fn record_blocks(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        pipelines: &Pipelines,
        silu: (&wgpu::BindGroup, u32),
        blocks: &Batch,
    ) {
        let batch = blocks.tokens;
        let conv = |pass: &mut wgpu::ComputePass<'_>, bind| {
            record_pass(pass, &self.conv, bind, self.hidden_groups, blocks.rows());
        };
        for layer in &self.layers {
            record_pass(pass, &pipelines.norm, &layer.attention_norm, 1, batch);
            record_op(pass, pipelines, &layer.attention_conv.offsets, batch);
            conv(pass, &layer.attention_conv.before);
            record_op(pass, pipelines, &layer.qkv, batch);
            let qk_groups = self.num_heads + DRAFT_KV_HEADS as u32;
            record_pass(pass, &pipelines.qk, &layer.qk, qk_groups, blocks.rows());
            self.attention
                .record(pass, &layer.attention, self.num_heads, blocks);
            record_op(pass, pipelines, &layer.o_proj, batch);
            conv(pass, &layer.attention_conv.after);
            record_pass(pass, &pipelines.norm, &layer.mlp_norm, 1, batch);
            record_op(pass, pipelines, &layer.mlp_conv.offsets, batch);
            conv(pass, &layer.mlp_conv.before);
            record_op(pass, pipelines, &layer.gate_up, batch);
            record_pass(pass, &pipelines.silu, silu.0, silu.1, batch);
            record_op(pass, pipelines, &layer.down, batch);
            conv(pass, &layer.mlp_conv.after);
        }
        record_pass(pass, &pipelines.norm, &self.final_norm, 1, batch);
        record_op(pass, pipelines, &self.selector, batch);
    }
}
