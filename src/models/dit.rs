use crate::layers;
use anyhow::Result;
use mlx_rs::Array;
use mlx_rs::Dtype;
use mlx_rs::builder::Builder;
use mlx_rs::error::Exception;
use mlx_rs::fast::scaled_dot_product_attention;
use mlx_rs::macros::ModuleParameters;
use mlx_rs::module::{Module, Param};
use mlx_rs::nn::{self, Linear, RmsNorm};
use mlx_rs::ops::{arange, broadcast_to, concatenate_axis, split_sections, zeros_dtype};

#[derive(Debug, Clone, ModuleParameters)]
pub(crate) struct DitModel {
    #[param]
    input_pos: Param<Array>,
    #[param]
    cond_projection: Linear,
    #[param]
    cond_x_merge_linear: Linear,
    #[param]
    final_mlp: FinalMlp,
    #[param]
    t_embedder: TimestepEmbedder,
    #[param]
    transformer: DitTransformer,
}

impl DitModel {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_tensor(
        &mut self,
        x: &Array,
        prompt_x: &Array,
        t: &Array,
        style: &Array,
        cond: &Array,
        style_r: &Array,
        seq_len: i32,
        cfg_rate: f32,
    ) -> Result<Array> {
        let stacked_x = concatenate_axis(&[x.clone(), x.clone()], 0)?;
        let stacked_prompt_x = concatenate_axis(
            &[
                prompt_x.clone(),
                zeros_dtype(&[1, 128, seq_len], Dtype::Float16)?,
            ],
            0,
        )?;
        let stacked_dphi = self
            .forward(DitInput {
                x: &stacked_x,
                prompt_x: &stacked_prompt_x,
                t,
                style,
                cond,
                style_r,
            })
            .map_err(anyhow::Error::from)?;
        cfm_cfg_dphi(&stacked_dphi, cfg_rate).map_err(Into::into)
    }

    pub(super) fn new() -> Result<Self, Exception> {
        let input_pos = (0..16_384).map(i64::from).collect::<Vec<_>>();
        Ok(Self {
            input_pos: Param::new(Array::from_slice(&input_pos, &[16_384])),
            cond_projection: layers::linear(768, 768, true)?,
            cond_x_merge_linear: layers::linear(1216, 768, true)?,
            final_mlp: FinalMlp::new()?,
            t_embedder: TimestepEmbedder::new()?,
            transformer: DitTransformer::new()?,
        })
    }

    fn build_x_in(
        &mut self,
        x: &Array,
        prompt_x: &Array,
        style: &Array,
        cond: &Array,
        style_r: &Array,
    ) -> Result<Array, Exception> {
        let batch = x.dim(0);
        let time = x.dim(2);
        let cond = self.cond_projection.forward(cond)?;
        let x = x.transpose_axes(&[0, 2, 1])?;
        let prompt_x = prompt_x.transpose_axes(&[0, 2, 1])?;
        let x_in = concatenate_axis(&[x, prompt_x, cond], -1)?;
        let style_seq = broadcast_to(&style.reshape(&[batch, 1, 192])?, &[batch, time, 192])?;
        concatenate_axis(&[x_in, style_seq.add(style_r)?], -1)
    }

    fn final_mlp(&mut self, x: &Array) -> Result<Array, Exception> {
        self.final_mlp.forward(x)
    }
}

struct DitInput<'a> {
    x: &'a Array,
    prompt_x: &'a Array,
    t: &'a Array,
    style: &'a Array,
    cond: &'a Array,
    style_r: &'a Array,
}

impl Module<DitInput<'_>> for DitModel {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, input: DitInput<'_>) -> Result<Self::Output, Self::Error> {
        let t1 = self.t_embedder.forward(input.t)?;
        let x_in = self.build_x_in(
            input.x,
            input.prompt_x,
            input.style,
            input.cond,
            input.style_r,
        )?;
        let x_merged = self.cond_x_merge_linear.forward(&x_in)?;
        let x_res = self.transformer.forward(TransformerInput {
            x: &x_merged,
            t1: &t1,
        })?;
        self.final_mlp(&x_res)?.transpose_axes(&[0, 2, 1])
    }

    fn training_mode(&mut self, mode: bool) {
        self.cond_projection.training_mode(mode);
        self.cond_x_merge_linear.training_mode(mode);
        self.final_mlp.training_mode(mode);
        self.t_embedder.training_mode(mode);
        self.transformer.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct TimestepEmbedder {
    #[param]
    mlp: TimestepMlp,
    #[param]
    freqs: Param<Array>,
}

impl TimestepEmbedder {
    fn new() -> Result<Self, Exception> {
        let half = 128;
        let freqs = arange::<_, f32>(0, half, None)?
            .multiply(Array::from_f32(-(10000.0f32).ln() / half as f32))?
            .exp()?;
        Ok(Self {
            mlp: TimestepMlp::new()?,
            freqs: Param::new(freqs),
        })
    }

    fn forward(&mut self, t: &Array) -> Result<Array, Exception> {
        let x = timestep_embedding(t, &self.freqs.value)?;
        self.mlp.forward(&x)
    }

    fn training_mode(&mut self, mode: bool) {
        self.mlp.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct DitTransformer {
    #[param]
    layers: Vec<DitTransformerLayer>,
    #[param]
    norm: AdaLayerNorm,
}

impl DitTransformer {
    fn new() -> Result<Self, Exception> {
        let mut layers = Vec::with_capacity(17);
        for layer in 0..17 {
            layers.push(DitTransformerLayer::new(layer > 8)?);
        }
        Ok(Self {
            layers,
            norm: AdaLayerNorm::new()?,
        })
    }
}

struct TransformerInput<'a> {
    x: &'a Array,
    t1: &'a Array,
}

impl Module<TransformerInput<'_>> for DitTransformer {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, input: TransformerInput<'_>) -> Result<Self::Output, Self::Error> {
        let c = input.t1.expand_dims(1)?;
        let mut x = input.x.clone();
        let mut skip_list = Vec::new();

        for (index, layer) in self.layers.iter_mut().enumerate() {
            let skip = if index > 8 { skip_list.pop() } else { None };
            x = layer.forward(TransformerLayerInput {
                x: &x,
                c: &c,
                skip: skip.as_ref(),
            })?;
            if index < 8 {
                skip_list.push(x.clone());
            }
        }

        self.norm.forward(AdaLayerNormInput { x: &x, c: &c })
    }

    fn training_mode(&mut self, mode: bool) {
        for layer in &mut self.layers {
            layer.training_mode(mode);
        }
        self.norm.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct DitTransformerLayer {
    #[param]
    skip_in_linear: Option<Linear>,
    #[param]
    attention_norm: AdaLayerNorm,
    #[param]
    attention: Attention,
    #[param]
    ffn_norm: AdaLayerNorm,
    #[param]
    feed_forward: FeedForward,
}

impl DitTransformerLayer {
    fn new(with_skip: bool) -> Result<Self, Exception> {
        let skip_in_linear = if with_skip {
            Some(layers::linear(1536, 768, true)?)
        } else {
            None
        };
        Ok(Self {
            skip_in_linear,
            attention_norm: AdaLayerNorm::new()?,
            attention: Attention::new()?,
            ffn_norm: AdaLayerNorm::new()?,
            feed_forward: FeedForward::new()?,
        })
    }
}

struct TransformerLayerInput<'a> {
    x: &'a Array,
    c: &'a Array,
    skip: Option<&'a Array>,
}

impl Module<TransformerLayerInput<'_>> for DitTransformerLayer {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, input: TransformerLayerInput<'_>) -> Result<Self::Output, Self::Error> {
        let x = match (input.skip, self.skip_in_linear.as_mut()) {
            (Some(skip), Some(skip_in_linear)) => {
                skip_in_linear.forward(&concatenate_axis(&[input.x.clone(), skip.clone()], -1)?)?
            }
            (None, None) => input.x.clone(),
            _ => return Err(Exception::custom("DiT skip layer mismatch")),
        };
        let attn_in = self
            .attention_norm
            .forward(AdaLayerNormInput { x: &x, c: input.c })?;
        let h = x.add(&self.attention.forward(AttentionInput { x: &attn_in })?)?;
        let ffn_in = self
            .ffn_norm
            .forward(AdaLayerNormInput { x: &h, c: input.c })?;
        h.add(&self.feed_forward.forward(&ffn_in)?)
    }

    fn training_mode(&mut self, mode: bool) {
        if let Some(skip_in_linear) = &mut self.skip_in_linear {
            skip_in_linear.training_mode(mode);
        }
        self.attention_norm.training_mode(mode);
        self.attention.training_mode(mode);
        self.ffn_norm.training_mode(mode);
        self.feed_forward.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct AdaLayerNorm {
    #[param]
    norm: RmsNorm,
    #[param]
    project_layer: Linear,
}

impl AdaLayerNorm {
    fn new() -> Result<Self, Exception> {
        Ok(Self {
            norm: nn::RmsNormBuilder::new(768).eps(1.0e-5).build()?,
            project_layer: layers::linear(768, 1536, true)?,
        })
    }
}

struct AdaLayerNormInput<'a> {
    x: &'a Array,
    c: &'a Array,
}

impl Module<AdaLayerNormInput<'_>> for AdaLayerNorm {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, input: AdaLayerNormInput<'_>) -> Result<Self::Output, Self::Error> {
        let projected = self.project_layer.forward(input.c)?;
        let parts = split_sections(&projected, &[768], -1)?;
        if parts.len() != 2 {
            return Err(Exception::custom("AdaLN split failed"));
        }
        let normed = self.norm.forward(input.x)?;
        parts[0].multiply(&normed)?.add(&parts[1])
    }

    fn training_mode(&mut self, mode: bool) {
        self.norm.training_mode(mode);
        self.project_layer.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct Attention {
    #[param]
    wqkv: Linear,
    #[param]
    wo: Linear,
}

impl Attention {
    fn new() -> Result<Self, Exception> {
        Ok(Self {
            wqkv: layers::linear(768, 2304, false)?,
            wo: layers::linear(768, 768, false)?,
        })
    }
}

struct AttentionInput<'a> {
    x: &'a Array,
}

impl Module<AttentionInput<'_>> for Attention {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, input: AttentionInput<'_>) -> Result<Self::Output, Self::Error> {
        let batch = input.x.dim(0);
        let time = input.x.dim(1);
        let weights = split_sections(&self.wqkv.weight.value, &[768, 1536], 0)?;
        if weights.len() != 3 {
            return Err(Exception::custom("DiT qkv weight split failed"));
        }
        let parts = weights
            .iter()
            .map(|weight| input.x.matmul(weight.t()))
            .collect::<Result<Vec<_>, _>>()?;
        let q = parts[0]
            .reshape(&[batch, time, 12, 64])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = parts[1]
            .reshape(&[batch, time, 12, 64])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let q = mlx_rs::fast::rope(&q, 64, true, 10000.0, 1.0, 0, None)?;
        let k = mlx_rs::fast::rope(&k, 64, true, 10000.0, 1.0, 0, None)?;
        let v = parts[2]
            .reshape(&[batch, time, 12, 64])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let y = scaled_dot_product_attention(&q, &k, &v, 1.0 / 8.0, None, None)?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[batch, time, 768])?;
        self.wo.forward(&y)
    }

    fn training_mode(&mut self, mode: bool) {
        self.wqkv.training_mode(mode);
        self.wo.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct FeedForward {
    #[param]
    w1: Linear,
    #[param]
    w2: Linear,
    #[param]
    w3: Linear,
}

impl FeedForward {
    fn new() -> Result<Self, Exception> {
        Ok(Self {
            w1: layers::linear(768, 2048, false)?,
            w2: layers::linear(2048, 768, false)?,
            w3: layers::linear(768, 2048, false)?,
        })
    }
}

impl Module<&Array> for FeedForward {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let w1 = self.w1.forward(x)?;
        let w3 = self.w3.forward(x)?;
        let gated = nn::silu(&w1)?.multiply(&w3)?;
        self.w2.forward(&gated)
    }

    fn training_mode(&mut self, mode: bool) {
        self.w1.training_mode(mode);
        self.w2.training_mode(mode);
        self.w3.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct FinalMlp {
    #[param]
    linear0: Linear,
    #[param]
    linear2: Linear,
}

impl FinalMlp {
    fn new() -> Result<Self, Exception> {
        Ok(Self {
            linear0: layers::linear(768, 768, true)?,
            linear2: layers::linear(768, 128, true)?,
        })
    }
}

impl Module<&Array> for FinalMlp {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let x = self.linear0.forward(x)?;
        let x = nn::silu(&x)?;
        self.linear2.forward(&x)
    }

    fn training_mode(&mut self, mode: bool) {
        self.linear0.training_mode(mode);
        self.linear2.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct TimestepMlp {
    #[param]
    linear0: Linear,
    #[param]
    linear2: Linear,
}

impl TimestepMlp {
    fn new() -> Result<Self, Exception> {
        Ok(Self {
            linear0: layers::linear(256, 768, true)?,
            linear2: layers::linear(768, 768, true)?,
        })
    }
}

impl Module<&Array> for TimestepMlp {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let x = self.linear0.forward(x)?;
        let x = nn::silu(&x)?;
        self.linear2.forward(&x)
    }

    fn training_mode(&mut self, mode: bool) {
        self.linear0.training_mode(mode);
        self.linear2.training_mode(mode);
    }
}

fn timestep_embedding(t: &Array, freqs: &Array) -> Result<Array, Exception> {
    let batch = t.dim(0);
    let args = t
        .reshape(&[batch, 1])?
        .multiply(freqs)?
        .multiply(&Array::from_f32(1000.0).as_dtype(Dtype::Float16)?)?;
    concatenate_axis(&[args.cos()?, args.sin()?], -1)
}

fn cfm_cfg_dphi(stacked_dphi_dt: &Array, cfg_rate: f32) -> Result<Array, Exception> {
    let parts = split_sections(stacked_dphi_dt, &[1], 0)?;
    if parts.len() != 2 {
        return Err(Exception::custom("CFG split failed"));
    }
    let cond = parts[0].multiply(&Array::from_f32(1.0 + cfg_rate).as_dtype(Dtype::Float16)?)?;
    let uncond = parts[1].multiply(&Array::from_f32(cfg_rate).as_dtype(Dtype::Float16)?)?;
    cond.subtract(&uncond)
}
