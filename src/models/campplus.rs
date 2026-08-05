use crate::layers;
use anyhow::Result;
use mlx_rs::Array;
use mlx_rs::builder::Builder;
use mlx_rs::error::Exception;
use mlx_rs::macros::ModuleParameters;
use mlx_rs::module::Module;
use mlx_rs::nn::{self, BatchNorm, Conv1d, Conv2d};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::{broadcast_to, concatenate_axis, maximum, mean_axes, sigmoid, sum_axes};
use std::path::Path;

#[derive(Debug, Clone, ModuleParameters)]
pub(crate) struct CampPlus {
    #[param]
    head: FcmHead,
    #[param]
    xvector: XVector,
    #[param]
    dense: DenseLayer,
}

impl CampPlus {
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let mut model = Self::new()?;
        crate::models::load_safetensors_strict(&mut model, path)?;
        model.training_mode(false);
        Ok(model)
    }

    pub(crate) fn forward_tensor(&mut self, feat: &Array) -> Result<Array> {
        self.forward(feat).map_err(Into::into)
    }

    fn new() -> Result<Self, Exception> {
        Ok(Self {
            head: FcmHead::new()?,
            xvector: XVector::new()?,
            dense: DenseLayer::new(1024, 192)?,
        })
    }
}

impl Module<&Array> for CampPlus {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, feat: &Array) -> Result<Self::Output, Self::Error> {
        let x = if feat.shape().len() == 2 {
            feat.reshape(&[1, feat.dim(0), feat.dim(1)])?
        } else {
            feat.clone()
        };
        if x.shape().len() != 3 {
            return Err(Exception::custom("CAMPPlus input must be [B,T,F]"));
        }
        let mut x = x.transpose_axes(&[0, 2, 1])?;
        x = self.head.forward(&x)?;
        x = self.xvector.forward(&x)?;
        x = stats_pool(&x)?;
        self.dense.forward(&x)
    }

    fn training_mode(&mut self, mode: bool) {
        self.head.training_mode(mode);
        self.xvector.training_mode(mode);
        self.dense.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct FcmHead {
    #[param]
    conv1: Conv2d,
    #[param]
    bn1: BatchNorm,
    #[param]
    layer1: Vec<BasicResBlock>,
    #[param]
    layer2: Vec<BasicResBlock>,
    #[param]
    conv2: Conv2d,
    #[param]
    bn2: BatchNorm,
}

impl FcmHead {
    fn new() -> Result<Self, Exception> {
        Ok(Self {
            conv1: conv2d(1, 32, 3, (1, 1))?,
            bn1: nn::BatchNormBuilder::new(32).build()?,
            layer1: vec![
                BasicResBlock::new((2, 1), true)?,
                BasicResBlock::new((1, 1), false)?,
            ],
            layer2: vec![
                BasicResBlock::new((2, 1), true)?,
                BasicResBlock::new((1, 1), false)?,
            ],
            conv2: layers::conv2d(32, 32, (3, 3), (2, 1), (1, 1), (1, 1), 1, false)?,
            bn2: nn::BatchNormBuilder::new(32).build()?,
        })
    }
}

impl Module<&Array> for FcmHead {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x_nct: &Array) -> Result<Self::Output, Self::Error> {
        let mut x = x_nct
            .reshape(&[x_nct.dim(0), 1, x_nct.dim(1), x_nct.dim(2)])?
            .transpose_axes(&[0, 2, 3, 1])?;
        x = self.conv1.forward(&x)?;
        x = relu(&self.bn1.forward(&x)?)?;
        for layer in &mut self.layer1 {
            x = layer.forward(&x)?;
        }
        for layer in &mut self.layer2 {
            x = layer.forward(&x)?;
        }
        x = self.conv2.forward(&x)?;
        x = relu(&self.bn2.forward(&x)?)?;
        let batch = x.dim(0);
        let height = x.dim(1);
        let width = x.dim(2);
        let channels = x.dim(3);
        x.transpose_axes(&[0, 3, 1, 2])?
            .reshape(&[batch, channels * height, width])
    }

    fn training_mode(&mut self, mode: bool) {
        self.conv1.training_mode(mode);
        self.bn1.training_mode(mode);
        for layer in &mut self.layer1 {
            layer.training_mode(mode);
        }
        for layer in &mut self.layer2 {
            layer.training_mode(mode);
        }
        self.conv2.training_mode(mode);
        self.bn2.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct BasicResBlock {
    #[param]
    conv1: Conv2d,
    #[param]
    bn1: BatchNorm,
    #[param]
    conv2: Conv2d,
    #[param]
    bn2: BatchNorm,
    #[param]
    shortcut: Option<Shortcut>,
}

impl BasicResBlock {
    fn new(stride: (i32, i32), with_shortcut: bool) -> Result<Self, Exception> {
        let shortcut = if with_shortcut {
            Some(Shortcut::new(stride)?)
        } else {
            None
        };
        Ok(Self {
            conv1: layers::conv2d(32, 32, (3, 3), stride, (1, 1), (1, 1), 1, false)?,
            bn1: nn::BatchNormBuilder::new(32).build()?,
            conv2: conv2d(32, 32, 3, (1, 1))?,
            bn2: nn::BatchNormBuilder::new(32).build()?,
            shortcut,
        })
    }
}

impl Module<&Array> for BasicResBlock {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let mut out = self.conv1.forward(x)?;
        out = relu(&self.bn1.forward(&out)?)?;
        out = self.conv2.forward(&out)?;
        out = self.bn2.forward(&out)?;
        let shortcut = match &mut self.shortcut {
            Some(shortcut) => shortcut.forward(x)?,
            None => x.clone(),
        };
        relu(&out.add(&shortcut)?)
    }

    fn training_mode(&mut self, mode: bool) {
        self.conv1.training_mode(mode);
        self.bn1.training_mode(mode);
        self.conv2.training_mode(mode);
        self.bn2.training_mode(mode);
        if let Some(shortcut) = &mut self.shortcut {
            shortcut.training_mode(mode);
        }
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct XVector {
    #[param]
    tdnn: TdnnLayer,
    #[param]
    block1: DenseTdnnBlock,
    #[param]
    transit1: TransitLayer,
    #[param]
    block2: DenseTdnnBlock,
    #[param]
    transit2: TransitLayer,
    #[param]
    block3: DenseTdnnBlock,
    #[param]
    transit3: TransitLayer,
    #[param]
    out_nonlinear: Nonlinear,
}

impl XVector {
    fn new() -> Result<Self, Exception> {
        Ok(Self {
            tdnn: TdnnLayer::new(320, 128, 5, 2, 2, 1)?,
            block1: DenseTdnnBlock::new(128, 12, 1)?,
            transit1: TransitLayer::new(512, 256)?,
            block2: DenseTdnnBlock::new(256, 24, 2)?,
            transit2: TransitLayer::new(1024, 512)?,
            block3: DenseTdnnBlock::new(512, 16, 2)?,
            transit3: TransitLayer::new(1024, 512)?,
            out_nonlinear: Nonlinear::new(512)?,
        })
    }
}

impl Module<&Array> for XVector {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let mut x = self.tdnn.forward(x)?;
        x = self.block1.forward(&x)?;
        x = self.transit1.forward(&x)?;
        x = self.block2.forward(&x)?;
        x = self.transit2.forward(&x)?;
        x = self.block3.forward(&x)?;
        x = self.transit3.forward(&x)?;
        self.out_nonlinear.forward(&x)
    }

    fn training_mode(&mut self, mode: bool) {
        self.tdnn.training_mode(mode);
        self.block1.training_mode(mode);
        self.transit1.training_mode(mode);
        self.block2.training_mode(mode);
        self.transit2.training_mode(mode);
        self.block3.training_mode(mode);
        self.transit3.training_mode(mode);
        self.out_nonlinear.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct TdnnLayer {
    #[param]
    linear: Conv1d,
    #[param]
    nonlinear: Nonlinear,
}

impl TdnnLayer {
    fn new(
        input_channels: i32,
        output_channels: i32,
        kernel_size: i32,
        stride: i32,
        padding: i32,
        dilation: i32,
    ) -> Result<Self, Exception> {
        Ok(Self {
            linear: layers::conv1d(
                input_channels,
                output_channels,
                kernel_size,
                stride,
                padding,
                dilation,
                1,
                false,
            )?,
            nonlinear: Nonlinear::new(output_channels)?,
        })
    }
}

impl Module<&Array> for TdnnLayer {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let x = conv1d_nct(&mut self.linear, x)?;
        self.nonlinear.forward(&x)
    }

    fn training_mode(&mut self, mode: bool) {
        self.linear.training_mode(mode);
        self.nonlinear.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct DenseTdnnBlock {
    #[param]
    layers: Vec<CamDenseTdnnLayer>,
}

impl DenseTdnnBlock {
    fn new(input_channels: i32, layer_count: usize, dilation: i32) -> Result<Self, Exception> {
        let mut layers = Vec::with_capacity(layer_count);
        let mut channels = input_channels;
        for _ in 0..layer_count {
            layers.push(CamDenseTdnnLayer::new(channels, dilation)?);
            channels += 32;
        }
        Ok(Self { layers })
    }
}

impl Module<&Array> for DenseTdnnBlock {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, input: &Array) -> Result<Self::Output, Self::Error> {
        let mut x = input.clone();
        for layer in &mut self.layers {
            let y = layer.forward(&x)?;
            x = concatenate_axis(&[x, y], 1)?;
        }
        Ok(x)
    }

    fn training_mode(&mut self, mode: bool) {
        for layer in &mut self.layers {
            layer.training_mode(mode);
        }
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct CamDenseTdnnLayer {
    #[param]
    nonlinear1: Nonlinear,
    #[param]
    linear1: Conv1d,
    #[param]
    nonlinear2: Nonlinear,
    #[param]
    cam_layer: CamLayer,
}

impl CamDenseTdnnLayer {
    fn new(input_channels: i32, dilation: i32) -> Result<Self, Exception> {
        Ok(Self {
            nonlinear1: Nonlinear::new(input_channels)?,
            linear1: layers::conv1d(input_channels, 128, 1, 1, 0, 1, 1, false)?,
            nonlinear2: Nonlinear::new(128)?,
            cam_layer: CamLayer::new(dilation)?,
        })
    }
}

impl Module<&Array> for CamDenseTdnnLayer {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let mut y = self.nonlinear1.forward(x)?;
        y = conv1d_nct(&mut self.linear1, &y)?;
        y = self.nonlinear2.forward(&y)?;
        self.cam_layer.forward(&y)
    }

    fn training_mode(&mut self, mode: bool) {
        self.nonlinear1.training_mode(mode);
        self.linear1.training_mode(mode);
        self.nonlinear2.training_mode(mode);
        self.cam_layer.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct CamLayer {
    #[param]
    linear_local: Conv1d,
    #[param]
    linear1: Conv1d,
    #[param]
    linear2: Conv1d,
}

impl CamLayer {
    fn new(dilation: i32) -> Result<Self, Exception> {
        Ok(Self {
            linear_local: layers::conv1d(128, 32, 3, 1, dilation, dilation, 1, false)?,
            linear1: layers::conv1d(128, 64, 1, 1, 0, 1, 1, true)?,
            linear2: layers::conv1d(64, 32, 1, 1, 0, 1, 1, true)?,
        })
    }
}

impl Module<&Array> for CamLayer {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let y = conv1d_nct(&mut self.linear_local, x)?;
        let context = mean_axes(x, &[-1], true)?.add(&seg_pooling_avg_ceil(x, 100)?)?;
        let mut m = conv1d_nct(&mut self.linear1, &context)?;
        m = relu(&m)?;
        m = conv1d_nct(&mut self.linear2, &m)?;
        y.multiply(&sigmoid(&m)?)
    }

    fn training_mode(&mut self, mode: bool) {
        self.linear_local.training_mode(mode);
        self.linear1.training_mode(mode);
        self.linear2.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct TransitLayer {
    #[param]
    linear: Conv1d,
    #[param]
    nonlinear: Nonlinear,
}

impl TransitLayer {
    fn new(input_channels: i32, output_channels: i32) -> Result<Self, Exception> {
        Ok(Self {
            linear: layers::conv1d(input_channels, output_channels, 1, 1, 0, 1, 1, false)?,
            nonlinear: Nonlinear::new(input_channels)?,
        })
    }
}

impl Module<&Array> for TransitLayer {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let x = self.nonlinear.forward(x)?;
        conv1d_nct(&mut self.linear, &x)
    }

    fn training_mode(&mut self, mode: bool) {
        self.linear.training_mode(mode);
        self.nonlinear.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct DenseLayer {
    #[param]
    linear: Conv1d,
    #[param]
    nonlinear: Nonlinear,
}

impl DenseLayer {
    fn new(input_channels: i32, output_channels: i32) -> Result<Self, Exception> {
        Ok(Self {
            linear: layers::conv1d(input_channels, output_channels, 1, 1, 0, 1, 1, false)?,
            nonlinear: Nonlinear::new_without_affine(output_channels)?,
        })
    }
}

impl Module<&Array> for DenseLayer {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let mut y = conv1d_nct(&mut self.linear, &x.reshape(&[x.dim(0), x.dim(1), 1])?)?;
        y = y.reshape(&[y.dim(0), y.dim(1)])?;
        self.nonlinear.forward_2d(&y)
    }

    fn training_mode(&mut self, mode: bool) {
        self.linear.training_mode(mode);
        self.nonlinear.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct Nonlinear {
    #[param]
    batchnorm: BatchNorm,
}

impl Nonlinear {
    fn new(channels: i32) -> Result<Self, Exception> {
        Ok(Self {
            batchnorm: nn::BatchNormBuilder::new(channels).build()?,
        })
    }

    fn new_without_affine(channels: i32) -> Result<Self, Exception> {
        Ok(Self {
            batchnorm: nn::BatchNormBuilder::new(channels).affine(false).build()?,
        })
    }

    fn forward_2d(&mut self, x: &Array) -> Result<Array, Exception> {
        self.batchnorm.forward(x)
    }
}

impl Module<&Array> for Nonlinear {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        relu(&batch_norm_nct(&mut self.batchnorm, x)?)
    }

    fn training_mode(&mut self, mode: bool) {
        self.batchnorm.training_mode(mode);
    }
}

#[derive(Debug, Clone, ModuleParameters)]
struct Shortcut {
    #[param]
    conv: Conv2d,
    #[param]
    batchnorm: BatchNorm,
}

impl Shortcut {
    fn new(stride: (i32, i32)) -> Result<Self, Exception> {
        Ok(Self {
            conv: layers::conv2d(32, 32, (1, 1), stride, (0, 0), (1, 1), 1, false)?,
            batchnorm: nn::BatchNormBuilder::new(32).build()?,
        })
    }
}

impl Module<&Array> for Shortcut {
    type Output = Array;
    type Error = Exception;

    fn forward(&mut self, x: &Array) -> Result<Self::Output, Self::Error> {
        let x = self.conv.forward(x)?;
        self.batchnorm.forward(&x)
    }

    fn training_mode(&mut self, mode: bool) {
        self.conv.training_mode(mode);
        self.batchnorm.training_mode(mode);
    }
}

fn conv1d_nct(layer: &mut Conv1d, x: &Array) -> Result<Array, Exception> {
    let y = layer.forward(&x.transpose_axes(&[0, 2, 1])?)?;
    y.transpose_axes(&[0, 2, 1])
}

fn batch_norm_nct(layer: &mut BatchNorm, x: &Array) -> Result<Array, Exception> {
    let y = layer.forward(&x.transpose_axes(&[0, 2, 1])?)?;
    y.transpose_axes(&[0, 2, 1])
}

fn conv2d(
    input_channels: i32,
    output_channels: i32,
    kernel: i32,
    stride: (i32, i32),
) -> Result<Conv2d, Exception> {
    layers::conv2d(
        input_channels,
        output_channels,
        (kernel, kernel),
        stride,
        (1, 1),
        (1, 1),
        1,
        false,
    )
}

fn relu(x: &Array) -> Result<Array, Exception> {
    maximum(x, Array::from_f32(0.0))
}

fn stats_pool(x: &Array) -> Result<Array, Exception> {
    let mean = mean_axes(x, &[-1], false)?;
    let centered = x.subtract(&mean.reshape(&[x.dim(0), x.dim(1), 1])?)?;
    let denom = Array::from_f32((x.dim(2) - 1) as f32);
    let std = sum_axes(&centered.multiply(&centered)?, &[-1], false)?
        .divide(&denom)?
        .sqrt()?;
    concatenate_axis(&[mean, std], -1)
}

fn seg_pooling_avg_ceil(x: &Array, seg_len: i32) -> Result<Array, Exception> {
    let time = x.dim(2);
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < time {
        let end = (start + seg_len).min(time);
        let mean = mean_axes(x.index((.., .., start..end)), &[-1], true)?;
        chunks.push(broadcast_to(&mean, &[x.dim(0), x.dim(1), end - start])?);
        start = end;
    }
    concatenate_axis(&chunks.iter().collect::<Vec<_>>(), 2)
}
