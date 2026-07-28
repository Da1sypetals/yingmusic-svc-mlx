use mlx_rs::Array;
use mlx_rs::error::Exception;
use mlx_rs::module::Param;
use mlx_rs::nn::{Conv1d, Conv2d, Embedding, Linear};

pub(crate) fn linear(input_dims: i32, output_dims: i32, bias: bool) -> Result<Linear, Exception> {
    Ok(Linear {
        weight: Param::new(Array::zeros::<f32>(&[output_dims, input_dims])?),
        bias: Param::new(if bias {
            Some(Array::zeros::<f32>(&[output_dims])?)
        } else {
            None
        }),
    })
}

pub(crate) fn embedding(embedding_count: i32, dimensions: i32) -> Result<Embedding, Exception> {
    Ok(Embedding {
        weight: Param::new(Array::zeros::<f32>(&[embedding_count, dimensions])?),
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1d(
    input_channels: i32,
    output_channels: i32,
    kernel_size: i32,
    stride: i32,
    padding: i32,
    dilation: i32,
    groups: i32,
    bias: bool,
) -> Result<Conv1d, Exception> {
    Ok(Conv1d {
        weight: Param::new(Array::zeros::<f32>(&[
            output_channels,
            kernel_size,
            input_channels,
        ])?),
        bias: Param::new(if bias {
            Some(Array::zeros::<f32>(&[output_channels])?)
        } else {
            None
        }),
        stride,
        padding,
        dilation,
        groups,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d(
    input_channels: i32,
    output_channels: i32,
    kernel_size: (i32, i32),
    stride: (i32, i32),
    padding: (i32, i32),
    dilation: (i32, i32),
    groups: i32,
    bias: bool,
) -> Result<Conv2d, Exception> {
    Ok(Conv2d {
        weight: Param::new(Array::zeros::<f32>(&[
            output_channels,
            kernel_size.0,
            kernel_size.1,
            input_channels,
        ])?),
        bias: Param::new(if bias {
            Some(Array::zeros::<f32>(&[output_channels])?)
        } else {
            None
        }),
        stride,
        padding,
        dilation,
        groups,
    })
}
