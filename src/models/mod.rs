pub(crate) mod campplus;
pub(crate) mod dit;
pub(crate) mod length_regulator;
pub(crate) mod whisper;

use anyhow::{Result, ensure};
use mlx_rs::Array;
use mlx_rs::Dtype;
use mlx_rs::module::{ModuleParameters, ModuleParametersExt};
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

pub(crate) struct YingMusicModel {
    pub(crate) dit: dit::DitModel,
    pub(crate) length_regulator: length_regulator::LengthRegulator,
}

impl YingMusicModel {
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let tensors = Array::load_safetensors(path)?;

        let mut dit = dit::DitModel::new()?;
        load_safetensors_strict_from_map(&mut dit, &tensors, path, Some("dit"))?;
        cast_module_params(&mut dit, Dtype::Float16);

        let mut length_regulator = length_regulator::LengthRegulator::new()?;
        load_safetensors_strict_from_map(
            &mut length_regulator,
            &tensors,
            path,
            Some("length_regulator"),
        )?;

        Ok(Self {
            dit,
            length_regulator,
        })
    }
}

pub(crate) fn load_safetensors_strict<M>(module: &mut M, path: &Path) -> Result<()>
where
    M: ModuleParameters,
{
    let tensors = Array::load_safetensors(path)?;
    load_safetensors_strict_from_map(module, &tensors, path, None)
}

fn load_safetensors_strict_from_map<M>(
    module: &mut M,
    tensors: &HashMap<String, Array>,
    path: &Path,
    prefix: Option<&str>,
) -> Result<()>
where
    M: ModuleParameters,
{
    let prefix = prefix.map(|value| format!("{value}."));
    let loaded = tensors
        .iter()
        .filter_map(|(key, value)| match &prefix {
            Some(prefix) => key
                .strip_prefix(prefix)
                .map(|stripped| (stripped.to_string(), value.clone())),
            None => Some((key.clone(), value.clone())),
        })
        .collect::<Vec<_>>();
    let loaded_keys = loaded
        .iter()
        .map(|(key, _)| key.clone())
        .collect::<BTreeSet<_>>();
    let expected_keys = module
        .parameters()
        .flatten()
        .keys()
        .map(|key| key.to_string())
        .collect::<BTreeSet<_>>();
    let missing = expected_keys
        .difference(&loaded_keys)
        .cloned()
        .collect::<Vec<_>>();
    let extra = loaded_keys
        .difference(&expected_keys)
        .cloned()
        .collect::<Vec<_>>();
    ensure!(
        missing.is_empty() && extra.is_empty(),
        "safetensor key mismatch for {}: missing={missing:?} extra={extra:?}",
        path.display()
    );

    let mut params = module.parameters_mut().flatten();
    for (key, value) in loaded {
        let param = params.get_mut(&*key).expect("safetensor key was validated");
        ensure!(
            param.shape() == value.shape(),
            "safetensor shape mismatch for {}::{key}: expected {:?}, got {:?}",
            path.display(),
            param.shape(),
            value.shape()
        );
        **param = value;
    }
    module.eval()?;
    Ok(())
}

pub(crate) fn cast_module_params(module: &mut impl ModuleParametersExt, target: Dtype) {
    for (_name, param) in module.parameters_mut().flatten() {
        if matches!(
            param.dtype(),
            Dtype::Float16 | Dtype::Float32 | Dtype::Float64 | Dtype::Bfloat16
        ) {
            *param = param.as_dtype(target).expect("cast module params");
        }
    }
}
