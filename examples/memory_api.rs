use anyhow::{Result, bail, ensure};
use clap::Parser;
use std::path::PathBuf;
use yingmusic::{
    Cancelled, F0Estimator, F0Estimators, InferParams, Progress, YingMusicSvc, YingMusicSvcPaths,
    load_audio_mono, resample_mono, write_float_wav,
};

const MODEL_SAMPLE_RATE: u32 = 44_100;
const FEATURE_SAMPLE_RATE: u32 = 16_000;
const HOP_LENGTH: usize = 512;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "/Users/daisy/develop/audiokit/app/Models/yingmusic")]
    checkpoints: PathBuf,
    #[arg(long, default_value = "/Users/daisy/develop/audiokit/akie.wav")]
    source: PathBuf,
    #[arg(long, default_value = "/Users/daisy/develop/audiokit/azi.wav")]
    reference: PathBuf,
    #[arg(long, default_value = "memory_api_output.wav")]
    output: PathBuf,
    #[arg(long, default_value_t = 4)]
    diffusion_steps: usize,
    #[arg(long, default_value = "rmvpe")]
    estimator: String,
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = Args::parse();
    let estimator = match args.estimator.as_str() {
        "rmvpe" => F0Estimator::Rmvpe,
        "fcpe" => F0Estimator::Fcpe,
        other => bail!("unknown estimator: {other}"),
    };

    let source_44k = load_audio_mono(&args.source, MODEL_SAMPLE_RATE)?;
    let reference_44k = load_audio_mono(&args.reference, MODEL_SAMPLE_RATE)?;
    println!(
        "source {} samples, reference {} samples",
        source_44k.len(),
        reference_44k.len()
    );

    // 单独的音高检测入口
    let mut f0_estimators = F0Estimators::load(
        &args.checkpoints.join("rmvpe.safetensors"),
        &args.checkpoints.join("fcpe.safetensors"),
    )?;
    let source_16k = resample_mono(&source_44k, MODEL_SAMPLE_RATE, FEATURE_SAMPLE_RATE)?;
    let f0_standalone = f0_estimators.estimate_f0(estimator, &source_16k)?;
    let voiced = f0_standalone.iter().filter(|f| **f > 0.0).count();
    println!(
        "standalone f0: {} frames, voiced {}/{}",
        f0_standalone.len(),
        voiced,
        f0_standalone.len()
    );
    ensure!(!f0_standalone.is_empty(), "standalone f0 is empty");
    ensure!(voiced > 0, "standalone f0 has no voiced frames");

    // 内存形态的合成接口
    let paths = YingMusicSvcPaths {
        whisper: args.checkpoints.join("whisper.safetensors"),
        rmvpe: args.checkpoints.join("rmvpe.safetensors"),
        fcpe: args.checkpoints.join("fcpe.safetensors"),
        campplus: args.checkpoints.join("campplus.safetensors"),
        yingmusic: args.checkpoints.join("yingmusic_step_000640.safetensors"),
        pupu_vocoder: args.checkpoints.join("pupu-vocoder-large.safetensors"),
        pc_nsf_hifigan: args.checkpoints.join("pc-nsf-hifigan.safetensors"),
    };
    let params = InferParams {
        f0_estimator: estimator,
        diffusion_steps: args.diffusion_steps,
        pitch_shift: 0.0,
        pitch_fine_tune_cents: 0.0,
        cfg_rate: 0.9,
        input_gain_db: 0.0,
        keep_first_vocoder_output: true,
        collect_video_mel: false,
    };
    let mut svc = YingMusicSvc::new(&paths)?;
    let mut progress = |event: Progress| {
        match event {
            Progress::Stage(name) => println!("stage: {name}"),
            Progress::Diffusion { done, total } => {
                if done == 1 || done == total {
                    println!("diffusion {done}/{total}");
                }
            }
            Progress::ChunkStage { name, chunk, total } => {
                println!("chunk stage: {name} {chunk}/{total}")
            }
        }
        true
    };
    let result = svc.infer_samples(&source_44k, &reference_44k, &params, Some(&mut progress))?;

    // 输出时长与输入一致（允许一个 hop 以内的取整差异）
    let length_delta = result.audio.len().abs_diff(source_44k.len());
    println!(
        "output {} samples, input {} samples, delta {length_delta}",
        result.audio.len(),
        source_44k.len()
    );
    ensure!(
        length_delta <= HOP_LENGTH,
        "output length differs from input by more than one hop"
    );
    ensure!(
        result.audio.iter().all(|s| s.is_finite()),
        "output contains non-finite samples"
    );
    let first_vocoder = result
        .first_vocoder
        .as_ref()
        .expect("first vocoder output must be present");
    ensure!(
        first_vocoder.len() == result.audio.len(),
        "first vocoder output length mismatch"
    );

    // 合成结果携带的 F0 与单独检测一致
    ensure!(
        result.f0.len() == f0_standalone.len(),
        "f0 frame count mismatch: {} vs {}",
        result.f0.len(),
        f0_standalone.len()
    );
    let max_diff = result
        .f0
        .iter()
        .zip(f0_standalone.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("f0 max abs diff vs standalone: {max_diff}");
    ensure!(max_diff < 1e-3, "f0 mismatch vs standalone detection");

    write_float_wav(&args.output, &result.audio, MODEL_SAMPLE_RATE)?;
    println!("wrote {}", args.output.display());

    // 取消：首个 diffusion 步返回 false，应当得到 Cancelled
    let mut cancel_progress = |event: Progress| !matches!(event, Progress::Diffusion { .. });
    let cancelled = svc.infer_samples(
        &source_44k,
        &reference_44k,
        &params,
        Some(&mut cancel_progress),
    );
    let err = match cancelled {
        Ok(_) => bail!("cancellation must abort inference"),
        Err(err) => err,
    };
    ensure!(
        err.downcast_ref::<Cancelled>().is_some(),
        "expected Cancelled error, got: {err}"
    );
    println!("cancellation works: {err}");

    println!("all memory API checks passed");
    Ok(())
}
