use anyhow::{Context, Result, anyhow, ensure};
use clap::Parser;
use metal::{CaptureDescriptor, CaptureManager, Device, MTLCaptureDestination};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use yingmusic::{F0Estimator, InferParams, Progress, YingMusicSvc, YingMusicSvcPaths};

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "checkpoints/mlx")]
    checkpoints: PathBuf,
    #[arg(long)]
    source: PathBuf,
    #[arg(long)]
    reference: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    warmup_output: PathBuf,
    #[arg(long)]
    trace: PathBuf,
    #[arg(long, default_value_t = 16)]
    diffusion_steps: usize,
    #[arg(long, default_value_t = 14.0)]
    pitch_shift: f32,
    #[arg(long, default_value_t = 0.0)]
    pitch_fine_tune_cents: f32,
    #[arg(long, default_value_t = 0.9)]
    cfg_rate: f32,
    #[arg(long, default_value_t = -2.0)]
    input_gain_db: f32,
    #[arg(long)]
    warmup_only: bool,
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = Args::parse();
    ensure_parent_exists(&args.output)?;
    ensure_parent_exists(&args.warmup_output)?;
    let trace = canonical_output_path(&args.trace)?;

    let paths = YingMusicSvcPaths {
        whisper: args.checkpoints.join("whisper.safetensors"),
        rmvpe: args.checkpoints.join("rmvpe.safetensors"),
        fcpe: args.checkpoints.join("fcpe.safetensors"),
        campplus: args.checkpoints.join("campplus.safetensors"),
        yingmusic: args.checkpoints.join("yingmusic_step_000640.safetensors"),
        pupu_vocoder: args
            .checkpoints
            .join("vocoders/pupu-vocoder-large.safetensors"),
        pc_nsf_hifigan: args.checkpoints.join("vocoders/pc-nsf-hifigan.safetensors"),
    };
    let params = InferParams {
        f0_estimator: F0Estimator::Rmvpe,
        diffusion_steps: args.diffusion_steps,
        pitch_shift: args.pitch_shift,
        pitch_fine_tune_cents: args.pitch_fine_tune_cents,
        cfg_rate: args.cfg_rate,
        input_gain_db: args.input_gain_db,
        keep_first_vocoder_output: false,
        collect_video_mel: false,
    };
    let mut svc = YingMusicSvc::new(&paths)?;

    let warmup_start = Instant::now();
    svc.infer(
        &args.source,
        &args.reference,
        &params,
        &args.warmup_output,
        None,
        None::<&mut fn(Progress)>,
    )?;
    println!("warmup_seconds={:.6}", warmup_start.elapsed().as_secs_f64());
    if args.warmup_only {
        return Ok(());
    }

    let device = Device::system_default().context("找不到 Metal device")?;
    let manager = CaptureManager::shared();
    let destination = MTLCaptureDestination::GpuTraceDocument;
    ensure!(
        manager.supports_destination(destination),
        "当前 Metal 工具链不支持导出 GPU trace"
    );
    let descriptor = CaptureDescriptor::new();
    descriptor.set_capture_device(&device);
    descriptor.set_destination(destination);
    descriptor.set_output_url(trace);

    let mut capture_started = false;
    let mut capture_finished = false;
    let profile_start = Instant::now();
    svc.infer(
        &args.source,
        &args.reference,
        &params,
        &args.output,
        None,
        Some(&mut |event| match event {
            Progress::Stage("diffusion") => {
                manager
                    .start_capture(&descriptor)
                    .map_err(|error| anyhow!(error))
                    .expect("启动 Metal capture 失败");
                capture_started = true;
                println!("capture_started=diffusion");
            }
            Progress::ChunkStage {
                name: "pupu vocoder",
                chunk: 1,
                ..
            } => {
                assert!(capture_started, "Metal capture 尚未开始");
                manager.stop_capture();
                capture_finished = true;
                println!("capture_stopped=chunk_1_diffusion_complete");
            }
            _ => {}
        }),
    )?;
    ensure!(
        capture_finished,
        "Metal capture 没有覆盖首个 diffusion chunk"
    );
    println!(
        "profile_seconds={:.6}",
        profile_start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn ensure_parent_exists(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn canonical_output_path(path: &Path) -> Result<PathBuf> {
    ensure_parent_exists(path)?;
    let file_name = path.file_name().context("输出路径缺少文件名")?;
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    Ok(parent.canonicalize()?.join(file_name))
}
