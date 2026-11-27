use std::path::PathBuf;

use kira_spatial_3d_viewer::{run_viewer, run_viewer_from_manifest};

enum Input {
    Run(PathBuf),
    Mesh {
        prefix: PathBuf,
        polylines: Option<PathBuf>,
    },
}

fn main() {
    let input = match parse_args(std::env::args_os().skip(1)) {
        Ok(input) => input,
        Err(msg) => {
            eprintln!("{msg}");
            eprintln!(
                "usage: kira-spatial-3d-viewer --run <manifest> | --mesh <prefix> [--polylines <path>]"
            );
            std::process::exit(2);
        }
    };
    let result = match input {
        Input::Run(path) => run_viewer_from_manifest(&path),
        Input::Mesh { prefix, polylines } => run_viewer(&prefix, polylines.as_deref()),
    };
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn parse_args(mut args: impl Iterator<Item = std::ffi::OsString>) -> Result<Input, String> {
    let mut run = None;
    let mut mesh = None;
    let mut polylines = None;
    while let Some(arg) = args.next() {
        let destination = match arg.to_str() {
            Some("--run") => &mut run,
            Some("--mesh") => &mut mesh,
            Some("--polylines") => &mut polylines,
            _ => return Err(format!("unknown argument: {}", arg.to_string_lossy())),
        };
        if destination.is_some() {
            return Err(format!("duplicate argument: {}", arg.to_string_lossy()));
        }
        *destination =
            Some(PathBuf::from(args.next().ok_or_else(|| {
                format!("missing value for {}", arg.to_string_lossy())
            })?));
    }
    match (run, mesh, polylines) {
        (Some(path), None, None) => Ok(Input::Run(path)),
        (None, Some(prefix), polylines) => Ok(Input::Mesh { prefix, polylines }),
        _ => Err("specify either --run or --mesh with optional --polylines".to_owned()),
    }
}
