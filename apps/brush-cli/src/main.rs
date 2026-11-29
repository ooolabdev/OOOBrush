#![recursion_limit = "256"]

// Headless trainer binary. The viewer lives in brush-app (the `brush` binary);
// this is a lean build of just the training path for quick CLI iteration.
#[cfg(not(target_family = "wasm"))]
fn main() -> anyhow::Result<()> {
    use brush_cli::{Cli, init_cli_logging, run_command};
    use clap::Parser;

    let args = Cli::parse().validate()?;

    if args.with_viewer {
        anyhow::bail!(
            "brush-cli is headless and can't open a viewer. Pass a source to train, \
             or build the `brush` binary (brush-app) for the viewer."
        );
    }

    init_cli_logging()?;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to initialize tokio runtime");

    runtime.block_on(run_command(args))
}

#[cfg(target_family = "wasm")]
fn main() {}
