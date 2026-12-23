use std::process;

use clap::{Parser, Subcommand};
use shanqiang_core::logistic;
use shanqiang_core::{predict, predict_value, validate};

#[derive(Parser)]
#[command(
    name = "shanqiang",
    version = env!("CARGO_PKG_VERSION"),
    about = "Taiwan Muntjac (shanqiang) — decision-tree scoring CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Version,
    Predict {
        #[arg(long)]
        tree_json: String,
        #[arg(long)]
        features_json: String,
    },
    PredictValue {
        #[arg(long)]
        tree_json: String,
        #[arg(long)]
        features_json: String,
    },
    Validate {
        #[arg(long)]
        tree_json: String,
    },
    Logistic {
        #[arg(long)]
        model_json: String,
        #[arg(long)]
        features_json: String,
    },
    LogisticClass {
        #[arg(long)]
        model_json: String,
        #[arg(long)]
        features_json: String,
        #[arg(long)]
        threshold: f64,
    },
}

fn parse(label: &str, raw: &str) -> serde_json::Value {
    serde_json::from_str(raw).unwrap_or_else(|e| {
        eprintln!("{label}: {e}");
        process::exit(2);
    })
}

fn print_result(res: Result<serde_json::Value, String>) {
    match res {
        Ok(v) => println!("{}", serde_json::to_string_pretty(&v).unwrap()),
        Err(e) => {
            eprintln!("{e}");
            process::exit(1);
        }
    }
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Version => println!("shanqiang {}", env!("CARGO_PKG_VERSION")),
        Commands::Predict {
            tree_json,
            features_json,
        } => print_result(predict(
            &parse("tree_json", &tree_json),
            &parse("features_json", &features_json),
        )),
        Commands::PredictValue {
            tree_json,
            features_json,
        } => print_result(predict_value(
            &parse("tree_json", &tree_json),
            &parse("features_json", &features_json),
        )),
        Commands::Validate { tree_json } => {
            print_result(validate(&parse("tree_json", &tree_json)))
        }
        Commands::Logistic {
            model_json,
            features_json,
        } => print_result(logistic::predict(
            &parse("model_json", &model_json),
            &parse("features_json", &features_json),
            None,
        )),
        Commands::LogisticClass {
            model_json,
            features_json,
            threshold,
        } => print_result(logistic::predict(
            &parse("model_json", &model_json),
            &parse("features_json", &features_json),
            Some(threshold),
        )),
    }
}
