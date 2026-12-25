//! Trains the networks, for example for ten hours:
//!
//! ```sh
//! cargo run --release --bin train -- runs/night --hours 10
//! ```
//!
//! After a stop, the same command goes on.

use trix_bots::training::{Settings, train};

fn main() {
    let mut words = std::env::args().skip(1);
    let Some(folder) = words.next().filter(|word| !word.starts_with('-')) else {
        stop("say where the results should go");
    };
    let mut settings = Settings {
        folder: folder.into(),
        hours: 10.0,
        threads: std::thread::available_parallelism().map_or(1, usize::from),
        lessons: 0.03,
        room: 2_000_000,
        batch: 4096,
        exams: true,
    };
    while let Some(option) = words.next() {
        if option == "--no-exams" {
            settings.exams = false;
            continue;
        }
        let number = words.next().and_then(|word| word.parse::<f64>().ok());
        let Some(number) = number.filter(|&number| number > 0.0) else {
            stop(&format!("{option} needs a number"));
        };
        match option.as_str() {
            "--hours" => settings.hours = number,
            "--threads" => settings.threads = number.ceil() as usize,
            "--lessons" => settings.lessons = number.min(1.0),
            "--room" => settings.room = number.ceil() as usize,
            "--batch" => settings.batch = number.ceil() as usize,
            _ => stop(&format!("there is no option {option}")),
        }
    }
    if let Err(error) = train(settings) {
        stop(&error.to_string());
    }
}

fn stop(reason: &str) -> ! {
    eprintln!("{reason}");
    eprintln!("Usage: train <folder> [options], for example");
    eprintln!("       train runs/night --hours 10");
    eprintln!("Options, with what they are otherwise:");
    eprintln!("--hours 10      how long all of it takes");
    eprintln!("--threads       processor threads to use (all)");
    eprintln!("--lessons 0.03  share of the time in which the rule-based player plays");
    eprintln!("--room 2000000  exercises that each network remembers, 400 bytes each");
    eprintln!("--batch 4096    exercises in each step");
    eprintln!("--no-exams      do not measure how well the networks play");
    std::process::exit(2);
}
