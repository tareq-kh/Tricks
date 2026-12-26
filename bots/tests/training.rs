//! Whether a short training goes through, and goes on after a stop.

use std::fs;
use std::sync::Arc;

use trix_bots::arena::{Player, compare};
use trix_bots::network::Network;
use trix_bots::training::{Settings, train};

#[test]
fn a_short_training_already_beats_random_moves() {
    let folder = std::env::temp_dir().join(format!("trix-training-{}", std::process::id()));
    let run = |seconds: f64| {
        let settings = Settings {
            folder: folder.clone(),
            hours: seconds / 3600.0,
            threads: 2,
            lessons: 0.1,
            room: 100_000,
            batch: 256,
            exams: false,
        };
        train(settings).unwrap();
        let file = |name: &str| fs::read(folder.join(name)).unwrap();
        // The state starts with the seconds so far.
        let spent = f64::from_le_bytes(file("state")[..8].try_into().unwrap());
        // The last round can take long when other programs are busy.
        assert!((seconds..seconds + 60.0).contains(&spent), "{spent} seconds");
        let older = fs::read_dir(&folder).unwrap().filter(|entry| {
            entry.as_ref().unwrap().file_name().to_str().unwrap().starts_with("older-")
        });
        (spent, older.count(), Arc::new(Network::new(&file("network.trix")).unwrap()))
    };

    let (spent, older, _) = run(30.0);
    assert!(older > 0);
    let (_, more, network) = run(spent + 10.0);
    assert!(more > older);
    fs::write(folder.join("state"), "something else").unwrap();
    let other = Settings {
        folder: folder.clone(),
        hours: 1.0,
        threads: 1,
        lessons: 0.1,
        room: 1,
        batch: 1,
        exams: false,
    };
    assert!(train(other).is_err());
    fs::remove_dir_all(&folder).unwrap();

    let player = Player::Thinker { guide: Some(network), deals: 0 };
    let report = compare(&player, &Player::new("random").unwrap(), 50);
    println!("{:+.0} ± {:.0} points a match", report.points.value, report.points.margin);
    assert!(report.points.value > report.points.margin, "{report:?}");
}
