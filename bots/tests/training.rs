//! Whether a short training goes through, and goes on after a stop.

use std::fs;
use std::sync::Arc;

use trix_bots::arena::{Player, compare};
use trix_bots::network::{Network, Size};
use trix_bots::training::{Settings, train};
use trix_engine::cards::each;
use trix_engine::moves::CHOOSE;

#[test]
fn a_short_training_already_beats_random_moves() {
    let folder = std::env::temp_dir().join(format!("trix-training-{}", std::process::id()));
    let settings = |seconds: f64| Settings {
        folder: folder.clone(),
        hours: seconds / 3600.0,
        threads: 2,
        size: Size::ALL[0],
        start: None,
        attack: false,
        lessons: 0.1,
        room: 100_000,
        batch: 256,
        exams: false,
    };
    let run = |seconds: f64| {
        train(settings(seconds)).unwrap();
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
    // It keeps its size, even if a newer version of this program would choose another one.
    let length = |name| fs::metadata(folder.join(name)).unwrap().len();
    let before = ["state", "network.trix"].map(length);
    train(Settings { size: Size::ALL[1], ..settings(1.0) }).unwrap();
    assert_eq!(["state", "network.trix"].map(length), before);
    fs::write(folder.join("state"), "something else").unwrap();
    assert!(train(settings(1.0)).is_err());

    // A larger network goes on from this one in another folder.
    let next = folder.join("next");
    let larger = |size, seconds| Settings {
        folder: next.clone(),
        size,
        start: Some(folder.join("network.trix")),
        ..settings(seconds)
    };
    train(larger(Size::ALL[1], 1.0)).unwrap();
    let attack = Settings { folder: folder.join("attack"), ..larger(Size::ALL[0], 1.0) };
    train(Settings { attack: true, ..attack }).unwrap();
    let first = Network::new(&fs::read(next.join("older-00.trix")).unwrap()).unwrap();
    for contracts in (1..32).map(|left| left << CHOOSE) {
        for contract in each(contracts) {
            assert_eq!(first.later(contracts, contract), network.later(contracts, contract));
        }
    }
    fs::remove_file(next.join("state")).unwrap();
    fs::rename(next.join("network.trix"), folder.join("network.trix")).unwrap();
    assert!(train(larger(Size::ALL[0], 1.0)).is_err(), "a smaller one can't");
    fs::remove_dir_all(&folder).unwrap();

    let [before, after] = [network, Arc::new(first)].map(|network| {
        let player = Player::Thinker { guide: Some(network), deals: 0 };
        let report = compare(&player, &Player::new("random").unwrap(), 50);
        println!("{:+.0} ± {:.0} points a match", report.points.value, report.points.margin);
        assert!(report.points.value > report.points.margin, "{report:?}");
        report.points.value
    });
    assert!(
        (before - after).abs() < 10.0,
        "the larger network does not start where the other ended"
    );
}
