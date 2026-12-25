//! Python access to the engine. The package `trix` wraps this module in friendlier types.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use trix_bots::arena::{self, Player};
use trix_bots::inputs::{History, inputs, swaps};
use trix_bots::network::{self, Memory, PARTS, SIZES};
use trix_bots::practice::{self, Exercise, Habits, Team};
use trix_bots::search::{self, Search};
use trix_engine::cards::Cards;
use trix_engine::moves;
use trix_engine::{self as engine, Contract, Error, Phase, State, View, shuffle};

/// The lower and the higher half, because JAX prefers 32-bit numbers.
fn halves(word: u64) -> [u32; 2] {
    [word as u32, (word >> 32) as u32]
}

fn refuse(error: Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// The attributes of `trix.Rules`, which has already checked them.
#[derive(FromPyObject)]
struct Rules {
    doubling: bool,
    contract_order: Option<[String; 5]>,
    free_heart_leads: bool,
    forced_discard: bool,
    own_double_pays_leader: bool,
    swapped_points: bool,
    redeal: bool,
    stop_early: bool,
}

impl Rules {
    fn read(self) -> PyResult<engine::Rules> {
        let contract = |name: String| {
            let found = Contract::ALL.into_iter().find(|contract| contract.name() == name);
            found.ok_or_else(|| PyValueError::new_err(format!("there is no contract {name}")))
        };
        let contract_order = match self.contract_order {
            None => None,
            Some([a, b, c, d, e]) => {
                Some([contract(a)?, contract(b)?, contract(c)?, contract(d)?, contract(e)?])
            }
        };
        Ok(engine::Rules {
            doubling: self.doubling,
            contract_order,
            free_heart_leads: self.free_heart_leads,
            forced_discard: self.forced_discard,
            own_double_pays_leader: self.own_double_pays_leader,
            swapped_points: self.swapped_points,
            redeal: self.redeal,
            stop_early: self.stop_early,
        })
    }
}

/// One match. `trix.Match` wraps it. Sets of cards and of moves are integers with one bit each.
#[pyclass]
struct Match(engine::Match);

#[pymethods]
impl Match {
    #[new]
    fn new(seed: u64, rules: Rules) -> PyResult<Self> {
        Ok(Match(engine::Match::new(Some(seed), rules.read()?)))
    }

    fn play(&mut self, mv: u8) -> PyResult<()> {
        self.0.play(mv).map_err(refuse)
    }

    #[getter]
    fn legal(&self) -> u64 {
        self.0.state.legal()
    }

    #[getter]
    fn phase(&self) -> &'static str {
        self.0.state.phase.name()
    }

    #[getter]
    fn to_move(&self) -> usize {
        self.0.state.to_move
    }

    #[getter]
    fn deal(&self) -> u8 {
        self.0.state.deal
    }

    #[getter]
    fn owner(&self) -> usize {
        self.0.state.owner
    }

    #[getter]
    fn contract(&self) -> Option<&'static str> {
        self.0.state.contract.map(Contract::name)
    }

    #[getter]
    fn scores(&self) -> [i32; 4] {
        self.0.state.scores
    }

    #[getter]
    fn points(&self) -> [i32; 4] {
        self.0.state.points
    }

    #[getter]
    fn hands(&self) -> [Cards; 4] {
        self.0.state.hands
    }

    #[getter]
    fn moves(&self) -> Vec<u16> {
        // As u16, because Python would show a list of u8 as bytes.
        self.0.moves.iter().map(|&mv| mv.into()).collect()
    }

    /// The score sheet: owner, contract, doubled cards per seat, and points.
    #[getter]
    fn results(&self) -> Vec<(usize, &'static str, [Cards; 4], [i32; 4])> {
        let line = |r: &engine::DealResult| (r.owner, r.contract.name(), r.doubled, r.points);
        self.0.results.iter().map(line).collect()
    }

    /// What the search bot would do for the seat to move. With 0 deals, it is what its guide would
    /// do: the network, or the rule-based player without one.
    #[pyo3(signature = (deals, network=None))]
    fn bot_move(&self, py: Python, deals: u32, network: Option<&Network>) -> PyResult<u8> {
        let (view, legal) = self.turn()?;
        let guide = network.map(|network| network.0.clone());
        Ok(py.detach(|| search::choose(&view, legal, deals, &guide)))
    }

    /// The points that the search bot expects from every legal move.
    #[pyo3(signature = (deals, network=None))]
    fn expected_points(
        &self,
        py: Python,
        deals: u32,
        network: Option<&Network>,
    ) -> PyResult<Vec<(u8, f64)>> {
        let (view, legal) = self.turn()?;
        let guide = network.map(|network| network.0.clone());
        Ok(py.detach(|| {
            let mut search = Search::new(&view, legal, guide);
            search.think(deals);
            search.points().collect()
        }))
    }

    /// What a network sees when the seat to move decides: which of the networks it is, and its
    /// inputs as one bit each in 32-bit numbers.
    fn inputs(&self) -> PyResult<(usize, Vec<u32>)> {
        let (view, legal) = self.turn()?;
        let words = inputs(&view, &History::new(&view), legal);
        Ok((network::part(&view), words.into_iter().flat_map(halves).collect()))
    }

    fn view<'py>(&self, py: Python<'py>, seat: usize) -> PyResult<Bound<'py, PyDict>> {
        if seat > 3 {
            return Err(PyValueError::new_err("seats are numbered 0 to 3"));
        }
        let view = self.0.view(seat);
        let left = Contract::ALL.into_iter().filter(|&c| view.used >> c as u8 & 1 == 0);
        let dict = PyDict::new(py);
        dict.set_item("seat", view.seat)?;
        dict.set_item("phase", view.phase.name())?;
        dict.set_item("to_move", view.to_move)?;
        dict.set_item("asked", view.asked)?;
        dict.set_item("deal", view.deal)?;
        dict.set_item("redeals", view.redeals)?;
        dict.set_item("owner", view.owner)?;
        dict.set_item("contract", view.contract.map(Contract::name))?;
        dict.set_item("contracts_left", left.map(Contract::name).collect::<Vec<_>>())?;
        dict.set_item("scores", view.scores)?;
        dict.set_item("points", view.points)?;
        dict.set_item("hand", view.hand)?;
        dict.set_item("hand_sizes", view.hand_sizes)?;
        dict.set_item("plays", view.plays)?;
        dict.set_item("trick", view.trick)?;
        dict.set_item("captured", view.captured)?;
        dict.set_item("doubled", view.doubled)?;
        dict.set_item("excluded", view.excluded)?;
        dict.set_item("could_hold", view.could_hold)?;
        Ok(dict)
    }
}

impl Match {
    /// What the seat to move may know, and what it may do.
    fn turn(&self) -> PyResult<(View, u64)> {
        let state = &self.0.state;
        if state.phase == Phase::Over {
            return Err(PyValueError::new_err("the match is over"));
        }
        Ok((self.0.view(state.to_move), state.legal()))
    }
}

/// Many matches at once, with the seeds `seed`, `seed + 1` and so on.
///
/// Every property is a numpy array with one entry or row per table. Sets of cards and of moves are
/// uint64 with one bit each; `trix.unpack` turns them into booleans. These arrays show everything,
/// hidden cards included, so a player should only get their own hand and `could_hold`.
#[pyclass]
struct Tables {
    states: Vec<State>,
    seeds: Vec<u64>,
}

impl Tables {
    fn column<'py, T: numpy::Element>(
        &self,
        py: Python<'py>,
        value: impl Fn(&State) -> T,
    ) -> Bound<'py, PyArray1<T>> {
        PyArray1::from_iter(py, self.states.iter().map(value))
    }

    fn rows<'py, T: numpy::Element>(
        &self,
        py: Python<'py>,
        value: impl Fn(&State) -> [T; 4],
    ) -> PyResult<Bound<'py, PyArray2<T>>> {
        let flat = PyArray1::from_iter(py, self.states.iter().flat_map(value));
        flat.reshape([self.states.len(), 4])
    }
}

/// Deals the next cards if the table is waiting for them.
fn deal_next(state: &mut State, seed: u64) {
    if state.phase == Phase::Deal {
        let hands = shuffle(seed, state.deal, state.redeals);
        state.deal(hands).expect("a shuffled deck is a full deal");
    }
}

#[pymethods]
impl Tables {
    #[new]
    #[pyo3(signature = (count, seed=0, rules=None))]
    fn new(count: usize, seed: u64, rules: Option<Rules>) -> PyResult<Self> {
        let rules = rules.map_or(Ok(engine::Rules::default()), Rules::read)?;
        let seeds: Vec<u64> = (0..count as u64).map(|i| seed.wrapping_add(i)).collect();
        let mut states = vec![State::new(rules); count];
        states.iter_mut().zip(&seeds).for_each(|(state, &seed)| deal_next(state, seed));
        Ok(Tables { states, seeds })
    }

    /// Plays one move at every table, given as a uint8 array. Entries for finished matches are
    /// ignored. If any move is illegal, nothing is played anywhere.
    fn play(&mut self, moves: PyReadonlyArray1<u8>) -> PyResult<()> {
        let moves = moves.as_array();
        if moves.len() != self.states.len() {
            return Err(PyValueError::new_err("give one move per table"));
        }
        for (table, (state, &mv)) in self.states.iter().zip(moves).enumerate() {
            if state.phase != Phase::Over && (mv >= 64 || state.legal() >> mv & 1 == 0) {
                let error = Error::Illegal(mv);
                return Err(PyValueError::new_err(format!("table {table}: {error}")));
            }
        }
        for ((state, &mv), &seed) in self.states.iter_mut().zip(moves).zip(&self.seeds) {
            if state.phase != Phase::Over {
                state.play(mv).map_err(refuse)?;
                deal_next(state, seed);
            }
        }
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.states.len()
    }

    /// The legal moves. None when the match is over.
    #[getter]
    fn legal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        self.column(py, State::legal)
    }

    #[getter]
    fn over<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.column(py, |state| state.phase == Phase::Over)
    }

    /// The phase's number in `trix.PHASES`.
    #[getter]
    fn phase<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        self.column(py, |state| state.phase as i32)
    }

    #[getter]
    fn to_move<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        self.column(py, |state| state.to_move as i32)
    }

    /// How many deals are finished.
    #[getter]
    fn deal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        self.column(py, |state| state.deal.into())
    }

    /// How often the current deal has been thrown in.
    #[getter]
    fn redeals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        self.column(py, |state| state.redeals as i32)
    }

    /// The owner of the kingdom.
    #[getter]
    fn owner<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        self.column(py, |state| state.owner as i32)
    }

    /// The contract's number in `trix.CONTRACTS`, or -1.
    #[getter]
    fn contract<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        self.column(py, |state| state.contract.map_or(-1, |contract| contract as i32))
    }

    /// The contracts already played in this kingdom, one bit each.
    #[getter]
    fn used<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        self.column(py, |state| state.used.into())
    }

    /// Who led the current trick.
    #[getter]
    fn leader<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        self.column(py, |state| state.leader as i32)
    }

    /// The card that the player to move may double, or -1.
    #[getter]
    fn asked<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        self.column(py, |state| state.asked().map_or(-1, i32::from))
    }

    /// The cards in the current trick, in the order they were played, then -1.
    #[getter]
    fn trick<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i32>>> {
        self.rows(py, |state| {
            std::array::from_fn(|i| state.trick().get(i).map_or(-1, |&card| card.into()))
        })
    }

    /// Points from finished deals.
    #[getter]
    fn scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i32>>> {
        self.rows(py, |state| state.scores)
    }

    /// Points from the current deal.
    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i32>>> {
        self.rows(py, |state| state.points)
    }

    #[getter]
    fn hands<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u64>>> {
        self.rows(py, |state| state.hands)
    }

    /// Cards that everyone knows a seat does not hold, because of what happened at the table.
    #[getter]
    fn excluded<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u64>>> {
        self.rows(py, |state| state.excluded)
    }

    /// The cards each seat has doubled.
    #[getter]
    fn doubled<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u64>>> {
        self.rows(py, |state| state.doubled)
    }

    /// The cards each seat has won in tricks.
    #[getter]
    fn captured<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u64>>> {
        self.rows(py, |state| state.captured)
    }

    /// The cards each player could hold, as far as this seat can tell.
    fn could_hold<'py>(&self, py: Python<'py>, seat: usize) -> PyResult<Bound<'py, PyArray2<u64>>> {
        self.rows(py, |state| state.could_hold(seat))
    }
}

/// The names of the 64 moves, in order.
#[pyfunction]
fn move_names() -> Vec<String> {
    (0..64).map(moves::name).collect()
}

/// A trained network, from the bytes of its file.
#[pyclass(frozen)]
struct Network(Arc<network::Network>);

#[pymethods]
impl Network {
    #[new]
    fn new(file: &[u8]) -> PyResult<Self> {
        let network = network::Network::new(file).map_err(PyValueError::new_err)?;
        Ok(Network(Arc::new(network)))
    }

    /// Reads the file that `trix.train` writes.
    #[staticmethod]
    fn load(file: PathBuf) -> PyResult<Self> {
        Network::new(&std::fs::read(file)?)
    }

    /// The points that the network expects from every legal move of the player to move, from now
    /// until the end of the deal. For a contract, it is how much better than the average player
    /// it goes, in this deal and in the owner's later ones.
    fn values(&self, game: &Match) -> PyResult<Vec<(u8, f32)>> {
        let (view, legal) = game.turn()?;
        Ok(self.0.values(&view, &History::new(&view), legal, &mut Memory::default()).collect())
    }
}

/// Players who practise in the background, for `trix.train`.
#[pyclass(frozen)]
struct Practice(practice::Practice);

type Table<'py, T> = Bound<'py, PyArray2<T>>;

#[pymethods]
impl Practice {
    /// The rule-based player takes all seats at first.
    #[new]
    fn new(threads: usize, seed: u64, exercises: f64, random_moves: f64, older: f64) -> Self {
        let habits = Habits { exercises, random_moves, older };
        Practice(practice::Practice::start(threads, seed, habits, Team::default()))
    }

    /// Lets these networks play from now on. The newest opponent is the last one.
    fn change(&self, learner: &Network, opponents: Vec<PyRef<Network>>) {
        let opponents = opponents.iter().map(|network| network.0.clone()).collect();
        self.0.change(Team { learner: Some(learner.0.clone()), opponents });
    }

    /// Waits up to a second for this many exercises for one network. Returns which network they
    /// are for, their inputs and legal moves as one bit each in 32-bit numbers, and the points
    /// that every move brought.
    #[allow(clippy::type_complexity)]
    fn take<'py>(
        &self,
        py: Python<'py>,
        count: usize,
    ) -> PyResult<Option<(usize, Table<'py, u32>, Table<'py, u32>, Table<'py, i16>)>> {
        let Some((part, exercises)) = py.detach(|| self.0.take(count, Duration::from_secs(1)))
        else {
            return Ok(None);
        };
        fn table<'py, T: numpy::Element, I: Iterator<Item = T>>(
            py: Python<'py>,
            exercises: &[Exercise],
            row: impl Fn(&Exercise) -> I,
        ) -> PyResult<Table<'py, T>> {
            let flat: Vec<T> = exercises.iter().flat_map(row).collect();
            let width = flat.len() / exercises.len();
            PyArray1::from_vec(py, flat).reshape([exercises.len(), width])
        }
        let inputs = table(py, &exercises, |one| one.inputs.into_iter().flat_map(halves))?;
        let legal = table(py, &exercises, |one| halves(one.legal).into_iter())?;
        let points = table(py, &exercises, |one| one.points.into_iter())?;
        Ok(Some((part, inputs, legal, points)))
    }

    /// How many matches have been started.
    #[getter]
    fn matches(&self) -> u64 {
        self.0.matches()
    }
}

/// How the suits can change places: the new suit of each suit, and where that takes every input
/// and every move.
#[pyfunction]
fn suit_swaps(py: Python) -> PyResult<(Table<i32>, Table<i32>, Table<i32>)> {
    let swaps = swaps();
    let table = |flat: Vec<i32>| {
        let width = flat.len() / swaps.len();
        PyArray1::from_vec(py, flat).reshape([swaps.len(), width])
    };
    let suits = swaps.iter().flat_map(|swap| swap.suits.map(i32::from)).collect();
    let inputs = swaps.iter().flat_map(|swap| swap.inputs.iter().map(|&i| i as i32)).collect();
    let moves = swaps.iter().flat_map(|swap| swap.moves.iter().map(|&i| i as i32)).collect();
    Ok((table(suits)?, table(inputs)?, table(moves)?))
}

/// Lets a player play against three of another kind, as the program `arena` does. Returns the
/// share of the matches it won in percent and its points per match, each with its margin.
#[pyfunction]
fn compare(py: Python, one: &str, others: &str, matches: u64) -> PyResult<[(f64, f64); 2]> {
    if matches < 2 {
        return Err(PyValueError::new_err("play at least 2 matches"));
    }
    let [one, others] = [Player::new(one), Player::new(others)];
    let (one, others) =
        (one.map_err(PyValueError::new_err)?, others.map_err(PyValueError::new_err)?);
    let report = py.detach(|| arena::compare(&one, &others, matches));
    Ok([report.wins, report.points].map(|average| (average.value, average.margin)))
}

#[pymodule]
fn _engine(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Match>()?;
    module.add_class::<Tables>()?;
    module.add_class::<Network>()?;
    module.add_class::<Practice>()?;
    module.add("LAYERS", SIZES)?;
    module.add("PARTS", PARTS)?;
    module.add_function(wrap_pyfunction!(compare, module)?)?;
    module.add_function(wrap_pyfunction!(suit_swaps, module)?)?;
    module.add_function(wrap_pyfunction!(move_names, module)?)
}
