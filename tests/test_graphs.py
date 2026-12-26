"""The graphs of the training: what the page makes of a log, and which files it hands out."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

ROOT = Path(__file__).parents[1]
ERRORS = "king 1.592, queens 1.731, diamonds 0.947, ltoosh 0.350, trix 0.684, choice 2.066"
# The training was stopped once, went on after the last save, and crashed once.
LOG = f"""\
 0:00  16 processor threads play and learn.
 0:00  The networks have layers of 1024 and 128 numbers.
 0:00  They started with what runs/second/network.trix had learned.
 0:03  10.0 million exercises since the start. Error: {ERRORS}
 0:41  EXAM of older-00.trix against three rule-based players: wins 36% of the matches (25% is even), +86 points a match, give or take 7
 0:41  EXAM of older-00.trix against three copies of the first version: wins 25% of the matches (25% is even), +0 points a match, give or take 0
 0:42  EXAM of older-00.trix against three strangers: wins 70% of the matches (25% is even), +401 points a match, give or take 6
 0:45  EXAM of older-00.trix against three quick search bots: wins 20% of the matches (25% is even), -28 points a match, give or take 13
 0:52  200.0 million exercises since the start. Error: {ERRORS}
 0:50  16 processor threads play and learn until 9:30.
 0:50  1.0 million exercises since the start. Error: {ERRORS}
It has crashed. It goes on in a minute from what was saved.
 0:50  16 processor threads play and learn until 9:30.
 1:05  37.0 million exercises since the start. Error: {ERRORS.replace("1.592", "1.401")}
"""
NEW = " 1:16  EXAM of older-01.trix against three rule-based players: wins 41% of the matches (25% is even), +120 points a match, give or take 7\n"
NEW += " 1:16  STOPPED: the networks now lose against their first version, so something is wrong\n"


@pytest.fixture
def graphs(tmp_path, network_file):
    """The address of the graphs, and the log that they show."""
    for name, age in ("first night", 60), ("second", 0):
        (tmp_path / name).mkdir()
        log = tmp_path / name / "log.txt"
        log.write_text(LOG)
        os.utime(log, (log.stat().st_mtime - age,) * 2)
    network_file.rename(tmp_path / "second" / "network.trix")
    (tmp_path / "second" / "state").write_bytes(b"state")
    command = [sys.executable, ROOT / "graphs.py", "--runs", tmp_path, "--port", "8100"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as server:
        yield re.search(r"http://\S+", server.stdout.readline())[0], log
        server.terminate()


def test_it_hands_out_logs_and_networks_and_nothing_else(graphs):
    address, log = graphs
    assert json.load(urlopen(f"{address}/trainings")) == ["second", "first night"]
    assert urlopen(f"{address}/first%20night/log.txt").read().decode() == LOG
    assert urlopen(f"{address}/second/network.trix").read() == (log.parent / "network.trix").read_bytes()
    assert urlopen(f"{address}/second/table").read() == (ROOT / "trix.html").read_bytes()
    for path in "second/state", "first%20night/network.trix", "third/log.txt", "second/../second/state", "../graphs.py":
        with pytest.raises(HTTPError, match="404"):
            urlopen(f"{address}/{path}")


def test_the_page_shows_what_the_log_says(graphs):
    try:
        subprocess.run(["node", "-e", "require('playwright')"], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("this test needs Node and Playwright")
    address, log = graphs
    script = Path(__file__).with_name("read_graphs.js")
    run = subprocess.run(["node", script, address, log, NEW], check=True, stdout=subprocess.PIPE)
    page = json.loads(run.stdout)
    before, after = page["before"], page["after"]
    assert page["errors"] == []
    assert before["state"].startswith("Running. It has crashed and gone on (1×). Checked at ")
    # 238 million in all: 200 before the stop, 1 before the crash and 37 since.
    assert before["tiles"] == [
        "Time 1:05 of 9:30 hours, and then the last exams",
        "Exercises 238 million 41,100 a second",
        "Against rule-based players +86 points a match, wins 36%",
        "Against copies of the first version 0 points a match, wins 25%",
        "Against strangers +401 points a match, wins 70%",
        "Against quick search bots −28 points a match, wins 20%",
    ]
    assert before["charts"][:5] == [
        "Against three rule-based players: +86 at 0:41, +86 at 0:41",
        "Against three quick search bots: −28 at 0:45, −28 at 0:45",
        "Against three copies of the first version: 0 at 0:41, 0 at 0:41",
        "Against three strangers: +401 at 0:42, +401 at 0:42",
        "King of Hearts: 1.592 at 0:03, 1.401 at 1:05",
    ]
    assert (before["dots"], after["dots"]) == ([1, 1, 1, 1], [2, 1, 1, 1])
    assert after["state"].startswith("It has stopped: the networks now lose against their first version, so ")
    assert after["exams"] == [
        ["0:41", "older-00.trix", "rule-based players", "36%", "+86 ± 7"],
        ["0:41", "older-00.trix", "copies of the first version", "25%", "0 ± 0"],
        ["0:42", "older-00.trix", "strangers", "70%", "+401 ± 6"],
        ["0:45", "older-00.trix", "quick search bots", "20%", "−28 ± 13"],
        ["1:16", "older-01.trix", "rule-based players", "41%", "+120 ± 7"],
    ]
    assert after["tiles"][2] == "Against rule-based players +120 points a match, wins 41%"
    tip = ["+120", "points a match, give or take 7", "wins 41% of the matches", "older-01.trix", "1:16"]
    assert page["tip"].split("\n") == tip
    assert page["table"] == {"trained": True, "players": ["person", "network", "network", "network"]}
