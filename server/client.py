#!/usr/bin/env python3
"""A small program that talks to the server. Start the server first, then this one.

    new left 2C 5C JC 3D 9D KD 4H 8H QH 6S TS AS 7C    your 13 cards in left's kingdom
    new 2C 5C ...                                      the next deal: the server knows whose it is
    left queens                                        what happens, one or more things at once
    left KC
    me 5C, right 3C, across 8C
    undo                                               takes back the last line
"""

import json
import sys
import urllib.error
import urllib.request

ADDRESS = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
SEATS = ["me", "right", "across", "left"]


def send(path: str, **body) -> dict:
    request = urllib.request.Request(ADDRESS + path, json.dumps(body).encode())
    try:
        with urllib.request.urlopen(request) as answer:
            return json.load(answer)
    except urllib.error.HTTPError as error:
        return json.load(error)
    except urllib.error.URLError as error:
        return {"error": f"no server at {ADDRESS}: is it running? ({error.reason})"}


def ask(line: str) -> dict:
    words = line.lower().split()
    if words[0] == "undo":
        return send("/undo")
    if words[0] != "new":
        return send("/play", play=line)
    words.pop(0)
    body = {"owner": words.pop(0)} if words and words[0] in SEATS else {}
    return send("/new", hand=" ".join(words), **body)


print(__doc__)
while True:
    try:
        line = input("> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not line:
        continue
    answer = ask(line)
    if "error" in answer:
        print("  !", answer["error"])
        continue
    print(" ", answer["table"])
    if answer["play"]:
        points = ", ".join(f"{move} {value:+}" for move, value in answer["points"].items())
        print("  =>", answer["say"], f"({points})" if points else "")
