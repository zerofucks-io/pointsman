"""Drive the shared Lab simulation from this computer.

    from simulator.lab.drive import note, start, do
"""
import json
import urllib.request

URL = "http://127.0.0.1:8900/api/lab"


def do(type, **data):
    body = json.dumps({"type": type, **data}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=20))
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read().decode()) from None


def note(title, text="", table=None):
    do("note", title=title, text=text, table=table)


def start(config, speed=5):
    do("start", config=config)
    do("run", playing=True, speed=speed)
