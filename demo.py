"""Live demo client: talk to the running service like the assistant's user, and watch it remember, update and forget.

  python demo.py                       # service on http://localhost:8000
  python demo.py --base http://localhost:8001

At the prompt:
  <any text>             a chat message from the user ("remember this")
  <text ending in ?>     a question (so is anything starting with '?')
  <message> then ? <q>   send the message, then ask the question
  e @someone: text       an app event: a Slack DM that arrives from someone else (a fact that only arrives via an app)
  /reset                 wipe memory
  /ts 2026-11-10T09:00   set the clock for the next messages (default: starts 2026-11-10 09:00, +20 min per message)
  /quit
"""
import argparse
import datetime as dt
import json
import re
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://localhost:8000")
args = ap.parse_args()
BASE = args.base.rstrip("/")
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
clock = dt.datetime(2026, 11, 10, 9, 0, tzinfo=IST)
n = 0


def post(path, body, timeout=120):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def send(msg):
    global clock, n
    n += 1
    msg["id"] = f"m{n:03d}"
    msg["ts"] = clock.isoformat()
    t = time.time()
    post("/message", {"message": msg})
    print(f"   stored as {msg['id']} at {clock.strftime('%a %d %b %H:%M')}  ({time.time() - t:.1f}s)")
    clock += dt.timedelta(minutes=20)


def ask(question):
    t = time.time()
    out = post("/answer", {"question": question})
    print(f"\nANSWER: {out['answer']}   ({time.time() - t:.1f}s)")
    for e in out.get("evidence", []):
        print(f"   evidence {e['message_id']}: {e['text'][:110]}")
    if not out.get("evidence"):
        print("   evidence: none")


def handle(line):
    global clock, n
    line = line.strip()
    if not line:
        return
    if line == "/reset":
        post("/reset", {})
        n = 0
        print("   memory wiped")
    elif line.startswith("/ts "):
        clock = dt.datetime.fromisoformat(line[4:].strip()).replace(tzinfo=IST)
        print("   clock set to", clock.isoformat())
    elif line.startswith("e ") and ":" in line:
        who, _, text = line[2:].partition(":")
        send({"type": "event", "source": "inbound", "op": "add_message",
              "data": {"id": f"ev{n + 1}", "from": who.strip(), "to": "@me", "text": text.strip(), "ts": clock.isoformat()}})
    elif line.startswith("?"):
        ask(line.lstrip("? ").strip())
    elif line.endswith("?"):
        ask(line)
    else:
        send({"type": "chat", "turns": [{"role": "user", "content": line}]})


post("/reset", {})
print(f"Connected to {BASE}. Memory is empty. Type text to tell the assistant something, a question ending in ? to ask, /quit to exit.")
while True:
    try:
        line = input("\n> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if line == "/quit":
        break
    for part in re.split(r"\s+then\s+(?=\?)", line):  # "message then ? question" = two steps
        handle(part)
