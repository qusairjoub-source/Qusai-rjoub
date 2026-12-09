import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder=".")
CORS(app)

DB_FILE = "learned_codes.json"
STATE_FILE = "learner_state.json"

TOPICS = [
    ("self attention transformer", "Python"),
    ("cosine similarity vector search", "Rust"),
    ("adam optimizer gradient descent", "JavaScript"),
    ("topk retrieval ranking", "Go"),
]

worker_started = False
worker_lock = threading.Lock()


def load_db():
    if os.path.exists(DB_FILE):
        with open(DB_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
    return []


def save_db(items):
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"enabled": True, "interval_sec": 45, "topic_index": 0, "total_learned": 0, "last_run": None}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def detect_lang(code_text, default_lang="Python"):
    if re.search(r"\bdef\s+\w+\s*\(|\bimport\s+\w+", code_text):
        return "Python"
    if re.search(r"\bfunction\s+\w+\s*\(|\bconst\s+\w+\s*=", code_text):
        return "JavaScript"
    if re.search(r"\bpub\s+fn\s+\w+|\blet\s+mut\b", code_text):
        return "Rust"
    if re.search(r"\bpackage\s+\w+|\bfunc\s+\w+\s*\(", code_text):
        return "Go"
    return default_lang


def search_github_codes(query, lang="Python", limit=3):
    q = urllib.parse.quote(f"{query} language:{lang}")
    url = f"https://api.github.com/search/code?q={q}&per_page={limit}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "Nubough-Auto-Server/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="ignore"))

    discovered = []
    for item in payload.get("items", []):
        html_url = item.get("html_url", "")
        repo_full = (item.get("repository") or {}).get("full_name", "")
        path = item.get("path", "code")
        if "/blob/" not in html_url:
            continue
        raw_url = html_url.replace("https://github.com/", "https://raw.githubusercontent.com/").replace("/blob/", "/")
        try:
            r_req = urllib.request.Request(raw_url, headers={"User-Agent": "Nubough-Auto-Server/1.0"})
            with urllib.request.urlopen(r_req, timeout=10) as r_resp:
                src = r_resp.read().decode("utf-8", errors="ignore")
            snippet = "\n".join(src.splitlines()[:40]).strip()
            if len(snippet) > 25:
                discovered.append(
                    {
                        "lang": detect_lang(snippet, lang),
                        "topic": f"{repo_full}/{path}",
                        "code": snippet[:2200],
                    }
                )
        except Exception:
            continue
    return discovered


def run_learning_step(custom_query=None, custom_lang=None):
    state = load_state()
    if custom_query:
        query, lang = custom_query, (custom_lang or "Python")
    else:
        idx = int(state.get("topic_index", 0)) % len(TOPICS)
        query, lang = TOPICS[idx]
        state["topic_index"] = (idx + 1) % len(TOPICS)

    added_items = []
    try:
        found = search_github_codes(query=query, lang=lang, limit=3)
        db = load_db()
        seen = {re.sub(r"\s+", " ", x.get("code", "")).strip() for x in db}
        for item in found:
            fp = re.sub(r"\s+", " ", item["code"]).strip()
            if fp and fp not in seen:
                seen.add(fp)
                db.insert(0, item)
                added_items.append(item)
        if added_items:
            save_db(db)
            state["total_learned"] = int(state.get("total_learned", 0)) + len(added_items)
    except Exception:
        pass

    state["last_run"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_state(state)
    return added_items, state


def background_worker():
    while True:
        state = load_state()
        if state.get("enabled", True):
            run_learning_step()
        time.sleep(max(20, int(state.get("interval_sec", 45))))


def start_worker_once():
    global worker_started
    with worker_lock:
        if not worker_started:
            t = threading.Thread(target=background_worker, daemon=True)
            t.start()
            worker_started = True


start_worker_once()


@app.route("/")
def index():
    return send_from_directory(".", "nubough-final-platform.html")


@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({"state": load_state(), "total_codes": len(load_db())})


@app.route("/api/codes", methods=["GET"])
def get_codes():
    return jsonify({"codes": load_db()})


@app.route("/api/config", methods=["POST"])
def config():
    body = request.get_json(silent=True) or {}
    state = load_state()
    if "enabled" in body:
        state["enabled"] = bool(body["enabled"])
    if "interval_sec" in body:
        state["interval_sec"] = max(20, int(body["interval_sec"]))
    save_state(state)
    return jsonify({"ok": True, "state": state})


@app.route("/api/learn-now", methods=["POST"])
def learn_now():
    body = request.get_json(silent=True) or {}
    added, state = run_learning_step(body.get("query"), body.get("lang"))
    return jsonify({"ok": True, "added": len(added), "items": added, "state": state})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5050"))
    app.run(host="0.0.0.0", port=port, debug=False)
              
