"""Study H: send the prompts to Claude models through the Message Batches API.
The API key is read from a file at the moment a request is sent and goes only to api.anthropic.com.
  python run_claude.py KEYFILE pilot [MODEL ...] 20 queries per model, direct requests; prints usage and projected cost
  python run_claude.py KEYFILE submit           one batch per model (refused if the projected maximum exceeds the cap)
  python run_claude.py KEYFILE collect          fetches finished batches; writes responses_<model>.jsonl
Files (in the folder given by STUDY_H_DIR, default: this script's folder): prompts.jsonl in; batches.json, pilot.jsonl,
responses_<model>.jsonl, spend.json out."""
import http.client, json, os, re, sys, time

DIR = os.environ.get("STUDY_H_DIR", os.path.dirname(os.path.abspath(__file__)))
HOST = "api.anthropic.com"; VERSION = "2023-06-01"; CAP = 30.0; BATCH = 0.5; MAX_TOKENS = 64
MODELS = {  # name: (model id, input $/MTok, output $/MTok, extra request fields)
    "haiku45": ("claude-haiku-4-5-20251001", 1.0, 5.0, {}),
    "opus46": ("claude-opus-4-6", 5.0, 25.0, {}),
    "haiku55": ("claude-haiku-5-5", 0.10, 0.50, {"thinking": {"type": "disabled"}}),
}


def api(keyfile, method, path, payload=None, timeout=120):
    """One request to api.anthropic.com; returns (status, parsed body or text). No redirects are followed."""
    try:
        with open(keyfile, encoding="utf8") as f:
            raw = f.read(); m = re.search(r"sk-ant-[A-Za-z0-9_\-]+", raw)
            headers = {"x-api-key": m.group(0) if m else raw.strip(), "anthropic-version": VERSION, "content-type": "application/json"}
            del raw, m
        c = http.client.HTTPSConnection(HOST, timeout=timeout)
        c.request(method, path, body=None if payload is None else json.dumps(payload), headers=headers)
        r = c.getresponse(); body = r.read().decode("utf8"); status = r.status; c.close(); del headers
        try: return status, json.loads(body)
        except ValueError: return status, body
    except Exception as e:
        return -1, type(e).__name__


NO_TEMPERATURE = {"haiku55"}   # the API rejects temperature for this model; its default sampling is used


def params(name, p):
    mid, _, _, extra = MODELS[name]
    q = {"model": mid, "max_tokens": MAX_TOKENS, "temperature": 0, "system": p["system"],
         "messages": [{"role": "user", "content": p["prompt"]}], **extra}
    if name in NO_TEMPERATURE: del q["temperature"]
    return q


def cost(name, usage, batch=True):
    _, pi, po, _ = MODELS[name]
    return (usage.get("input_tokens", 0) * pi + usage.get("output_tokens", 0) * po) / 1e6 * (BATCH if batch else 1)


def load_spend():
    f = os.path.join(DIR, "spend.json")
    return json.load(open(f)) if os.path.exists(f) else {"pilot": 0.0, "batches": 0.0}


def save_spend(s): json.dump(s, open(os.path.join(DIR, "spend.json"), "w"), indent=1)


def text_of(msg):
    return "".join(b.get("text", "") for b in msg.get("content", []) if b.get("type") == "text")


def main():
    keyfile, mode = sys.argv[1], sys.argv[2]
    prompts = [json.loads(l) for l in open(os.path.join(DIR, "prompts.jsonl"), encoding="utf8")]
    ids = {f"q{k:05d}": p for k, p in enumerate(prompts)}
    spend = load_spend()
    if mode == "pilot":
        out = open(os.path.join(DIR, "pilot.jsonl"), "a", encoding="utf8"); tok = {}
        for name in (sys.argv[3:] or MODELS):
            n_in = n_out = 0
            for p in prompts[::len(prompts) // 20][:20]:
                st, r = api(keyfile, "POST", "/v1/messages", params(name, p))
                if st != 200:
                    print(name, "status", st, (r.get("error", {}).get("message") if isinstance(r, dict) else r)); break
                u = r.get("usage", {}); n_in += u.get("input_tokens", 0); n_out += u.get("output_tokens", 0)
                spend["pilot"] += cost(name, u, batch=False)
                out.write(json.dumps({"model": name, "id": p["id"], "answer": text_of(r), "usage": u,
                                      "blocks": [b.get("type") for b in r.get("content", [])]}) + "\n")
            tok[name] = (n_in, n_out)
        out.close(); save_spend(spend)
        total_max = 0.0
        for name, (n_in, n_out) in tok.items():
            if n_in == 0: continue
            per_in = n_in / 20; per_out = n_out / 20
            est = cost(name, {"input_tokens": per_in * len(prompts), "output_tokens": per_out * len(prompts)})
            mx = cost(name, {"input_tokens": per_in * 1.1 * len(prompts), "output_tokens": MAX_TOKENS * len(prompts)})
            total_max += mx
            print(f"{name}: {per_in:.0f} input and {per_out:.1f} output tokens per query; batch estimate ${est:.2f}, at most ${mx:.2f}")
        print(f"pilot spent ${spend['pilot']:.3f}; all batches at most ${total_max:.2f}; cap ${CAP:.0f}")
    elif mode == "submit":
        bf = os.path.join(DIR, "batches.json"); batches = json.load(open(bf)) if os.path.exists(bf) else {}
        for name in MODELS:
            if name in batches: print(name, "already submitted:", batches[name]); continue
            req = [{"custom_id": k, "params": params(name, p)} for k, p in ids.items()]
            mx = cost(name, {"input_tokens": 400 * len(req), "output_tokens": MAX_TOKENS * len(req)})
            if spend["pilot"] + spend["batches"] + mx > CAP:
                print(name, f"not submitted: projected maximum ${mx:.2f} would pass the cap"); continue
            st, r = api(keyfile, "POST", "/v1/messages/batches", {"requests": req}, timeout=1800)
            if st != 200: print(name, "status", st, (r.get("error", {}).get("message") if isinstance(r, dict) else r)); continue
            batches[name] = r["id"]; spend["batches"] += mx; save_spend(spend)   # reserve the maximum until collected
            json.dump(batches, open(bf, "w"), indent=1); print(name, "submitted", r["id"], f"(at most ${mx:.2f})")
    elif mode == "collect":
        batches = json.load(open(os.path.join(DIR, "batches.json"))); spent = spend["pilot"]
        for name, bid in batches.items():
            st, r = api(keyfile, "GET", f"/v1/messages/batches/{bid}")
            if st != 200: print(name, "status", st); continue
            print(name, r.get("processing_status"), r.get("request_counts"))
            if r.get("processing_status") != "ended": continue
            st, body = api(keyfile, "GET", f"/v1/messages/batches/{bid}/results", timeout=1800)
            if st != 200: print(name, "results status", st); continue
            lines = body.splitlines() if isinstance(body, str) else [json.dumps(x) for x in body]
            with open(os.path.join(DIR, f"responses_{name}.jsonl"), "w", encoding="utf8") as f:
                for line in lines:
                    if not line.strip(): continue
                    x = json.loads(line); res = x.get("result", {})
                    msg = res.get("message", {}) if res.get("type") == "succeeded" else {}
                    u = msg.get("usage", {}); spent += cost(name, u)
                    f.write(json.dumps({"id": ids[x["custom_id"]]["id"], "status": res.get("type"), "answer": text_of(msg),
                                        "usage": u, "model": msg.get("model")}, ensure_ascii=False) + "\n")
            print(name, "written", len(lines), "results")
        spend["actual"] = spent; save_spend(spend); print(f"actual spend so far ${spent:.2f}")


if __name__ == "__main__":
    main()
