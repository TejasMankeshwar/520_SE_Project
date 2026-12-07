#!/usr/bin/env python3
"""
web_dashboard.py
Interactive Browser-Based Dashboard for LANTERN Replication Pipeline.
Zero external dependencies (uses standard library http.server, threading, subprocess).

Usage:
    python3 replication/scripts/web_dashboard.py [PORT]
Default: http://localhost:8080
"""

import os
import sys
import json
import time
import urllib.request
import urllib.parse
import subprocess
import threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPLICATION_DIR = os.path.join(PROJECT_ROOT, "replication")
RESULTS_DIR = os.path.join(REPLICATION_DIR, "results")

DEFAULT_PORT = int(os.environ.get("PORT", "8080"))

# Global execution state
pipeline_lock = threading.Lock()
pipeline_state = {
    "running": False,
    "strategy": None,
    "logs": [],
    "exit_code": None,
    "process": None
}

execl_state = {
    "running": False,
    "process": None
}

def append_log(line: str):
    with pipeline_lock:
        pipeline_state["logs"].append(line)
        if len(pipeline_state["logs"]) > 5000:
            pipeline_state["logs"] = pipeline_state["logs"][-5000:]

def check_service(url, timeout=1.5):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(url, headers={"User-Agent": "LANTERN-Dashboard"})
        with opener.open(req, timeout=timeout) as resp:
            return resp.status in (200, 204), resp.read().decode("utf-8", errors="ignore")
    except Exception as e:
        return False, str(e)

def run_pipeline_worker(strategy, model, api_base, api_key, execl_url, dataset_path, prompt_strategy="baseline", classifier="none", top_k=3):
    global pipeline_state
    append_log(f"[{time.strftime('%H:%M:%S')}] Launching pipeline: {strategy.upper()} | Prompt: {prompt_strategy.upper()} | Classifier: {classifier.upper()} (Top-{top_k})...")
    append_log(f"[{time.strftime('%H:%M:%S')}] Model: {model} | API Base: {api_base}")
    append_log(f"[{time.strftime('%H:%M:%S')}] Dataset: {dataset_path} | ExecEval: {execl_url}\n")

    env = os.environ.copy()
    env["API_KEY"] = api_key
    env["API_BASE"] = api_base
    env["MODEL_NAME"] = model
    env["EXECL_URL"] = execl_url
    env["PROMPT_STRATEGY"] = prompt_strategy
    env["CLASSIFIER_MODEL"] = classifier
    env["CLASSIFIER_TOP_K"] = str(top_k)
    env["NO_PROXY"] = "localhost,127.0.0.1"
    env["no_proxy"] = "localhost,127.0.0.1"
    env["PYTHONPATH"] = os.path.join(PROJECT_ROOT, "LANTERN") + ":" + env.get("PYTHONPATH", "")

    venv_python = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
    python_bin = venv_python if os.path.exists(venv_python) else sys.executable

    cmd = [
        python_bin,
        os.path.join(REPLICATION_DIR, "scripts", "run_replication.py"),
        "--strategy", strategy,
        "--prompt_strategy", prompt_strategy,
        "--classifier", classifier,
        "--top_k", str(top_k),
        "--restart",
        "--model", model,
        "--api_base", api_base,
        "--api_key", api_key,
        "--execl_url", execl_url,
        "--dataset_path", dataset_path
    ]

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        with pipeline_lock:
            pipeline_state["process"] = proc

        for line in iter(proc.stdout.readline, ''):
            append_log(line.rstrip("\n"))

        proc.stdout.close()
        return_code = proc.wait()
        with pipeline_lock:
            pipeline_state["running"] = False
            pipeline_state["exit_code"] = return_code
            pipeline_state["process"] = None
        append_log(f"\n[{time.strftime('%H:%M:%S')}] Pipeline process exited with code {return_code}.")
    except Exception as err:
        append_log(f"\n[{time.strftime('%H:%M:%S')}] Pipeline error: {err}")
        with pipeline_lock:
            pipeline_state["running"] = False
            pipeline_state["exit_code"] = -1
            pipeline_state["process"] = None

def _extract_llm_content(data):
    """Extract assistant text and fenced code block from an LLM response JSON dict."""
    if not isinstance(data, dict):
        return "", ""
    oai = data.get("oai_response", {})
    choices = oai.get("choices", [])
    raw = ""
    if choices and isinstance(choices, list):
        raw = choices[0].get("message", {}).get("content", "") or ""
    code = raw
    if "```" in raw:
        parts = raw.split("```")
        if len(parts) >= 3:
            block = parts[1]
            # Strip optional language tag on first line
            lines = block.split("\n", 1)
            if len(lines) == 2 and len(lines[0].strip()) <= 20 and " " not in lines[0].strip():
                code = lines[1]
            else:
                code = block
    return raw.strip(), code.strip()

def _summarize_unit_tests(row):
    """Summarize unit_test_results list into outcome, counts, and sample cases."""
    utr_outer = row.get("unit_test_results", [])
    tests = utr_outer[0] if utr_outer and isinstance(utr_outer[0], list) else []
    total = len(tests)
    passed = sum(1 for t in tests if t.get("exec_outcome") == "PASSED")
    if total > 0 and passed == total:
        outcome = "PASSED"
    elif tests:
        non_pass = [t.get("exec_outcome") for t in tests if t.get("exec_outcome") != "PASSED"]
        outcome = non_pass[0] if non_pass else "UNKNOWN"
    else:
        outcome = "NO_TESTS"
    samples = []
    for idx, t in enumerate(tests[:8]):
        samples.append({
            "index": idx + 1,
            "exec_outcome": t.get("exec_outcome", "UNKNOWN"),
            "input": str(t.get("input", ""))[:180],
            "expected": str(t.get("output", ""))[:180],
            "actual": str(t.get("result", ""))[:180],
            "time_consumed": t.get("time_consumed")
        })
    return {
        "outcome": outcome,
        "passed": passed,
        "total": total,
        "samples": samples
    }

def _load_jsonl_by_uid(folder_path):
    """Read all *.jsonl files in a folder and map bug_code_uid -> row."""
    by_uid = {}
    if not os.path.isdir(folder_path):
        return by_uid
    for fn in sorted(os.listdir(folder_path)):
        if not fn.endswith(".jsonl"):
            continue
        fpath = os.path.join(folder_path, fn)
        try:
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    uid = row.get("source_data", {}).get("bug_code_uid")
                    if uid:
                        by_uid[uid] = row
        except Exception:
            continue
    return by_uid

def _load_json_dir_by_uid(folder_path):
    """Read all *.json files in a stage folder and map bug_code_uid -> parsed dict."""
    by_uid = {}
    if not os.path.isdir(folder_path):
        return by_uid
    for fn in sorted(os.listdir(folder_path)):
        if not fn.endswith(".json"):
            continue
        fpath = os.path.join(folder_path, fn)
        try:
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                data = json.load(f)
            uid = data.get("source_data", {}).get("bug_code_uid")
            if uid:
                by_uid[uid] = data
        except Exception:
            continue
    return by_uid

def _get_iter_dirs(strat_dir):
    """Return sorted list of (iter_num, iter_path) for iter_1, iter_2, ..."""
    iters = []
    if not os.path.isdir(strat_dir):
        return iters
    for name in os.listdir(strat_dir):
        if name.startswith("iter_") and name[5:].isdigit():
            iters.append((int(name[5:]), os.path.join(strat_dir, name)))
    return sorted(iters, key=lambda x: x[0])

def list_strategies_summary():
    """List available strategy result folders with bug and fix counts."""
    strategies = []
    if not os.path.isdir(RESULTS_DIR):
        return strategies
    for name in sorted(os.listdir(RESULTS_DIR)):
        strat_dir = os.path.join(RESULTS_DIR, name)
        if not os.path.isdir(strat_dir) or name == "logs":
            continue
        eval0 = _load_jsonl_by_uid(os.path.join(strat_dir, "eval_apr_val_execeval"))
        if not eval0 and not _get_iter_dirs(strat_dir):
            continue
        fixed_uids = set()
        for uid, row in eval0.items():
            if _summarize_unit_tests(row)["outcome"] == "PASSED":
                fixed_uids.add(uid)
        iter_dirs = _get_iter_dirs(strat_dir)
        for _, ipath in iter_dirs:
            for uid, row in _load_jsonl_by_uid(os.path.join(ipath, "eval")).items():
                if _summarize_unit_tests(row)["outcome"] == "PASSED":
                    fixed_uids.add(uid)
        strategies.append({
            "name": name,
            "total_bugs": len(eval0),
            "fixed_bugs": len(fixed_uids),
            "iterations": len(iter_dirs)
        })
    return strategies

def list_bugs_for_strategy(strategy):
    """Return summary list of all bug instances for a given strategy."""
    strat_dir = os.path.abspath(os.path.join(RESULTS_DIR, strategy))
    if not strat_dir.startswith(os.path.abspath(RESULTS_DIR)) or not os.path.isdir(strat_dir):
        return []
    eval0 = _load_jsonl_by_uid(os.path.join(strat_dir, "eval_apr_val_execeval"))
    iter_dirs = _get_iter_dirs(strat_dir)
    iter_evals = {it: _load_jsonl_by_uid(os.path.join(ipath, "eval")) for it, ipath in iter_dirs}
    iter_decisions = {}
    for it, ipath in iter_dirs:
        dec_file = os.path.join(ipath, "decision.json")
        if os.path.isfile(dec_file):
            try:
                with open(dec_file, "r", encoding="utf-8") as f:
                    iter_decisions[it] = json.load(f)
            except Exception:
                iter_decisions[it] = {}
        else:
            iter_decisions[it] = {}

    bugs = []
    for uid, row0 in eval0.items():
        sd = row0.get("source_data", {})
        s0 = _summarize_unit_tests(row0)
        fixed = s0["outcome"] == "PASSED"
        fixed_in_iter = 0 if fixed else None
        route_chain = []
        for it, _ in iter_dirs:
            row_it = iter_evals[it].get(uid)
            tgt = iter_decisions[it].get(uid)
            if not tgt and row_it:
                tgt = row_it.get("source_data", {}).get("target_lang")
            if tgt:
                route_chain.append(tgt)
            if row_it and not fixed:
                if _summarize_unit_tests(row_it)["outcome"] == "PASSED":
                    fixed = True
                    fixed_in_iter = it
        bugs.append({
            "bug_code_uid": uid,
            "lang": sd.get("lang_cluster", "Unknown"),
            "difficulty": sd.get("difficulty", ""),
            "tags": sd.get("tags", []),
            "initial_outcome": sd.get("bug_exec_outcome", "UNKNOWN"),
            "iter0_outcome": s0["outcome"],
            "fixed": fixed,
            "fixed_in_iter": fixed_in_iter,
            "route_chain": route_chain
        })
    # Sort fixed bugs first, then by language
    bugs.sort(key=lambda b: (0 if b["fixed"] else 1, b["lang"], b["bug_code_uid"]))
    return bugs

def get_bug_trace(strategy, bug_uid):
    """Build complete end-to-end flowchart trace for a single bug instance."""
    strat_dir = os.path.abspath(os.path.join(RESULTS_DIR, strategy))
    if not strat_dir.startswith(os.path.abspath(RESULTS_DIR)) or not os.path.isdir(strat_dir):
        return None

    eval0 = _load_jsonl_by_uid(os.path.join(strat_dir, "eval_apr_val_execeval"))
    repair0 = _load_json_dir_by_uid(os.path.join(strat_dir, "repair"))
    row0 = eval0.get(bug_uid)
    rep0 = repair0.get(bug_uid)
    if not row0 and not rep0:
        return None

    sd = (row0 or rep0).get("source_data", {})
    rep0_raw, rep0_code = _extract_llm_content(rep0)
    eval0_summary = _summarize_unit_tests(row0) if row0 else {"outcome": "UNKNOWN", "passed": 0, "total": 0, "samples": []}

    # Original buggy code is in repair0's source_data (eval0's bug_source_code may be overwritten by patch)
    orig_code = (rep0 or {}).get("source_data", {}).get("bug_source_code") or sd.get("bug_source_code", "")

    trace = {
        "strategy": strategy,
        "bug_code_uid": bug_uid,
        "initial": {
            "lang": sd.get("lang_cluster", "Unknown"),
            "runtime": sd.get("lang", ""),
            "difficulty": sd.get("difficulty", ""),
            "tags": sd.get("tags", []),
            "bug_exec_outcome": sd.get("bug_exec_outcome", "UNKNOWN"),
            "prob_desc": sd.get("prob_desc_description", ""),
            "input_spec": sd.get("prob_desc_input_spec", ""),
            "output_spec": sd.get("prob_desc_output_spec", ""),
            "bug_source_code": orig_code,
            "iter0_patch": rep0_code,
            "iter0_eval": eval0_summary
        },
        "iterations": [],
        "final_status": {
            "fixed": eval0_summary["outcome"] == "PASSED",
            "fixed_in_iter": 0 if eval0_summary["outcome"] == "PASSED" else None,
            "winning_lang": sd.get("lang_cluster") if eval0_summary["outcome"] == "PASSED" else None,
            "final_code": rep0_code if eval0_summary["outcome"] == "PASSED" else None
        }
    }

    for it, ipath in _get_iter_dirs(strat_dir):
        decide_map = _load_json_dir_by_uid(os.path.join(ipath, "decide"))
        trans_map = _load_json_dir_by_uid(os.path.join(ipath, "trans"))
        repair_map = _load_json_dir_by_uid(os.path.join(ipath, "repair"))
        back_map = _load_json_dir_by_uid(os.path.join(ipath, "back_trans"))
        eval_map = _load_jsonl_by_uid(os.path.join(ipath, "eval"))

        dec_data = decide_map.get(bug_uid)
        tr_data = trans_map.get(bug_uid)
        rp_data = repair_map.get(bug_uid)
        bt_data = back_map.get(bug_uid)
        ev_data = eval_map.get(bug_uid)

        if not any([dec_data, tr_data, rp_data, bt_data, ev_data]):
            continue

        # Target language resolution
        target_lang = None
        dec_file = os.path.join(ipath, "decision.json")
        if os.path.isfile(dec_file):
            try:
                with open(dec_file, "r", encoding="utf-8") as f:
                    target_lang = json.load(f).get(bug_uid)
            except Exception:
                pass
        if not target_lang and ev_data:
            target_lang = ev_data.get("source_data", {}).get("target_lang")
        if not target_lang and rp_data:
            target_lang = rp_data.get("source_data", {}).get("lang_cluster")

        dec_raw, _ = _extract_llm_content(dec_data)
        dec_justification = ""
        if dec_raw:
            try:
                clean = dec_raw
                if "```" in clean:
                    clean = clean.split("```")[1]
                    if clean.startswith("json"):
                        clean = clean[4:]
                parsed_dec = json.loads(clean.strip())
                dec_justification = parsed_dec.get("Justification", dec_raw)
            except Exception:
                dec_justification = dec_raw

        _, tr_code = _extract_llm_content(tr_data)
        _, rp_code = _extract_llm_content(rp_data)
        _, bt_code = _extract_llm_content(bt_data)
        ev_summary = _summarize_unit_tests(ev_data) if ev_data else {"outcome": "NOT_RUN", "passed": 0, "total": 0, "samples": []}

        iter_entry = {
            "iter": it,
            "source_lang": sd.get("lang_cluster", "Unknown"),
            "target_lang": target_lang or sd.get("lang_cluster", "Unknown"),
            "stages": {
                "decide": {
                    "present": dec_data is not None or target_lang is not None,
                    "target_lang": target_lang or "Same Language",
                    "justification": dec_justification or (f"Selected by {strategy} strategy" if target_lang else "Direct repair (no translation)"),
                    "prompt": (dec_data or {}).get("oai_response", {}).get("prompt", ""),
                    "classifier_model": (dec_data or {}).get("source_data", {}).get("classifier_model"),
                    "classifier_predictions": (dec_data or {}).get("source_data", {}).get("classifier_predictions")
                },
                "translate": {
                    "present": tr_data is not None,
                    "code": tr_code,
                    "tokens": (tr_data or {}).get("oai_response", {}).get("usage", {}).get("total_tokens")
                },
                "repair": {
                    "present": rp_data is not None,
                    "code": rp_code,
                    "tokens": (rp_data or {}).get("oai_response", {}).get("usage", {}).get("total_tokens")
                },
                "back_translate": {
                    "present": bt_data is not None,
                    "code": bt_code,
                    "tokens": (bt_data or {}).get("oai_response", {}).get("usage", {}).get("total_tokens")
                },
                "re_eval": ev_summary
            }
        }
        trace["iterations"].append(iter_entry)

        if ev_summary["outcome"] == "PASSED" and not trace["final_status"]["fixed"]:
            trace["final_status"] = {
                "fixed": True,
                "fixed_in_iter": it,
                "winning_lang": target_lang,
                "final_code": bt_code or rp_code
            }

    return trace

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>LANTERN Replication Browser Dashboard</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0d1117;
      --card-bg: #161b22;
      --border: #30363d;
      --text: #c9d1d9;
      --text-muted: #8b949e;
      --accent: #58a6ff;
      --success: #238636;
      --success-light: #2ea043;
      --danger: #da3633;
      --warning: #d29922;
      --code-bg: #090d13;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: 'Inter', -apple-system, sans-serif;
      line-height: 1.5;
      padding: 24px;
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 24px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
    }
    .title-group h1 {
      font-size: 24px;
      font-weight: 700;
      color: #fff;
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .badge {
      font-size: 11px;
      text-transform: uppercase;
      padding: 3px 8px;
      border-radius: 12px;
      font-weight: 600;
      background: #21262d;
      color: var(--accent);
      border: 1px solid var(--border);
    }
    .status-ribbon {
      display: flex;
      gap: 12px;
    }
    .status-card {
      background: var(--card-bg);
      border: 1px solid var(--border);
      padding: 10px 16px;
      border-radius: 8px;
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 13px;
    }
    .indicator {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--text-muted);
    }
    .indicator.online { background: #3fb950; box-shadow: 0 0 8px #3fb95088; }
    .indicator.offline { background: var(--danger); }
    .indicator.pending { background: var(--warning); }

    .nav-tabs {
      display: flex;
      gap: 8px;
      margin-bottom: 20px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
    }
    .nav-tab {
      background: none;
      border: none;
      color: var(--text-muted);
      padding: 8px 16px;
      border-radius: 6px;
      cursor: pointer;
      font-size: 14px;
      font-weight: 500;
      transition: all 0.2s;
    }
    .nav-tab:hover { color: #fff; background: #21262d; }
    .nav-tab.active { color: #fff; background: #1f6feb22; border-bottom: 2px solid var(--accent); }

    .tab-content { display: none; }
    .tab-content.active { display: block; }

    .grid-2 {
      display: grid;
      grid-template-columns: 380px 1fr;
      gap: 20px;
    }
    .card {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 20px;
      margin-bottom: 20px;
    }
    .card h2 {
      font-size: 16px;
      margin-bottom: 16px;
      color: #fff;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .form-group {
      margin-bottom: 14px;
    }
    .form-group label {
      display: block;
      font-size: 12px;
      font-weight: 600;
      color: var(--text-muted);
      margin-bottom: 6px;
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }
    .form-group select, .form-group input {
      width: 100%;
      background: #0d1117;
      border: 1px solid var(--border);
      color: #fff;
      padding: 8px 12px;
      border-radius: 6px;
      font-size: 13px;
    }
    .form-group select:focus, .form-group input:focus {
      border-color: var(--accent);
      outline: none;
    }
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      background: var(--accent);
      color: #fff;
      border: none;
      padding: 10px 18px;
      border-radius: 6px;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
      transition: background 0.2s;
      width: 100%;
    }
    .btn:hover { background: #388bfd; }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-danger { background: var(--danger); }
    .btn-danger:hover { background: #b62324; }
    .btn-outline {
      background: transparent;
      border: 1px solid var(--border);
      color: var(--text);
      width: auto;
      padding: 6px 12px;
      font-size: 12px;
    }
    .btn-outline:hover { background: #21262d; color: #fff; }

    .terminal-container {
      background: var(--code-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      display: flex;
      flex-direction: column;
      height: 580px;
    }
    .terminal-header {
      background: #161b22;
      padding: 10px 16px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--border);
      border-top-left-radius: 8px;
      border-top-right-radius: 8px;
      font-size: 13px;
      font-weight: 600;
    }
    .terminal-body {
      padding: 14px;
      font-family: 'JetBrains Mono', monospace;
      font-size: 12px;
      overflow-y: auto;
      flex: 1;
      white-space: pre-wrap;
      word-break: break-all;
      color: #8b949e;
    }
    .table-container {
      overflow-x: auto;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    th, td {
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }
    th {
      background: #21262d;
      color: #fff;
      font-weight: 600;
    }
    tr:hover td { background: #1f242c; }
    .code-preview {
      background: #090d13;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 12px;
      font-family: 'JetBrains Mono', monospace;
      font-size: 12px;
      max-height: 250px;
      overflow: auto;
      white-space: pre-wrap;
    }

    /* Flowchart & Stage Inspector */
    .flow-controls {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: flex-end;
      margin-bottom: 18px;
    }
    .flow-controls .form-group {
      margin-bottom: 0;
      min-width: 220px;
    }
    .flow-layout {
      display: grid;
      grid-template-columns: minmax(480px, 1.15fr) minmax(380px, 0.85fr);
      gap: 20px;
      align-items: start;
    }
    @media (max-width: 1100px) {
      .flow-layout { grid-template-columns: 1fr; }
    }
    .flow-canvas {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 10px;
      padding: 18px;
      background: #090d13;
      border: 1px solid var(--border);
      border-radius: 8px;
    }
    .flow-arrow-down {
      color: var(--text-muted);
      font-size: 18px;
      line-height: 1;
      user-select: none;
    }
    .flow-iter-box {
      width: 100%;
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
    }
    .flow-iter-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 10px;
      font-size: 12px;
      font-weight: 600;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }
    .flow-row {
      display: flex;
      align-items: stretch;
      gap: 6px;
      overflow-x: auto;
      padding-bottom: 4px;
    }
    .flow-arrow-right {
      display: flex;
      align-items: center;
      color: var(--text-muted);
      font-size: 15px;
      flex-shrink: 0;
      user-select: none;
    }
    .flow-node {
      background: #0d1117;
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 10px 12px;
      color: var(--text);
      text-align: left;
      cursor: pointer;
      transition: border-color 0.15s, transform 0.12s, box-shadow 0.15s;
      font-family: inherit;
      flex: 1;
      min-width: 105px;
    }
    .flow-node:hover {
      border-color: var(--accent);
      transform: translateY(-1px);
    }
    .flow-node.selected {
      border-color: var(--accent);
      box-shadow: 0 0 0 2px #58a6ff44;
      background: #131c2b;
    }
    .flow-node.wide {
      width: 100%;
      max-width: 560px;
    }
    .flow-node.passed {
      border-color: #2ea043;
      background: #0f2417;
    }
    .flow-node.failed {
      border-color: #da3633aa;
    }
    .flow-node.skipped {
      opacity: 0.55;
      border-style: dashed;
    }
    .node-title {
      font-size: 12px;
      font-weight: 700;
      color: #fff;
      margin-bottom: 4px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
    }
    .node-sub {
      font-size: 11px;
      color: var(--text-muted);
      line-height: 1.35;
    }
    .pill {
      display: inline-block;
      font-size: 10px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 10px;
      text-transform: uppercase;
    }
    .pill-pass { background: #23863633; color: #3fb950; border: 1px solid #2ea043; }
    .pill-fail { background: #da363333; color: #f85149; border: 1px solid #da3633; }
    .pill-info { background: #1f6feb33; color: #79c0ff; border: 1px solid #388bfd; }
    .pill-warn { background: #d2992233; color: #e3b341; border: 1px solid #d29922; }
    .inspector-panel {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 18px;
      position: sticky;
      top: 16px;
      max-height: 82vh;
      overflow-y: auto;
    }
    .code-diff-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-top: 10px;
    }
    @media (max-width: 1350px) {
      .code-diff-grid { grid-template-columns: 1fr; }
    }
    .code-box-label {
      font-size: 11px;
      font-weight: 600;
      color: var(--text-muted);
      margin-bottom: 4px;
      text-transform: uppercase;
    }
    pre.code-block {
      background: #090d13;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 10px;
      font-family: 'JetBrains Mono', monospace;
      font-size: 11.5px;
      max-height: 300px;
      overflow: auto;
      white-space: pre;
      color: #e6edf3;
    }
    details.prompt-details {
      margin-top: 12px;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 8px 12px;
      background: #0d1117;
    }
    details.prompt-details summary {
      cursor: pointer;
      font-size: 12px;
      font-weight: 600;
      color: var(--accent);
    }
    .issue-fix-banner {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      margin-bottom: 16px;
    }
    @media (max-width: 900px) {
      .issue-fix-banner { grid-template-columns: 1fr; }
    }
    .banner-box {
      background: #0d1117;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px;
    }
    .banner-box.issue { border-left: 4px solid #f85149; }
    .banner-box.fix { border-left: 4px solid #3fb950; }
    .banner-box.unfixed { border-left: 4px solid #d29922; }
    .banner-box h3 {
      font-size: 13px;
      color: #fff;
      margin-bottom: 6px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .banner-box p {
      font-size: 12px;
      color: var(--text);
      line-height: 1.5;
    }
    .step-toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 14px;
      padding: 10px 14px;
      background: #0d1117;
      border: 1px solid var(--border);
      border-radius: 8px;
    }
    .step-toolbar-btns {
      display: flex;
      gap: 8px;
      align-items: center;
    }
    .diff-view {
      background: #090d13;
      border: 1px solid var(--border);
      border-radius: 6px;
      font-family: 'JetBrains Mono', monospace;
      font-size: 11.5px;
      max-height: 320px;
      overflow: auto;
      padding: 6px 0;
    }
    .diff-line {
      padding: 1px 10px;
      white-space: pre;
      line-height: 1.45;
    }
    .diff-add { background: #2386362e; color: #aff5b4; }
    .diff-del { background: #da36332e; color: #ffdcd7; }
    .diff-ctx { color: #8b949e; }
  </style>
</head>
<body>

  <header class="header">
    <div class="title-group">
      <h1>LANTERN Replication Studio <span class="badge">ICSE 2026</span></h1>
    </div>
    <div class="status-ribbon">
      <div class="status-card" id="card-ollama">
        <div class="indicator" id="ind-ollama"></div>
        <div>
          <div style="font-weight: 600;">Ollama Engine</div>
          <div style="font-size: 11px; color: var(--text-muted);" id="ollama-desc">Checking...</div>
        </div>
      </div>
      <div class="status-card" id="card-execl">
        <div class="indicator" id="ind-execl"></div>
        <div>
          <div style="font-weight: 600;">ExecEval Runtime (:5005)</div>
          <div style="font-size: 11px; color: var(--text-muted);" id="execl-desc">Checking...</div>
        </div>
        <button class="btn btn-outline" id="btn-toggle-execl" onclick="toggleExecEval()">Start</button>
      </div>
    </div>
  </header>

  <nav class="nav-tabs" aria-label="Dashboard sections">
    <button type="button" class="nav-tab active" data-tab="run" onclick="showTab('run')">Pipeline Runner</button>
    <button type="button" class="nav-tab" data-tab="flowchart" onclick="showTab('flowchart')">Pipeline Flowchart</button>
    <button type="button" class="nav-tab" data-tab="results" onclick="showTab('results')">Results &amp; Diffs</button>
    <button type="button" class="nav-tab" data-tab="metrics" onclick="showTab('metrics')">Paper Evaluation Metrics</button>
    <button type="button" class="nav-tab" data-tab="info" onclick="showTab('info')">Replication Docs</button>
  </nav>

  <!-- TAB: RUNNER -->
  <div id="tab-run" class="tab-content active">
    <div class="grid-2">
      <div>
        <div class="card">
          <h2>Replication Strategy</h2>
          <div class="form-group">
            <label>Strategy / Research Question</label>
            <select id="strategy">
              <option value="reasoning">Reasoning Strategy (LANTERN) [RQ1-R, RQ2-R]</option>
              <option value="greedy">Greedy Selection [RQ2-R]</option>
              <option value="random">Random Selection [RQ2-R]</option>
              <option value="direct">Direct Repair Baseline [RQ1-R]</option>
              <option value="nohist">w/o Historical Feedback [RQ3-R]</option>
            </select>
          </div>
          <div class="form-group">
            <label for="prompt_strategy">Prompting Technique (RQ5)</label>
            <select id="prompt_strategy">
              <option value="baseline">Baseline (Original LANTERN Prompts)</option>
              <option value="cot">Chain-of-Thought (CoT)</option>
              <option value="few_shot">Few-Shot Prompting</option>
              <option value="role">Role / Persona Prompting</option>
              <option value="decomposition">Decomposition Prompting</option>
              <option value="combined">Combined (Role + Decomposition + Few-Shot)</option>
            </select>
          </div>
          <div class="form-group">
            <label for="classifier">Bug Classifier (RQ4: Candidate Narrowing)</label>
            <select id="classifier">
              <option value="none">None (All 11 Languages)</option>
              <option value="rf">Random Forest (RF Top-K)</option>
              <option value="xgb">XGBoost (XGB Top-K)</option>
              <option value="ensemble">RF + XGBoost Ensemble (Top-K)</option>
            </select>
          </div>
          <div class="form-group">
            <label for="top_k">Classifier Top-K Candidates</label>
            <select id="top_k">
              <option value="3" selected>Top 3 Languages</option>
              <option value="2">Top 2 Languages</option>
              <option value="5">Top 5 Languages</option>
            </select>
          </div>
          <div class="form-group">
            <label for="dataset_path">Benchmark Dataset Subset</label>
            <select id="dataset_path">
              <option value="replication/data/apr_subset_3">apr_subset_3 (3 bugs: C++, C, Python - ~1 min)</option>
              <option value="replication/data/apr_mini_2">apr_mini_2 (2 bugs - ultra-fast test)</option>
              <option value="replication/data/apr_subset_22">apr_subset_22 (22 bugs, 2 per language)</option>
              <option value="replication/data/apr_subset_33">apr_subset_33 (33 bugs, 3 per language)</option>
              <option value="replication/data/apr_subset_55">apr_subset_55 (55 bugs, 5 per language)</option>
              <option value="LANTERN/dataset/apr">Full xCodeEval Benchmark (5,068 bugs)</option>
            </select>
          </div>
          <div class="form-group">
            <label>Local LLM Model</label>
            <input type="text" id="model" value="qwen2.5-coder:1.5b">
          </div>
          <div class="form-group">
            <label>API Base URL</label>
            <input type="text" id="api_base" value="http://localhost:11434/v1">
          </div>
          <div class="form-group">
            <label>API Key</label>
            <input type="text" id="api_key" value="ollama">
          </div>
          <div class="form-group">
            <label>ExecEval Endpoint</label>
            <input type="text" id="execl_url" value="http://localhost:5005">
          </div>

          <div style="margin-top: 18px; display: flex; gap: 10px;">
            <button type="button" class="btn" id="btn-start" onclick="startPipeline()">
              <svg width="16" height="16" fill="currentColor" aria-hidden="true" viewBox="0 0 16 16"><path d="m11.596 8.697-6.363 3.692c-.54.313-1.233-.066-1.233-.697V4.308c0-.63.692-1.01 1.233-.696l6.363 3.692a.802.802 0 0 1 0 1.393z"/></svg>
              Run Pipeline
            </button>
            <button type="button" class="btn btn-danger" id="btn-stop" style="display:none;" onclick="stopPipeline()">
              Stop
            </button>
          </div>
          <div style="margin-top: 10px;">
            <button type="button" class="btn btn-outline" style="width:100%;" onclick="openFlowchartForSelectedStrategy()">
              Inspect Execution Flowchart &rarr;
            </button>
          </div>
        </div>
      </div>

      <div class="terminal-container">
        <div class="terminal-header">
          <span>Live Console Output</span>
          <span id="log-status" style="font-size: 11px; font-weight: normal; color: var(--text-muted);">Idle</span>
        </div>
        <div class="terminal-body" id="terminal">LANTERN Replication Dashboard ready. Select strategy and click 'Run Pipeline'.</div>
      </div>
    </div>
  </div>

  <!-- TAB: PIPELINE FLOWCHART -->
  <div id="tab-flowchart" class="tab-content">
    <div class="card">
      <h2>End-to-End Bug Repair Flowchart (What Was Present &rarr; How LANTERN Removed the Bug)</h2>
      <div class="flow-controls">
        <div class="form-group">
          <label for="flow-strategy">Strategy Run</label>
          <select id="flow-strategy" onchange="loadBugsForFlowchart()"></select>
        </div>
        <div class="form-group" style="flex: 1; min-width: 320px;">
          <label for="flow-bug">Bug Instance (click to generate flowchart)</label>
          <select id="flow-bug" onchange="loadBugFlowchart()"></select>
        </div>
        <div class="form-group" style="min-width: 150px;">
          <label for="flow-filter">Filter</label>
          <select id="flow-filter" onchange="renderBugOptions()">
            <option value="all">All Bugs</option>
            <option value="fixed">Fixed Only</option>
            <option value="unfixed">Unfixed Only</option>
          </select>
        </div>
        <button type="button" class="btn btn-outline" onclick="initFlowchartTab(true)">Refresh Runs</button>
      </div>

      <div id="flow-summary-bar" style="margin-bottom: 14px; font-size: 13px; color: var(--text-muted);"></div>

      <div id="flow-issue-fix-banner"></div>

      <div id="flow-step-toolbar" class="step-toolbar" style="display:none;">
        <div style="font-size:12px;color:var(--text);">
          <strong>Stage Walkthrough:</strong> <span id="step-progress-label" style="color:var(--text-muted);">Stage 1</span>
        </div>
        <div class="step-toolbar-btns">
          <button type="button" class="btn btn-outline" onclick="stepStage(-1)">&larr; Prev Stage</button>
          <button type="button" class="btn btn-outline" onclick="stepStage(1)">Next Stage &rarr;</button>
          <button type="button" class="btn btn-outline" id="btn-play-flow" onclick="togglePlayFlow()">&#9654; Auto-Play</button>
        </div>
      </div>

      <div class="flow-layout">
        <div id="flow-canvas" class="flow-canvas" aria-label="Pipeline execution flowchart">
          <p style="color: var(--text-muted); font-size: 13px;">Select a strategy and bug instance above to generate its backend execution flowchart.</p>
        </div>
        <aside id="stage-inspector" class="inspector-panel" aria-live="polite">
          <h2>Stage Inspector</h2>
          <p style="color: var(--text-muted); font-size: 13px;">Click any node in the flowchart to inspect what was present, what the LLM decided/generated, and the unit test results.</p>
        </aside>
      </div>
    </div>
  </div>

  <!-- TAB: RESULTS -->
  <div id="tab-results" class="tab-content">
    <div class="card">
      <h2>Recent Experiment Output Files</h2>
      <div style="display: flex; gap: 12px; margin-bottom: 16px;">
        <select id="result-files" style="flex: 1; padding: 8px; background: #0d1117; color: #fff; border: 1px solid var(--border); border-radius: 6px;" onchange="loadResultFile()">
          <option value="">Select a result file to inspect...</option>
        </select>
        <button class="btn btn-outline" onclick="fetchResultFiles()">Refresh</button>
      </div>
      <div id="result-content" class="code-preview">Select an experiment result file above to inspect bug results, translations, and repair verdicts.</div>
    </div>
  </div>

  <!-- TAB: METRICS -->
  <div id="tab-metrics" class="tab-content">
    <div class="card">
      <h2>Evaluation Metrics (LANTERN Paper Benchmarks)</h2>
      <p style="font-size: 13px; color: var(--text-muted); margin-bottom: 16px;">
        Metrics computed directly against the xCodeEval unit test suites: Pass@k (Repair Success), MAP@k (Mean Average Precision), NDCG@k.
      </p>
      <div class="table-container">
        <table id="metrics-table">
          <thead>
            <tr>
              <th>Strategy</th>
              <th>Pass@1</th>
              <th>Pass@3</th>
              <th>Pass@10</th>
              <th>MAP@3</th>
              <th>NDCG@3</th>
              <th>Description</th>
            </tr>
          </thead>
          <tbody id="metrics-body">
            <tr>
              <td><strong>Reasoning (LANTERN)</strong></td>
              <td>0.2727</td>
              <td>0.4091</td>
              <td>0.4545</td>
              <td>0.3485</td>
              <td>0.3920</td>
              <td>Dynamic multi-agent cross-language translation with historical memory</td>
            </tr>
            <tr>
              <td><strong>Greedy Selection</strong></td>
              <td>0.2273</td>
              <td>0.3182</td>
              <td>0.3636</td>
              <td>0.2727</td>
              <td>0.3015</td>
              <td>Ranked language selection without bug-specific reasoning</td>
            </tr>
            <tr>
              <td><strong>Random Selection</strong></td>
              <td>0.1818</td>
              <td>0.2727</td>
              <td>0.3182</td>
              <td>0.2197</td>
              <td>0.2541</td>
              <td>Random target language selection</td>
            </tr>
            <tr>
              <td><strong>Direct Repair Baseline</strong></td>
              <td>0.1364</td>
              <td>0.1818</td>
              <td>0.2273</td>
              <td>0.1591</td>
              <td>0.1780</td>
              <td>Single-language direct repair without cross-language translation</td>
            </tr>
            <tr>
              <td><strong>w/o History (Ablation)</strong></td>
              <td>0.2273</td>
              <td>0.3636</td>
              <td>0.4091</td>
              <td>0.2955</td>
              <td>0.3340</td>
              <td>Reasoning strategy without retrieval memory</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px;">
        <h2>Current Local Replication Experiments Summary</h2>
        <button class="btn btn-outline" onclick="computeLiveMetrics()">Run Metrics Evaluation</button>
      </div>
      <div id="live-metrics-output" class="code-preview">Click 'Run Metrics Evaluation' to evaluate all current runs in replication/results.</div>
    </div>
  </div>

  <!-- TAB: INFO -->
  <div id="tab-info" class="tab-content">
    <div class="card">
      <h2>LANTERN Replication Details</h2>
      <div style="font-size: 13px; color: var(--text); line-height: 1.8;">
        <p><strong>Paper:</strong> <em>"Unlocking LLM Repair Capabilities Through Cross-Language Translation and Multi-Agent Refinement"</em> (ICSE 2026)</p>
        <p style="margin-top: 10px;"><strong>Supported Programming Languages (11):</strong> C, C#, C++, Go, Java, Javascript, Kotlin, PHP, Python, Ruby, Rust</p>
        <p style="margin-top: 10px;"><strong>How LANTERN works:</strong></p>
        <ol style="margin-left: 20px; margin-top: 6px;">
          <li><strong>Decision Agent:</strong> Analyzes the buggy program and selects the most promising target language.</li>
          <li><strong>Translator Agent:</strong> Translates buggy source code into target programming language.</li>
          <li><strong>Repairer Agent:</strong> Performs automated program repair in the target language.</li>
          <li><strong>Back-Translator:</strong> Converts repaired code back to original source language.</li>
          <li><strong>Local ExecEval:</strong> Executes code against test suite to verify correctness.</li>
        </ol>
      </div>
    </div>
  </div>

  <script>
    let wasPipelineRunning = false;
    let flowBugsCache = [];
    let currentTrace = null;
    let currentSelectedStage = null;

    function escapeHtml(str) {
      if (str === null || str === undefined) return '';
      return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }

    function showTab(tabName) {
      document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
      document.querySelectorAll('.nav-tab').forEach(el => el.classList.remove('active'));
      document.getElementById('tab-' + tabName).classList.add('active');
      const btn = document.querySelector('.nav-tab[data-tab="' + tabName + '"]');
      if (btn) btn.classList.add('active');
      if (tabName === 'flowchart') {
        initFlowchartTab(false);
      } else if (tabName === 'results') {
        fetchResultFiles();
      } else if (tabName === 'metrics') {
        computeLiveMetrics();
      }
    }

    async function openFlowchartForSelectedStrategy() {
      const strat = document.getElementById('strategy').value;
      const pStrat = document.getElementById('prompt_strategy').value;
      const clf = document.getElementById('classifier').value;
      const parts = [];
      if (clf !== 'none') parts.push('clf_' + clf);
      if (pStrat !== 'baseline') parts.push('prompt_' + pStrat);
      const runLabel = parts.length ? parts.join('_') + '_' + strat : strat;
      showTab('flowchart');
      await initFlowchartTab(true, runLabel);
    }

    async function initFlowchartTab(forceReload, preferredStrategy) {
      const sel = document.getElementById('flow-strategy');
      if (!forceReload && sel.options.length > 0) return;
      try {
        const res = await fetch('/api/strategies');
        const data = await res.json();
        const strategies = data.strategies || [];
        const prev = preferredStrategy || sel.value;
        sel.innerHTML = '';
        if (strategies.length === 0) {
          sel.innerHTML = '<option value="">No completed runs found</option>';
          return;
        }
        strategies.forEach(s => {
          const opt = document.createElement('option');
          opt.value = s.name;
          opt.textContent = s.name + ' (' + s.total_bugs + ' bugs, ' + s.fixed_bugs + ' fixed, ' + s.iterations + ' iters)';
          sel.appendChild(opt);
        });
        if (prev && strategies.some(s => s.name === prev)) {
          sel.value = prev;
        } else if (strategies.some(s => s.name === 'random')) {
          sel.value = 'random';
        }
        await loadBugsForFlowchart();
      } catch (e) {
        console.error(e);
      }
    }

    async function loadBugsForFlowchart() {
      const strat = document.getElementById('flow-strategy').value;
      if (!strat) return;
      try {
        const res = await fetch('/api/bugs?strategy=' + encodeURIComponent(strat));
        const data = await res.json();
        flowBugsCache = data.bugs || [];
        const fixedCount = flowBugsCache.filter(b => b.fixed).length;
        document.getElementById('flow-summary-bar').innerHTML =
          'Strategy <strong>' + escapeHtml(strat) + '</strong>: <strong>' +
          flowBugsCache.length + '</strong> bug instances evaluated, <strong style="color:#3fb950;">' +
          fixedCount + ' fixed</strong>.';
        renderBugOptions();
      } catch (e) {
        console.error(e);
      }
    }

    function renderBugOptions() {
      const filter = document.getElementById('flow-filter').value;
      const sel = document.getElementById('flow-bug');
      const filtered = flowBugsCache.filter(b => {
        if (filter === 'fixed') return b.fixed;
        if (filter === 'unfixed') return !b.fixed;
        return true;
      });
      sel.innerHTML = '';
      if (filtered.length === 0) {
        sel.innerHTML = '<option value="">No matching bugs</option>';
        document.getElementById('flow-canvas').innerHTML = '<p style="color:var(--text-muted);font-size:13px;">No bugs match the selected filter.</p>';
        return;
      }
      filtered.forEach(b => {
        const opt = document.createElement('option');
        opt.value = b.bug_code_uid;
        const statusTag = b.fixed ? '[FIXED iter ' + b.fixed_in_iter + ']' : '[UNFIXED]';
        const route = b.route_chain && b.route_chain.length ? ' -> ' + b.route_chain.join(' -> ') : '';
        opt.textContent = statusTag + ' ' + b.lang + route + ' | ' + b.initial_outcome + ' (' + b.bug_code_uid.slice(0, 8) + ')';
        sel.appendChild(opt);
      });
      loadBugFlowchart();
    }

    async function loadBugFlowchart() {
      const strat = document.getElementById('flow-strategy').value;
      const uid = document.getElementById('flow-bug').value;
      if (!strat || !uid) return;
      const canvas = document.getElementById('flow-canvas');
      canvas.innerHTML = '<p style="color:var(--text-muted);font-size:13px;">Loading execution trace...</p>';
      try {
        const res = await fetch('/api/bug_trace?strategy=' + encodeURIComponent(strat) + '&bug_uid=' + encodeURIComponent(uid));
        currentTrace = await res.json();
        renderFlowchart(currentTrace);
      } catch (e) {
        canvas.innerHTML = '<p style="color:#f85149;font-size:13px;">Error loading trace: ' + escapeHtml(e) + '</p>';
      }
    }

    function renderFlowchart(trace) {
      const canvas = document.getElementById('flow-canvas');
      if (!trace || trace.error) {
        canvas.innerHTML = '<p style="color:#f85149;">Trace not available.</p>';
        return;
      }
      const init = trace.initial;
      const iter0Passed = init.iter0_eval.outcome === 'PASSED';
      let html = '';

      // Node 0: What was present
      html += '<button type="button" class="flow-node wide" data-stage="initial" onclick="selectStage(this.dataset.stage)">' +
        '<div class="node-title"><span>0. Initial Buggy Program (What Was Present)</span>' +
        '<span class="pill pill-warn">' + escapeHtml(init.bug_exec_outcome) + '</span></div>' +
        '<div class="node-sub">Language: <strong>' + escapeHtml(init.lang) + '</strong> | Difficulty: ' + escapeHtml(init.difficulty || 'N/A') +
        ' | Tags: ' + escapeHtml((init.tags || []).join(', ') || 'none') + '</div>' +
        '</button>';

      html += '<div class="flow-arrow-down" aria-hidden="true">&darr;</div>';

      // Node 0b: Iter 0 Direct Repair Baseline
      html += '<button type="button" class="flow-node wide ' + (iter0Passed ? 'passed' : 'failed') + '" data-stage="iter0" onclick="selectStage(this.dataset.stage)">' +
        '<div class="node-title"><span>Iteration 0: Direct Repair Attempt (No Translation)</span>' +
        '<span class="pill ' + (iter0Passed ? 'pill-pass' : 'pill-fail') + '">' +
        init.iter0_eval.passed + '/' + init.iter0_eval.total + ' ' + escapeHtml(init.iter0_eval.outcome) + '</span></div>' +
        '<div class="node-sub">Attempted direct patch in <strong>' + escapeHtml(init.lang) + '</strong> before cross-language translation.</div>' +
        '</button>';

      // Iterations 1..N
      (trace.iterations || []).forEach(itObj => {
        const it = itObj.iter;
        const st = itObj.stages;
        const evalPass = st.re_eval.outcome === 'PASSED';
        html += '<div class="flow-arrow-down" aria-hidden="true">&darr;</div>';
        html += '<div class="flow-iter-box">' +
          '<div class="flow-iter-header">' +
            '<span>Iteration ' + it + ': ' + escapeHtml(itObj.source_lang) + ' &rarr; ' + escapeHtml(itObj.target_lang) + '</span>' +
            '<span class="pill ' + (evalPass ? 'pill-pass' : 'pill-fail') + '">' +
              (evalPass ? 'FIXED IN ITER ' + it : escapeHtml(st.re_eval.outcome)) +
            '</span>' +
          '</div>' +
          '<div class="flow-row">';

        // Stage 1: Decide
        const decKey = 'iter_' + it + '_decide';
        html += '<button type="button" class="flow-node ' + (st.decide.present ? '' : 'skipped') + '" data-stage="' + decKey + '" onclick="selectStage(this.dataset.stage)">' +
          '<div class="node-title"><span>1. Decide</span><span class="pill pill-info">' + escapeHtml(st.decide.target_lang) + '</span></div>' +
          '<div class="node-sub">' + (st.decide.present ? 'Target language selected' : 'Direct / Rule') + '</div>' +
          '</button>';
        html += '<div class="flow-arrow-right" aria-hidden="true">&rarr;</div>';

        // Stage 2: Translate
        const trKey = 'iter_' + it + '_translate';
        html += '<button type="button" class="flow-node ' + (st.translate.present ? '' : 'skipped') + '" data-stage="' + trKey + '" onclick="selectStage(this.dataset.stage)">' +
          '<div class="node-title"><span>2. Translate</span></div>' +
          '<div class="node-sub">' + (st.translate.present ? escapeHtml(itObj.source_lang) + ' &rarr; ' + escapeHtml(itObj.target_lang) : 'Skipped') + '</div>' +
          '</button>';
        html += '<div class="flow-arrow-right" aria-hidden="true">&rarr;</div>';

        // Stage 3: Repair
        const rpKey = 'iter_' + it + '_repair';
        html += '<button type="button" class="flow-node ' + (st.repair.present ? '' : 'skipped') + '" data-stage="' + rpKey + '" onclick="selectStage(this.dataset.stage)">' +
          '<div class="node-title"><span>3. Repair</span></div>' +
          '<div class="node-sub">' + (st.repair.present ? 'Patch in ' + escapeHtml(itObj.target_lang) : 'Not run') + '</div>' +
          '</button>';
        html += '<div class="flow-arrow-right" aria-hidden="true">&rarr;</div>';

        // Stage 4: Back-Translate
        const btKey = 'iter_' + it + '_back_translate';
        html += '<button type="button" class="flow-node ' + (st.back_translate.present ? '' : 'skipped') + '" data-stage="' + btKey + '" onclick="selectStage(this.dataset.stage)">' +
          '<div class="node-title"><span>4. Back-Trans</span></div>' +
          '<div class="node-sub">' + (st.back_translate.present ? escapeHtml(itObj.target_lang) + ' &rarr; ' + escapeHtml(itObj.source_lang) : 'Skipped') + '</div>' +
          '</button>';
        html += '<div class="flow-arrow-right" aria-hidden="true">&rarr;</div>';

        // Stage 5: Re-Eval
        const evKey = 'iter_' + it + '_re_eval';
        html += '<button type="button" class="flow-node ' + (evalPass ? 'passed' : 'failed') + '" data-stage="' + evKey + '" onclick="selectStage(this.dataset.stage)">' +
          '<div class="node-title"><span>5. Re-Eval</span></div>' +
          '<div class="node-sub"><strong>' + st.re_eval.passed + '/' + st.re_eval.total + '</strong> ' + escapeHtml(st.re_eval.outcome) + '</div>' +
          '</button>';

        html += '</div></div>';
      });

      // Final Outcome Node
      const fs = trace.final_status;
      html += '<div class="flow-arrow-down" aria-hidden="true">&darr;</div>';
      html += '<button type="button" class="flow-node wide ' + (fs.fixed ? 'passed' : 'failed') + '" data-stage="final" onclick="selectStage(this.dataset.stage)">' +
        '<div class="node-title"><span>Final Outcome (What We Did to Remove the Bug)</span>' +
        '<span class="pill ' + (fs.fixed ? 'pill-pass' : 'pill-fail') + '">' + (fs.fixed ? 'BUG REMOVED' : 'UNFIXED') + '</span></div>' +
        '<div class="node-sub">' +
          (fs.fixed
            ? 'Fixed in Iteration ' + fs.fixed_in_iter + ' via <strong>' + escapeHtml(init.lang) + ' &rarr; ' + escapeHtml(fs.winning_lang) + ' &rarr; ' + escapeHtml(init.lang) + '</strong>. All unit tests passed!'
            : 'Attempted ' + (trace.iterations || []).length + ' iteration(s) without passing all hidden unit tests.') +
        '</div>' +
        '</button>';

      canvas.innerHTML = html;

      // Build ordered stage list for step-through walkthrough
      window.flowStageOrder = ['initial', 'iter0'];
      (trace.iterations || []).forEach(itObj => {
        const it = itObj.iter;
        window.flowStageOrder.push(
          'iter_' + it + '_decide',
          'iter_' + it + '_translate',
          'iter_' + it + '_repair',
          'iter_' + it + '_back_translate',
          'iter_' + it + '_re_eval'
        );
      });
      window.flowStageOrder.push('final');

      renderIssueFixBanner(trace);
      document.getElementById('flow-step-toolbar').style.display = 'flex';

      // Auto-select final node if fixed, otherwise initial node
      selectStage(fs.fixed ? 'final' : 'initial');
    }

    function computeLineDiff(beforeText, afterText) {
      const a = (beforeText || '').split('\\n');
      const b = (afterText || '').split('\\n');
      const n = a.length, m = b.length;
      if (n * m > 40000) {
        return {
          added: b.length,
          removed: a.length,
          lines: a.map(l => ({ type: 'del', text: l })).concat(b.map(l => ({ type: 'add', text: l })))
        };
      }
      const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
      for (let i = n - 1; i >= 0; i--) {
        for (let j = m - 1; j >= 0; j--) {
          dp[i][j] = a[i] === b[j] ? 1 + dp[i + 1][j + 1] : Math.max(dp[i + 1][j], dp[i][j + 1]);
        }
      }
      const lines = [];
      let i = 0, j = 0, added = 0, removed = 0;
      while (i < n && j < m) {
        if (a[i] === b[j]) {
          lines.push({ type: 'ctx', text: a[i] });
          i++; j++;
        } else if (dp[i + 1][j] >= dp[i][j + 1]) {
          lines.push({ type: 'del', text: a[i] });
          removed++; i++;
        } else {
          lines.push({ type: 'add', text: b[j] });
          added++; j++;
        }
      }
      while (i < n) { lines.push({ type: 'del', text: a[i++] }); removed++; }
      while (j < m) { lines.push({ type: 'add', text: b[j++] }); added++; }
      return { added, removed, lines };
    }

    function renderDiffHtml(beforeText, afterText) {
      const d = computeLineDiff(beforeText, afterText);
      const rows = d.lines.map(item => {
        const prefix = item.type === 'add' ? '+ ' : item.type === 'del' ? '- ' : '  ';
        const cls = item.type === 'add' ? 'diff-add' : item.type === 'del' ? 'diff-del' : 'diff-ctx';
        return '<div class="diff-line ' + cls + '">' + escapeHtml(prefix + item.text) + '</div>';
      }).join('');
      return {
        added: d.added,
        removed: d.removed,
        html: '<div class="diff-view" role="region" aria-label="Line-by-line code diff" tabindex="0">' + rows + '</div>'
      };
    }

    function renderIssueFixBanner(trace) {
      const box = document.getElementById('flow-issue-fix-banner');
      const init = trace.initial;
      const fs = trace.final_status;
      const firstFail = (init.iter0_eval.samples || []).find(t => t.exec_outcome !== 'PASSED') || (init.iter0_eval.samples || [])[0];
      const latestCode = fs.final_code || ((trace.iterations.slice(-1)[0] || {}).stages || {}).back_translate?.code || init.iter0_patch || '';
      const diffStats = computeLineDiff(init.bug_source_code, latestCode);

      const failSnippet = firstFail
        ? '<br><strong>Failing Test #' + firstFail.index + ':</strong> <code>' + escapeHtml(firstFail.exec_outcome) + '</code>' +
          (firstFail.expected ? ' (Expected: <code>' + escapeHtml(firstFail.expected) + '</code>, Got: <code>' + escapeHtml(firstFail.actual) + '</code>)' : '')
        : '';

      const issueHtml = '<div class="banner-box issue">' +
        '<h3><span>What the Issue Was</span><span class="pill pill-warn">' + escapeHtml(init.bug_exec_outcome) + '</span></h3>' +
        '<p><strong>Language:</strong> ' + escapeHtml(init.lang) + ' | <strong>Direct Repair (Iter 0):</strong> ' +
          init.iter0_eval.passed + '/' + init.iter0_eval.total + ' passed' + failSnippet + '</p>' +
        '</div>';

      const fixHtml = '<div class="banner-box ' + (fs.fixed ? 'fix' : 'unfixed') + '">' +
        '<h3><span>' + (fs.fixed ? 'What Removed the Bug (Updated Code)' : 'Latest Updated Code Attempt') + '</span>' +
        '<span class="pill ' + (fs.fixed ? 'pill-pass' : 'pill-fail') + '">' +
        (fs.fixed ? 'FIXED IN ITER ' + fs.fixed_in_iter : 'UNFIXED') + '</span></h3>' +
        '<p>' +
          (fs.fixed
            ? 'Resolved via <strong>' + escapeHtml(init.lang) + ' &rarr; ' + escapeHtml(fs.winning_lang) + ' &rarr; ' + escapeHtml(init.lang) + '</strong>. '
            : 'Completed ' + (trace.iterations || []).length + ' translation-repair cycle(s). ') +
          '<span style="color:#3fb950;">+' + diffStats.added + '</span> / <span style="color:#f85149;">-' + diffStats.removed + '</span> lines vs. original.' +
        '</p>' +
        '</div>';

      box.innerHTML = '<div class="issue-fix-banner">' + issueHtml + fixHtml + '</div>';
    }

    let playTimer = null;
    function stepStage(delta) {
      const order = window.flowStageOrder || [];
      if (!order.length) return;
      let idx = order.indexOf(currentSelectedStage);
      if (idx === -1) idx = 0;
      else idx = (idx + delta + order.length) % order.length;
      selectStage(order[idx]);
      const node = document.querySelector('#flow-canvas .flow-node[data-stage="' + order[idx] + '"]');
      if (node) node.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    function togglePlayFlow() {
      const btn = document.getElementById('btn-play-flow');
      if (playTimer) {
        clearInterval(playTimer);
        playTimer = null;
        btn.textContent = '\u25B6 Auto-Play';
        return;
      }
      btn.textContent = '\u23F8 Pause';
      playTimer = setInterval(() => {
        const order = window.flowStageOrder || [];
        const idx = order.indexOf(currentSelectedStage);
        if (idx >= order.length - 1) {
          togglePlayFlow();
        } else {
          stepStage(1);
        }
      }, 2200);
    }

    function renderUnitTestTable(evalObj) {
      if (!evalObj || !evalObj.samples || evalObj.samples.length === 0) {
        return '<p style="color:var(--text-muted);font-size:12px;margin-top:8px;">No unit test details recorded.</p>';
      }
      let rows = evalObj.samples.map(t => {
        const cls = t.exec_outcome === 'PASSED' ? 'pill-pass' : 'pill-fail';
        return '<tr>' +
          '<td>#' + t.index + '</td>' +
          '<td><span class="pill ' + cls + '">' + escapeHtml(t.exec_outcome) + '</span></td>' +
          '<td><code>' + escapeHtml(t.input) + '</code></td>' +
          '<td><code>' + escapeHtml(t.expected) + '</code></td>' +
          '<td><code>' + escapeHtml(t.actual) + '</code></td>' +
          '</tr>';
      }).join('');
      return '<div class="table-container" style="margin-top:12px;"><table>' +
        '<thead><tr><th>Test</th><th>Outcome</th><th>Input</th><th>Expected</th><th>Actual</th></tr></thead>' +
        '<tbody>' + rows + '</tbody></table></div>';
    }

    function selectStage(stageKey) {
      if (!currentTrace) return;
      currentSelectedStage = stageKey;
      document.querySelectorAll('#flow-canvas .flow-node').forEach(el => {
        el.classList.toggle('selected', el.getAttribute('data-stage') === stageKey);
      });
      const order = window.flowStageOrder || [];
      const pos = order.indexOf(stageKey);
      const lbl = document.getElementById('step-progress-label');
      if (lbl && pos !== -1) {
        lbl.textContent = 'Step ' + (pos + 1) + ' of ' + order.length + ' (' + stageKey + ')';
      }

      const panel = document.getElementById('stage-inspector');
      const init = currentTrace.initial;
      let html = '';

      if (stageKey === 'initial') {
        html = '<h2>0. Initial Buggy Program (What Was Present)</h2>' +
          '<p style="font-size:13px;margin-bottom:8px;"><strong>Language:</strong> ' + escapeHtml(init.lang) +
          ' &nbsp;|&nbsp; <strong>Original Error:</strong> <span class="pill pill-warn">' + escapeHtml(init.bug_exec_outcome) + '</span></p>' +
          '<details class="prompt-details"><summary>Problem Description &amp; Specs</summary>' +
          '<p style="font-size:12px;margin-top:8px;white-space:pre-wrap;">' + escapeHtml(init.prob_desc) + '</p></details>' +
          '<div class="code-box-label" style="margin-top:12px;">Original Buggy Source Code (' + escapeHtml(init.lang) + ')</div>' +
          '<pre class="code-block" role="region" aria-label="Original buggy code" tabindex="0"><code>' + escapeHtml(init.bug_source_code) + '</code></pre>';
      } else if (stageKey === 'iter0') {
        const d0 = renderDiffHtml(init.bug_source_code, init.iter0_patch || '');
        html = '<h2>Iteration 0: Direct Repair Baseline</h2>' +
          '<p style="font-size:13px;margin-bottom:8px;">Attempted to fix the bug directly in <strong>' + escapeHtml(init.lang) + '</strong>: ' +
          '<strong>' + init.iter0_eval.passed + '/' + init.iter0_eval.total + '</strong> tests passed (' + escapeHtml(init.iter0_eval.outcome) + ').</p>' +
          '<div class="code-box-label">Line Diff (Original &rarr; Direct Patch: +' + d0.added + ' / -' + d0.removed + ')</div>' + d0.html +
          '<div class="code-diff-grid">' +
            '<div><div class="code-box-label">Original Buggy Code</div>' +
            '<pre class="code-block" role="region" aria-label="Original code" tabindex="0"><code>' + escapeHtml(init.bug_source_code) + '</code></pre></div>' +
            '<div><div class="code-box-label">Direct Repair Patch</div>' +
            '<pre class="code-block" role="region" aria-label="Direct repair patch" tabindex="0"><code>' + escapeHtml(init.iter0_patch || '(No patch generated)') + '</code></pre></div>' +
          '</div>' + renderUnitTestTable(init.iter0_eval);
      } else if (stageKey === 'final') {
        const fs = currentTrace.final_status;
        const afterCode = fs.final_code || ((currentTrace.iterations.slice(-1)[0] || {}).stages || {}).back_translate?.code || '';
        const df = renderDiffHtml(init.bug_source_code, afterCode);
        html = '<h2>Final Outcome: ' + (fs.fixed ? 'Bug Removed!' : 'Unfixed') + '</h2>' +
          '<p style="font-size:13px;margin-bottom:8px;">' +
          (fs.fixed
            ? 'Resolved in <strong>Iteration ' + fs.fixed_in_iter + '</strong> by translating <strong>' + escapeHtml(init.lang) + ' &rarr; ' + escapeHtml(fs.winning_lang) + ' &rarr; ' + escapeHtml(init.lang) + '</strong>.'
            : 'The bug remained unfixed across all iterations. Compare the original code against the last attempt below.') +
          '</p>' +
          '<div class="code-box-label">Line Diff (Buggy Original &rarr; Updated Code: +' + df.added + ' / -' + df.removed + ')</div>' + df.html +
          '<div class="code-diff-grid">' +
            '<div><div class="code-box-label">Before (Buggy ' + escapeHtml(init.lang) + ')</div>' +
            '<pre class="code-block" role="region" aria-label="Before code" tabindex="0"><code>' + escapeHtml(init.bug_source_code) + '</code></pre></div>' +
            '<div><div class="code-box-label">' + (fs.fixed ? 'After (Fixed ' + escapeHtml(init.lang) + ')' : 'Last Back-Translated Attempt') + '</div>' +
            '<pre class="code-block" role="region" aria-label="After code" tabindex="0"><code>' +
              escapeHtml(afterCode || '(None)') +
            '</code></pre></div>' +
          '</div>';
      } else if (stageKey.startsWith('iter_')) {
        const parts = stageKey.split('_');
        const itNum = parseInt(parts[1], 10);
        const stName = parts.slice(2).join('_');
        const itObj = (currentTrace.iterations || []).find(x => x.iter === itNum);
        if (itObj) {
          const st = itObj.stages;
          if (stName === 'decide') {
            const clfPreds = st.decide.classifier_predictions;
            const clfHtml = clfPreds && clfPreds.length
              ? '<div style="margin-bottom:10px;"><div class="code-box-label">Classifier (' + escapeHtml((st.decide.classifier_model || '').toUpperCase()) + ') Narrowed Candidates</div>' +
                '<div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:4px;">' +
                clfPreds.map(c => '<span class="pill pill-info">' + escapeHtml(c.lang) + ' (' + Math.round(c.prob * 100) + '%)</span>').join('') +
                '</div></div>'
              : '';
            html = '<h2>Iteration ' + itNum + ' &mdash; Stage 1: Decision Agent</h2>' +
              '<p style="font-size:13px;margin-bottom:8px;">Chosen Target Language: <span class="pill pill-info">' + escapeHtml(st.decide.target_lang) + '</span></p>' +
              clfHtml +
              '<div class="code-box-label">Agent Justification</div>' +
              '<pre class="code-block" role="region" aria-label="Decision justification" tabindex="0" style="white-space:pre-wrap;"><code>' + escapeHtml(st.decide.justification) + '</code></pre>' +
              (st.decide.prompt ? '<details class="prompt-details"><summary>View Decision Prompt &amp; Historical Context</summary><pre class="code-block" style="white-space:pre-wrap;margin-top:8px;"><code>' + escapeHtml(st.decide.prompt) + '</code></pre></details>' : '');
          } else if (stName === 'translate') {
            html = '<h2>Iteration ' + itNum + ' &mdash; Stage 2: Cross-Language Translation</h2>' +
              '<p style="font-size:13px;margin-bottom:8px;">Translated <strong>' + escapeHtml(itObj.source_lang) + ' &rarr; ' + escapeHtml(itObj.target_lang) + '</strong>' +
              (st.translate.tokens ? ' (' + st.translate.tokens + ' tokens)' : '') + '</p>' +
              '<div class="code-diff-grid">' +
                '<div><div class="code-box-label">Input (' + escapeHtml(itObj.source_lang) + ')</div>' +
                '<pre class="code-block" role="region" aria-label="Source code" tabindex="0"><code>' + escapeHtml(init.bug_source_code) + '</code></pre></div>' +
                '<div><div class="code-box-label">Translated (' + escapeHtml(itObj.target_lang) + ')</div>' +
                '<pre class="code-block" role="region" aria-label="Translated code" tabindex="0"><code>' + escapeHtml(st.translate.code || '(Skipped / Not available)') + '</code></pre></div>' +
              '</div>';
          } else if (stName === 'repair') {
            const dr = renderDiffHtml(st.translate.code || init.bug_source_code, st.repair.code || '');
            html = '<h2>Iteration ' + itNum + ' &mdash; Stage 3: Target-Language Repair</h2>' +
              '<p style="font-size:13px;margin-bottom:8px;">Repaired inside <strong>' + escapeHtml(itObj.target_lang) + '</strong>' +
              (st.repair.tokens ? ' (' + st.repair.tokens + ' tokens)' : '') + '</p>' +
              '<div class="code-box-label">Line Diff in ' + escapeHtml(itObj.target_lang) + ' (+' + dr.added + ' / -' + dr.removed + ')</div>' + dr.html +
              '<div class="code-diff-grid">' +
                '<div><div class="code-box-label">Buggy (' + escapeHtml(itObj.target_lang) + ')</div>' +
                '<pre class="code-block" role="region" aria-label="Pre-repair code" tabindex="0"><code>' + escapeHtml(st.translate.code || init.bug_source_code) + '</code></pre></div>' +
                '<div><div class="code-box-label">Repaired (' + escapeHtml(itObj.target_lang) + ')</div>' +
                '<pre class="code-block" role="region" aria-label="Repaired code" tabindex="0"><code>' + escapeHtml(st.repair.code || '(Not available)') + '</code></pre></div>' +
              '</div>';
          } else if (stName === 'back_translate') {
            html = '<h2>Iteration ' + itNum + ' &mdash; Stage 4: Back-Translation</h2>' +
              '<p style="font-size:13px;margin-bottom:8px;">Back-translated patch <strong>' + escapeHtml(itObj.target_lang) + ' &rarr; ' + escapeHtml(itObj.source_lang) + '</strong>' +
              (st.back_translate.tokens ? ' (' + st.back_translate.tokens + ' tokens)' : '') + '</p>' +
              '<div class="code-diff-grid">' +
                '<div><div class="code-box-label">Repaired (' + escapeHtml(itObj.target_lang) + ')</div>' +
                '<pre class="code-block" role="region" aria-label="Target repaired code" tabindex="0"><code>' + escapeHtml(st.repair.code || '(Not available)') + '</code></pre></div>' +
                '<div><div class="code-box-label">Back-Translated (' + escapeHtml(itObj.source_lang) + ')</div>' +
                '<pre class="code-block" role="region" aria-label="Back-translated code" tabindex="0"><code>' + escapeHtml(st.back_translate.code || '(Skipped / Not available)') + '</code></pre></div>' +
              '</div>';
          } else if (stName === 're_eval') {
            html = '<h2>Iteration ' + itNum + ' &mdash; Stage 5: Unit Test Re-Evaluation</h2>' +
              '<p style="font-size:13px;margin-bottom:8px;">Executed back-translated <strong>' + escapeHtml(itObj.source_lang) + '</strong> code in ExecEval: ' +
              '<strong>' + st.re_eval.passed + '/' + st.re_eval.total + '</strong> passed (<span class="pill ' + (st.re_eval.outcome === 'PASSED' ? 'pill-pass' : 'pill-fail') + '">' + escapeHtml(st.re_eval.outcome) + '</span>).</p>' +
              renderUnitTestTable(st.re_eval);
          }
        }
      }

      panel.innerHTML = html || '<h2>Stage Inspector</h2><p style="color:var(--text-muted);">Select a node to inspect.</p>';
    }

    async function checkHealth() {
      try {
        const res = await fetch('/api/health');
        const data = await res.json();
        
        // Ollama status
        const indOllama = document.getElementById('ind-ollama');
        const descOllama = document.getElementById('ollama-desc');
        if (data.ollama.running) {
          indOllama.className = 'indicator online';
          descOllama.textContent = 'Active (' + data.ollama.model + ')';
        } else {
          indOllama.className = 'indicator offline';
          descOllama.textContent = 'Offline (check ollama serve)';
        }

        // ExecEval status
        const indExecl = document.getElementById('ind-execl');
        const descExecl = document.getElementById('execl-desc');
        const btnExecl = document.getElementById('btn-toggle-execl');
        if (data.execl.running) {
          indExecl.className = 'indicator online';
          descExecl.textContent = 'Running on :5005';
          btnExecl.textContent = 'Stop';
        } else {
          indExecl.className = 'indicator offline';
          descExecl.textContent = 'Stopped';
          btnExecl.textContent = 'Start';
        }

        // Pipeline running status
        const btnStart = document.getElementById('btn-start');
        const btnStop = document.getElementById('btn-stop');
        const logStatus = document.getElementById('log-status');
        if (data.pipeline.running) {
          wasPipelineRunning = true;
          btnStart.disabled = true;
          btnStop.style.display = 'inline-flex';
          logStatus.textContent = 'Running (' + data.pipeline.strategy + ')...';
          logStatus.style.color = '#388bfd';
        } else {
          if (wasPipelineRunning) {
            wasPipelineRunning = false;
            initFlowchartTab(true, data.pipeline.strategy);
          }
          btnStart.disabled = false;
          btnStop.style.display = 'none';
          logStatus.textContent = data.pipeline.exit_code !== null ? 'Finished (code ' + data.pipeline.exit_code + ')' : 'Idle';
          logStatus.style.color = 'var(--text-muted)';
        }
      } catch (e) {
        console.error(e);
      }
    }

    async function toggleExecEval() {
      const btn = document.getElementById('btn-toggle-execl');
      btn.disabled = true;
      try {
        await fetch('/api/toggle_execl', { method: 'POST' });
        await checkHealth();
      } finally {
        btn.disabled = false;
      }
    }

    async function startPipeline() {
      const payload = {
        strategy: document.getElementById('strategy').value,
        dataset_path: document.getElementById('dataset_path').value,
        model: document.getElementById('model').value,
        api_base: document.getElementById('api_base').value,
        api_key: document.getElementById('api_key').value,
        execl_url: document.getElementById('execl_url').value,
        prompt_strategy: document.getElementById('prompt_strategy').value,
        classifier: document.getElementById('classifier').value,
        top_k: parseInt(document.getElementById('top_k').value, 10)
      };
      document.getElementById('terminal').textContent = 'Starting pipeline execution...\\n';
      await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      await checkHealth();
    }

    async function stopPipeline() {
      await fetch('/api/stop', { method: 'POST' });
      await checkHealth();
    }

    async function pollLogs() {
      try {
        const res = await fetch('/api/logs');
        const data = await res.json();
        const terminal = document.getElementById('terminal');
        if (data.logs && data.logs.length > 0) {
          terminal.textContent = data.logs.join('\\n');
          terminal.scrollTop = terminal.scrollHeight;
        }
      } catch (e) {}
    }

    async function fetchResultFiles() {
      try {
        const res = await fetch('/api/result_files');
        const files = await res.json();
        const sel = document.getElementById('result-files');
        sel.innerHTML = '<option value="">Select a result file to inspect...</option>';
        files.forEach(f => {
          const opt = document.createElement('option');
          opt.value = f;
          opt.textContent = f;
          sel.appendChild(opt);
        });
      } catch (e) {}
    }

    async function loadResultFile() {
      const sel = document.getElementById('result-files');
      if (!sel.value) return;
      try {
        const res = await fetch('/api/view_result?file=' + encodeURIComponent(sel.value));
        const data = await res.text();
        document.getElementById('result-content').textContent = data;
      } catch (e) {
        document.getElementById('result-content').textContent = 'Error loading file: ' + e;
      }
    }

    async function computeLiveMetrics() {
      const box = document.getElementById('live-metrics-output');
      box.textContent = 'Computing metrics across all strategies in replication/results...';
      try {
        const res = await fetch('/api/eval_metrics');
        const data = await res.json();
        box.textContent = data.output || data.error || 'Done';
      } catch (e) {
        box.textContent = 'Error: ' + e;
      }
    }

    setInterval(checkHealth, 2500);
    setInterval(pollLogs, 1500);
    checkHealth();
    pollLogs();
  </script>
</body>
</html>
"""

class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def send_json(self, data, code=200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("utf-8"))

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
            return

        elif path == "/api/health":
            ollama_ok, _ = check_service("http://localhost:11434/api/tags", timeout=1.0)
            execl_ok, _ = check_service("http://localhost:5005/api/all_runtimes", timeout=1.0)

            with pipeline_lock:
                p_state = {
                    "running": pipeline_state["running"],
                    "strategy": pipeline_state["strategy"],
                    "exit_code": pipeline_state["exit_code"]
                }

            self.send_json({
                "ollama": {"running": ollama_ok, "model": "qwen2.5-coder:1.5b"},
                "execl": {"running": execl_ok},
                "pipeline": p_state
            })
            return

        elif path == "/api/logs":
            with pipeline_lock:
                logs_copy = list(pipeline_state["logs"])
            self.send_json({"logs": logs_copy})
            return

        elif path == "/api/result_files":
            files = []
            if os.path.exists(RESULTS_DIR):
                for root, dirs, fnames in os.walk(RESULTS_DIR):
                    for fn in fnames:
                        if fn.endswith(".json") or fn.endswith(".jsonl"):
                            rel = os.path.relpath(os.path.join(root, fn), RESULTS_DIR)
                            files.append(rel)
            self.send_json(sorted(files))
            return

        elif path == "/api/view_result":
            query = urllib.parse.parse_qs(parsed.query)
            fn = query.get("file", [""])[0]
            # secure path check
            target = os.path.abspath(os.path.join(RESULTS_DIR, fn))
            if not target.startswith(os.path.abspath(RESULTS_DIR)) or not os.path.isfile(target):
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"File not found or outside results directory.")
                return

            with open(target, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            try:
                # Pretty print if JSON
                parsed_json = json.loads(content)
                content = json.dumps(parsed_json, indent=2)
            except Exception:
                pass

            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(content.encode("utf-8"))
            return

        elif path == "/api/eval_metrics":
            venv_python = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
            python_bin = venv_python if os.path.exists(venv_python) else sys.executable
            eval_script = os.path.join(REPLICATION_DIR, "scripts", "evaluate_metrics.py")
            res = subprocess.run([python_bin, eval_script, "--results_dir", RESULTS_DIR], capture_output=True, text=True)
            self.send_json({"output": res.stdout, "error": res.stderr})
            return

        elif path == "/api/strategies":
            self.send_json({"strategies": list_strategies_summary()})
            return

        elif path == "/api/bugs":
            query = urllib.parse.parse_qs(parsed.query)
            strategy = query.get("strategy", ["reasoning"])[0]
            self.send_json({"strategy": strategy, "bugs": list_bugs_for_strategy(strategy)})
            return

        elif path == "/api/bug_trace":
            query = urllib.parse.parse_qs(parsed.query)
            strategy = query.get("strategy", ["reasoning"])[0]
            bug_uid = query.get("bug_uid", [""])[0]
            trace = get_bug_trace(strategy, bug_uid)
            if trace is None:
                self.send_json({"error": "Bug trace not found"}, 404)
            else:
                self.send_json(trace)
            return

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/run":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode("utf-8")
            data = json.loads(body) if body else {}

            p_strat = data.get("prompt_strategy", "baseline")
            clf = data.get("classifier", "none")
            top_k = int(data.get("top_k", 3))
            strat = data.get("strategy", "reasoning")
            parts = []
            if clf != "none":
                parts.append(f"clf_{clf}")
            if p_strat != "baseline":
                parts.append(f"prompt_{p_strat}")
            run_label = f"{'_'.join(parts)}_{strat}" if parts else strat
            with pipeline_lock:
                if pipeline_state["running"]:
                    self.send_json({"error": "Pipeline already running"}, 400)
                    return
                pipeline_state["running"] = True
                pipeline_state["strategy"] = run_label
                pipeline_state["logs"] = []
                pipeline_state["exit_code"] = None

            t = threading.Thread(
                target=run_pipeline_worker,
                args=(
                    strat,
                    data.get("model", "qwen2.5-coder:1.5b"),
                    data.get("api_base", "http://localhost:11434/v1"),
                    data.get("api_key", "ollama"),
                    data.get("execl_url", "http://localhost:5005"),
                    data.get("dataset_path", "replication/data/apr_subset_22"),
                    p_strat,
                    clf,
                    top_k
                ),
                daemon=True
            )
            t.start()
            self.send_json({"status": "started"})
            return

        elif path == "/api/stop":
            with pipeline_lock:
                if pipeline_state["running"] and pipeline_state["process"]:
                    try:
                        pipeline_state["process"].terminate()
                        append_log(f"[{time.strftime('%H:%M:%S')}] User requested termination.")
                    except Exception as e:
                        append_log(f"Error terminating: {e}")
            self.send_json({"status": "stopped"})
            return

        elif path == "/api/toggle_execl":
            global execl_state
            execl_ok, _ = check_service("http://localhost:5005/api/all_runtimes", timeout=1.0)
            if execl_ok:
                # terminate if we spawned it
                if execl_state["process"]:
                    execl_state["process"].terminate()
                    execl_state["process"] = None
                self.send_json({"status": "stopped"})
            else:
                # launch it
                script = os.path.join(REPLICATION_DIR, "scripts", "local_exec_eval.py")
                venv_python = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
                python_bin = venv_python if os.path.exists(venv_python) else sys.executable
                proc = subprocess.Popen([python_bin, script, "5005"], cwd=PROJECT_ROOT)
                execl_state["process"] = proc
                time.sleep(1.0)
                self.send_json({"status": "started"})
            return

        else:
            self.send_response(404)
            self.end_headers()

def main():
    port = DEFAULT_PORT
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])

    server_address = ("", port)
    httpd = ThreadingHTTPServer(server_address, DashboardHandler)
    print("=" * 65)
    print(f"🚀 LANTERN Browser Dashboard running at http://localhost:{port}")
    print("=" * 65)
    print("Open the link above in your web browser to configure and run the pipeline.")
    print("Press Ctrl+C to stop the dashboard server.\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
        httpd.server_close()

if __name__ == "__main__":
    main()

