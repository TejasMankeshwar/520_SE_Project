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
from http.server import HTTPServer, BaseHTTPRequestHandler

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
        req = urllib.request.Request(url, headers={"User-Agent": "LANTERN-Dashboard"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status in (200, 204), resp.read().decode("utf-8", errors="ignore")
    except Exception as e:
        return False, str(e)

def run_pipeline_worker(strategy, model, api_base, api_key, execl_url, dataset_path):
    global pipeline_state
    append_log(f"[{time.strftime('%H:%M:%S')}] Launching pipeline for strategy: {strategy.upper()}...")
    append_log(f"[{time.strftime('%H:%M:%S')}] Model: {model} | API Base: {api_base}")
    append_log(f"[{time.strftime('%H:%M:%S')}] Dataset: {dataset_path} | ExecEval: {execl_url}\n")

    env = os.environ.copy()
    env["API_KEY"] = api_key
    env["API_BASE"] = api_base
    env["MODEL_NAME"] = model
    env["EXECL_URL"] = execl_url
    env["PYTHONUNBUFFERED"] = "1"
    
    venv_site = os.path.join(PROJECT_ROOT, ".venv", "Lib", "site-packages")
    python_paths = [os.path.join(PROJECT_ROOT, "LANTERN")]
    if os.path.exists(venv_site):
        python_paths.append(venv_site)
    if env.get("PYTHONPATH"):
        python_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_paths)

    venv_win = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe")
    venv_unix = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
    python_bin = sys.executable
    if os.path.exists(venv_win):
        python_bin = venv_win
    elif os.path.exists(venv_unix):
        python_bin = venv_unix

    cmd = [
        python_bin,
        os.path.join(REPLICATION_DIR, "scripts", "run_replication.py"),
        "--strategy", strategy,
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

  <nav class="nav-tabs">
    <button class="nav-tab active" onclick="showTab('run')">Pipeline Runner</button>
    <button class="nav-tab" onclick="showTab('results')">Results & Diffs</button>
    <button class="nav-tab" onclick="showTab('metrics')">Paper Evaluation Metrics</button>
    <button class="nav-tab" onclick="showTab('info')">Replication Docs</button>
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
              <option value="classifier">LANTERN + Bug Classifier [RQ4 Extension]</option>
              <option value="greedy">Greedy Selection [RQ2-R]</option>
              <option value="random">Random Selection [RQ2-R]</option>
              <option value="direct">Direct Repair Baseline [RQ1-R]</option>
              <option value="nohist">w/o Historical Feedback [RQ3-R]</option>
            </select>
          </div>
          <div class="form-group">
            <label>Benchmark Dataset Subset</label>
            <select id="dataset_path">
              <option value="replication/data/apr_mini_2">apr_mini_2 (2 bugs - Quick Browser Test)</option>
              <option value="replication/data/apr_subset_22">apr_subset_22 (22 bugs, 2 per language)</option>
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
            <button class="btn" id="btn-start" onclick="startPipeline()">
              <svg width="16" height="16" fill="currentColor" viewBox="0 0 16 16"><path d="m11.596 8.697-6.363 3.692c-.54.313-1.233-.066-1.233-.697V4.308c0-.63.692-1.01 1.233-.696l6.363 3.692a.802.802 0 0 1 0 1.393z"/></svg>
              Run Pipeline
            </button>
            <button class="btn btn-danger" id="btn-stop" style="display:none;" onclick="stopPipeline()">
              Stop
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
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; gap: 12px; flex-wrap: wrap;">
        <div>
          <h2 style="margin-bottom: 4px;">Live Local Experiments Summary (All Proposal Metrics)</h2>
          <p style="font-size: 12px; color: var(--text-muted);">
            Computed directly from <code>replication/results</code>: Pass@1/Pass@10, MAP@k, NDCG@k, Precision@k, Recall@k, F1@k, First Fix Iteration, Translation Attempts, and LLM Token Usage.
          </p>
        </div>
        <div style="display: flex; align-items: center; gap: 8px;">
          <label for="eval-k" style="font-size: 12px; color: var(--text-muted);">k:</label>
          <select id="eval-k" style="background: #0d1117; border: 1px solid var(--border); color: #fff; padding: 5px 8px; border-radius: 6px; font-size: 12px;" onchange="computeLiveMetrics()">
            <option value="1">1</option>
            <option value="3" selected>3</option>
            <option value="5">5</option>
            <option value="10">10</option>
          </select>
          <button class="btn btn-outline" onclick="computeLiveMetrics()">Refresh Metrics</button>
        </div>
      </div>
      <div class="table-container" style="margin-bottom: 16px;">
        <table id="live-metrics-table">
          <thead>
            <tr>
              <th>Strategy</th>
              <th>Iters</th>
              <th>Langs</th>
              <th>Fixed</th>
              <th>Pass@1</th>
              <th>Pass@10</th>
              <th id="th-map">MAP@3</th>
              <th id="th-ndcg">NDCG@3</th>
              <th id="th-p">P@3</th>
              <th id="th-r">R@3</th>
              <th id="th-f1">F1@3</th>
              <th>First Fix It</th>
              <th>Trans Att</th>
              <th>LLM Calls</th>
              <th>Total Tokens</th>
            </tr>
          </thead>
          <tbody id="live-metrics-body">
            <tr><td colspan="15" style="color: var(--text-muted);">Loading live metrics...</td></tr>
          </tbody>
        </table>
      </div>
      <div id="live-metrics-output" class="code-preview">Click 'Refresh Metrics' to evaluate all current runs in replication/results.</div>
    </div>

    <div class="card">
      <h2>Reference Targets (LANTERN ICSE '26 / Proposal Baseline Targets)</h2>
      <p style="font-size: 13px; color: var(--text-muted); margin-bottom: 16px;">
        Static reference table for target comparison against multi-sample paper settings.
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
    function showTab(tabName) {
      document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
      document.querySelectorAll('.nav-tab').forEach(el => el.classList.remove('active'));
      document.getElementById('tab-' + tabName).classList.add('active');
      event.target.classList.add('active');
      if (tabName === 'results') {
        fetchResultFiles();
      } else if (tabName === 'metrics') {
        computeLiveMetrics();
      }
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
          btnStart.disabled = true;
          btnStop.style.display = 'inline-flex';
          logStatus.textContent = 'Running (' + data.pipeline.strategy + ')...';
          logStatus.style.color = '#388bfd';
        } else {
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
        execl_url: document.getElementById('execl_url').value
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
      const tbody = document.getElementById('live-metrics-body');
      const k = document.getElementById('eval-k') ? document.getElementById('eval-k').value : '3';
      document.getElementById('th-map').textContent = 'MAP@' + k;
      document.getElementById('th-ndcg').textContent = 'NDCG@' + k;
      document.getElementById('th-p').textContent = 'P@' + k;
      document.getElementById('th-r').textContent = 'R@' + k;
      document.getElementById('th-f1').textContent = 'F1@' + k;
      box.textContent = 'Computing metrics across all strategies in replication/results...';
      try {
        const res = await fetch('/api/eval_metrics?k=' + encodeURIComponent(k));
        const data = await res.json();
        box.textContent = data.output || data.error || 'Done';
        if (data.rows && data.rows.length > 0) {
          tbody.innerHTML = '';
          data.rows.forEach(r => {
            const tr = document.createElement('tr');
            const p10 = r['Pass@10'] !== null && r['Pass@10'] !== undefined ? Number(r['Pass@10']).toFixed(4) : 'N/A (n=1)';
            const ffi = r['AvgFirstFixIter'] !== null && r['AvgFirstFixIter'] !== undefined ? Number(r['AvgFirstFixIter']).toFixed(2) : '-';
            const tok = r['TotalTokens'] !== null && r['TotalTokens'] !== undefined ? Number(r['TotalTokens']).toLocaleString() : 'N/A';
            tr.innerHTML = `
              <td><strong>${r['Strategy']}</strong></td>
              <td>${r['Iters']}</td>
              <td>${r['Langs']}</td>
              <td>${r['Fixed']}</td>
              <td>${Number(r['Pass@1']).toFixed(4)}</td>
              <td>${p10}</td>
              <td>${Number(r['MAP@' + k]).toFixed(4)}</td>
              <td>${Number(r['NDCG@' + k]).toFixed(4)}</td>
              <td>${Number(r['P@' + k]).toFixed(4)}</td>
              <td>${Number(r['R@' + k]).toFixed(4)}</td>
              <td>${Number(r['F1@' + k]).toFixed(4)}</td>
              <td>${ffi}</td>
              <td>${r['TransAttempts']}</td>
              <td>${r['LLMCalls']}</td>
              <td>${tok}</td>
            `;
            tbody.appendChild(tr);
          });
        } else {
          tbody.innerHTML = '<tr><td colspan="15" style="color: var(--text-muted);">No completed experiment results found yet.</td></tr>';
        }
      } catch (e) {
        box.textContent = 'Error: ' + e;
        tbody.innerHTML = '<tr><td colspan="15" style="color: var(--danger);">Error loading metrics: ' + e + '</td></tr>';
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
            query = urllib.parse.parse_qs(parsed.query)
            k_val = query.get("k", ["3"])[0]
            if not str(k_val).isdigit():
                k_val = "3"
            venv_win = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe")
            venv_unix = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
            python_bin = sys.executable
            if os.path.exists(venv_win):
                python_bin = venv_win
            elif os.path.exists(venv_unix):
                python_bin = venv_unix
            eval_script = os.path.join(REPLICATION_DIR, "scripts", "evaluate_metrics.py")
            res_txt = subprocess.run([python_bin, eval_script, "--results_dir", RESULTS_DIR, "--k", str(k_val)], capture_output=True, text=True)
            res_json = subprocess.run([python_bin, eval_script, "--results_dir", RESULTS_DIR, "--k", str(k_val), "--json"], capture_output=True, text=True)
            rows = []
            try:
                rows = json.loads(res_json.stdout).get("rows", [])
            except Exception:
                rows = []
            self.send_json({"output": res_txt.stdout, "error": res_txt.stderr, "rows": rows})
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

            with pipeline_lock:
                if pipeline_state["running"]:
                    self.send_json({"error": "Pipeline already running"}, 400)
                    return
                pipeline_state["running"] = True
                pipeline_state["strategy"] = data.get("strategy", "reasoning")
                pipeline_state["logs"] = []
                pipeline_state["exit_code"] = None

            t = threading.Thread(
                target=run_pipeline_worker,
                args=(
                    data.get("strategy", "reasoning"),
                    data.get("model", "qwen2.5-coder:1.5b"),
                    data.get("api_base", "http://localhost:11434/v1"),
                    data.get("api_key", "ollama"),
                    data.get("execl_url", "http://localhost:5005"),
                    data.get("dataset_path", "replication/data/apr_subset_22")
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
                venv_win = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe")
                venv_unix = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
                python_bin = sys.executable
                if os.path.exists(venv_win):
                    python_bin = venv_win
                elif os.path.exists(venv_unix):
                    python_bin = venv_unix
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
    httpd = HTTPServer(server_address, DashboardHandler)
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

