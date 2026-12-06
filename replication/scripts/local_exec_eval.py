"""
local_exec_eval.py
A lightweight local execution server emulating ExecEval on http://localhost:5000.
Allows running the LANTERN replication and extension pipelines locally without Docker.
Executes code against test inputs with timeouts and standard output comparisons.
"""

import sys
import os
import json
import subprocess
import tempfile
import shutil
from http.server import HTTPServer, BaseHTTPRequestHandler
import threading

PORT = int(os.environ.get("EXECL_PORT", "5005"))

class ExecEvalHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Suppress noisy HTTP logging
        pass

    def do_GET(self):
        if self.path.endswith("/api/all_runtimes"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            runtimes = [
                "GNU C11", "Mono C#", "GNU C++17", "Go", "Java 17",
                "Node.js", "Kotlin 1.4", "PHP", "PyPy 3", "Ruby 3", "Rust 2018"
            ]
            self.wfile.write(json.dumps({"runtimes": runtimes}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path.endswith("/api/execute_code"):
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            try:
                data = json.loads(body)
            except Exception as e:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
                return

            language = data.get("language", "")
            source_code = data.get("source_code", "")
            unittests = data.get("unittests", [])
            stop_on_first_fail = data.get("stop_on_first_fail", True)

            results = self._execute(language, source_code, unittests, stop_on_first_fail)
            response = {"data": results}

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def _execute(self, language, source_code, unittests, stop_on_first_fail):
        results = []
        temp_dir = tempfile.mkdtemp(prefix="exec_eval_")

        try:
            # Language mappings and handlers
            is_py = "PyPy" in language or "Python" in language
            is_js = "Node" in language or "Javascript" in language or "JS" in language
            is_cpp = "C++" in language or "Clang++" in language
            is_c = ("C11" in language or "GNU C" in language) and not is_cpp
            is_ruby = "Ruby" in language
            is_java = "Java" in language
            is_go = language.strip().lower() in ("go", "golang")
            is_php = "PHP" in language.upper()

            cmd_prefix = None
            compile_success = True

            if is_py:
                src_path = os.path.join(temp_dir, "solution.py")
                with open(src_path, "w", encoding="utf-8") as f:
                    f.write(source_code)
                cmd_prefix = [sys.executable, src_path]

            elif is_js and shutil.which("node"):
                src_path = os.path.join(temp_dir, "solution.js")
                with open(src_path, "w", encoding="utf-8") as f:
                    f.write(source_code)
                cmd_prefix = ["node", src_path]

            elif is_cpp or is_c:
                compiler = (
                    (shutil.which("clang++") or shutil.which("g++"))
                    if is_cpp
                    else (shutil.which("clang") or shutil.which("gcc"))
                )
                if compiler:
                    ext = ".cpp" if is_cpp else ".c"
                    bin_name = "solution.exe" if os.name == "nt" else "solution.out"
                    src_path = os.path.join(temp_dir, f"solution{ext}")
                    bin_path = os.path.join(temp_dir, bin_name)
                    with open(src_path, "w", encoding="utf-8") as f:
                        f.write(source_code)
                    comp = subprocess.run([compiler, "-O2", src_path, "-o", bin_path],
                                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
                    if comp.returncode != 0:
                        compile_success = False
                    else:
                        cmd_prefix = [bin_path]

            elif is_ruby and shutil.which("ruby"):
                src_path = os.path.join(temp_dir, "solution.rb")
                with open(src_path, "w", encoding="utf-8") as f:
                    f.write(source_code)
                cmd_prefix = ["ruby", src_path]

            elif is_go and shutil.which("go"):
                # Single-file build. Go 1.16+ compiles `go build file.go` outside a
                # module, so no go.mod is needed. Source must declare `package main`;
                # if the model omits it this is a genuine COMPILATION_ERROR.
                src_path = os.path.join(temp_dir, "solution.go")
                bin_name = "solution.exe" if os.name == "nt" else "solution.out"
                bin_path = os.path.join(temp_dir, bin_name)
                with open(src_path, "w", encoding="utf-8") as f:
                    f.write(source_code)
                # Uses the default shared GOCACHE: it is concurrency-safe, and
                # isolating it per request would force a cold rebuild per bug.
                # Timeout is 60s, not 10s, to absorb the first cold compile.
                comp = subprocess.run(
                    ["go", "build", "-o", bin_path, src_path],
                    capture_output=True, text=True, encoding="utf-8",
                    errors="replace", timeout=60, cwd=temp_dir,
                )
                if comp.returncode != 0:
                    compile_success = False
                else:
                    cmd_prefix = [bin_path]

            elif is_php and shutil.which("php"):
                # Interpreted, so syntax errors surface at run time as a non-zero
                # exit -> RUNTIME_ERROR rather than COMPILATION_ERROR.
                # Note: source is written verbatim. If the model omits the opening
                # `<?php` tag, PHP echoes the file as raw text and the test scores
                # WRONG_ANSWER. That matches real ExecEval, so we do not inject it.
                src_path = os.path.join(temp_dir, "solution.php")
                with open(src_path, "w", encoding="utf-8") as f:
                    f.write(source_code)
                cmd_prefix = ["php", src_path]

            elif is_java and shutil.which("javac") and shutil.which("java"):
                src_path = os.path.join(temp_dir, "Main.java")
                with open(src_path, "w", encoding="utf-8") as f:
                    f.write(source_code)
                comp = subprocess.run(["javac", "-encoding", "UTF-8", src_path],
                                      capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
                if comp.returncode != 0:
                    compile_success = False
                else:
                    cmd_prefix = ["java", "-cp", temp_dir, "Main"]

            if not compile_success:
                for ut in unittests:
                    results.append({
                        "input": ut.get("input", ""),
                        "output": ut.get("output", []),
                        "result": None,
                        "exec_outcome": "COMPILATION_ERROR",
                        "peak_memory_consumed": None,
                        "time_consumed": None
                    })
                    if stop_on_first_fail:
                        break
                return results

            if cmd_prefix is None:
                # No handler for this language (Mono C#, Kotlin, Rust) or its
                # toolchain is not installed on this machine. The patch was never
                # executed, so we CANNOT say it failed. Reporting RUNTIME_ERROR
                # here silently scored five of eleven languages as 0% and taught
                # the analyzer to avoid exactly the languages LANTERN favours.
                # UNSUPPORTED is excluded from the pass@k denominator downstream.
                for ut in unittests:
                    results.append({
                        "input": ut.get("input", ""),
                        "output": ut.get("output", []),
                        "result": None,
                        "exec_outcome": "UNSUPPORTED",
                        "peak_memory_consumed": None,
                        "time_consumed": None
                    })
                    if stop_on_first_fail:
                        break
                return results

            # Run test cases
            for ut in unittests:
                test_input = ut.get("input", "")
                expected_outputs = [str(o).strip() for o in ut.get("output", [])]
                try:
                    proc = subprocess.run(
                        cmd_prefix,
                        input=test_input,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=3
                    )
                    actual_output = proc.stdout.strip()

                    if proc.returncode != 0:
                        outcome = "RUNTIME_ERROR"
                    elif any(actual_output == exp or actual_output.split() == exp.split() for exp in expected_outputs):
                        outcome = "PASSED"
                    else:
                        outcome = "WRONG_ANSWER"

                    results.append({
                        "input": test_input,
                        "output": expected_outputs,
                        "result": actual_output,
                        "exec_outcome": outcome,
                        "peak_memory_consumed": "1000 kB",
                        "time_consumed": 0.05
                    })
                except subprocess.TimeoutExpired:
                    results.append({
                        "input": test_input,
                        "output": expected_outputs,
                        "result": None,
                        "exec_outcome": "TIME_LIMIT_EXCEEDED",
                        "peak_memory_consumed": None,
                        "time_consumed": 3.0
                    })
                except Exception as e:
                    results.append({
                        "input": test_input,
                        "output": expected_outputs,
                        "result": None,
                        "exec_outcome": "RUNTIME_ERROR",
                        "peak_memory_consumed": None,
                        "time_consumed": None
                    })

                if stop_on_first_fail and results[-1]["exec_outcome"] != "PASSED":
                    break

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

        return results


def run_server(port=PORT):
    server = HTTPServer(("0.0.0.0", port), ExecEvalHandler)
    print(f"Local ExecEval server running on http://localhost:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local ExecEval server.")
        server.server_close()

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    run_server(port)
