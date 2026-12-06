# Fixing the Evaluation Harness: Why Our Numbers Were Wrong

**Branch:** `fix/exec-eval-unsupported-accounting`
**Files changed:** 5 (`+143 / -22`)
**Short version:** Our local test runner was marking five of our eleven
languages as "failed" without ever running their code. Every Pass@k number we
have produced so far is affected. This document explains what went wrong, why
it mattered more than it looks, and what the fix changes.

---

## 1. The bug in one sentence

`local_exec_eval.py` had code to run Python, JavaScript, C, C++, Ruby and Java.
It had **no code at all** for Go, Rust, Kotlin, PHP and C# — but instead of
saying so, it reported those bugs as `RUNTIME_ERROR`, which looks exactly like
a patch that was run and crashed.

---

## 2. What was happening before

Here is the old fallback, the branch that runs when no language handler matched:

```python
if cmd_prefix is None:
    # Fallback for languages without local compiler (e.g. C#, Rust, Kotlin, PHP)
    for ut in unittests:
        results.append({
            ...
            "exec_outcome": "RUNTIME_ERROR",   # <-- the problem
        })
```

`cmd_prefix` is the command we would use to run the program. If it is `None`,
it means **we never ran anything**. But the code reported `RUNTIME_ERROR`, and
`RUNTIME_ERROR` means "the program ran and crashed."

Those are two completely different things, and the rest of the pipeline could
not tell them apart.

### The evidence

This is the real outcome distribution from `results/reasoning/iter_1`:

```
Go          -> {'RUNTIME_ERROR': 1}            <-- zero variety
Kotlin 1.4  -> {'RUNTIME_ERROR': 2}            <-- zero variety
Mono C#     -> {'RUNTIME_ERROR': 1}            <-- zero variety
PHP         -> {'RUNTIME_ERROR': 2}            <-- zero variety
Rust 2018   -> {'RUNTIME_ERROR': 1}            <-- zero variety

Node.js     -> {'WRONG_ANSWER': 2, 'PASSED': 1}
PyPy 3      -> {'PASSED': 1, 'TIME_LIMIT_EXCEEDED': 1}
Ruby 3      -> {'PASSED': 7, 'WRONG_ANSWER': 1, 'RUNTIME_ERROR': 1}
GNU C++17   -> {'COMPILATION_ERROR': 1, 'WRONG_ANSWER': 1}
```

Look at the pattern. Every language we *can* run produces a mix of outcomes.
The five languages we *cannot* run produce one outcome, every single time,
with no variation at all. Real program execution is never that tidy. That is
the signature of a hardcoded value, not a measurement.

---

## 3. Why this mattered more than "some numbers are low"

If this only made five languages score zero, it would be bad but simple. It was
worse than that, in three separate ways.

### Problem A: the scores were wrong

A bug we never ran was counted as a bug we ran and failed. That pulled every
strategy's average down.

### Problem B: it taught the system the wrong lesson

This is the serious one. LANTERN is a feedback loop:

```
analyzer picks a target language
        |
        v
    translate, repair, test
        |
        v
 result saved into repair history
        |
        v
 history is shown to the analyzer next round  --> it learns what works
```

So when the analyzer picked Rust:

1. We never ran the Rust code.
2. We recorded "Rust failed."
3. That fake failure went into `repair_history.json` and into the per-bug
   `pass@10` table.
4. Next iteration, the analyzer read that history and learned: *avoid Rust.*

Rust is the language the paper reports the **largest** improvement for
(+22% Pass@10). We were systematically training our analyzer to avoid the
single best option, using evidence we invented.

This is very likely why our RQ2-R result came out backwards. We measured:

| Strategy    | Pass@1     |
|-------------|------------|
| `reasoning` (full LANTERN) | 0.0000 |
| `greedy`    | 0.0455     |
| `random`    | **0.1364** |

Random selection beat the paper's actual method. That looked like a finding.
It is more likely an artifact: `random` ignored the poisoned history and
sometimes stumbled onto Python or C++, which we can actually run. `reasoning`
read the history, believed it, and walked straight into the dead languages.

### Problem C: results changed depending on whose laptop ran them

The same fallback fires when a language *has* a handler but the tool is not
installed on that machine. Compare:

| Tool   | Tejas (Mac) | Utsav (Windows) |
|--------|-------------|-----------------|
| ruby   | installed   | **not installed** |
| go     | ?           | not installed   |
| php    | ?           | not installed   |

Ruby scored `PASSED: 7` in our results because Tejas had Ruby. On a machine
without Ruby, those same bugs would silently score zero — **same config, same
data, different answer, and no error message.** For a software engineering
project, that reproducibility hole is itself worth writing about.

---

## 4. What the fix does

### Fix 1: say "we didn't run this" instead of "this failed"

We added a new outcome, `UNSUPPORTED`, used only when the harness could not
execute the code at all:

```python
if cmd_prefix is None:
    # No handler for this language, or its toolchain is not installed.
    # The patch was never executed, so we CANNOT say it failed.
    "exec_outcome": "UNSUPPORTED",
```

Now the rest of the pipeline can tell the difference between
*"this patch is broken"* and *"we couldn't check this patch."*

### Fix 2: leave unmeasured bugs out of the score

In `get_result.py`, a bug marked `UNSUPPORTED` is no longer counted as a zero.
It is dropped from the calculation entirely, and we report how many bugs were
actually measured.

**Worked example.** Say we test 2 Python bugs (1 passes) and 2 C++ bugs
(0 pass), and 5 other languages are `UNSUPPORTED`:

```
OLD behaviour
  Python  = 50%    (1 of 2 passed)
  C++     =  0%    (0 of 2 passed - a real result)
  Go      =  0%    <-- never ran
  Rust    =  0%    <-- never ran
  Kotlin  =  0%    <-- never ran
  C#      =  0%    <-- never ran
  PHP     =  0%    <-- never ran
  ... divided across all 11 languages
  AVERAGE = 4.55%          <-- mostly made of fake zeroes

NEW behaviour
  Python  = 50%  (n=2)
  C++     =  0%  (n=2)     <-- still 0, because it genuinely failed
  excluded, nothing executable: Go, Rust, Kotlin, C#, PHP
  AVERAGE = 25.0%          <-- average of the languages we actually tested
```

Two things to notice:

- **C++ still scores 0.0.** We did not make the numbers look better. C++ ran,
  C++ failed, that zero is real and it stays. Only unmeasured bugs are removed.
- **The average is now over 2 languages, not 11.** And we print `n=` next to
  each score so nobody mistakes "0% out of 2 bugs" for "0% out of 22 bugs."

### Fix 3: stop feeding fake failures back into the loop

- `history.py` no longer records an unexecuted patch as a failure pattern.
- `retrieval.py` no longer counts unexecutable attempts in a bug's `pass@10`.

Together these stop the analyzer from "learning" that Rust, Go, Kotlin, PHP
and C# are bad choices based on tests we never ran.

### Fix 4: added Go and PHP handlers

Go and PHP are now actually executed:

- **Go** — compiled with `go build`, then run. (60 second compile timeout
  instead of 10, because Go's first build is slow.)
- **PHP** — run with the `php` interpreter, same as Ruby.

### Fix 5: three smaller bugs found along the way

| Bug | What went wrong | Fix |
|---|---|---|
| `NaN` scores | A language with no data called `.mean()` on an empty list, giving `NaN`. Those `NaN`s then averaged in as zero. | Mark the language `measured: false` instead. |
| `KeyError` crash | A bug that was `UNSUPPORTED` in its source language but became runnable after translation would crash the scorer. | Adopt the bug instead of crashing. |
| Fake perfect score | For a bug with no attempts, `estimate_pass_at_k(0, 0, 10)` returns **1.0** — a perfect score for a bug we never tested. | Skip those bugs. |

---

## 5. How this was checked

- All five changed files compile.
- Live server test: Python still returns `PASSED` / `WRONG_ANSWER` correctly;
  Go, PHP and Rust now return `UNSUPPORTED`.
- 10 assertions on synthetic data, all passing — **including a check that a
  language which genuinely runs and fails keeps its real `0.0`**, so the filter
  is not quietly hiding bad results.
- Multi-iteration test covering the `KeyError` case described above.
- `evaluate_metrics.py` still reads both old and new result files, so nothing
  already saved breaks.

---

## 6. What is still broken

**Rust, Kotlin and C# still have no handler.** They are now reported honestly
as `UNSUPPORTED` and excluded from the metrics instead of being silently scored
zero, but we still cannot test them. Getting them back needs real toolchains
installed. Rust matters most, since that is where the paper's biggest gain is.

**The Go and PHP handlers are untested.** Neither tool was installed on the
machine where this was written, so only the routing logic was exercised, not
the actual compile-and-run calls. **Someone with Go and PHP installed should
run one bug in each before trusting those numbers.**

**Unrelated bug, worth knowing:** `evaluate_metrics.py` reads the iteration
number out of the filename using the last field — but the last field of
`results_direct_replication_iter_1_2026_11_11_11_54.json` is the **minute**
(`54`), not the iteration. It works today only because our timestamps happened
to increase. If a run crosses an hour boundary (iter_1 at `11_59`, iter_2 at
`12_03`), then `59 > 03` and it will silently report the wrong iteration. It is
a one-line fix, not done here.

---

## 7. What the team needs to do

1. **Treat every current number as provisional.** Everything in
   `METRICS_ANALYSIS.md` was produced under the old accounting.
2. **Re-run the five replication strategies** so RQ1-R / RQ2-R / RQ3-R can be
   compared fairly.
3. **Verify Go and PHP** on a machine that has them installed.
4. **Always report `n` with a rate.** `0%` over 2 bugs and `0%` over 22 bugs
   are very different claims.

A note on how to write this up: the honest framing is that our replication was
**underpowered and inconclusive**, not that it "verified the paper." With a
1.5B model, `n=1`, and 22 bugs, we do not have the statistical power to confirm
or refute LANTERN. This fix removes a measurement artifact; it does not by
itself make `reasoning` beat `random`. If the inversion survives a clean re-run,
that is a legitimate result worth reporting — but only once we can show it is
not the harness talking.
