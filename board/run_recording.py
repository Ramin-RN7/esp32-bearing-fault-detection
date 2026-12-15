r"""Gate 6: run recordings through the board, one window at a time, and write the result files.

Run from the repo root (the board connected, nothing else using its COM port):

    python board\run_recording.py H_10_0              # one recording (9 windows, about 18 minutes)
    python board\run_recording.py --limit 3           # the next 3 recordings that have no result file yet
    python board\run_recording.py                     # all recordings that have no result file yet

Order: the 5 golden recordings first, then the rest. For each recording the script copies its WAV and its fold
model to the board, runs board\gate6_window.py once per window (the script's NAME and K lines are replaced in a
temporary copy), reads the `feat` and `prob` lines the board printed, writes board\full\NAME.json in the format
of docs/DECISION_CONTRACT.md section 6, removes the WAV it copied, and checks the file with scripts\check_board.py.

A recording that already has board\full\NAME.json is skipped, so the script can be stopped and started again at
any time. To stop cleanly after the current recording, create an empty file board\full\STOP (delete it before the
next start). A window that fails (no feat/prob line, a timeout, a value that is not a finite number) is retried
once; if it fails again nothing is written for that recording and the script goes on to the next one.

What the PC does: it starts the board, reads the printed numbers, takes the mean of the 9 printed probabilities as
the recording score and compares it with 0.5. Features and probabilities are computed on the board.
"""
import argparse
import csv
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "board" / "full"
WAVS = ROOT / "01_uottawa_wavs" / "wav"
MODELS = ROOT / "reference" / "a5" / "models"
SCRIPT = ROOT / "board" / "gate6_window.py"
TMP = ROOT / "board" / "_tmp_gate6.py"
GOLDEN = ["H_10_0", "B_11_2", "H_13_0", "C_19_2", "H_2_0"]
WINDOW_TIMEOUT = 400   # seconds; one window takes about 118 s


def mpremote(args, timeout=60):
    """Run `python -m mpremote ...` and return (returncode, stdout, stderr)."""
    p = subprocess.run([sys.executable, "-m", "mpremote"] + args, cwd=ROOT, capture_output=True,
                       timeout=timeout, text=True, encoding="utf-8", errors="replace")
    return p.returncode, p.stdout, p.stderr


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def all_recordings():
    with open(ROOT / "reference" / "a5" / "decisions.csv", newline="") as f:
        names = [row["recording"] for row in csv.DictReader(f)]
    return GOLDEN + [n for n in names if n not in GOLDEN]


def wav_path(name):
    hits = list(WAVS.glob("*/%s_mic_16000Hz.wav" % name))
    if len(hits) != 1:
        raise FileNotFoundError("WAV for %s: found %d under %s" % (name, len(hits), WAVS))
    return hits[0]


def run_window(name, k):
    """One window on the board. Returns (features, probability, seconds); raises on any problem."""
    src = SCRIPT.read_text()
    src, n1 = re.subn(r"^NAME = .*$", "NAME = '%s'" % name, src, count=1, flags=re.M)
    src, n2 = re.subn(r"^K = .*$", "K = %d" % k, src, count=1, flags=re.M)
    if n1 != 1 or n2 != 1:
        raise RuntimeError("gate6_window.py: NAME or K line not found")
    TMP.write_text(src)
    t0 = time.time()
    rc, out, err = mpremote(["run", str(TMP)], timeout=WINDOW_TIMEOUT)
    secs = time.time() - t0
    feat = [l.split() for l in out.splitlines() if l.startswith("feat ")]
    prob = [l.split() for l in out.splitlines() if l.startswith("prob ")]
    if len(feat) != 1 or len(prob) != 1:
        raise RuntimeError("no feat/prob line (return code %s): %s" % (rc, (out + err).strip()[-300:]))
    f = [float(x) for x in feat[0][1:]]
    p = float(prob[0][1])
    if len(f) != 25 or not all(math.isfinite(x) for x in f) or not (math.isfinite(p) and 0.0 <= p <= 1.0):
        raise RuntimeError("features or probability not valid numbers: %s" % (feat[0][:5],))
    return f, p, secs


def do_recording(name):
    bearing = int(name.split("_")[1])
    model_name = "lobo_bearing_%02d.json" % bearing
    wav = wav_path(name)
    board_wav = "%s_mic_16000Hz.wav" % name
    rc, out, _ = mpremote(["fs", "ls"])
    had_wav = board_wav in out
    if not had_wav:
        log("%s: copying WAV (%d bytes) and %s" % (name, wav.stat().st_size, model_name))
        rc, _, err = mpremote(["fs", "cp", str(wav), ":" + board_wav], timeout=300)
        if rc:
            raise RuntimeError("copy of the WAV failed: " + err.strip()[-300:])
    rc, _, err = mpremote(["fs", "cp", str(MODELS / model_name), ":" + model_name], timeout=120)
    if rc:
        raise RuntimeError("copy of the model failed: " + err.strip()[-300:])
    windows, t_rec = [], time.time()
    try:
        for k in range(9):
            for attempt in (1, 2):
                try:
                    f, p, secs = run_window(name, k)
                    break
                except Exception as e:                   # noqa: BLE001 - any failure: retry once, then give up
                    log("%s window %d attempt %d FAILED: %s" % (name, k + 1, attempt, e))
                    if attempt == 2:
                        raise
                    time.sleep(5)
            windows.append({"window": k + 1, "features": f, "probability": p})
            log("%s window %d: P(fault) %.6f, %.0f s" % (name, k + 1, p, secs))
    finally:
        if not had_wav:
            mpremote(["fs", "rm", ":" + board_wav])
    score = sum(w["probability"] for w in windows) / 9
    result = {"recording": name, "model": "models/" + model_name, "windows": windows,
              "score": score, "decision": 1 if score >= 0.5 else 0}
    path = OUT / (name + ".json")
    path.write_text(json.dumps(result))
    log("%s: written %s, score %.6f, decision %d, %.0f s" % (name, path.name, score, result["decision"],
                                                              time.time() - t_rec))
    venv = ROOT / ".venv" / "Scripts" / "python.exe"      # the checker needs numpy and scipy, which the repo's venv has
    py = str(venv) if venv.exists() else sys.executable
    p = subprocess.run([py, str(ROOT / "scripts" / "check_board.py"), str(path)], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    log("CHECK " + p.stdout.strip().replace("\n", "\n      ") + (p.stderr.strip()[-300:] if p.returncode and p.stderr else ""))


def keep_awake():
    try:                                            # Windows: no sleep while this script runs; undone on exit
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    except Exception:                               # noqa: BLE001
        print("could not switch off sleep; keep the PC awake yourself")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="recordings to run (default: all without a result file)")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many recordings")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    keep_awake()
    todo = [n for n in (a.names or all_recordings()) if not (OUT / (n + ".json")).exists()]
    log("to do: %d recordings%s" % (len(todo), "" if not a.limit else " (limit %d)" % a.limit))
    done = 0
    for name in todo:
        if (OUT / "STOP").exists():
            log("STOP file found, stopping")
            break
        if a.limit and done >= a.limit:
            break
        try:
            do_recording(name)
            done += 1
        except Exception as e:                       # noqa: BLE001
            log("%s: NOT WRITTEN: %s" % (name, e))
    TMP.unlink(missing_ok=True)
    left = [n for n in all_recordings() if not (OUT / (n + ".json")).exists()]
    log("finished this run: %d recordings written, %d without a result file" % (done, len(left)))


if __name__ == "__main__":
    main()
