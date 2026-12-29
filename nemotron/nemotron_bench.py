"""Pomiar: czy polski Nemotron (NeMo-Speech.cpp) i Vosk nadążają na zwykłym procesorze.
python nemotron_bench.py solo|duo|vosk --worker DIR --lib L --model M --vosk V --wav W --secs N --tag T"""
import argparse, json, multiprocessing as mp, os, sys, time, wave
import numpy as np

def load(path, start, secs):
    w = wave.open(path); assert w.getframerate() == 16000 and w.getnchannels() == 1
    w.setpos(start * 16000)
    return np.frombuffer(w.readframes(secs * 16000), dtype=np.int16)

class Feed:
    """Podaje dźwięk i liczy opóźnienie: koniec liczenia kawałka minus chwila, w której mógł przyjść z mikrofonu."""
    def __init__(self, a, t0):
        self.a, self.t0, self.i, self.busy, self.lag, self.due, self.start = a, t0, 0, [], [], None, None
        self.free = 0.0
    def done(self):
        if self.start is None: return
        now = time.perf_counter(); d = now - self.start; self.busy.append(d)
        if self.t0 is not None: self.lag.append(now - self.due)
        else: self.free = max(self.free, self.due) + d; self.lag.append(self.free - self.due)
        self.start = None
    def read(self, n):
        self.done(); b = self.a[self.i:self.i + n]; self.i += len(b)
        self.due = self.i / 16000 + (self.t0 or 0)
        if self.t0 is not None:
            while (r := self.due - time.perf_counter()) > 0: time.sleep(min(r, .005))
        self.start = time.perf_counter(); return b
    def stats(self):
        q = lambda x, p: round(float(np.percentile(x, p)), 3)
        return dict(audio=round(len(self.a) / 16000), rtf=round(sum(self.busy) / (len(self.a) / 16000), 3),
                    lag_p50=q(self.lag, 50), lag_p95=q(self.lag, 95), lag_max=q(self.lag, 100))

def mem():
    try:
        import psutil; m = psutil.Process().memory_info(); return round(getattr(m, "peak_wset", m.rss) / 1e9, 2)
    except ImportError: return None

def nemo(o, ready, go, out):
    sys.path.insert(0, o.worker); import local_stream_worker as W
    t = time.time(); e = W.NemoCppStream(o.model, lib=o.lib, gpu=o.gpu); ls = round(time.time() - t, 1)
    e.run(W._array_reader(np.zeros(32000, dtype=np.float32)), lambda *x: None)
    f = Feed(load(o.wav, o.start, o.secs), None); words = []
    ready.set(); go.wait()
    if o.live: f.t0 = time.perf_counter()
    e.run(lambda n: f.read(n).astype(np.float32) / 32768, lambda k, ws, *x: words.extend(ws) if k == "f" else None)
    f.done(); out.put(dict(engine="nemotron", load_s=ls, mem_gb=mem(), words=len(words), text=" ".join(words), **f.stats()))

def vosk(o, ready, go, out):
    import vosk as V
    V.SetLogLevel(-1); r = V.KaldiRecognizer(V.Model(o.vosk), 16000); words = []
    f = Feed(load(o.wav, o.start, o.secs), None); ready.set(); go.wait()
    if o.live: f.t0 = time.perf_counter()
    while len(b := f.read(1600)):
        if r.AcceptWaveform(b.tobytes()): words += json.loads(r.Result())["text"].split()
        else: r.PartialResult()
    f.start = None; words += json.loads(r.FinalResult())["text"].split()
    out.put(dict(engine="vosk", mem_gb=mem(), words=len(words), text=" ".join(words), **f.stats()))

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("mode")
    for k in ("worker", "lib", "model", "vosk", "wav", "tag"): p.add_argument("--" + k)
    p.add_argument("--start", type=int, default=60); p.add_argument("--secs", type=int, default=180)
    p.add_argument("--gpu", type=int, default=-1); p.add_argument("--live", action="store_true")
    p.add_argument("--cpus", type=int, default=0, help="ile wątków procesora wolno użyć"); p.add_argument("--out", default="out")
    o = p.parse_args()
    if o.cpus:
        import psutil; psutil.Process().cpu_affinity(list(range(o.cpus)))   # dziedziczą procesy potomne
    fs = dict(solo=[nemo], vosk=[vosk], duo=[nemo, vosk])[o.mode]
    go, q = mp.Event(), mp.Queue(); ps = []
    for fn in fs:
        ev = mp.Event(); pr = mp.Process(target=fn, args=(o, ev, go, q)); pr.start(); ps.append(pr)
        while not ev.wait(1):
            if not pr.is_alive(): sys.exit(f"{fn.__name__}: proces padł, kod {pr.exitcode}")
    go.set(); os.makedirs(o.out, exist_ok=True)
    for _ in ps:
        while True:
            try: r = q.get(timeout=5); break
            except Exception:
                if any(x.exitcode for x in ps): sys.exit(f"proces padł: {[x.exitcode for x in ps]}")
        json.dump(r, open(f"{o.out}/{o.tag}-{r['engine']}.json", "w", encoding="utf-8"), ensure_ascii=False)
        r.pop("text"); print("WYNIK", json.dumps(dict(tag=o.tag, **r)), flush=True)
    for x in ps: x.join()
