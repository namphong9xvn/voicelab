import os, sys, re, csv, wave, queue, threading, subprocess, tempfile, traceback
if sys.stdout is None: sys.stdout = open(os.devnull, "w")
if sys.stderr is None: sys.stderr = open(os.devnull, "w")
import numpy as np, imageio_ffmpeg

SR, MAX_SPEED = 48000, 1.3
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BASE = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")

def ffmpeg(*args):
    p = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", *args], capture_output=True, creationflags=NOWIN)
    if p.returncode: raise RuntimeError(p.stderr.decode("utf-8", "ignore")[-500:])
    return p.stdout

def decode(path, speed=1.0):
    raw = ffmpeg("-i", path, "-af", f"atempo={speed:.3f}", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-")
    x = np.frombuffer(raw, np.float32)
    loud = np.flatnonzero(np.abs(x) > 0.01)
    return x[loud[0]:loud[-1]+1] if len(loud) else x[:0]

def speak(tts, text, voice, path):
    tts.save(tts.infer(text, voice=voice), path)

def read_srt(path, lab):
    cues = []
    for block in re.split(r"\n\s*\n", open(path, encoding="utf-8-sig").read().replace("\r", "")):
        m = TIME.search(block)
        if not m: continue
        g = [int(x) for x in m.groups()]
        body = re.sub(r"<[^>]+>", "", block[m.end():]).strip()
        tag = re.match(r"([AB]):\s*", body)
        if tag:
            if tag[1] != lab: raise ValueError(f"Chọn nhầm ô: {os.path.basename(path)} có câu nhãn {tag[1]}.")
            body = body[tag.end():]
        sec = lambda a: a[0]*3600 + a[1]*60 + a[2] + a[3]/1000
        cues.append((sec(g[:4]), sec(g[4:]), lab, " ".join(body.split())))
    return cues

def write_wav(path, x):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1)*32767).astype(np.int16).tobytes())

GAP, EARLY, STEP = 0.12, 0.3, 0.07   # nghi giua cau, doc som toi da, chenh toc do giua 2 cau ke nhau

def syllables(t): return len(re.findall(r"\w+", t))

import json, hashlib, urllib.request
LABS = "ABCD"
NAMES = {"A": "Nam", "B": "Nữ", "C": "C", "D": "D"}
COLORS = {"A": "#008080", "B": "#FF2D55", "C": "#7E57C2", "D": "#A67C00"}

def level(x):   # can am luong giua cac cau va cac giong
    loud = x[np.abs(x) > 0.01]
    if not len(loud): return x
    return x * min(0.1/float(np.sqrt(np.mean(loud**2))), 0.97/float(np.abs(x).max()))

def spoken(text, table):
    for a, b in table:
        text = re.sub(rf"(?<!\w){re.escape(a)}(?!\w)", lambda m: b, text, flags=re.I)
    return text

def ollama(path, body=None):
    req = urllib.request.Request("http://127.0.0.1:11434" + path, body and json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r: return json.load(r)

def shorten(items):
    names = [m["name"] for m in ollama("/api/tags")["models"]]
    model = next((n for n in names if "qwen" in n), names[0])
    ask = 'Rút gọn lời thoại tiếng Việt, giữ ý, xưng hô và văn nói. "max" là số âm tiết tối đa. Chỉ trả JSON: giữ khóa, giá trị là câu mới.'
    r = ollama("/api/chat", {"model": model, "stream": False, "think": False, "format": "json",
               "messages": [{"role": "system", "content": ask}, {"role": "user", "content": json.dumps(items, ensure_ascii=False)}]})
    return json.loads(r["message"]["content"])

def window(items, t, sec):   # tron rieng doan can nghe
    out = np.zeros(max(1, int(sec*SR)), np.float32)
    for a, _, x, _ in items:
        if x is None: continue
        s = int(round((a-t)*SR))
        lo, hi = max(0, s), min(len(out), s+len(x))
        if hi > lo: out[lo:hi] += x[lo-s:hi-s]
    return out

def place(lines, keys, clips, cache, rate, speed=1.0):
    n, raws = len(lines), [clips.get(k) for k in keys]
    for r in raws:
        if r and (r, 1.0) not in cache: cache[r, 1.0] = level(decode(r))
    durs = [len(cache[r, 1.0])/SR if r else syllables(l["text"])/rate for l, r in zip(lines, raws)]
    nxt = [lines[i+1]["start"] if i+1 < n else l["end"]+3 for i, l in enumerate(lines)]
    room = [max(0.3, b - l["start"] - GAP) for l, b in zip(lines, nxt)]
    rates = {}   # bu nhip giua cac giong bang mot he so co dinh cho moi giong
    for v in {k[0] for k in keys}:
        got = [(syllables(l["text"]), d) for l, k, r, d in zip(lines, keys, raws, durs) if k[0] == v and r and syllables(l["text"]) >= 5]
        if len(got) >= 8: rates[v] = sum(a for a, _ in got)/sum(b for _, b in got)
    target = sum(rates.values())/len(rates) if rates else 0
    fac = {v: min(1.1, max(0.9, target/r)) for v, r in rates.items()}
    items, speeds, free = [], [], 0.0
    for i, (l, r) in enumerate(zip(lines, raws)):
        s, x = round(speed*fac.get(keys[i][0], 1.0), 2), None
        d = durs[i]/s if r else max(0.3, l["end"]-l["start"])
        if r:
            if (r, s) not in cache: cache[r, s] = level(decode(r, s))
            x = cache[r, s]; d = len(x)/SR
        at = l["start"]
        if not l["pin"] and d > room[i]: at -= min(EARLY, d-room[i])
        at = max(at, free, 0.0)   # khong bao gio de len cau truoc
        free = at + d + GAP
        items.append((at, d, x if x is None or l.get("vol", 1.0) == 1 else x*l["vol"], max(0, at+d-nxt[i]))); speeds.append(s)
    risk = [d/v/(r+EARLY) for d, v, r in zip(durs, speeds, room)]
    return items, speeds, durs, risk

def mix(items):
    track = np.zeros(max([int(a*SR)+len(x) for a, d, x, _ in items if x is not None], default=1), np.float32)
    for a, d, x, _ in items:
        if x is not None: track[int(a*SR):int(a*SR)+len(x)] += x
    return track

def stamp(t):
    ms = round(t*1000)
    return f"{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}"

def srt_text(lines, labeled=False):
    return "".join(f"{n}\n{stamp(l['start'])} --> {stamp(l['end'])}\n{l['lab'] + ': ' if labeled else ''}{l['text']}\n\n"
                   for n, l in enumerate(lines, 1))

def line_name(n, lab, at):
    return f"{n:04}_{ {'A': 'nam', 'B': 'nu'}.get(lab, lab)}_{stamp(at).replace(':', '-').replace(',', '.')}.wav"

def main():
    import time, shutil, cv2, tkinter as tk
    from tkinter import filedialog, messagebox
    from PIL import Image, ImageTk
    import customtkinter as ctk, ui, winsound
    from vieneu import Vieneu
    ctk.set_appearance_mode("dark")
    root = ctk.CTk(fg_color=ui.BG); ui.init_fonts(root)
    root.title("VoiceLab [fb.com/tomolab.official]"); root.geometry("1150x820")
    root.columnconfigure(0, weight=1); root.rowconfigure(1, weight=1)
    icon = os.path.join(getattr(sys, "_MEIPASS", BASE), "logo.ico")
    if os.path.isfile(icon): root.iconbitmap(icon)
    q, tmp, clips, cache, peaks = queue.Queue(), tempfile.mkdtemp(), {}, {}, {}
    S = {"lines": [], "items": [], "sel": 0, "job": None, "cap": None, "tts": None, "voices": {}, "busy": False, "undo": [], "drag": None, "rate": 4.2, "width": 1, "multi": set(), "dir": None, "base": None, "saved": {}, "dict": [], "speed": 1.0, "pos": 0.0}
    paths = {k: tk.StringVar() for k in "ABV"}
    menus, PPS, TOP, H = {}, 70, 18, 58

    top = ui.card(root); top.grid(row=0, column=0, sticky="ew", padx=12, pady=6); top.columnconfigure(1, weight=1)
    def choose(k):
        p = filedialog.askopenfilename()
        if not p: return
        stop(); paths[k].set(p)
        if k == "V": S["cap"] = cv2.VideoCapture(p); return
        try: load_project()
        except Exception as e:
            paths[k].set(""); return say(f"LỖI: {e}")
        S["undo"].clear(); select(0); warn()
    for r, (k, name) in enumerate((("A", "Sub NAM"), ("B", "Sub NỮ"), ("V", "Video (không bắt buộc)"))):
        ctk.CTkLabel(top, text=name, font=ui.font()).grid(row=r, column=0, padx=10, pady=2, sticky="w")
        ctk.CTkEntry(top, textvariable=paths[k], font=ui.font()).grid(row=r, column=1, sticky="ew")
        ui.button(top, "Chọn…", lambda k=k: choose(k), width=70).grid(row=r, column=2, padx=8)
        if k != "V":
            menus[k] = ctk.CTkOptionMenu(top, values=["Đang tải giọng…"], width=200, font=ui.font(), command=lambda v: (save_project(), draw()))
            menus[k].grid(row=r, column=3, padx=8)
            ui.button(top, "Nghe thử", lambda k=k: sample(k), width=80).grid(row=r, column=4, padx=(0, 8))
    extra = ctk.CTkFrame(top, fg_color="transparent"); extra.grid(row=3, column=0, columnspan=5, sticky="w", padx=10, pady=4)
    more = tk.BooleanVar(value=False)
    ctk.CTkSwitch(extra, text="Thêm giọng C, D", variable=more, font=ui.font(), command=lambda: draw()).pack(side="left")
    ctk.CTkLabel(extra, text="VoiceLab", font=ui.font(20, "bold"), text_color="#00A3A3").pack(side="right", padx=(30, 0))
    for k in "CD":
        ctk.CTkLabel(extra, text=f"Giọng {k}", font=ui.font()).pack(side="left", padx=(14, 4))
        menus[k] = ctk.CTkOptionMenu(extra, values=["Đang tải giọng…"], width=180, font=ui.font(), command=lambda v: (save_project(), draw()))
        menus[k].pack(side="left")
        ui.button(extra, "Nghe thử", lambda k=k: sample(k), width=80).pack(side="left", padx=4)

    holder = tk.Frame(root, bg="black"); holder.grid(row=1, column=0, sticky="nsew", padx=12)
    screen = tk.Label(holder, bg="black", fg="gray", text="Xem trước video")
    screen.place(relwidth=1, relheight=1)   # hinh video khong lam xe dich bo cuc
    canvas = tk.Canvas(root, height=TOP+2*H+4, bg="#1C1C1E", highlightthickness=0)
    canvas.grid(row=2, column=0, sticky="ew", padx=12, pady=(6, 0))
    scroll = ctk.CTkScrollbar(root, orientation="horizontal", command=canvas.xview)
    scroll.grid(row=3, column=0, sticky="ew", padx=12); canvas.config(xscrollcommand=scroll.set)
    canvas.bind("<MouseWheel>", lambda e: canvas.xview_scroll(-e.delta//40, "units"))

    row = ctk.CTkFrame(root, fg_color="transparent"); row.grid(row=4, column=0, sticky="ew", padx=12, pady=6); row.columnconfigure(0, weight=1)
    edit = ctk.CTkEntry(row, font=ui.font(17), height=38); edit.grid(row=0, column=0, sticky="ew")
    ctk.CTkLabel(row, text="Tốc độ chung", font=ui.font()).grid(row=0, column=1, padx=8)
    gspd = ctk.CTkOptionMenu(row, width=100, font=ui.font(), values=["0.9x", "1.0x", "1.05x", "1.1x", "1.15x", "1.2x", "1.3x"],
                             command=lambda v: set_speed(float(v[:-1])))
    gspd.grid(row=0, column=2); gspd.set("1.0x")
    vol = ctk.CTkOptionMenu(row, width=90, font=ui.font(), values=["50%", "75%", "100%", "125%", "150%"], command=lambda v: apply(vol=int(v[:-1])/100))
    vol.grid(row=0, column=3, padx=(8, 0))
    tms = ctk.CTkEntry(row, width=235, font=ui.font()); tms.grid(row=0, column=4, padx=(8, 0))
    def set_time(e=None):
        m = TIME.search(tms.get())
        if not m or not S["lines"]: return say("Mốc thời gian dạng 00:00:01,000 --> 00:00:02,500")
        g = [int(v) for v in m.groups()]
        a, b = (h*3600 + mi*60 + sc + ms/1000 for h, mi, sc, ms in (g[:4], g[4:]))
        l = S["lines"][S["sel"]]
        if b > a: change(lambda: l.update(start=a, end=b, pin=True), l)
    tms.bind("<Return>", set_time)
    bars = [ctk.CTkFrame(root, fg_color="transparent") for _ in range(2)]
    for r, b in enumerate(bars): b.grid(row=5+r, column=0, sticky="w", padx=12, pady=2)
    info = ctk.CTkLabel(root, text="Đang nạp giọng…", font=ui.font(), wraplength=1100, justify="left", height=40); info.grid(row=7, column=0, sticky="w", padx=14)
    def say(m): info.configure(text=m)

    def key(l): return (S["voices"].get(menus[l["lab"]].get()), spoken(l["text"], S["dict"]))
    def cpath(k): return os.path.join(S["dir"] or tmp, hashlib.md5(f"{k[0]}|{k[1]}".encode()).hexdigest() + ".wav")
    def compute():
        keys = [key(l) for l in S["lines"]]
        for k in keys:   # giong da tao tu lan truoc
            if k not in clips and k[0] is not None and os.path.isfile(cpath(k)): clips[k] = cpath(k)
        return place(S["lines"], keys, clips, cache, S["rate"], S["speed"])
    def lanes(): return 4 if more.get() or any(l["lab"] in "CD" for l in S["lines"]) else 2
    def lane_at(y): return LABS[max(0, min(lanes()-1, int((y-TOP)//H)))]

    def load_dict():
        p = os.path.join(BASE, "tu_dien.txt")
        if not os.path.isfile(p):
            with open(p, "w", encoding="utf-8-sig") as f: f.write("# moi dong: tu=cach doc\n")
        with open(p, encoding="utf-8-sig") as f:
            S["dict"] = sorted([l.strip().split("=", 1) for l in f if "=" in l and l[0] not in "#="], key=lambda a: -len(a[0]))
        return p

    def load_project():
        labs = [j for j in "AB" if paths[j].get()]
        files = [paths[j].get() for j in labs]
        lines = [{"start": c[0], "end": c[1], "lab": c[2], "text": c[3], "speed": None, "pin": False}
                 for j in labs for c in read_srt(paths[j].get(), j)]
        S["base"] = re.sub(r"_(nam|nu)$", "", os.path.splitext(files[0])[0])
        S["dir"] = S["base"] + "_subvoice"; os.makedirs(S["dir"], exist_ok=True)
        pj, S["saved"] = S["base"] + ".subvoice.json", {}
        if os.path.isfile(pj):
            with open(pj, encoding="utf-8") as f: data = json.load(f)
            if set(labs) <= set(data["labs"]) and os.path.getmtime(pj) >= max(map(os.path.getmtime, files)) - 1: lines = data["lines"]
            S["saved"] = data["voices"]; restore()
            S["speed"] = data.get("speed", 1.0); gspd.set(f"{S['speed']}x")
        load_dict(); S["lines"] = sorted(lines, key=lambda l: l["start"])

    def restore():
        for k, name in S["saved"].items():
            if name in S["voices"]: menus[k].set(name)

    def sample(k):
        if S["busy"] or not S["tts"]: return
        voice = S["voices"][menus[k].get()]; S["busy"] = True
        def work():
            try:
                p = os.path.join(tmp, "thu.wav"); speak(S["tts"], "Xin chào, đây là giọng đọc thử.", voice, p)
                winsound.PlaySound(p, winsound.SND_FILENAME | winsound.SND_ASYNC)
            except Exception as e: q.put(("say", f"LỖI: {e}"))
            finally: S["busy"] = False
        threading.Thread(target=work, daemon=True).start()

    def draw():
        S["items"], S["speeds"], S["durs"], S["risk"] = compute()
        left = canvas.canvasx(0)
        canvas.delete("all")
        end = max([a+d for a, d, *_ in S["items"]], default=0)
        for t in range(0, int(end)+5, 5):
            canvas.create_text(t*PPS+2, 8, anchor="w", fill="gray", text=f"{t//60:02}:{t%60:02}")
        S["rects"] = []
        for i, ((at, d, x, late), l) in enumerate(zip(S["items"], S["lines"])):
            x0, w, y = at*PPS, max(d*PPS, 24), TOP + LABS.index(l["lab"])*H
            r, tag = S["risk"][i], f"c{i}"
            base = "#FF453A" if late > 0.1 or (x is None and r > 1) else "#FF9F0A" if x is None and r > 0.92 else ""
            rect = canvas.create_rectangle(x0, y+2, x0+w, y+H-4, fill="#555" if x is None else COLORS[l["lab"]], outline=base, width=3, tags=tag)
            S["rects"].append((rect, base, x0, x0+w, y))
            if x is not None and len(x):
                k = (id(x), max(2, int(w/3)))
                if k not in peaks: peaks[k] = (x, [min(1.0, float(np.abs(p).max())) if len(p) else 0 for p in np.array_split(x, k[1])])
                p = peaks[k][1]
                xs, mid = np.linspace(x0, x0+w, len(p)), y+37
                canvas.create_polygon([(a, mid-v*14) for a, v in zip(xs, p)] + [(a, mid+v*14) for a, v in zip(xs[::-1], p[::-1])], fill="#E5E5EA", tags=tag)
            canvas.create_text(x0+8, y+12, anchor="w", fill="white", text=f"{i+1}. {l['text']}"[:max(3, int(w/8))], tags=tag)
        S["width"] = end*PPS + 1500
        canvas.config(scrollregion=(0, 0, S["width"], TOP+lanes()*H), height=TOP+lanes()*H+4)
        canvas.xview_moveto(left/S["width"])   # giu nguyen vi tri dang xem
        highlight(); cursor()

    def highlight():   # chi doi vien, khong ve lai nen khong bi giat
        canvas.delete("handle")
        for i, (l, (rect, base, x0, x1, y)) in enumerate(zip(S["lines"], S["rects"])):
            on = i == S["sel"] or id(l) in S["multi"]
            canvas.itemconfig(rect, outline="#FFD60A" if on else base)
            if i == S["sel"]:
                for hx in (x0, x1-5): canvas.create_rectangle(hx, y+14, hx+5, y+H-16, fill="#FFD60A", outline="", tags=("handle", f"c{i}"))

    def reveal(x):   # chi cuon khi khoi nam ngoai man hinh
        left, w = canvas.canvasx(0), canvas.winfo_width()
        if x < left or x > left + w*0.9: canvas.xview_moveto(max(0, x - w*0.15)/S["width"])

    def warn():
        bad = [str(i+1) for i, (r, it) in enumerate(zip(S["risk"], S["items"])) if (it[2] is None and r > 1) or it[3] > 0.1]
        table = " · ".join(f"{v}x: {sum(r*S['speed']/v > 1 for r in S['risk'])}" for v in (1.0, 1.1, 1.2, 1.3))
        say((f"{len(bad)} câu tràn: số {', '.join(bad[:25])}" if bad else "Không có câu nào tràn.") + f"\nƯớc tính số câu tràn theo tốc độ chung: {table}")

    def select(i, redraw=True, keep=False):
        if not S["lines"]: draw(); return
        stop(); S["sel"] = i = max(0, min(i, len(S["lines"])-1))
        if not keep: S["multi"] = set()
        draw() if redraw else highlight()
        S["pos"] = S["items"][i][0]; cursor()
        l = S["lines"][i]
        for box, value in ((edit, l["text"]), (tms, f"{stamp(l['start'])} --> {stamp(l['end'])}")):
            box.delete(0, "end"); box.insert(0, value)
        vol.set(f"{round(l.get('vol', 1)*100)}%")
        if redraw: reveal(S["items"][i][0]*PPS)
        late, n, r = S["items"][i][3], syllables(l["text"]), S["risk"][i]
        say(f"Câu {i+1}/{len(S['lines'])} · tốc độ {S['speeds'][i]:.2f}x" + (f" · tràn {late:.1f}s" if late > 0.1 else "") + (f" · {n} âm tiết, nên còn {int(n/r)}" if r > 1 else ""))

    def file_for(lab):
        if lab in "AB": return paths[lab].get() or f"{S['base']}_{'nam' if lab == 'A' else 'nu'}.srt"
        return f"{S['base']}_{lab}.srt"

    def save_project():
        if not S["base"]: return
        pj = S["base"] + ".subvoice.json"
        with open(pj + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"speed": S["speed"], "lines": S["lines"], "labs": [k for k in "AB" if paths[k].get()],
                       "voices": {k: m.get() for k, m in menus.items()}}, f, ensure_ascii=False)
        os.replace(pj + ".tmp", pj)

    def save_all():
        for lab in LABS:
            rows, p = [l for l in S["lines"] if l["lab"] == lab], file_for(lab)
            if not rows and not (paths[lab].get() if lab in "AB" else os.path.isfile(p)): continue
            if os.path.isfile(p) and not os.path.isfile(p+".bak"): shutil.copy(p, p+".bak")
            with open(p, "w", encoding="utf-8-sig") as f: f.write(srt_text(rows))
        save_project()

    def change(fn, focus):
        S["undo"] = S["undo"][-49:] + [[dict(l) for l in S["lines"]]]
        fn(); S["lines"].sort(key=lambda l: l["start"]); save_all()
        m = S["multi"]
        S["multi"] = m
        select(next((i for i, l in enumerate(S["lines"]) if l is focus), S["sel"]), keep=True)

    def undo(e=None):
        if S["undo"]: S["lines"] = S["undo"].pop(); save_all(); select(S["sel"])

    def commit():
        if not S["lines"]: return
        l, new = S["lines"][S["sel"]], " ".join(edit.get().split())
        if new and new != l["text"]: change(lambda: l.update(text=new), l)

    def targets():
        return [l for l in S["lines"] if id(l) in S["multi"]] or S["lines"][S["sel"]:S["sel"]+1]

    def apply(**kw):
        t = targets()
        if t: change(lambda: [l.update(kw) for l in t], S["lines"][S["sel"]])

    def set_speed(v):
        S["speed"] = v; draw(); save_project(); warn()

    def remove():
        t = targets()
        change(lambda: S["lines"].__setitem__(slice(None), [x for x in S["lines"] if all(x is not y for y in t)]), None)

    def hit(e):
        x = canvas.canvasx(e.x)
        for i, (_, _, x0, x1, y) in enumerate(S.get("rects", [])):
            if x0 <= x <= x1 and y <= e.y <= y+H: return i, x
        return None, x

    def zone(i, x):
        _, _, x0, x1, _ = S["rects"][i]
        edge = min(10, (x1-x0)/3)
        return "left" if x < x0+edge else "right" if x > x1-edge else "move"

    def hover(e):
        i, x = hit(e)
        canvas.config(cursor="" if i is None else "fleur" if zone(i, x) == "move" else "sb_h_double_arrow")

    def press(e):
        canvas.focus_set(); commit(); i, x = hit(e); S["drag"] = None
        if i is None: return seek(x/PPS)
        if e.state & 5:   # Ctrl: chon them/bo, Shift: chon mot day
            S["multi"].add(id(S["lines"][S["sel"]]))
            if e.state & 1: S["multi"] |= {id(l) for l in S["lines"][min(i, S["sel"]):max(i, S["sel"])+1]}
            else: S["multi"] ^= {id(S["lines"][i])}
            highlight(); return say(f"Đã chọn {len(S['multi'])} câu")
        select(i, redraw=False)
        S["drag"] = {"i": i, "x0": x, "y0": e.y, "last": (x, e.y), "mode": zone(i, x)}

    def span(g, x):   # moc thoi gian moi khi keo mep
        i = g["i"]; at, d = S["items"][i][:2]
        if g["mode"] == "right": return at, max(at+0.3, x/PPS)
        low = max((a+b+GAP for a, b, *_ in S["items"][:i]), default=0)
        return min(max(x/PPS, low), at+d-0.3), at+d

    def motion(e):
        g = S["drag"]
        if not g: return
        x, tag = canvas.canvasx(e.x), f"c{g['i']}"
        if g["mode"] == "move":
            canvas.move(tag, x-g["last"][0], e.y-g["last"][1])
            at = max(0, S["items"][g["i"]][0] + (x-g["x0"])/PPS); say(f"Bắt đầu: {stamp(at)}")
        else:
            a, b = span(g, x); _, _, _, _, y = S["rects"][g["i"]]
            canvas.delete("handle")
            canvas.coords(S["rects"][g["i"]][0], a*PPS, y+2, b*PPS, y+H-4)
            say(f"{stamp(a)} --> {stamp(b)}  ({b-a:.2f}s)")
        g["last"] = (x, e.y)

    def release(e):
        g, S["drag"] = S["drag"], None
        if not g: return
        x, i = canvas.canvasx(e.x), g["i"]
        if abs(x-g["x0"]) < 4 and abs(e.y-g["y0"]) < 8: return
        l, at, had = S["lines"][i], S["items"][i][0], S["items"][i][2] is not None
        if g["mode"] != "move":
            a, b = span(g, x)
            kw = {"start": a, "end": b, "pin": True}
            return change(lambda: l.update(kw), l)
        start, lab = max(0, at + (x-g["x0"])/PPS), lane_at(e.y)
        other = lab != l["lab"]
        change(lambda: l.update(start=start, end=start+l["end"]-l["start"], lab=lab, pin=True), l)
        if other and had: generate(only=[l])

    def context(e):
        commit(); i, x = hit(e)
        if not (paths["A"].get() or paths["B"].get()): return
        lab, m = lane_at(e.y), tk.Menu(root, tearoff=0)
        def insert(t, lab):
            new = {"start": max(0, t), "end": max(0, t)+2, "lab": lab, "text": "Câu mới", "speed": None, "pin": True}
            change(lambda: S["lines"].append(new), new); edit.focus_set(); edit.select_range(0, "end")
        if i is None:
            m.add_command(label="Chèn câu mới tại đây", command=lambda: insert(x/PPS, lab))
        else:
            if id(S["lines"][i]) not in S["multi"]: select(i, redraw=False)
            l = S["lines"][i]; at, d, *_ = S["items"][i]
            for v in LABS: m.add_command(label=f"Chuyển sang giọng {NAMES[v]}", command=lambda v=v: apply(lab=v))
            m.add_command(label="Chèn câu trước", command=lambda: insert(at-2, l["lab"]))
            m.add_command(label="Chèn câu sau", command=lambda: insert(at+d+GAP, l["lab"]))
            m.add_command(label="Vị trí tự động", command=lambda: change(lambda: l.update(pin=False), l))
            m.add_command(label="Xóa câu", command=remove)
        m.tk_popup(e.x_root, e.y_root)

    for ev, fn in (("<Button-1>", press), ("<B1-Motion>", motion), ("<ButtonRelease-1>", release), ("<Button-3>", context), ("<Motion>", hover)):
        canvas.bind(ev, fn)
    root.bind("<Control-z>", undo)

    def generate(then_play=False, only=None):
        if S["busy"] or not S["tts"] or not S["lines"]: return say("Hãy đợi nạp giọng và chọn file sub.")
        load_dict(); draw()
        todo = list(dict.fromkeys(key(l) for l in (only or S["lines"]) if syllables(l["text"]) and key(l) not in clips))
        bad = [str(i+1) for i, (l, r) in enumerate(zip(S["lines"], S["risk"])) if r > 1 and key(l) in todo]
        if len(bad) > 0 and len(todo) > 1 and not messagebox.askyesno("Cảnh báo tràn thời gian",
                f"{len(bad)} câu dễ tràn: số {', '.join(bad[:30])}\n\nVẫn tạo giọng? (Chọn No để sửa trước)"): return
        S["busy"] = True; stop()
        def work():
            try:
                for n, k in enumerate(todo):
                    raw = cpath(k)
                    speak(S["tts"], k[1], k[0], raw + ".tmp.wav"); os.replace(raw + ".tmp.wav", raw)
                    cache[raw, 1.0] = level(decode(raw)); clips[k] = raw
                    q.put(("say", f"Đang tạo giọng {n+1}/{len(todo)}"))
                sec = sum(len(cache[clips[k], 1.0]) for k in todo)/SR
                if len(todo) > 5 and sec: S["rate"] = sum(syllables(k[1]) for k in todo)/sec
                q.put(("say", "Đang xếp timeline…")); compute()
                q.put(("done", then_play))
            except Exception as e: q.put(("say", f"LỖI: {e}"))
            finally: S["busy"] = False
        threading.Thread(target=work, daemon=True).start()

    def reread(e=None):
        commit(); canvas.focus_set()
        if S["lines"]: generate(then_play=True, only=[S["lines"][S["sel"]]])

    def open_dict(): os.startfile(load_dict())

    def zoom(f):
        nonlocal PPS
        t = canvas.canvasx(0)/PPS
        PPS = max(15, min(300, PPS*f)); draw()
        canvas.xview_moveto(t*PPS/S["width"])
    canvas.bind("<Control-MouseWheel>", lambda e: zoom(1.25 if e.delta > 0 else 0.8))

    def ai_short():
        commit()
        if S["busy"] or not S["lines"]: return
        draw()
        bad = [(l, int(syllables(l["text"])/r)) for l, r in zip(S["lines"], S["risk"]) if r > 1]
        if not bad: return say("Không có câu nào cần rút gọn.")
        items = {str(n): {"text": l["text"], "max": m} for n, (l, m) in enumerate(bad[:12])}
        S["busy"] = True; say("AI đang rút gọn…")
        def work():
            try:
                got = shorten(items)
                q.put(("short", [(bad[int(k)][0], v) for k, v in got.items() if k in items and isinstance(v, str) and v.strip()]))
            except Exception as e: q.put(("say", f"LỖI (cần bật Ollama và có mô hình): {e}"))
            finally: S["busy"] = False
        threading.Thread(target=work, daemon=True).start()
    edit.bind("<Return>", reread)

    def stop():
        if S["job"]: root.after_cancel(S["job"]); S["job"] = None
        winsound.PlaySound(None, 0)

    def cursor():
        canvas.delete("head"); x = S["pos"]*PPS
        canvas.create_line(x, 0, x, TOP+4*H, fill="#FFFFFF", width=2, tags="head")
        canvas.create_polygon(x-7, 0, x+7, 0, x, 11, fill="#FF453A", tags="head")

    def show_frame():
        ok, frame = S["cap"].retrieve()
        if ok:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img.thumbnail((max(320, screen.winfo_width()-4), max(160, screen.winfo_height()-4)))
            screen.photo = ImageTk.PhotoImage(img); screen.config(image=screen.photo)

    def seek(t):
        stop(); S["pos"] = max(0, t); cursor()
        if S["cap"]: S["cap"].set(cv2.CAP_PROP_POS_MSEC, S["pos"]*1000); S["cap"].grab(); show_frame()

    def play(original=False, one=False):
        stop()
        if not S["lines"]: return
        l, item, wav = S["lines"][S["sel"]], S["items"][S["sel"]], os.path.join(tmp, "play.wav")
        later = False
        if original:
            if not paths["V"].get(): return say("Chưa chọn video.")
            t, dur = l["start"], l["end"]-l["start"]+0.3
            ffmpeg("-ss", str(t), "-t", str(dur), "-i", paths["V"].get(), "-vn", wav)
        else:
            if one:
                if item[2] is None: return say("Câu này chưa tạo giọng.")
                t, part = item[0], item[2]
            else:
                end = max((a+len(x)/SR for a, _, x, _ in S["items"] if x is not None), default=0)
                if not end: return say("Chưa tạo giọng.")
                t = S["pos"] if S["pos"] < end-0.05 else 0
                part, later = window(S["items"], t, min(60, end-t)), t+60 < end
            dur = len(part)/SR; write_wav(wav, part)
        if S["cap"]: S["cap"].set(cv2.CAP_PROP_POS_MSEC, t*1000)
        winsound.PlaySound(wav, winsound.SND_FILENAME | winsound.SND_ASYNC)
        t0 = time.perf_counter()
        def tick():
            now = time.perf_counter() - t0
            S["pos"] = t + min(now, dur); cursor(); reveal(S["pos"]*PPS)
            if now >= dur:
                S["job"] = None
                if later: play()
                return
            cap = S["cap"]
            if cap and cap.grab():
                while cap.get(cv2.CAP_PROP_POS_MSEC) < S["pos"]*1000 and cap.grab(): pass
                show_frame()
            S["job"] = root.after(30, tick)
        tick()

    def toggle(): stop() if S["job"] else play()

    def space(e):
        if e.widget.winfo_class() not in ("Entry", "Text"):   # dang go chu thi phim cach van la dau cach
            toggle(); return "break"
    root.bind("<space>", space)

    def ready():
        commit()
        if S["busy"] or not S["lines"]: return False
        draw()
        miss = sum(it[2] is None and syllables(l["text"]) > 0 for l, it in zip(S["lines"], S["items"]))
        if miss: say(f"Còn {miss} câu chưa tạo giọng, hãy bấm Tạo giọng.")
        return not miss

    def export():
        if not ready(): return
        base = re.sub(r"_(nam|nu)$", "", os.path.splitext(os.path.basename(paths["A"].get() or paths["B"].get()))[0])
        out = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV", "*.wav")], initialfile=base+"_longtieng.wav")
        if out: write_wav(out, mix(S["items"])); say(f"Đã xuất: {out}")

    def save_one():
        if not S["lines"]: return
        i = S["sel"]; at, _, x, _ = S["items"][i]
        if x is None: return say("Câu này chưa tạo giọng.")
        out = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV", "*.wav")], initialfile=line_name(i+1, S["lines"][i]["lab"], at))
        if out: write_wav(out, x); say(f"Đã lưu: {out}")

    def save_each():
        if not ready(): return
        folder = filedialog.askdirectory()
        if not folder: return
        out = os.path.join(folder, "tung_cau_" + time.strftime("%Y%m%d_%H%M%S")); os.makedirs(out, exist_ok=True)
        for n, (l, (at, _, x, _)) in enumerate(zip(S["lines"], S["items"]), 1):
            if x is not None: write_wav(os.path.join(out, line_name(n, l["lab"], at)), x)
        say(f"Đã lưu từng câu vào {out}")

    def overwrite():
        commit()
        if not S["lines"]: return
        loaded = [paths[k].get() for k in "AB" if paths[k].get()]
        base = re.sub(r"_(nam|nu)$", "", os.path.splitext(loaded[0])[0])
        guess = next((p for p in (base+"_AB.srt", base+".srt") if os.path.isfile(p)), "")
        p = filedialog.askopenfilename(title="Chọn file SRT gốc cần ghi đè", filetypes=[("SRT", "*.srt")],
                                       initialdir=os.path.dirname(loaded[0]), initialfile=os.path.basename(guess))
        if not p: return
        if os.path.abspath(p) in map(os.path.abspath, loaded): return say("Đây là file sub tách, đã được tự lưu. Hãy chọn file gốc.")
        with open(p, encoding="utf-8-sig", errors="replace") as f: old = f.read()
        msg = f"Ghi đè {os.path.basename(p)}?\n\nFile đang có {len(TIME.findall(old))} câu, bản mới có {len(S['lines'])} câu."
        if len({l["lab"] for l in S["lines"]}) < 2: msg += "\n\nCHÚ Ý: chỉ có một giọng, câu của giọng kia (nếu có) sẽ mất."
        if not messagebox.askyesno("Ghi đè file gốc", msg + "\nBản cũ được giữ thành file .bak."): return
        try:
            shutil.copy(p, f"{p}.{time.strftime('%Y%m%d_%H%M%S')}.bak")
            with open(p, "w", encoding="utf-8-sig") as f: f.write(srt_text(S["lines"], bool(re.search(r"(?m)^[AB]:", old))))
            say(f"Đã ghi đè: {p}")
        except OSError as e: say(f"LỖI: không ghi được file ({e})")

    for b, specs in zip(bars, (
            (("Tạo giọng", generate, True), ("Nghe thử câu này", reread, False), ("Rút gọn (AI)", ai_short, False), ("Cảnh báo tràn", lambda: (commit(), draw(), warn()), False), ("Phát / Dừng (Space)", toggle, False),
             ("Nghe tiếng gốc", lambda: play(True), False), ("Hoàn tác", undo, False)),
            (("Xuất 1 file chung", export, True), ("Tải câu này", save_one, False), ("Tải rời tất cả câu", save_each, False), ("Ghi đè sub gốc", overwrite, False), ("Từ điển phát âm", open_dict, False), ("Thu nhỏ", lambda: zoom(0.7), False), ("Phóng to", lambda: zoom(1.4), False)))):
        for text, cmd, primary in specs:
            ui.button(b, text, cmd, primary=primary, width=115).pack(side="left", padx=3)

    def load():
        try:
            tts = Vieneu(); q.put(("voices", (tts, dict(tts.list_preset_voices()))))
        except Exception as e: q.put(("say", f"LỖI: {e}"))

    def poll():
        while not q.empty():
            kind, v = q.get()
            if kind == "say": say(v)
            elif kind == "short":
                text = "\n\n".join(f"{l['text']}\n→ {new}" for l, new in v)
                if v and messagebox.askyesno("Nhận câu rút gọn?", text): change(lambda: [l.update(text=new) for l, new in v], v[0][0])
                else: say("Giữ nguyên lời cũ.")
            elif kind == "voices":
                S["tts"], S["voices"] = v
                for i, m in enumerate(menus.values()):
                    names = list(S["voices"]); m.configure(values=names); m.set(names[min(i, len(names)-1)])
                restore(); draw(); say("Đã nạp giọng.")
            else:
                select(S["sel"])
                if v: play(one=True)
                else: warn()
        root.after(100, poll)

    threading.Thread(target=load, daemon=True).start(); poll(); root.mainloop()

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        try:
            import cv2, PIL.ImageTk, customtkinter, ui
            from vieneu import Vieneu
            t = Vieneu()
            p = os.path.join(tempfile.gettempdir(), "self.wav")
            speak(t, "Xin chào.", t.list_preset_voices()[0][1], p)
            assert len(decode(p))
        except Exception:
            open(os.path.join(BASE, "selftest.log"), "w", encoding="utf-8").write(traceback.format_exc())
            sys.exit(1)
    else:
        main()
