import os, sys, re, csv, shutil, threading, subprocess, queue
# Ban exe --windowed khong co console: chan loi khi thu vien ghi ra stdout/stderr
if sys.stdout is None: sys.stdout = open(os.devnull, "w")
if sys.stderr is None: sys.stderr = open(os.devnull, "w")
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np

MODEL_ID = "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech"
BASE = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models", "gender")
SR = 16000
TIME = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{1,3})\s*-->\s*(\d+):(\d\d):(\d\d)[,.](\d{1,3})")

def read_srt(path):
    raw = open(path, "rb").read()
    encs = ["utf-16"] if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ["utf-8-sig", "gb18030", "cp1258", "latin-1"]
    for enc in encs:
        try:
            text = raw.decode(enc); break
        except UnicodeDecodeError:
            continue
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")):
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            m = TIME.search(line)
            if m:
                g = m.groups()
                t = lambda h, mi, s, ms: int(h)*3600 + int(mi)*60 + int(s) + int(ms.ljust(3, "0"))/1000
                cues.append({"time": line.strip(), "start": t(*g[:4]), "end": t(*g[4:]), "lines": lines[i+1:]})
                break
    if not cues:
        raise ValueError("Không đọc được câu thoại nào trong file SRT.")
    return cues

def load_audio(path):
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", path, "-vn",
           "-af", "highpass=f=70,lowpass=f=7600", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    p = subprocess.run(cmd, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode or not p.stdout:
        raise RuntimeError("Không tách được âm thanh:\n" + p.stderr.decode("utf-8", "ignore")[-500:])
    return np.frombuffer(p.stdout, dtype=np.float32).copy()

class Classifier:
    def __init__(self, log):
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification as M
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if not os.path.exists(os.path.join(MODEL_DIR, "preprocessor_config.json")):
            log("Lần đầu chạy: đang tải mô hình AI (~1,3 GB, cần Internet)...")
            cache = os.path.join(BASE, "models", "cache")
            M.from_pretrained(MODEL_ID, cache_dir=cache).save_pretrained(MODEL_DIR)
            AutoFeatureExtractor.from_pretrained(MODEL_ID, cache_dir=cache).save_pretrained(MODEL_DIR)
            shutil.rmtree(cache, ignore_errors=True)
        log(f"Đang nạp mô hình ({self.device.upper()})...")
        self.fx = AutoFeatureExtractor.from_pretrained(MODEL_DIR)
        self.model = M.from_pretrained(MODEL_DIR).to(self.device).eval()
        names = {int(i): n.lower() for i, n in self.model.config.id2label.items()}
        self.male = next((i for i, n in names.items() if n in ("male", "m")), 1)

    def male_prob(self, clip):
        # chia cau dai thanh doan 5s, lay trung binh theo do dai
        parts = [clip[i:i+5*SR] for i in range(0, len(clip), 5*SR)]
        parts = [p for p in parts if len(p) >= SR//2] or [clip]
        total = 0.0
        for p in parts:
            x = self.fx(p, sampling_rate=SR, return_tensors="pt").input_values.to(self.device)
            with self.torch.inference_mode():
                prob = self.model(x).logits.softmax(-1)[0, self.male].item()
            total += prob * len(p)
        return total / sum(len(p) for p in parts)

def voiced(clip):
    # bo cac khung 30ms qua nho (khoang lang)
    n = int(SR * 0.03)
    if len(clip) < n: return clip[:0]
    f = clip[:len(clip)//n*n].reshape(-1, n)
    rms = np.sqrt((f**2).mean(axis=1))
    return f[rms > max(rms.max()*0.08, 0.002)].ravel()

def save_results(cues, rows, stem):
    out = []
    for k, (c, r) in enumerate(zip(cues, rows), 1):
        text = list(c["lines"]) or [""]
        if r[2]: text[0] = f"{r[2]}: {text[0]}"
        out.append(f"{k}\n{c['time']}\n" + "\n".join(text))
    with open(stem + "_kiemtra.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["STT", "Thời gian", "Nhãn", "Tin cậy", "Cần kiểm tra", "Nội dung"])
        w.writerows(rows)
    for lab, name in (("A", "nam"), ("B", "nu")):  # sub rieng cho tung giong
        part = [c for c, r in zip(cues, rows) if r[2] == lab]
        with open(f"{stem}_{name}.srt", "w", encoding="utf-8-sig") as f:
            f.write("".join(f"{i}\n{c['time']}\n" + "\n".join(c["lines"]) + "\n\n" for i, c in enumerate(part, 1)))
    with open(stem + "_AB.srt", "w", encoding="utf-8-sig") as f:
        f.write("\n\n".join(out) + "\n")

def process(media, srt, outdir, threshold, log, progress, clf=None):
    cues = read_srt(srt)
    log("Đang tách âm thanh...")
    audio = load_audio(media)
    clf = clf or Classifier(log)
    log(f"Đang phân tích {len(cues)} câu thoại...")
    rows, last, review = [], "A", 0
    for k, c in enumerate(cues, 1):
        clip = voiced(audio[max(0, int((c["start"]-0.05)*SR)):max(0, int((c["end"]+0.05)*SR))])
        notes = []
        if len(clip) < SR*0.2:
            label, conf = last, 0.0
            notes.append("không có tiếng rõ, lấy theo câu trước")
        else:
            if len(clip) < SR: notes.append("câu quá ngắn")
            p = clf.male_prob(np.pad(clip, (0, max(0, SR-len(clip)))))
            label, conf = ("A", p) if p >= 0.5 else ("B", 1-p)
            if conf < threshold: notes.append("độ tin cậy thấp")
        if sum(l.lstrip().startswith(("-", "–")) for l in c["lines"]) >= 2:
            notes.append("có thể có 2 người nói")
        last = label
        review += bool(notes)
        rows.append([k, c["time"], label, f"{conf:.0%}", "; ".join(notes), " / ".join(c["lines"])])
        progress(k*100/len(cues))
    stem = os.path.join(outdir, os.path.splitext(os.path.basename(srt))[0])
    old = stem + "_kiemtra.csv"
    if os.path.isfile(old):  # giu lai nhan da gan tay
        with open(old, encoding="utf-8-sig", newline="") as f:
            prev = list(csv.reader(f))[1:]
        if len(prev) == len(rows):
            for r, o in zip(rows, prev):
                if o[4] == "đã duyệt" and o[1] == r[1]: r[2], r[4] = o[2], o[4]
    save_results(cues, rows, stem)
    log(f"Xong! {len(cues)} câu, {review} câu nên kiểm tra lại.\n{stem}_AB.srt\n{stem}_kiemtra.csv")
    return clf

def main():
    import customtkinter as ctk, ui
    ctk.set_appearance_mode("system")
    root = ctk.CTk(fg_color=ui.BG)
    ui.init_fonts(root)
    root.title("GenderSub")
    root.geometry("820x640"); root.minsize(760, 580)
    root.columnconfigure(0, weight=1); root.rowconfigure(4, weight=1)
    media, srt, outdir = tk.StringVar(), tk.StringVar(), tk.StringVar()
    model, thr = tk.StringVar(value="qwen3.5:9b"), tk.IntVar(value=80)
    q, state, busy = queue.Queue(), {"clf": None}, []

    def label(master, text, size=13, weight="normal", **kw):
        return ctk.CTkLabel(master, text=text, font=ui.font(size, weight), **kw)

    head = ctk.CTkFrame(root, fg_color="transparent"); head.grid(row=0, column=0, sticky="w", padx=24, pady=(18, 8))
    label(head, "GenderSub", 26, "bold").pack(anchor="w")
    label(head, "Gắn nhãn giọng Nam (A) và Nữ (B) cho phụ đề", 13, text_color="gray").pack(anchor="w")

    def pick(var, kind):
        if kind == "dir": p = filedialog.askdirectory()
        else:
            ext = "*.srt" if kind == "srt" else "*.mp4 *.mkv *.avi *.mov *.webm *.ts *.mp3 *.wav *.m4a *.aac *.flac *.ogg"
            p = filedialog.askopenfilename(filetypes=[("Tệp hỗ trợ", ext), ("Tất cả", "*.*")])
        if p:
            var.set(p)
            if kind == "srt" and not outdir.get(): outdir.set(os.path.dirname(p))

    files = ui.card(root); files.grid(row=1, column=0, sticky="ew", padx=20, pady=6)
    files.columnconfigure(1, weight=1)
    for r, (text, var, kind) in enumerate([("Video / âm thanh", media, "media"),
            ("Phụ đề SRT", srt, "srt"), ("Thư mục lưu", outdir, "dir")]):
        label(files, text).grid(row=r, column=0, sticky="w", padx=16, pady=8)
        ctk.CTkEntry(files, textvariable=var, font=ui.font(), corner_radius=9, border_width=1).grid(row=r, column=1, sticky="ew")
        ui.button(files, "Chọn…", lambda v=var, k=kind: pick(v, k), width=80).grid(row=r, column=2, padx=14)

    def have_srt():
        if os.path.isfile(srt.get()): return True
        messagebox.showwarning("Thiếu tệp", "Hãy chọn tệp SRT trước.")

    def stem():
        return os.path.join(outdir.get(), os.path.splitext(os.path.basename(srt.get()))[0])

    def set_busy(on):
        for b in busy: b.configure(state="disabled" if on else "normal")

    def write(msg):
        box.insert("end", msg + "\n"); box.see("end")

    def run_thread(fn):
        set_busy(True); bar.set(0)
        def work():
            try: fn()
            except Exception as e: q.put(("log", f"LỖI: {e}"))
            q.put(("done", None))
        threading.Thread(target=work, daemon=True).start()

    def fix():
        if not have_srt(): return
        path, name = srt.get(), model.get()
        write("Đang sửa chữ bằng AI (cần Ollama đang chạy)…")
        def job():
            from fix_zh import fix_srt
            new, n = fix_srt(path, read_srt(path), name, lambda v: q.put(("bar", v)))
            q.put(("srt", new)); q.put(("log", f"Đã sửa {n} dòng, xem tệp _log.txt. Đang dùng {new}"))
        run_thread(job)

    def translate():
        if not have_srt(): return
        path, name = srt.get(), model.get()
        write("Đang dịch Trung → Việt bằng AI…")
        def job():
            from translate import translate_srt
            new, miss = translate_srt(path, read_srt(path), name, lambda v: q.put(("bar", v)))
            q.put(("srt", new)); q.put(("log", f"Đã dịch, còn {miss} câu chưa dịch được. Đang dùng {new}"))
        run_thread(job)

    def clean():
        if not have_srt(): return
        try:
            from clean import clean_srt
            path, before, after = clean_srt(srt.get(), read_srt(srt.get()))
        except Exception as e:
            return messagebox.showerror("Lỗi", str(e))
        srt.set(path); write(f"Đã dọn: {before} → {after} câu. Đang dùng {path}")

    def start():
        if not (os.path.isfile(media.get()) and os.path.isfile(srt.get()) and os.path.isdir(outdir.get())):
            return messagebox.showwarning("Thiếu thông tin", "Hãy chọn đủ video/âm thanh, tệp SRT và thư mục lưu.")
        args = (media.get(), srt.get(), outdir.get(), thr.get()/100)
        def job():
            state["clf"] = process(*args, lambda m: q.put(("log", m)), lambda v: q.put(("bar", v)), state["clf"])
        run_thread(job)

    def open_review():
        if not (os.path.isfile(media.get()) and os.path.isfile(srt.get()) and os.path.isdir(outdir.get())):
            return messagebox.showwarning("Thiếu thông tin", "Hãy chọn đủ video, tệp SRT và thư mục lưu.")
        try:
            from review import Review
            cues = read_srt(srt.get())
            src = srt.get().replace("_vi.srt", ".srt")  # ban goc tieng Trung de doi chieu
            orig = read_srt(src) if src != srt.get() and os.path.isfile(src) else None
            Review(root, media.get(), cues, stem(), save_results, srt.get(), orig if orig and len(orig) == len(cues) else None)
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    tools = ui.card(root); tools.grid(row=2, column=0, sticky="ew", padx=20, pady=6)
    label(tools, "Xử lý phụ đề", 13, "bold").pack(side="left", padx=16, pady=12)
    ctk.CTkEntry(tools, textvariable=model, width=130, font=ui.font(), corner_radius=9, border_width=1).pack(side="left")
    for text, cmd in (("Sửa chữ Trung (AI)", fix), ("Dọn câu trùng", clean), ("Dịch sang Việt", translate)):
        b = ui.button(tools, text, cmd, width=140); b.pack(side="left", padx=(10, 0)); busy.append(b)

    act = ctk.CTkFrame(root, fg_color="transparent"); act.grid(row=3, column=0, sticky="ew", padx=20, pady=6)
    go = ui.button(act, "Bắt đầu phân tích", start, primary=True, width=190, height=40); go.pack(side="left"); busy.append(go)
    ui.button(act, "Xem và sửa", open_review, width=150, height=40).pack(side="left", padx=10)
    spin = ctk.CTkOptionMenu(act, values=["70%", "80%", "90%"], width=80, font=ui.font(), command=lambda v: thr.set(int(v[:-1])))
    spin.set("80%"); spin.pack(side="right")
    label(act, "Cần kiểm tra khi tin cậy dưới").pack(side="right", padx=8)

    out = ui.card(root); out.grid(row=4, column=0, sticky="nsew", padx=20, pady=(6, 18))
    bar = ctk.CTkProgressBar(out, progress_color=ui.BLUE, height=6); bar.set(0); bar.pack(fill="x", padx=16, pady=(14, 6))
    box = ctk.CTkTextbox(out, font=ui.font(), fg_color="transparent", wrap="word"); box.pack(fill="both", expand=True, padx=10, pady=(0, 10))

    def poll():
        while not q.empty():
            kind, v = q.get()
            if kind == "log": write(v)
            elif kind == "bar": bar.set(v/100)
            elif kind == "srt": srt.set(v)
            else: set_busy(False)
        root.after(100, poll)

    poll(); root.mainloop()

def selftest():
    # GitHub Actions goi de chac chan file exe nap du thu vien
    try:
        import torch, cv2, customtkinter, imageio_ffmpeg, PIL.ImageTk, review, clean, fix_zh, translate, ui
        from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor
        assert os.path.isfile(imageio_ffmpeg.get_ffmpeg_exe())
        root = customtkinter.CTk(); ui.init_fonts(root); root.destroy()
    except Exception:
        import traceback
        open(os.path.join(BASE, "selftest.log"), "w", encoding="utf-8").write(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
