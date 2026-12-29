import os, csv, time, shutil, tempfile, subprocess
import tkinter as tk
from tkinter import ttk, messagebox
import cv2, imageio_ffmpeg, ui
import customtkinter as ctk
from PIL import Image, ImageTk
try: import winsound
except ImportError: winsound = None

class Review(ctk.CTkToplevel):
    def __init__(self, master, media, cues, stem, save_results, srt, orig=None):
        super().__init__(master, fg_color=ui.BG)
        self.after(250, self.lift)
        if os.path.isfile(stem + "_kiemtra.csv"):
            with open(stem + "_kiemtra.csv", encoding="utf-8-sig", newline="") as f:
                self.rows = list(csv.reader(f))[1:]
        else:  # chua phan tich: gan A/B hoan toan thu cong
            self.rows = [[str(k), c["time"], "", "", "chưa gán", " / ".join(c["lines"])] for k, c in enumerate(cues, 1)]
        self.srt, self.orig, self.shown = srt, orig, None
        if len(self.rows) != len(cues):
            self.destroy()
            raise ValueError("Kết quả không khớp file SRT, hãy phân tích lại.")
        self.media, self.cues, self.stem, self.save_results = media, cues, stem, save_results
        self.cap = cv2.VideoCapture(media)
        self.wav = os.path.join(tempfile.gettempdir(), f"gendersub_{os.getpid()}.wav")
        self.job = None
        self.title("Xem lại kết quả"); self.geometry("1150x640")
        self.columnconfigure(0, weight=3); self.columnconfigure(1, weight=2); self.rowconfigure(0, weight=1)

        left = ui.card(self); left.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        bar = ctk.CTkFrame(left, fg_color="transparent"); bar.pack(side="bottom", fill="x", padx=8, pady=8)
        self.src = ctk.CTkLabel(left, text="", wraplength=560, font=ui.font(13), text_color="gray")
        self.edit = ctk.CTkTextbox(left, height=72, font=ui.font(16), wrap="word", undo=True)
        ui.button(left, "Lưu lời (Ctrl+Enter)", self.commit).pack(side="bottom", pady=(0, 4))
        self.edit.pack(side="bottom", fill="x", padx=10, pady=4)
        self.src.pack(side="bottom", fill="x")
        self.edit.bind("<Control-Return>", lambda e: (self.commit(), self.tree.focus_set(), "break")[2])
        self.screen = tk.Label(left, bg="black", fg="white")
        self.screen.pack(fill="both", expand=True)
        for text, cmd in (("◀ Trước", lambda: self.move(-1)), ("▶ Phát", self.play),
                          ("■ Dừng", self.stop), ("Sau ▶", lambda: self.move(1)),
                          ("A - Nam", lambda: self.mark("A")), ("B - Nữ", lambda: self.mark("B"))):
            ui.button(bar, text, cmd, width=70).pack(side="left", padx=2)
        self.auto = tk.BooleanVar(value=False)
        ctk.CTkSwitch(bar, text="Liên tục", font=ui.font(), variable=self.auto).pack(side="left", padx=8)

        right = ui.card(self); right.grid(row=0, column=1, sticky="nsew", pady=6)
        self.only = tk.BooleanVar(value=False)
        ctk.CTkSwitch(right, text="Chỉ hiện câu cần kiểm tra", font=ui.font(), variable=self.only, command=self.fill).pack(anchor="w", padx=12, pady=10)
        k = self._get_window_scaling(); style = ttk.Style(self); style.theme_use("clam")
        style.configure("Treeview", font=(ui.FAMILY, 11), rowheight=int(30*k), borderwidth=0)
        style.configure("Treeview.Heading", font=(ui.FAMILY, 10, "bold"), relief="flat")
        style.map("Treeview", background=[("selected", ui.BLUE)], foreground=[("selected", "white")])
        cols = ("STT", "Nhãn", "Tin cậy", "Nội dung")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", selectmode="extended")
        for c, w in zip(cols, (45, 45, 60, 250)):
            self.tree.heading(c, text=c); self.tree.column(c, width=w, stretch=c == "Nội dung")
        self.tree.tag_configure("check", background="#fff1b8", foreground="black")
        sb = ctk.CTkScrollbar(right, command=self.tree.yview)
        self.tree.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y"); self.tree.pack(fill="both", expand=True)

        self.tree.bind("<<TreeviewSelect>>", lambda e: self.play())
        for key, fn in (("<space>", self.play), ("a", lambda: self.mark("A")), ("b", lambda: self.mark("B"))):
            self.bind(key, lambda e, f=fn: None if isinstance(e.widget, tk.Text) else (f(), "break")[1])
            self.tree.bind(key, lambda e, f=fn: (f(), "break")[1])
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.fill()

    def needs_check(self, i):
        return self.rows[i][4] not in ("", "đã duyệt")

    def values(self, i):
        r = self.rows[i]
        return (r[0], r[2], "đã duyệt" if r[4] == "đã duyệt" else r[3], r[5])

    def fill(self):
        self.stop()
        self.tree.delete(*self.tree.get_children())
        for i in range(len(self.rows)):
            if not self.only.get() or self.needs_check(i):
                self.tree.insert("", "end", iid=str(i), values=self.values(i), tags=("check",) if self.needs_check(i) else ())
        items = self.tree.get_children()
        if items: self.select(items[0])
        self.tree.focus_set()

    def select(self, iid):
        self.tree.selection_set(iid); self.tree.focus(iid); self.tree.see(iid)

    def current(self):
        s = self.tree.selection()
        return int(s[0]) if s else None

    def move(self, step):
        items, s = self.tree.get_children(), self.tree.selection()
        if s:
            n = items.index(s[0]) + step
            if 0 <= n < len(items): self.select(items[n]); return True
        return False

    def persist(self):
        try:
            if os.path.isfile(self.srt) and not os.path.isfile(self.srt + ".bak"):
                shutil.copy(self.srt, self.srt + ".bak")
            with open(self.srt, "w", encoding="utf-8-sig") as f:
                f.write("".join(f"{i}\n{c['time']}\n" + "\n".join(c["lines"]) + "\n\n" for i, c in enumerate(self.cues, 1)))
            self.save_results(self.cues, self.rows, self.stem)
            return True
        except OSError as e:
            messagebox.showerror("Không lưu được", f"Hãy đóng file CSV/SRT đang mở rồi thử lại.\n{e}", parent=self)
            return False

    def commit(self):
        i = self.shown
        if i is None: return
        lines = [l.strip() for l in self.edit.get("1.0", "end").split("\n") if l.strip()]
        if not lines or lines == [l.strip() for l in self.cues[i]["lines"] if l.strip()]: return
        self.cues[i]["lines"], self.rows[i][5] = lines, " / ".join(lines)
        if self.persist() and self.tree.exists(str(i)):
            self.tree.item(str(i), values=self.values(i))

    def mark(self, label):
        picked = self.tree.selection()
        if not picked: return
        self.commit()
        for iid in picked:
            self.rows[int(iid)][2], self.rows[int(iid)][4] = label, "đã duyệt"
        if not self.persist(): return
        for iid in picked:
            self.tree.item(iid, values=self.values(int(iid)), tags=())
        if len(picked) == 1: self.move(1)

    def stop(self):
        if self.job: self.after_cancel(self.job); self.job = None
        if winsound: winsound.PlaySound(None, 0)

    def play(self):
        self.stop()
        i = self.current()
        if i is None: return
        c = self.cues[i]
        if self.shown != i:
            self.commit()
            self.shown = i
            self.edit.delete("1.0", "end"); self.edit.insert("1.0", "\n".join(c["lines"]))
            self.edit.edit_reset()
            self.src.configure(text=" ".join(self.orig[i]["lines"]) if self.orig else "")
        self.start, self.dur = max(0, c["start"] - 0.3), c["end"] - c["start"] + 0.6
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-ss", str(self.start),
                        "-t", str(self.dur), "-i", self.media, "-vn", "-ac", "2", "-ar", "44100", self.wav],
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.cap.set(cv2.CAP_PROP_POS_MSEC, self.start * 1000)
        self.screen.config(image="", text="(không có hình)")
        if winsound and os.path.exists(self.wav):
            winsound.PlaySound(self.wav, winsound.SND_FILENAME | winsound.SND_ASYNC)
        self.t0 = time.perf_counter()
        self.tick()

    def tick(self):
        elapsed = time.perf_counter() - self.t0
        if elapsed >= self.dur:
            self.job = None
            if self.auto.get(): self.move(1)
            return
        target = (self.start + elapsed) * 1000
        got = self.cap.grab()
        while got and self.cap.get(cv2.CAP_PROP_POS_MSEC) < target:
            got = self.cap.grab()  # bo khung de khop tieng
        ok, frame = self.cap.retrieve() if got else (False, None)
        if ok:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img.thumbnail((max(320, self.screen.winfo_width() - 4), max(180, self.screen.winfo_height() - 4)))
            self.photo = ImageTk.PhotoImage(img)
            self.screen.config(image=self.photo, text="")
        self.job = self.after(30, self.tick)

    def close(self):
        self.commit()
        self.stop(); self.cap.release()
        if os.path.exists(self.wav): os.remove(self.wav)
        self.destroy()
