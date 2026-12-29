import os, sys, ctypes
import customtkinter as ctk
from tkinter import font as tkfont

BG, CARD = ("#F5F5F7", "#1C1C1E"), ("#FFFFFF", "#2C2C2E")
BLUE, GRAY = "#008080", ("#E9E9EB", "#3A3A3C")
TEXT = ("#1D1D1F", "#F5F5F7")
FAMILY = "Segoe UI"

_t = ctk.ThemeManager.theme
_t["CTkOptionMenu"].update(fg_color=[BLUE, BLUE], button_color=["#006666"]*2, button_hover_color=["#004F4F"]*2, text_color=["#FFFFFF"]*2)
_t["CTkSwitch"]["progress_color"] = [BLUE, BLUE]
_t["CTkProgressBar"]["progress_color"] = [BLUE, BLUE]

def init_fonts(root):
    global FAMILY
    res = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(res, "fonts", "Inter.ttf")
    if os.name == "nt" and os.path.isfile(path):
        ctypes.windll.gdi32.AddFontResourceExW(path, 0x10, 0)  # chi nap cho tien trinh nay
    have = tkfont.families(root)
    # uu tien font Apple neu may da cai, neu khong dung Inter (kieu tuong tu)
    FAMILY = next((f for f in ("SF Pro Text", "SF Pro Display", "Inter", "Inter Variable") if f in have), "Segoe UI")

def font(size=13, weight="normal"):
    return ctk.CTkFont(FAMILY, size, weight)

def card(master):
    return ctk.CTkFrame(master, fg_color=CARD, corner_radius=14)

def button(master, text, command, primary=False, **kw):
    kw.setdefault("height", 34)
    return ctk.CTkButton(master, text=text, command=command, corner_radius=9, font=font(13, "bold" if primary else "normal"),
                         fg_color=BLUE if primary else GRAY, text_color="#FFFFFF" if primary else TEXT,
                         hover_color="#006666" if primary else ("#DCDCE0", "#48484A"), **kw)
