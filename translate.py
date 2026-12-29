import os, sys, json, urllib.request

PROMPT = ('将中文字幕翻译成越南语用于配音。输入是JSON：键是序号，"zh"是原文，"max"是越南语最多音节数。'
          "像越南人日常聊天一样自然地说，按意思翻译，不要逐字直译，少用汉越词；"
          "根据人物关系选择 anh/em/chị/tao/mày 等称呼，适当用 à、nhé、đấy、chứ、mà 等语气词；"
          "简短，人称和人名前后一致。只输出JSON：键不变，值是越南语译文字符串。")

def ask(model, items, extra=""):
    body = {"model": model, "stream": False, "think": False, "format": "json",
            "options": {"temperature": 0.2, "num_ctx": 8192},
            "messages": [{"role": "system", "content": PROMPT + extra},
                         {"role": "user", "content": json.dumps(items, ensure_ascii=False)}]}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        try: return json.loads(json.load(r)["message"]["content"])
        except ValueError: return {}

def translate_srt(path, cues, model, progress):
    done = {}
    base = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
    note = os.path.join(base, "boi_canh.txt")  # nguoi dung tu mo ta nhan vat, cach xung ho
    note = "\n剧情和称呼说明：" + open(note, encoding="utf-8-sig").read() if os.path.isfile(note) else ""
    for s in range(0, len(cues), 20):
        for _ in range(2):  # thu lai cau bi thieu
            items = {str(i): {"zh": " ".join(cues[i]["lines"]), "max": max(3, int((cues[i]["end"]-cues[i]["start"])*4))}
                     for i in range(s, min(s+20, len(cues))) if i not in done}
            if not items: break
            got = ask(model, items, note + "\n前文译文（保持称呼一致）：" + " / ".join(done[i] for i in sorted(done)[-6:]))
            done.update({int(k): got[k].strip() for k in items if isinstance(got.get(k), str) and got[k].strip()})
        progress(min(100, (s+20)*100/len(cues)))
    out = os.path.splitext(path)[0] + "_vi.srt"
    with open(out, "w", encoding="utf-8-sig") as f:
        f.write("\n\n".join(f"{i+1}\n{c['time']}\n{done.get(i, ' '.join(c['lines']))}" for i, c in enumerate(cues)) + "\n")
    return out, len(cues) - len(done)
