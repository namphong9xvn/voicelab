import os, re, sys, json, urllib.request

PROMPT = ("你是中文字幕OCR校对员。下面JSON中是按顺序排列的字幕。只修正OCR造成的错别字(形近字，如 己/已、末/未、土/士)。"
          "不要改写、润色、增删任何字或标点；没有错误就原样返回。只输出JSON，键保持不变。")

def ask(model, items):
    body = {"model": model, "stream": False, "think": False, "format": "json",
            "options": {"temperature": 0, "num_ctx": 8192},
            "messages": [{"role": "system", "content": PROMPT},
                         {"role": "user", "content": json.dumps(items, ensure_ascii=False)}]}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(json.load(r)["message"]["content"])

def safe(old, new):
    # chi nhan sua thay the tung ky tu: cung do dai, doi it, khong dong vao so
    if not isinstance(new, str) or len(new) != len(old): return False
    diff = sum(a != b for a, b in zip(old, new))
    return 0 < diff <= max(1, len(old)//5) and re.findall(r"\d", old) == re.findall(r"\d", new)

def load_table():
    base = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
    path = os.path.join(base, "thay_the.txt")
    if not os.path.isfile(path): return []
    with open(path, encoding="utf-8-sig") as f:
        return [l.rstrip("\r\n").split("=", 1) for l in f if "=" in l and not l.startswith("#")]

def fix_srt(path, cues, model, progress):
    table, log = load_table(), []
    flat = [(c, i) for c in cues for i in range(len(c["lines"]))]
    for c, i in flat:
        old = c["lines"][i]
        for a, b in table:
            if a: c["lines"][i] = c["lines"][i].replace(a, b)
        if old != c["lines"][i]: log.append(f"[bảng] {c['time']} | {old} -> {c['lines'][i]}")
    for s in range(0, len(flat), 20):
        batch = flat[s:s+20]
        items = {str(n): c["lines"][i] for n, (c, i) in enumerate(batch)}
        try:
            result = ask(model, items)
        except ValueError:
            result = {}
            log.append(f"[bỏ qua] AI trả lời sai định dạng ở nhóm dòng {s+1}-{s+len(batch)}")
        for n, (c, i) in enumerate(batch):
            old, new = c["lines"][i], result.get(str(n))
            if safe(old, new):
                c["lines"][i] = new
                log.append(f"[AI] {c['time']} | {old} -> {new}")
            elif isinstance(new, str) and new != old:
                log.append(f"[đề xuất, chưa sửa] {c['time']} | {old} -> {new}")
        progress(min(100, (s+20)*100/len(flat)))
    stem = os.path.splitext(path)[0] + "_sua"
    with open(stem + ".srt", "w", encoding="utf-8-sig") as f:
        f.write("\n\n".join(f"{k}\n{c['time']}\n" + "\n".join(c["lines"]) for k, c in enumerate(cues, 1)) + "\n")
    with open(stem + "_log.txt", "w", encoding="utf-8-sig") as f:
        f.write("\n".join(log))
    return stem + ".srt", sum(l.startswith(("[AI]", "[bảng]")) for l in log)
