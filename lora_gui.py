#!/usr/bin/env python3
"""Simple LoRa TX/RX GUI. TX: HackRF. RX: HackRF or RTL-SDR. SF7-12, explicit header.
Needs: numpy, scipy, and hackrf_transfer / rtl_sdr on PATH."""
import os, queue, shutil, subprocess, sys, tempfile, threading
import numpy as np
from scipy.signal import firwin, lfilter, resample_poly

OS = 2                # baseband samples per chip
OFFSET = 300_000      # tune away from the signal to avoid the DC spike
RATE = {"hackrf": 2_000_000, "rtlsdr": 1_000_000}

def resolve_program(program):
    found = shutil.which(program)
    if found or os.name != "nt":
        return found or program

    executable = program if program.lower().endswith(".exe") else program + ".exe"
    app_dir = os.path.dirname(os.path.abspath(__file__))
    folders = [app_dir, os.path.join(app_dir, "bin")]
    for root in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
        if root:
            folders.extend((os.path.join(root, "PothosSDR", "bin"),
                            os.path.join(root, "HackRF", "bin")))
    local_programs = os.environ.get("LOCALAPPDATA")
    if local_programs:
        folders.append(os.path.join(local_programs, "Programs", "PothosSDR", "bin"))
    drive = os.environ.get("SystemDrive", "C:")
    folders.extend((os.path.join(drive + os.sep, "msys64", "mingw64", "bin"),
                    os.path.join(drive + os.sep, "msys64", "ucrt64", "bin")))

    for folder in folders:
        path = os.path.join(folder, executable)
        if os.path.isfile(path):
            return path
    return program

def missing_program_message(program):
    return (f"{program} was not found. Install the corresponding SDR command-line "
            "tools, add their folder to PATH, and restart the app.")

# ---------- coding ----------
def whitening(n):
    w, out = 0xFF, []
    for _ in range(n):
        out.append(w)
        w = ((w << 1) | (bin(w & 0xB8).count("1") & 1)) & 0xFF
    return out

def crc16(data):
    c = 0
    for b in data[:-2]:
        c ^= b << 8
        for _ in range(8):
            c = ((c << 1) ^ (0x1021 if c & 0x8000 else 0)) & 0xFFFF
    if len(data) > 0: c ^= data[-1]
    if len(data) > 1: c ^= data[-2] << 8
    return c

def header_check(n0, n1, n2):
    v = (n0 << 8) | (n1 << 4) | n2      # 12 header bits
    masks = (0xF00, 0x8E1, 0x49A, 0x257, 0x12F)
    return [bin(v & m).count("1") & 1 for m in masks]

def hamming(nib, cr):
    d = [(nib >> i) & 1 for i in (3, 2, 1, 0)]
    data = (d[3] << 3) | (d[2] << 2) | (d[1] << 1) | d[0]
    if cr == 1:
        return (data << 1) | (sum(d) & 1)
    p = (d[3]^d[2]^d[1], d[2]^d[1]^d[0], d[3]^d[2]^d[0], d[3]^d[1]^d[0])
    cw = (data << 4) | (p[0] << 3) | (p[1] << 2) | (p[2] << 1) | p[3]
    return cw >> (4 - cr)

def gray_inv(x):
    s = x >> 1
    while s:
        x ^= s
        s >>= 1
    return x

def encode_block(nibs, sf, app, cr):
    n, cws, syms = 4 + cr, [hamming(x, cr) for x in nibs], []
    for i in range(n):
        bits = [(cws[(i - j - 1) % app] >> (n - 1 - i)) & 1 for j in range(app)]
        if app < sf:
            bits += [sum(bits) & 1] + [0] * (sf - app - 1)
        v = int("".join(map(str, bits)), 2)
        syms.append((gray_inv(v) + 1) % (1 << sf))
    return syms

def decode_block(syms, sf, app, cr):
    n, cws = 4 + cr, [0] * app
    for i, s in enumerate(syms):
        s = (s - 1) % (1 << sf)
        if app < sf:
            step = 1 << (sf - app)
            s = ((s + step // 2) // step) % (1 << app)
        g = s ^ (s >> 1)
        for j in range(app):
            cws[(i - j - 1) % app] |= ((g >> (app - 1 - j)) & 1) << (n - 1 - i)
    return [min(range(16), key=lambda x: bin(hamming(x, cr) ^ c).count("1")) for c in cws]

def use_ldro(sf, bw):
    return (1 << sf) / bw > 0.016

def encode(payload, sf, bw, cr):
    n0, n1, n2 = len(payload) >> 4, len(payload) & 15, (cr << 1) | 1
    c = header_check(n0, n1, n2)
    nibs = [n0, n1, n2, c[0], (c[1] << 3) | (c[2] << 2) | (c[3] << 1) | c[4]]
    for b, w in zip(payload, whitening(len(payload))):
        nibs += [(b ^ w) & 15, (b ^ w) >> 4]
    crc = crc16(payload)
    nibs += [(crc >> s) & 15 for s in (0, 4, 8, 12)]
    first, app = sf - 2, sf - 2 * use_ldro(sf, bw)
    nibs += [0] * max(0, first - len(nibs))
    syms = encode_block(nibs[:first], sf, first, 4)
    for i in range(first, len(nibs), app):
        block = nibs[i:i + app]
        syms += encode_block(block + [0] * (app - len(block)), sf, app, cr)
    return syms

# ---------- modulation ----------
def chirp(sf, s=0):
    N = 1 << sf
    t = np.arange(N * OS) / OS
    ph = t * t / (2 * N) + (s / N - 0.5) * t - np.where(t >= N - s, t - (N - s), 0)
    return np.exp(2j * np.pi * ph).astype(np.complex64)

def modulate(payload, sf, bw, cr, sync=0x12):
    up = chirp(sf)
    parts = [up] * 8 + [chirp(sf, (sync >> 4) * 8), chirp(sf, (sync & 15) * 8)]
    parts += [up.conj(), up.conj(), up.conj()[:len(up) // 4]]
    parts += [chirp(sf, s) for s in encode(payload, sf, bw, cr)]
    return np.concatenate(parts)

# ---------- demodulation ----------
def peak(win, ref, pad=1):
    N = len(win) // OS
    X = np.abs(np.fft.fft(win * ref, len(win) * pad))
    M = X[:N * pad] + X[-N * pad:]       # fold the two images
    k = int(np.argmax(M))
    b = k / pad
    return (b + N / 2) % N - N / 2, M[k], M[k] / (np.mean(M) + 1e-12)

def demodulate(x, sf, bw):
    """Return (display message, samples to discard, received text)."""
    N, L = 1 << sf, (1 << sf) * OS
    down, up = chirp(sf).conj(), chirp(sf)
    run, last, pos = 0, 0, 0
    while pos + L <= len(x):
        b, _, q = peak(x[pos:pos + L], down)
        same = q > 6 and abs((b - last + N / 2) % N - N / 2) <= 1.5
        run, last = (run + 1 if same else int(q > 6)), b
        pos += L
        if run < 5:
            continue
        start = max(0, pos - L * 5)
        p = pos - int(round(b * OS))         # coarse alignment
        for _ in range(12):                  # look for the downchirps
            if p + 5 * L > len(x):
                return None, start, None
            if peak(x[p:p + L], up)[1] > 1.3 * peak(x[p:p + L], down)[1]:
                break
            p += L
        else:
            run = 0
            continue
        u = peak(x[p - 4 * L:p - 3 * L], down, 8)[0]
        d = peak(x[p:p + L], up, 8)[0]
        cfo, late = (u + d) / 2, (u - d) / 2
        data = p - int(round(late * OS)) + 2 * L + L // 4
        rot = np.exp(-2j * np.pi * cfo * np.arange(L) / L)

        def symbols(first, count):
            return [int(round(peak(x[data + i * L:data + (i + 1) * L] * rot, down, 4)[0])) % N
                    for i in range(first, first + count)]

        if data < 0 or data + 8 * L > len(x):
            return None, start, None
        nibs = decode_block(symbols(0, 8), sf, sf - 2, 4)
        n0, n1, n2 = nibs[:3]
        length, cr, has_crc = (n0 << 4) | n1, n2 >> 1, n2 & 1
        c = header_check(n0, n1, n2)
        got = [nibs[3] & 1] + [(nibs[4] >> i) & 1 for i in (3, 2, 1, 0)]
        if c != got or not 1 <= cr <= 4 or length == 0:
            run = 0
            continue
        app, rest, count = sf - 2 * use_ldro(sf, bw), nibs[5:], 8
        need = 2 * length + 4 * has_crc
        while len(rest) < need:
            if data + (count + 4 + cr) * L > len(x):
                return None, start, None
            rest += decode_block(symbols(count, 4 + cr), sf, app, cr)
            count += 4 + cr
        raw = [rest[2 * i] | (rest[2 * i + 1] << 4) for i in range(length)]
        msg = bytes(a ^ w for a, w in zip(raw, whitening(length)))
        status = "no CRC"
        if has_crc:
            r = sum(v << (4 * i) for i, v in enumerate(rest[2 * length:need]))
            expected = crc16(msg)
            status = (f"CRC OK 0x{r:04X}" if r == expected else
                      f"CRC FAIL RX 0x{r:04X} / calc 0x{expected:04X}")
        text = (f"[{status}, CR 4/{4 + cr}, offset {cfo * bw / N:+.0f} Hz] "
                f"RAW: {msg.hex(' ').upper()} | TEXT: {msg.decode(errors='replace')}")
        return text, data + count * L, msg.decode(errors='replace')
    return None, max(0, len(x) - 8 * L), None

# ---------- radio ----------
def receive(proc, dev, sf, bw, out):
    fs = RATE[dev]
    dec, n = fs // (bw * OS), fs // 10
    mix = np.exp(-2j * np.pi * OFFSET * np.arange(n) / fs).astype(np.complex64)
    taps = firwin(129, bw * 0.65, fs=fs)
    zi, buf = np.zeros(128, complex), np.zeros(0, np.complex64)
    stderr_data = []
    stderr_reader = threading.Thread(target=lambda: stderr_data.append(proc.stderr.read()), daemon=True)
    stderr_reader.start()
    processing_error = None
    try:
        while len(raw := proc.stdout.read(2 * n)) == 2 * n:
            if dev == "rtlsdr":
                a = (np.frombuffer(raw, np.uint8).astype(np.float32) - 127.5) / 128
            else:
                a = np.frombuffer(raw, np.int8).astype(np.float32) / 128
            y, zi = lfilter(taps, 1, (a[0::2] + 1j * a[1::2]) * mix, zi=zi)
            buf = np.concatenate([buf, y[::dec].astype(np.complex64)])
            while True:
                msg, used, received_text = demodulate(buf, sf, bw)
                buf = buf[used:]
                if not msg:
                    break
                out.put(("rx", msg, received_text))
    except Exception as e:
        processing_error = f"RX processing error: {e}"
        if proc.poll() is None:
            proc.terminate()
    finally:
        returncode = proc.wait()
        stderr_reader.join()
        error_text = stderr_data[0].decode(errors="replace").strip()
        if processing_error:
            error_text = f"{processing_error}\n{error_text}".strip()
        out.put(("rx_exit", proc, returncode, error_text))

def transmit(payload, freq, sf, bw, cr, gain, out):
    path, result = None, "TX error: transmission did not complete."
    try:
        fs = RATE["hackrf"]
        y = resample_poly(modulate(payload, sf, bw, cr), fs // (bw * OS), 1)
        y *= np.exp(2j * np.pi * OFFSET * np.arange(len(y)) / fs) * 0.8
        pad = np.zeros(fs // 20, complex)
        y = np.concatenate([pad, y, pad])
        iq = np.empty(2 * len(y), np.int8)
        iq[0::2] = np.clip(y.real * 127, -127, 127)
        iq[1::2] = np.clip(y.imag * 127, -127, 127)
        fd, path = tempfile.mkstemp(suffix=".iq")
        with os.fdopen(fd, "wb") as f:
            f.write(iq.tobytes())
        try:
            r = subprocess.run([resolve_program("hackrf_transfer"), "-t", path, "-f", str(freq - OFFSET), "-s", str(fs),
                                "-x", str(gain), "-a", "0"], capture_output=True, text=True, timeout=120)
        except FileNotFoundError as e:
            result = f"TX error: {missing_program_message(e.filename or 'hackrf_transfer')}"
        else:
            result = "Sent." if r.returncode == 0 else "TX error: " + r.stderr[-300:]
    except Exception as e:
        result = f"TX error: {e}"
    finally:
        if path is not None:
            try:
                os.remove(path)
            except OSError as e:
                result += f"; temporary IQ file cleanup failed: {e}"
        out.put(("tx_done", result))

# ---------- GUI ----------
def gui():
    import tkinter as tk
    from tkinter import messagebox, ttk, scrolledtext

    root = tk.Tk()
    root.title("LoRa SDR")
    root.geometry("1000x760")
    root.minsize(840, 640)
    colors = {
        "background": "#0B1220",
        "panel": "#121E30",
        "panel_alt": "#18283D",
        "input": "#0D1726",
        "border": "#263A52",
        "text": "#E7EFF8",
        "muted": "#97A9BD",
        "accent": "#40D7C2",
        "accent_hover": "#65E4D2",
        "accent_text": "#07151D",
        "success": "#A7E38C",
    }
    root.configure(background=colors["background"])
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    style.configure(".", font=("Segoe UI", 10), foreground=colors["text"])
    style.configure("TFrame", background=colors["background"])
    style.configure("Card.TFrame", background=colors["panel"])
    style.configure("TLabel", background=colors["background"], foreground=colors["text"])
    style.configure("Muted.TLabel", background=colors["background"], foreground=colors["muted"])
    style.configure("CardMuted.TLabel", background=colors["panel"], foreground=colors["muted"])
    style.configure("Title.TLabel", font=("Segoe UI Semibold", 21), foreground=colors["text"])
    style.configure("Subtitle.TLabel", font=("Segoe UI", 10), foreground=colors["muted"])
    style.configure("Status.TLabel", background=colors["panel_alt"], foreground=colors["accent"],
                    font=("Segoe UI Semibold", 9), padding=(12, 7))
    style.configure("Warning.Status.TLabel", background="#492B2D", foreground="#FFD0A8",
                    font=("Segoe UI Semibold", 9), padding=(12, 7))
    style.configure("TLabelframe", background=colors["panel"], bordercolor=colors["border"],
                    relief="solid", padding=14)
    style.configure("TLabelframe.Label", background=colors["panel"], foreground=colors["accent"],
                    font=("Segoe UI Semibold", 9))
    style.configure("TEntry", fieldbackground=colors["input"], foreground=colors["text"],
                    insertcolor=colors["text"], bordercolor=colors["border"], padding=(9, 8))
    style.configure("TCombobox", fieldbackground=colors["input"], background=colors["panel_alt"],
                    foreground=colors["text"], arrowcolor=colors["accent"], padding=(8, 7))
    style.map("TCombobox", fieldbackground=[("readonly", colors["input"])],
              foreground=[("readonly", colors["text"])],
              selectbackground=[("readonly", colors["accent"])],
              selectforeground=[("readonly", colors["accent_text"])])
    style.configure("TButton", background=colors["panel_alt"], foreground=colors["text"],
                    padding=(12, 9), borderwidth=0, font=("Segoe UI Semibold", 9))
    style.map("TButton", background=[("active", colors["border"]), ("disabled", colors["panel"])],
              foreground=[("disabled", colors["muted"])])
    style.configure("Accent.TButton", background=colors["accent"], foreground=colors["accent_text"])
    style.map("Accent.TButton", background=[("active", colors["accent_hover"])])
    style.configure("Secondary.TButton", background=colors["panel_alt"], foreground=colors["text"])

    out, state = queue.Queue(), {"rx": None, "tx": False}
    last_received = {"text": None}
    status_text = tk.StringVar(value="IDLE")
    main = ttk.Frame(root, padding=(20, 16))
    main.pack(fill="both", expand=True)

    header = ttk.Frame(main)
    header.pack(fill="x", pady=(0, 14))
    brand = ttk.Frame(header)
    brand.pack(side="left")
    logo = tk.Canvas(brand, width=58, height=58, bg=colors["panel"], highlightthickness=0)
    logo.pack(side="left", padx=(0, 13))
    logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")
    if os.path.isfile(logo_path):
        logo_image = tk.PhotoImage(file=logo_path)
        scale = max(1, (max(logo_image.width(), logo_image.height()) + 57) // 58)
        if scale > 1:
            logo_image = logo_image.subsample(scale, scale)
        logo.create_image(29, 29, image=logo_image)
        logo.image = logo_image
        root.iconphoto(True, logo_image)
    else:
        logo.create_oval(5, 5, 53, 53, outline=colors["border"], width=2)
        logo.create_arc(9, 9, 49, 49, start=35, extent=110, style="arc",
                        outline=colors["accent"], width=3)
        logo.create_arc(9, 9, 49, 49, start=215, extent=110, style="arc",
                        outline=colors["accent"], width=3)
        logo.create_oval(23, 23, 35, 35, fill=colors["accent"], outline="")
        logo.create_line(29, 13, 29, 19, fill=colors["success"], width=2)
        logo.create_line(29, 39, 29, 45, fill=colors["success"], width=2)
    brand_text = ttk.Frame(brand)
    brand_text.pack(side="left", anchor="center")
    ttk.Label(brand_text, text="LoRa SDR", style="Title.TLabel").pack(anchor="w")
    ttk.Label(brand_text, text="SATELLITE GROUND STATION", style="Subtitle.TLabel").pack(anchor="w")
    status_badge = ttk.Label(header, textvariable=status_text, style="Status.TLabel")
    status_badge.pack(side="right", anchor="center")

    fields = [("RX device", "rtlsdr", ["rtlsdr", "hackrf"]), ("Freq MHz", "436.0", None),
              ("SF", "7", [str(i) for i in range(7, 13)]), ("BW kHz", "125", ["125", "250", "500"]),
              ("CR 4/x (TX)", "5", ["5", "6", "7", "8"]), ("RX gain dB", "0", None),
              ("TX gain 0-47", "10", None)]
    v = {}
    settings = ttk.LabelFrame(main, text="RADIO SETTINGS")
    settings.pack(fill="x", pady=(0, 12))
    for column in range(4):
        settings.columnconfigure(column, weight=1)
    for i, (name, default, choices) in enumerate(fields):
        cell = ttk.Frame(settings, style="Card.TFrame")
        cell.grid(row=i // 4, column=i % 4, sticky="ew", padx=6, pady=5)
        ttk.Label(cell, text=name, style="CardMuted.TLabel").pack(anchor="w", pady=(0, 5))
        v[name] = tk.StringVar(value=default)
        if choices:
            w = ttk.Combobox(cell, textvariable=v[name], values=choices, width=12, state="readonly")
        else:
            w = ttk.Entry(cell, textvariable=v[name], width=12)
        w.pack(fill="x")

    controls = ttk.Frame(main)
    controls.pack(fill="x", pady=(0, 12))
    button = ttk.Button(controls, text="Start RX", style="Accent.TButton")
    button.pack(side="left")
    ttk.Label(controls, text="Half-duplex radio · RX resumes after TX", style="Muted.TLabel").pack(
        side="left", padx=12)

    tx_card = ttk.LabelFrame(main, text="TRANSMIT")
    tx_card.pack(fill="x", pady=(0, 12))
    text = tk.StringVar(value="Hello LoRa")
    tx_row = ttk.Frame(tx_card, style="Card.TFrame")
    tx_row.pack(fill="x", padx=6, pady=5)
    ttk.Label(tx_row, text="Message", style="Muted.TLabel").pack(side="left", padx=(0, 10))
    message_entry = ttk.Entry(tx_row, textvariable=text)
    message_entry.pack(side="left", fill="x", expand=True)
    tx_button = ttk.Button(tx_row, text="Send with HackRF", style="Accent.TButton")
    tx_button.pack(side="left", padx=(10, 0))
    ttk.Label(tx_card, text="UTF-8 payload, 1–255 bytes", style="Muted.TLabel").pack(
        anchor="w", padx=6, pady=(0, 5))

    log_card = ttk.LabelFrame(main, text="ACTIVITY & RECEIVED PACKETS")
    log_card.pack(fill="both", expand=True)
    log_toolbar = ttk.Frame(log_card, style="Card.TFrame")
    log_toolbar.pack(fill="x", padx=5, pady=(0, 8))
    ttk.Label(log_toolbar, text="Decoded text, raw payload bytes, CRC, and radio status",
              style="Muted.TLabel").pack(side="left")
    ttk.Button(log_toolbar, text="Copy RX text", command=lambda: copy_received(),
               style="Secondary.TButton").pack(side="right", padx=(6, 0))
    ttk.Button(log_toolbar, text="Clear log", command=lambda: clear_log(),
               style="Secondary.TButton").pack(side="right")
    log = scrolledtext.ScrolledText(
        log_card, width=80, height=14, wrap="word", exportselection=False,
        background=colors["input"], foreground=colors["text"], insertbackground=colors["accent"],
        selectbackground=colors["accent"], selectforeground=colors["accent_text"],
        font=("Consolas", 10), relief="flat", borderwidth=0, padx=12, pady=10,
        highlightthickness=1, highlightbackground=colors["border"], highlightcolor=colors["accent"])
    log.pack(fill="both", expand=True, padx=5, pady=(0, 5))

    def say(s):
        log.insert("end", s + "\n")
        log.see("end")

    def set_status(value):
        status_text.set(value)
        status_badge.configure(style="Warning.Status.TLabel" if value in ("RX WARNING", "ERROR")
                               else "Status.TLabel")

    def warn_rx(message):
        set_status("RX WARNING")
        say(f"RX WARNING: {message}")
        messagebox.showwarning("SDR receiver warning", message, parent=root)

    def copy_received():
        if last_received["text"] is None:
            return say("No received text to copy yet.")
        root.clipboard_clear()
        root.clipboard_append(last_received["text"])
        root.update()
        say("Copied received text to clipboard.")

    def clear_log():
        log.delete("1.0", "end")

    def params():
        return (round(float(v["Freq MHz"].get()) * 1e6), int(v["SF"].get()),
                int(v["BW kHz"].get()) * 1000)

    def stop():
        if state["rx"]:
            state["rx"].terminate()
            state["rx"].wait()
            state["rx"] = None
        button.config(text="Start RX")
        set_status("IDLE")

    def toggle():
        if state["tx"]:
            return
        if state["rx"]:
            return stop()
        set_status("STARTING RX")
        cmd = []
        try:
            freq, sf, bw = params()
            dev, g = v["RX device"].get(), int(float(v["RX gain dB"].get()))
            fs, f = str(RATE[dev]), str(freq - OFFSET)
            if dev == "rtlsdr":
                cmd = [resolve_program("rtl_sdr"), "-f", f, "-s", fs, "-g", str(g), "-"]
            else:
                cmd = [resolve_program("hackrf_transfer"), "-r", "-", "-f", f, "-s", fs, "-a", "0",
                       "-l", str(min(40, g // 8 * 8)), "-g", str(min(62, g // 2 * 2))]
            state["rx"] = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError as e:
            program = e.filename or (cmd[0] if cmd else "SDR tool")
            return warn_rx(missing_program_message(program))
        except Exception as e:
            set_status("ERROR")
            return say(f"Error: {e}")
        threading.Thread(target=receive, args=(state["rx"], dev, sf, bw, out), daemon=True).start()
        set_status("RECEIVING")
        button.config(text="Stop RX")
        say(f"Listening on {freq / 1e6} MHz, SF{sf}, {bw // 1000} kHz")

    def send():
        if state["tx"]:
            return
        try:
            freq, sf, bw = params()
            payload = text.get().encode()
            gain = max(0, min(47, int(v["TX gain 0-47"].get())))
            if not 0 < len(payload) <= 255:
                raise ValueError("message must be 1-255 bytes")
        except Exception as e:
            return say(f"Error: {e}")
        stop()      # HackRF is half duplex
        state["tx"] = True
        set_status("TRANSMITTING")
        button.config(text="Transmitting...", state="disabled")
        tx_button.config(state="disabled")
        say(f"Sending: {text.get()}")
        threading.Thread(target=transmit, args=(payload, freq, sf, bw, int(v["CR 4/x (TX)"].get()) - 4,
                                                gain, out), daemon=True).start()

    button.config(command=toggle)
    tx_button.config(command=send)

    def poll():
        while not out.empty():
            item = out.get()
            if isinstance(item, tuple) and item[0] == "rx":
                _, display, received_text = item
                last_received["text"] = received_text
                say(display)
            elif isinstance(item, tuple) and item[0] == "tx_done":
                say(item[1])
                state["tx"] = False
                button.config(text="Start RX", state="normal")
                tx_button.config(state="normal")
                set_status("RESUMING RX")
                toggle()
            elif isinstance(item, tuple) and item[0] == "rx_exit":
                _, proc, returncode, error_text = item
                if state["rx"] is proc:
                    state["rx"] = None
                    button.config(text="Start RX")
                    message = error_text[-1000:] or (
                        f"Receiver process stopped unexpectedly (exit code {returncode}). "
                        "Check that the SDR is connected and not in use by another application.")
                    warn_rx(message)
            else:
                say(item)
        root.after(100, poll)

    poll()
    root.protocol("WM_DELETE_WINDOW", lambda: (stop(), root.destroy()))
    root.mainloop()

def selftest():
    rng = np.random.default_rng(1)
    for sf in range(7, 13):
        for bw, cr in ((125000, 1), (250000, 4)):
            s = modulate(b"Hello LoRa 123", sf, bw, cr)
            x = np.concatenate([np.zeros(int(rng.integers(500, 9000))), s, np.zeros(20 << sf)])
            cfo = rng.uniform(-8000, 8000)
            x = x * np.exp(2j * np.pi * cfo * np.arange(len(x)) / (bw * OS))
            x = x + 0.5 * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
            msg = demodulate(x.astype(np.complex64), sf, bw)[0]
            print(sf, bw, cr, round(cfo), msg)

if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else gui()
