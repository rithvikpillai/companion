"""OpenStreetMap widgets for tkinter: Map (drag, wheel zoom, pins) and Search (type a place, pick from list).
Gps: small moving map as image, for the ride.
Tiles: tile.openstreetmap.org. Search: Esri ArcGIS World Geocoder, US and Canada. Both need internet."""
import io
import json
import os
import tempfile
import time
import tkinter as tk
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, zip_longest
from tkinter import ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

AGENT = {"User-Agent": "python-tk-map/1.0"}
CACHE = os.path.join(tempfile.gettempdir(), "osm_tiles")
KEEP = 7 * 86400                           # s, tile stays on disk
TILE, Z_MAX, Z_ONE = 256, 19, 15           # px, deepest zoom, zoom for a single place
HOME = 40.75, -73.99                       # lat, lon: map before any pin
GEO = "https://geocode.arcgis.com/arcgis/rest/services/World/GeocodeServer/"
POLL = 50                                  # ms between checks for downloads
SHOWN = 8                                  # places in list


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=10) as r:
        return r.read()


def load_tile(z, x, y):
    """Tile image, from disk if fresh. Runs in a thread."""
    path = os.path.join(CACHE, f"{z}_{x}_{y}.png")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < KEEP:
        return Image.open(path).convert("RGB")
    data = fetch(f"https://tile.openstreetmap.org/{z}/{x}/{y}.png")
    img = Image.open(io.BytesIO(data)).convert("RGB")
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return img


def ask(op, **args):
    return json.loads(fetch(GEO + op + "?" + urllib.parse.urlencode({**args, "f": "json"})))


def find(text, near):
    """[(name, key)] of places matching text. Mixes addresses near (lat, lon), all US + Canada, businesses near;
    names that start with text come first. Runs in a thread."""
    here = {"location": f"{near[1]:.3f},{near[0]:.3f}"}
    kinds = [{**here, "category": "Address,Postal,Populated Place"}, {}, here]
    if text[0].isdigit():                                  # house number: far away ones only if none near
        kinds.pop(1)
    with ThreadPoolExecutor(len(kinds)) as pool:
        lists = list(pool.map(lambda k: ask("suggest", text=text, countryCode="USA,CAN", maxSuggestions=SHOWN, **k)["suggestions"], kinds))
    out = {}
    for p in chain(*zip_longest(*lists)):                  # best of each, second best of each, ..
        if p and not p["isCollection"]:                    # collection: "pizza", not a place
            out.setdefault(p["text"], p["magicKey"])
    plain = lambda t: "".join(c for c in t.lower() if c.isalnum())
    return sorted(out.items(), key=lambda p: not plain(p[0]).startswith(plain(text)))[:SHOWN]


def locate(name, key):
    """(name, lat, lon) of a found place. Runs in a thread."""
    p = ask("findAddressCandidates", SingleLine=name, magicKey=key, maxLocations=1)["candidates"][0]["location"]
    return name, p["y"], p["x"]


def mercator(lat, lon):
    """World position, 0..1 (x east, y south)."""
    return np.array([(lon + 180) / 360, (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2])


def lat_lon(p):
    """World position 0..1 -> lat, lon."""
    return np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * p[1])))), p[0] * 360 - 180


class Gps:
    """Moving street map, north up, follows bike. Buttons on it: pan, back to bike, zoom."""
    PAD = {(1, 0): (0, -1), (0, 1): (-1, 0), (2, 1): (1, 0), (1, 2): (0, 1),   # (column, row) of button: pan direction,
           (1, 1): "center", (3, 0): 1, (3, 2): -1}                            # or zoom change
    B, STEP = 26, 80                       # px: button size, pan per click

    def __init__(self, line, zoom=16):
        """line: route (n, 2) lat, lon"""
        self.route, self.pan = line, np.zeros(2)               # pan: map center from bike, share of world map
        self.tiles, self.pool = {}, ThreadPoolExecutor(2)      # (zoom, x, y) -> download
        self.zoom(zoom)

    def zoom(self, z):
        self.z = int(np.clip(z, 10, Z_MAX))
        self.line = self.px(*self.route.T)

    def click(self, x, y, w, h):
        """Click at px from top left of a w x h map."""
        do = self.PAD.get((int(x // self.B), int((y - h + 3 * self.B) // self.B)))
        if do == "center":
            self.pan = np.zeros(2)
        elif isinstance(do, tuple):
            self.pan = self.pan + np.array(do) * self.STEP / (TILE * 2 ** self.z)
        elif do:
            self.zoom(self.z + do)

    def buttons(self, draw, h):
        """Pan arrows, dot (back to bike), + and -, bottom left."""
        for (col, row), do in self.PAD.items():
            x, y, r = (col + 0.5) * self.B, h + (row - 2.5) * self.B, self.B / 2 - 1
            draw.rectangle((x - r, y - r, x + r, y + r), (255, 255, 255), (130, 130, 130))
            if isinstance(do, tuple):
                d = np.array(do)
                side = np.array([-d[1], d[0]])
                draw.polygon([tuple(np.array([x, y]) + q) for q in (6 * d, 5 * side - 4 * d, -5 * side - 4 * d)], (40, 40, 40))
            elif do == "center":
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), (40, 40, 40))
            else:
                draw.line((x - 6, y, x + 6, y), (40, 40, 40), 2)
                if do > 0:
                    draw.line((x, y - 6, x, y + 6), (40, 40, 40), 2)

    def px(self, lat, lon):
        """Pixels on world map at this zoom."""
        return mercator(lat, lon).T * TILE * 2 ** self.z

    def image(self, w, h, bike, yaw, others=(), text=""):
        """(h, w, 3). bike, others: lat, lon. yaw: rad, 0 = east."""
        corner = np.round(self.px(*bike) + self.pan * TILE * 2 ** self.z - [w / 2, h / 2])
        img = Image.new("RGB", (w, h), (221, 221, 221))
        for x in range(int(corner[0] // TILE), int((corner[0] + w) // TILE) + 1):
            for y in range(int(corner[1] // TILE), int((corner[1] + h) // TILE) + 1):
                key = self.z, x, y
                if key not in self.tiles:
                    self.tiles[key] = self.pool.submit(load_tile, *key)
                job = self.tiles[key]
                if job.done() and not job.exception():         # else: gray until it is here
                    img.paste(job.result(), (int(x * TILE - corner[0]), int(y * TILE - corner[1])))
        draw = ImageDraw.Draw(img)
        p = self.line - corner
        near = np.flatnonzero((abs(p - [w / 2, h / 2]) < [w, h]).all(axis=1))
        for part in np.split(near, np.flatnonzero(np.diff(near) > 1) + 1):   # route may leave map and come back
            if len(part) > 1:
                draw.line([tuple(q) for q in p[part]], (31, 95, 208), 5, joint="curve")
        dot = lambda q, r, color: draw.ellipse((q[0] - r, q[1] - r, q[0] + r, q[1] + r), color, (255, 255, 255), 2)
        dot(p[-1], 8, (215, 25, 28))                           # goal
        for q in others:
            dot(self.px(*q) - corner, 7, (255, 115, 13))
        turn = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])   # image y is down
        arrow = np.array([[13, 0], [-9, 8], [-5, 0], [-9, -8]]) @ turn.T + self.px(*bike) - corner
        draw.polygon([tuple(q) for q in arrow], (20, 20, 20), (255, 255, 255))
        for s, x, y, anchor in ((text, 6, 5, "la"), ("© OpenStreetMap", w - 4, h - 4, "rd")):
            draw.rectangle(draw.textbbox((x, y), s, anchor=anchor), (255, 255, 255))
            draw.text((x, y), s, (0, 0, 0), anchor=anchor)
        self.buttons(draw, h)
        return np.asarray(img)


class Map(tk.Canvas):
    def __init__(self, parent, w=480, h=480):
        super().__init__(parent, width=w, height=h, bg="#ddd", highlightthickness=0)
        self.size, self.z, self.center = np.array([w, h]), Z_ONE, mercator(*HOME)
        self.line = []                                         # route, positions
        self.pins, self.tiles, self.jobs = [], {}, {}          # [(letter, color, position)], {(z, x, y): photo, None = failed}, downloads
        self.pool = ThreadPoolExecutor(2)
        self.bind("<Button-1>", self.grab)
        self.bind("<B1-Motion>", self.drag)
        self.bind("<MouseWheel>", self.wheel)
        self.bind("<Destroy>", lambda e: self.pool.shutdown(wait=False, cancel_futures=True))
        self.draw()
        self.poll()

    def show(self, pins):
        """pins: [(letter, color, lat, lon)]. Moves map so all are visible."""
        self.pins = [(s, color, mercator(lat, lon)) for s, color, lat, lon in pins]
        if self.pins:
            p = np.array([q for _, _, q in self.pins])
            span = np.maximum(np.ptp(p, axis=0), 1e-9)
            self.center = (p.min(0) + p.max(0)) / 2
            self.z = int(np.clip(np.log2((self.size - 100) / span / TILE).min(), 2, Z_ONE))
        self.draw()

    def show_line(self, points):
        """Route: [(lat, lon)], empty: none."""
        self.line = [mercator(*q) for q in points]
        self.draw()

    def grab(self, e):
        self.last = np.array([e.x, e.y])

    def drag(self, e):
        now = np.array([e.x, e.y])
        self.center = self.center - (now - self.last) / (TILE * 2 ** self.z)
        self.last = now
        self.draw()

    def wheel(self, e):
        """Zoom, point under mouse stays."""
        z, off = int(np.clip(self.z + np.sign(e.delta), 2, Z_MAX)), np.array([e.x, e.y]) - self.size / 2
        self.center = self.center + off / TILE * (0.5 ** self.z - 0.5 ** z)
        self.z = z
        self.draw()

    def draw(self):
        self.delete("all")
        n, (w, h) = 2 ** self.z, self.size
        corner = self.center * n * TILE - self.size / 2        # px of canvas top left
        (x0, y0), (x1, y1) = (corner // TILE).astype(int), ((corner + self.size) // TILE).astype(int)
        seen = set()
        for x in range(x0, x1 + 1):
            for y in range(max(y0, 0), min(y1, n - 1) + 1):
                key = self.z, x % n, y
                seen.add(key)
                if self.tiles.get(key):
                    px, py = np.array([x, y]) * TILE - corner
                    self.create_image(px, py, image=self.tiles[key], anchor="nw")
                elif key not in self.tiles and key not in self.jobs:
                    self.jobs[key] = self.pool.submit(load_tile, *key)
        for key in [k for k in self.jobs if k not in seen]:    # scrolled away: don't download
            if self.jobs[key].cancel():
                del self.jobs[key]
        if len(self.line) > 1:
            self.create_line(*(np.array(self.line) * n * TILE - corner).ravel().tolist(), fill="#1f5fd0", width=4)
        for s, color, p in self.pins:
            x, y = p * n * TILE - corner
            self.create_oval(x - 11, y - 11, x + 11, y + 11, fill=color, outline="white", width=2)
            self.create_text(x, y, text=s, fill="white", font=("Segoe UI", 10, "bold"))
        if any(k in self.tiles and self.tiles[k] is None for k in seen):
            self.create_text(w / 2, 14, text="some map tiles did not load", fill="#a00")
        t = self.create_text(w - 4, h - 3, text="© OpenStreetMap contributors, search by Esri", anchor="se", font=("Segoe UI", 8))
        self.tag_lower(self.create_rectangle(self.bbox(t), fill="white", outline=""), t)

    def poll(self):
        """Put finished downloads on map."""
        ready = [k for k, job in self.jobs.items() if job.done()]
        for k in ready:
            job = self.jobs.pop(k)
            self.tiles[k] = None if job.exception() else ImageTk.PhotoImage(job.result(), master=self)
        if ready:
            self.draw()
        self.after(POLL, self.poll)


class Search(ttk.Entry):
    """Text field with list of matching places below. get_place(): (name, lat, lon), None until one is picked.
    near(): lat, lon, places around it come first."""

    def __init__(self, parent, place, near, on_pick):
        super().__init__(parent, width=44)
        self.place_, self.near, self.on_pick = place, near, on_pick
        self.picked = None                                     # job that gets position of picked place
        self.insert(0, place[0])
        self.text, self.asked, self.found, self.job = place[0], place[0], [], None   # asked: text of last search
        self.list = tk.Listbox(parent, activestyle="none", exportselection=False)
        self.pool = ThreadPoolExecutor(1)
        self.bind("<KeyRelease>", self.typed)
        self.bind("<Down>", lambda e: self.move(1))
        self.bind("<Up>", lambda e: self.move(-1))
        self.bind("<Return>", lambda e: self.pick(self.list.curselection()[0] if self.list.curselection() else 0))
        self.bind("<Escape>", lambda e: self.list.place_forget())
        self.bind("<FocusIn>", lambda e: self.select_range(0, "end"))
        self.bind("<FocusOut>", lambda e: self.list.place_forget())
        self.list.bind("<Button-1>", self.click)
        self.bind("<Destroy>", lambda e: self.pool.shutdown(wait=False, cancel_futures=True))
        self.poll()

    def get_place(self):
        return self.place_

    def typed(self, _):
        """Text changed: list opens at once, old places stay until new ones arrive."""
        if self.get() == self.text:
            return
        self.text, self.place_, self.picked = self.get(), None, None
        if len(self.text.strip()) < 2:
            self.found, self.asked = [], ""
            self.list.place_forget()
        elif not self.found:
            self.fill(["searching..."])
        self.search()

    def search(self):
        """One search at a time: next one starts when last is back, with newest text."""
        if self.job is None and self.text != self.asked and len(self.text.strip()) >= 2:
            self.asked = self.text
            self.job = self.pool.submit(find, self.text.strip(), self.near())

    def poll(self):
        if self.job and self.job.done():
            job, self.job = self.job, None
            if not (self.place_ or self.picked) and len(self.text.strip()) >= 2:   # else: already picked, or cleared
                self.found = [] if job.exception() else job.result()
                self.fill([p[0] for p in self.found] or ["search failed, internet?" if job.exception() else "nothing found"])
            self.search()
        if self.picked and self.picked.done():
            job, self.picked = self.picked, None
            if job.exception():
                self.fill(["position not found, pick another"])
            else:
                self.place_ = job.result()
                self.on_pick()
        self.after(POLL, self.poll)

    def fill(self, lines):
        self.list.delete(0, "end")
        self.list.insert("end", *lines)
        self.list.config(height=len(lines))
        self.list.place(in_=self, relx=0, rely=1, relwidth=1)
        self.list.tkraise()

    def move(self, step):
        """Arrow keys: highlight next line."""
        if self.found:
            i = self.list.curselection()
            i = int(np.clip(i[0] + step if i else 0, 0, len(self.found) - 1))
            self.list.selection_clear(0, "end")
            self.list.selection_set(i)

    def click(self, e):
        self.pick(self.list.nearest(e.y))
        return "break"                     # keep focus in text field

    def pick(self, i):
        if i < len(self.found):
            self.picked = self.pool.submit(locate, *self.found[i])
            self.text = self.asked = self.found[i][0]
            self.delete(0, "end")
            self.insert(0, self.text)
            self.list.place_forget()
