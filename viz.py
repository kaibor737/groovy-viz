import colorsys
import io
import math
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np
import pygame
import soundcard as sc
from PIL import Image, ImageSequence

SAMPLE_RATE = 48000
FFT_SIZE = 2048
NUM_BARS = 80
FPS = 60
WIDTH, HEIGHT = 1280, 720
WINDOWED_SIZE = (1280, 720)

F_MIN, F_MAX = 30.0, 18000.0

GIF_DIR = Path(__file__).parent / "gifs"
GIF_MAX_SIZE = 360
GIF_DISPLAY_SECONDS = 10.0
INTERNET_IMAGE_EVERY = 4
INTERNET_IMAGE_URL = "https://picsum.photos/{size}"

# Native BPM each loop was authored at; playback is rescaled to the song's BPM.
GIF_NATIVE_BPM = {
    "catjam.gif": 128.0,
    "gandal.gif": 120.0,
    "gandalf-dance.gif": 120.0,
}
DEFAULT_GIF_BPM = 120.0

DOGE_PATH = Path(__file__).parent / "doge.jpg"
DOGE_MAX_SIZE = 200
DOGE_SPEED = 240.0
DOGE_SPEED_STEP = 1.25
DOGE_SPEED_MIN = 0.2
DOGE_SPEED_MAX = 8.0

SPARKLE_COUNT = 90

MADNESS_DURATION = 10.0
MADNESS_FIREWORK_CAP = 28
MADNESS_SHAKE_PEAK = 28.0


class AudioCapture:
    """Capture audio into a rolling FFT_SIZE buffer."""

    def __init__(self):
        self.buffer = np.zeros(FFT_SIZE, dtype=np.float32)
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        chunk = 512
        try:
            speaker = sc.default_speaker()
            mic = sc.get_microphone(id=str(speaker.name), include_loopback=True)
        except Exception:
            mic = sc.default_microphone()
            print("[viz] loopback capture unavailable; using default microphone input")

        with mic.recorder(samplerate=SAMPLE_RATE, blocksize=chunk) as rec:
            while self.running:
                data = rec.record(numframes=chunk)
                mono = data.mean(axis=1).astype(np.float32) if data.ndim == 2 else data.astype(np.float32)
                with self.lock:
                    self.buffer = np.concatenate([self.buffer[len(mono):], mono])

    def snapshot(self):
        with self.lock:
            return self.buffer.copy()

    def stop(self):
        self.running = False


def compute_bars(samples, edges):
    n = len(samples)
    windowed = samples * np.hanning(n)
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)

    num_bars = len(edges) - 1
    bars = np.zeros(num_bars)
    for i in range(num_bars):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if mask.any():
            bars[i] = spectrum[mask].max()

    bars = 20 * np.log10(bars + 1e-9)
    bars = np.clip((bars + 50) / 60, 0, 1)
    return bars


def hsv2rgb(h, s, v):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, max(0.0, min(1.0, s)), max(0.0, min(1.0, v)))
    return int(r * 255), int(g * 255), int(b * 255)


def draw_sunburst(surf, t):
    surf.fill((20, 5, 35))
    cx, cy = WIDTH // 2, HEIGHT // 2
    radius = max(WIDTH, HEIGHT) * 1.4
    n_rays = 24
    rotation = t * 0.12
    for i in range(n_rays):
        a0 = rotation + i * (2 * math.pi / n_rays)
        a1 = rotation + (i + 1) * (2 * math.pi / n_rays)
        if i % 2 == 0:
            col = hsv2rgb(0.07 + 0.03 * math.sin(t * 0.3), 0.7, 0.24)
        else:
            col = hsv2rgb(0.78 + 0.03 * math.sin(t * 0.4), 0.55, 0.13)
        pts = [
            (cx, cy),
            (cx + math.cos(a0) * radius, cy + math.sin(a0) * radius),
            (cx + math.cos(a1) * radius, cy + math.sin(a1) * radius),
        ]
        pygame.draw.polygon(surf, col, pts)

    overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    pulse_r = 220 + 30 * math.sin(t * 1.5)
    pygame.draw.circle(overlay, (15, 0, 25, 110), (cx, cy), int(pulse_r * 2))
    surf.blit(overlay, (0, 0))


def draw_bars(surf, smoothed, peaks, t, area):
    x0, y0, w, h = area
    bw = w / len(smoothed)
    slices = 14
    for i, val in enumerate(smoothed):
        if val <= 0.001:
            continue
        x = x0 + i * bw
        rect_x = int(x) + 1
        rect_w = max(1, int(bw) - 2)
        hue = (i / len(smoothed)) * 0.75 + t * 0.04

        for k in range(slices):
            frac_lo = k / slices
            frac_hi = (k + 1) / slices
            if frac_lo > val:
                break
            top_frac = min(frac_hi, val)
            seg_top_y = y0 + h - top_frac * h
            seg_bot_y = y0 + h - frac_lo * h
            value = 0.45 + 0.55 * top_frac
            col = hsv2rgb(hue, 0.88, value)
            pygame.draw.rect(surf, col, (rect_x, int(seg_top_y), rect_w, int(seg_bot_y - seg_top_y) + 1))

        peak_y = int(y0 + h - peaks[i] * h)
        cap_col = hsv2rgb(hue + 0.5, 0.35, 1.0)
        pygame.draw.rect(surf, cap_col, (rect_x, peak_y - 4, rect_w, 4))


class GifPlayer:
    """Cycles gifs with a random internet image dropped in every Nth slot."""

    def __init__(self, paths, max_size, display_seconds, image_every=INTERNET_IMAGE_EVERY):
        self.gifs = [
            self._load(p, max_size) + (GIF_NATIVE_BPM.get(p.name, DEFAULT_GIF_BPM),)
            for p in paths
        ]
        self.max_size = max_size
        self.display_seconds = display_seconds
        self.image_every = image_every

        self.display_count = 0
        self.gif_cursor = 0
        self.elapsed = 0.0
        self.frame_idx = 0
        self.frame_elapsed = 0.0
        self.current_frames = []
        self.current_durations = []
        self.current_native_bpm = 0.0  # 0 disables tempo scaling (e.g. fetched images)

        self._fetch_lock = threading.Lock()
        self._fetched_bytes = None
        self._fetching = False

        self._start_next_slot()

    @staticmethod
    def _load(path, max_size):
        img = Image.open(path)
        pil_frames, durations_ms = [], []
        for frame in ImageSequence.Iterator(img):
            pil_frames.append(frame.convert("RGBA"))
            durations_ms.append(frame.info.get("duration", 100) or 100)

        avg_ms = sum(durations_ms) / len(durations_ms)
        if avg_ms < 30:
            durations_ms = [150] * len(durations_ms)

        frames, durations = [], []
        for f, d_ms in zip(pil_frames, durations_ms):
            w, h = f.size
            scale = max_size / max(w, h)
            new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
            if new_size != f.size:
                f = f.resize(new_size, Image.LANCZOS)
            surf = pygame.image.fromstring(f.tobytes(), f.size, "RGBA").convert_alpha()
            frames.append(surf)
            durations.append(max(0.02, d_ms / 1000.0))
        return frames, durations

    def _start_next_slot(self):
        self.display_count += 1
        self.elapsed = 0.0
        self.frame_idx = 0
        self.frame_elapsed = 0.0

        is_image_slot = (self.display_count % self.image_every == 0)
        used_image = False
        if is_image_slot:
            surf = self._consume_fetched_image()
            if surf is not None:
                self.current_frames = [surf]
                self.current_durations = [self.display_seconds + 1.0]
                self.current_native_bpm = 0.0
                used_image = True
        if not used_image:
            self._use_gif()

        if (self.display_count + 1) % self.image_every == 0:
            self._spawn_fetch()

    def _use_gif(self):
        if not self.gifs:
            self.current_frames = []
            self.current_durations = []
            self.current_native_bpm = 0.0
            return
        frames, durations, native_bpm = self.gifs[self.gif_cursor]
        self.current_frames = frames
        self.current_durations = durations
        self.current_native_bpm = native_bpm
        self.gif_cursor = (self.gif_cursor + 1) % len(self.gifs)

    def _consume_fetched_image(self):
        with self._fetch_lock:
            data = self._fetched_bytes
            self._fetched_bytes = None
        if data is None:
            return None
        try:
            img = pygame.image.load(io.BytesIO(data)).convert_alpha()
            w, h = img.get_size()
            scale = self.max_size / max(w, h)
            return pygame.transform.smoothscale(
                img, (max(1, int(w * scale)), max(1, int(h * scale)))
            )
        except Exception as e:
            print(f"[viz] failed to decode fetched image: {e}")
            return None

    def _spawn_fetch(self):
        with self._fetch_lock:
            if self._fetching or self._fetched_bytes is not None:
                return
            self._fetching = True
        threading.Thread(target=self._fetch, daemon=True).start()

    def _fetch(self):
        try:
            url = INTERNET_IMAGE_URL.format(size=self.max_size)
            req = urllib.request.Request(url, headers={"User-Agent": "viz/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = resp.read()
            with self._fetch_lock:
                self._fetched_bytes = data
        except Exception as e:
            print(f"[viz] image fetch failed: {e}")
        finally:
            with self._fetch_lock:
                self._fetching = False

    def update(self, dt, song_bpm=0.0):
        if not self.current_frames:
            return
        if len(self.current_frames) > 1:
            # Stretch frame time so loop period maps native_bpm -> song_bpm.
            if self.current_native_bpm > 0 and song_bpm > 0:
                scale = self.current_native_bpm / song_bpm
            else:
                scale = 1.0
            self.frame_elapsed += dt
            while self.frame_elapsed >= self.current_durations[self.frame_idx] * scale:
                self.frame_elapsed -= self.current_durations[self.frame_idx] * scale
                self.frame_idx = (self.frame_idx + 1) % len(self.current_frames)
        self.elapsed += dt
        if self.elapsed >= self.display_seconds:
            self._start_next_slot()

    def current_surface(self):
        if not self.current_frames:
            return None
        return self.current_frames[self.frame_idx]


class DvdDoge:
    """Classic DVD-logo bouncer. Hue cycles on every wall hit."""

    def __init__(self, path, max_size, screen_w, screen_h):
        raw = pygame.image.load(str(path)).convert_alpha()
        w, h = raw.get_size()
        scale = max_size / max(w, h)
        self.base = pygame.transform.smoothscale(raw, (max(1, int(w * scale)), max(1, int(h * scale))))
        self.w, self.h = self.base.get_size()
        self.screen_w = screen_w
        self.screen_h = screen_h
        rng = np.random.default_rng()
        self.x = float(rng.uniform(0, screen_w - self.w))
        self.y = float(rng.uniform(0, screen_h - self.h))
        angle = rng.uniform(math.pi / 6, math.pi / 3)
        sx = 1.0 if rng.random() < 0.5 else -1.0
        sy = 1.0 if rng.random() < 0.5 else -1.0
        self.vx = DOGE_SPEED * math.cos(angle) * sx
        self.vy = DOGE_SPEED * math.sin(angle) * sy
        self.hue = rng.uniform(0, 1)
        self.speed_mult = 1.0

    def nudge_speed(self, factor):
        self.speed_mult = max(DOGE_SPEED_MIN, min(DOGE_SPEED_MAX, self.speed_mult * factor))

    def update(self, dt):
        self.x += self.vx * self.speed_mult * dt
        self.y += self.vy * self.speed_mult * dt
        bx = by = False
        if self.x <= 0:
            self.x = 0; self.vx = abs(self.vx); bx = True
        elif self.x + self.w >= self.screen_w:
            self.x = self.screen_w - self.w; self.vx = -abs(self.vx); bx = True
        if self.y <= 0:
            self.y = 0; self.vy = abs(self.vy); by = True
        elif self.y + self.h >= self.screen_h:
            self.y = self.screen_h - self.h; self.vy = -abs(self.vy); by = True
        if bx or by:
            self.hue = (self.hue + 0.137) % 1.0
        edge = min(self.w, self.h) * 0.18
        corner = False
        if bx and by:
            corner = True
        elif bx and (self.y < edge or self.y + self.h > self.screen_h - edge):
            corner = True
        elif by and (self.x < edge or self.x + self.w > self.screen_w - edge):
            corner = True
        return corner

    def corner_position(self):
        cx = self.x + self.w / 2
        cy = self.y + self.h / 2
        return (cx, cy)

    def draw(self, surf):
        r, g, b = colorsys.hsv_to_rgb(self.hue, 0.7, 1.0)
        tint = self.base.copy()
        tint.fill((int(r * 255), int(g * 255), int(b * 255), 255), special_flags=pygame.BLEND_RGBA_MULT)
        surf.blit(tint, (int(self.x), int(self.y)))


class SparkleField:
    """Drifting twinkly particles for ambient groove."""

    def __init__(self, count, screen_w, screen_h):
        self.screen_w = screen_w
        self.screen_h = screen_h
        rng = np.random.default_rng()
        self.x = rng.uniform(0, screen_w, count).astype(np.float32)
        self.y = rng.uniform(0, screen_h, count).astype(np.float32)
        self.vy = rng.uniform(-40.0, -8.0, count).astype(np.float32)
        self.vx = rng.uniform(-15.0, 15.0, count).astype(np.float32)
        self.size = rng.uniform(2.0, 5.0, count).astype(np.float32)
        self.hue = rng.uniform(0, 1, count).astype(np.float32)
        self.phase = rng.uniform(0, 2 * math.pi, count).astype(np.float32)

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        rng = np.random.default_rng()
        below = self.y < -10
        n = int(below.sum())
        if n:
            self.y[below] = self.screen_h + rng.uniform(0, 60, n).astype(np.float32)
            self.x[below] = rng.uniform(0, self.screen_w, n).astype(np.float32)
        self.x = np.where(self.x < -8, self.screen_w + 8, self.x)
        self.x = np.where(self.x > self.screen_w + 8, -8, self.x)

    def draw(self, surf, t):
        for i in range(len(self.x)):
            twinkle = 0.5 + 0.5 * math.sin(t * 3.0 + self.phase[i])
            h = (self.hue[i] + t * 0.08) % 1.0
            r, g, b = colorsys.hsv_to_rgb(h, 0.55, 0.7 + 0.3 * twinkle)
            sz = max(1, int(self.size[i] * (0.5 + 0.7 * twinkle)))
            pygame.draw.circle(surf, (int(r * 255), int(g * 255), int(b * 255)),
                               (int(self.x[i]), int(self.y[i])), sz)


class BassRings:
    """Concentric rings that pop out of the center on bass hits."""

    def __init__(self, screen_w, screen_h):
        self.cx = screen_w // 2
        self.cy = screen_h // 2
        self.max_r = max(screen_w, screen_h) * 0.9
        self.rings = []
        self.cooldown = 0.0
        self.bass_avg = 0.0

    def update(self, dt, bass_energy, t):
        self.bass_avg = 0.9 * self.bass_avg + 0.1 * bass_energy
        self.cooldown -= dt
        if bass_energy > self.bass_avg + 0.12 and bass_energy > 0.35 and self.cooldown <= 0:
            self.rings.append([20.0, (t * 0.25) % 1.0, 1.0])
            self.cooldown = 0.10
        alive = []
        for ring in self.rings:
            ring[0] += 320.0 * dt
            ring[2] -= 0.55 * dt
            if ring[2] > 0 and ring[0] < self.max_r:
                alive.append(ring)
        self.rings = alive

    def draw(self, surf):
        for radius, hue, alpha in self.rings:
            r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
            size = int(radius * 2) + 12
            ring_surf = pygame.Surface((size, size), pygame.SRCALPHA)
            pygame.draw.circle(ring_surf,
                               (int(r * 255), int(g * 255), int(b * 255), int(255 * alpha)),
                               (size // 2, size // 2), int(radius), width=4)
            surf.blit(ring_surf, (self.cx - size // 2, self.cy - size // 2))


class Firework:
    """Single radial particle burst with gravity + drag."""

    def __init__(self, x, y, hue=None):
        rng = np.random.default_rng()
        n = int(rng.integers(50, 90))
        angles = rng.uniform(0, 2 * np.pi, n).astype(np.float32)
        speeds = rng.uniform(80.0, 420.0, n).astype(np.float32)
        self.x = np.full(n, x, dtype=np.float32)
        self.y = np.full(n, y, dtype=np.float32)
        self.vx = (np.cos(angles) * speeds).astype(np.float32)
        self.vy = (np.sin(angles) * speeds).astype(np.float32)
        self.life = rng.uniform(0.6, 1.5, n).astype(np.float32)
        self.max_life = self.life.copy()
        self.size = rng.uniform(2.0, 5.0, n).astype(np.float32)
        self.hue = float(rng.uniform(0, 1)) if hue is None else float(hue)

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += 260.0 * dt
        decay = max(0.0, 1.0 - 0.6 * dt)
        self.vx *= decay
        self.life -= dt

    def alive(self):
        return bool(np.any(self.life > 0))

    def draw(self, surf):
        for i in range(len(self.x)):
            life = self.life[i]
            if life <= 0:
                continue
            t = float(life / self.max_life[i])
            r, g, b = colorsys.hsv_to_rgb((self.hue + (1 - t) * 0.2) % 1.0, 0.9, 0.5 + 0.5 * t)
            sz = max(1, int(self.size[i] * t))
            pygame.draw.circle(surf, (int(r * 255), int(g * 255), int(b * 255)),
                               (int(self.x[i]), int(self.y[i])), sz)


class CornerMadness:
    """Triggered by doge corner hits — fireworks, strobe, screen shake for 10s."""

    def __init__(self, screen_w, screen_h, duration=MADNESS_DURATION):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.duration = duration
        self.timer = 0.0
        self.active = False
        self.fireworks = []
        self.spawn_cd = 0.0
        self.strobe_phase = 0.0
        self.shake_x = 0.0
        self.shake_y = 0.0
        self.strobe_surf = pygame.Surface((screen_w, screen_h), pygame.SRCALPHA)

    def trigger(self, corner_pos):
        if self.active:
            return
        self.active = True
        self.timer = self.duration
        rng = np.random.default_rng()
        for _ in range(4):
            x = corner_pos[0] + float(rng.uniform(-50, 50))
            y = corner_pos[1] + float(rng.uniform(-50, 50))
            self.fireworks.append(Firework(x, y))

    def update(self, dt):
        rng = np.random.default_rng()
        if self.active:
            self.timer -= dt
            if self.timer <= 0:
                self.active = False
                self.shake_x = self.shake_y = 0.0
            else:
                self.spawn_cd -= dt
                if self.spawn_cd <= 0 and len(self.fireworks) < MADNESS_FIREWORK_CAP:
                    x = float(rng.uniform(60, self.screen_w - 60))
                    y = float(rng.uniform(60, self.screen_h * 0.75))
                    self.fireworks.append(Firework(x, y))
                    self.spawn_cd = float(rng.uniform(0.06, 0.18))
                self.strobe_phase += dt * 22.0
                intensity = (self.timer / self.duration) * MADNESS_SHAKE_PEAK
                self.shake_x = float(rng.uniform(-intensity, intensity))
                self.shake_y = float(rng.uniform(-intensity, intensity))
        else:
            self.shake_x = self.shake_y = 0.0
        for f in self.fireworks:
            f.update(dt)
        self.fireworks = [f for f in self.fireworks if f.alive()]

    def draw_fireworks(self, surf):
        for f in self.fireworks:
            f.draw(surf)

    def draw_strobe(self, surf):
        if not self.active:
            return
        if math.sin(self.strobe_phase) <= -0.2:
            return
        hue = (self.strobe_phase * 0.21) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
        alpha = int(60 + 70 * (math.sin(self.strobe_phase * 1.7) * 0.5 + 0.5))
        self.strobe_surf.fill((int(r * 255), int(g * 255), int(b * 255), alpha))
        surf.blit(self.strobe_surf, (0, 0))

    def shake_offset(self):
        return int(self.shake_x), int(self.shake_y)


class BpmTracker:
    """Spectral-flux onset envelope + autocorrelation tempo estimator with EMA smoothing."""

    ENV_RATE = 60.0          # envelope sample rate (Hz, matches render FPS)
    ENV_SECONDS = 4.0        # rolling envelope window
    BPM_MIN = 55.0
    BPM_MAX = 200.0
    REFRACTORY = 0.20        # min spacing between visual beat pulses
    RECOMPUTE_PERIOD = 0.40  # how often to rerun autocorrelation

    def __init__(self):
        self.env_len = int(self.ENV_RATE * self.ENV_SECONDS)
        self.envelope = deque([0.0] * self.env_len, maxlen=self.env_len)
        self.prev_spectrum = None
        self.env_avg = 0.0
        self.env_var = 0.0
        self.bpm = 0.0
        self.confidence = 0.0
        self.last_beat = -10.0
        self.recompute_cd = 0.0
        # Lag bounds in envelope samples
        self.lag_min = max(2, int(60.0 * self.ENV_RATE / self.BPM_MAX))
        self.lag_max = max(self.lag_min + 1, int(60.0 * self.ENV_RATE / self.BPM_MIN))

    def update(self, dt, t, spectrum):
        if self.prev_spectrum is None or len(self.prev_spectrum) != len(spectrum):
            flux = 0.0
        else:
            diff = spectrum - self.prev_spectrum
            flux = float(np.sum(np.maximum(diff, 0.0)))
        self.prev_spectrum = spectrum.copy()

        self.envelope.append(flux)
        # EMA mean and variance for adaptive thresholding
        self.env_avg = 0.92 * self.env_avg + 0.08 * flux
        dev = flux - self.env_avg
        self.env_var = 0.92 * self.env_var + 0.08 * dev * dev
        std = math.sqrt(self.env_var) + 1e-6

        # Visual beat pulse: peak that's notably above local baseline
        if (
            flux > self.env_avg + 1.6 * std
            and flux > 0.05
            and (t - self.last_beat) >= self.REFRACTORY
        ):
            self.last_beat = t

        self.recompute_cd -= dt
        if self.recompute_cd <= 0:
            self.recompute_cd = self.RECOMPUTE_PERIOD
            self._recompute()

    def _recompute(self):
        env = np.fromiter(self.envelope, dtype=np.float32, count=self.env_len)
        if env.std() < 1e-5:
            return
        env = env - env.mean()
        # Autocorrelation via FFT (faster + cleaner than np.correlate for this size)
        n = 1 << (self.env_len * 2 - 1).bit_length()
        spec = np.fft.rfft(env, n=n)
        acf = np.fft.irfft(spec * np.conj(spec), n=n)[: self.env_len]
        # Normalize by zero-lag
        if acf[0] <= 0:
            return
        acf = acf / acf[0]
        section = acf[self.lag_min : self.lag_max + 1]
        if section.size < 3:
            return
        # Harmonic summation with ±1 sample tolerance. Sampling the ACF on an
        # integer grid means the true peak (at non-integer lag) often falls
        # 0.5 samples off; widening the lookup keeps the fundamental from
        # losing to a sub-harmonic whose multiples happen to align exactly.
        def acf_window(center):
            lo = max(0, center - 1)
            hi = min(acf.size, center + 2)
            return float(acf[lo:hi].max()) if lo < hi else 0.0

        score = np.zeros(section.size, dtype=np.float32)
        for i in range(score.size):
            base_lag = self.lag_min + i
            score[i] = acf_window(base_lag)
            for h, weight in ((2, 0.5), (3, 0.33), (4, 0.25)):
                h_lag = base_lag * h
                if h_lag < acf.size:
                    score[i] += weight * acf_window(h_lag)
        peak_idx = int(np.argmax(score))
        peak_val = float(section[peak_idx])
        peak_lag = self.lag_min + peak_idx
        # Parabolic interpolation for sub-sample precision
        if 0 < peak_idx < section.size - 1:
            a, b, c = section[peak_idx - 1], section[peak_idx], section[peak_idx + 1]
            denom = a - 2 * b + c
            if abs(denom) > 1e-9:
                offset = 0.5 * (a - c) / denom
                peak_lag = peak_lag + float(np.clip(offset, -1.0, 1.0))
        # Confidence = peak relative to baseline magnitude in the searched range
        baseline = float(np.mean(np.abs(section)))
        confidence = peak_val / (baseline + 1e-6)
        if confidence < 1.4 or peak_val < 0.05:
            return

        raw_bpm = 60.0 * self.ENV_RATE / peak_lag

        if self.bpm < 40:
            self.bpm = raw_bpm
        else:
            self.bpm = 0.82 * self.bpm + 0.18 * raw_bpm
        self.confidence = confidence

    def value(self):
        return int(round(self.bpm)) if self.bpm >= 40 else 0

    def beat_pulse(self, t):
        dt = t - self.last_beat
        return max(0.0, 1.0 - dt / 0.18) if dt < 0.18 else 0.0


def draw_bpm(surf, font, tracker, t):
    bpm = tracker.value()
    text = f"BPM  {bpm:>3}" if bpm > 0 else "BPM  ---"
    pulse = tracker.beat_pulse(t)
    hue = (t * 0.1) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.7 + 0.3 * pulse)
    color = (int(r * 255), int(g * 255), int(b * 255))
    rendered = font.render(text, True, color)
    shadow = font.render(text, True, (10, 0, 20))
    pad = 32
    pos = (surf.get_width() - rendered.get_width() - pad, pad)
    dot_r = int(10 + 16 * pulse)
    pygame.draw.circle(surf, color, (pos[0] - 28, pos[1] + rendered.get_height() // 2), dot_r)
    surf.blit(shadow, (pos[0] + 3, pos[1] + 3))
    surf.blit(rendered, pos)


def draw_gif(surf, gif_player, t):
    frame = gif_player.current_surface()
    if frame is None:
        return
    bob = int(math.sin(t * 3.0) * 6)
    rect = frame.get_rect(center=(WIDTH // 2, HEIGHT // 2 + bob))
    surf.blit(frame, rect)


def draw_title(surf, font, t):
    text = "~ * G R O O V Y   S P E C T R U M * ~"
    base = font.render(text, True, (255, 255, 255))
    rainbow = pygame.Surface(base.get_size(), pygame.SRCALPHA)
    bw = rainbow.get_width()
    for x in range(0, bw, 2):
        col = hsv2rgb((x / bw) * 0.85 + t * 0.18, 0.85, 1.0)
        pygame.draw.line(rainbow, col, (x, 0), (x, rainbow.get_height()))
    rainbow.blit(base, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)

    shadow = font.render(text, True, (10, 0, 20))
    pos_x = (WIDTH - base.get_width()) // 2
    wob = math.sin(t * 1.8) * 5
    pos_y = int(20 + wob)
    surf.blit(shadow, (pos_x + 4, pos_y + 4))
    surf.blit(rainbow, (pos_x, pos_y))


def apply_window_size(width, height, doge, sparkles, rings, madness):
    global WIDTH, HEIGHT
    WIDTH, HEIGHT = max(640, int(width)), max(360, int(height))
    if doge is not None:
        doge.screen_w = WIDTH
        doge.screen_h = HEIGHT
        doge.x = min(max(0.0, doge.x), max(0.0, WIDTH - doge.w))
        doge.y = min(max(0.0, doge.y), max(0.0, HEIGHT - doge.h))
    sparkles.screen_w = WIDTH
    sparkles.screen_h = HEIGHT
    rings.cx = WIDTH // 2
    rings.cy = HEIGHT // 2
    rings.max_r = max(WIDTH, HEIGHT) * 0.9
    madness.screen_w = WIDTH
    madness.screen_h = HEIGHT
    madness.strobe_surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)


def create_display(fullscreen, windowed_size):
    if fullscreen:
        info = pygame.display.Info()
        return pygame.display.set_mode((info.current_w, info.current_h), pygame.FULLSCREEN)
    return pygame.display.set_mode(windowed_size, pygame.RESIZABLE)


def main():
    global WIDTH, HEIGHT
    pygame.init()
    fullscreen = sys.platform == "darwin"
    windowed_size = WINDOWED_SIZE
    screen = create_display(fullscreen, windowed_size)
    pygame.display.set_caption("Groovy Scooby Spectrum")
    WIDTH, HEIGHT = screen.get_size()
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("comicsansms", 44, bold=True)
    bpm_font = pygame.font.SysFont("comicsansms", 36, bold=True)

    edges = np.logspace(np.log10(F_MIN), np.log10(F_MAX), NUM_BARS + 1)
    audio = AudioCapture()

    gif_paths = sorted(GIF_DIR.glob("*.gif"))
    gif_player = GifPlayer(gif_paths, GIF_MAX_SIZE, GIF_DISPLAY_SECONDS) if gif_paths else None

    doge = DvdDoge(DOGE_PATH, DOGE_MAX_SIZE, WIDTH, HEIGHT) if DOGE_PATH.exists() else None
    sparkles = SparkleField(SPARKLE_COUNT, WIDTH, HEIGHT)
    rings = BassRings(WIDTH, HEIGHT)
    madness = CornerMadness(WIDTH, HEIGHT)
    bpm_tracker = BpmTracker()
    world = pygame.Surface((WIDTH, HEIGHT)).convert()

    smoothed = np.zeros(NUM_BARS)
    peaks = np.zeros(NUM_BARS)
    peak_vel = np.zeros(NUM_BARS)

    t0 = time.time()
    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        t = time.time() - t0

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_F11:
                    if not fullscreen:
                        windowed_size = screen.get_size()
                    fullscreen = not fullscreen
                    screen = create_display(fullscreen, windowed_size)
                    apply_window_size(*screen.get_size(), doge, sparkles, rings, madness)
                    world = pygame.Surface((WIDTH, HEIGHT)).convert()
                elif ev.key == pygame.K_RIGHT and doge is not None:
                    doge.nudge_speed(DOGE_SPEED_STEP)
                elif ev.key == pygame.K_LEFT and doge is not None:
                    doge.nudge_speed(1.0 / DOGE_SPEED_STEP)
            elif ev.type == pygame.VIDEORESIZE and not fullscreen:
                windowed_size = (ev.w, ev.h)
                screen = create_display(False, windowed_size)
                apply_window_size(ev.w, ev.h, doge, sparkles, rings, madness)
                world = pygame.Surface((WIDTH, HEIGHT)).convert()

        bars = compute_bars(audio.snapshot(), edges)

        rise, fall = 0.55, 0.12
        higher = bars > smoothed
        smoothed[higher] += (bars[higher] - smoothed[higher]) * rise
        smoothed[~higher] += (bars[~higher] - smoothed[~higher]) * fall

        new_peak = smoothed > peaks
        peaks[new_peak] = smoothed[new_peak]
        peak_vel[new_peak] = 0.0
        peak_vel[~new_peak] += 0.5 * dt
        peaks[~new_peak] = np.maximum(
            smoothed[~new_peak],
            peaks[~new_peak] - peak_vel[~new_peak] * dt,
        )

        bass_energy = float(np.mean(smoothed[:8])) if len(smoothed) >= 8 else 0.0

        sparkles.update(dt)
        corner_hit = False
        if doge is not None:
            corner_hit = doge.update(dt)
        rings.update(dt, bass_energy, t)
        bpm_tracker.update(dt, t, bars)
        if corner_hit and doge is not None:
            madness.trigger(doge.corner_position())
        madness.update(dt)

        draw_sunburst(world, t)
        sparkles.draw(world, t)
        if doge is not None:
            doge.draw(world)
        bar_h = int((HEIGHT - 200) * 0.5)
        bar_area = (60, HEIGHT - 60 - bar_h, WIDTH - 120, bar_h)
        draw_bars(world, smoothed, peaks, t, bar_area)
        rings.draw(world)
        if gif_player is not None:
            gif_player.update(dt, bpm_tracker.bpm)
            draw_gif(world, gif_player, t)
        madness.draw_fireworks(world)
        draw_bpm(world, bpm_font, bpm_tracker, t)
        draw_title(world, font, t)

        sx, sy = madness.shake_offset()
        if madness.active:
            screen.fill((0, 0, 0))
        screen.blit(world, (sx, sy))
        madness.draw_strobe(screen)

        pygame.display.flip()

    audio.stop()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
