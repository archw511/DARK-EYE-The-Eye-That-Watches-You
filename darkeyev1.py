import math
import random
import sys
import pygame

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# ==============================================================================
# KARANLIK SURVEILLANCE STİLİ TAM EKRAN ASCII GÖZ - v1 (B&W, pygame-ce)
# Yenilikler (v6):
#   1. 3B kubbeli gerçekçi kornea yansıması (kavisli pencere catchlight + ıslak menisküs)
#   2. Çok harmonikli organik göz bebeği (sfinkter kası) deformasyonu & asimetrik kasılma
#   3. Hafif CCTV / analog kamera paraziti (sensör kumlanması, tarama bandı, satır kayması)
#   4. Balistik anlık bakış sıçramaları (mikro-sakkadlar & paranoyak odak yoklamaları)
# ==============================================================================
WIDTH, HEIGHT = 1280, 720
FPS = 60

# Karanlık matris yoğunluk karakter dizisi (koyudan tam beyaza)
CHARS = " .,:;i1tfLCG08#%@MW"

COLS = 176 if HAS_NUMPY else 128
ROWS = 76 if HAS_NUMPY else 56
CELL_W = WIDTH / COLS
CELL_H = HEIGHT / ROWS

# Göz oranları (ekranı dolduran yakın çekim)
EYE_W = 0.86
EYE_H = 0.56
IRIS_R = 0.305
PUPIL_BASE_R = 0.116

pygame.init()
pygame.display.set_caption("ASCII Eye Tracker v6 - Surveillance B&W (pygame-ce)")
screen = pygame.display.set_mode((WIDTH, HEIGHT))
clock = pygame.time.Clock()

font_size = max(8, int(CELL_H * 1.12))
font = pygame.font.SysFont("consolas,couriernew,dejavusansmono,monospace", font_size, bold=True)

# 28 gri tonu kademesi
LEVELS = 28
NUM_CHARS = len(CHARS)
glyph_cache = [
    [
        font.render(CHARS[c_idx], True, (val, val, val))
        for val in (int((lvl / (LEVELS - 1)) * 255) for lvl in range(LEVELS))
    ]
    for c_idx in range(NUM_CHARS)
]

X_POS = [int(c * CELL_W) for c in range(COLS)]
Y_POS = [int(r * CELL_H) for r in range(ROWS)]

# Yatay matriks / kamera satır çizgileri
scanline_surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
for y in range(0, HEIGHT, max(2, int(CELL_H))):
    pygame.draw.line(scanline_surf, (0, 0, 0, 110), (0, y), (WIDTH, y), 1)


def clamp(v: float, mn: float, mx: float) -> float:
    return mn if v < mn else (mx if v > mx else v)


def hash_1d(n: float) -> float:
    s = math.sin(n * 127.1 + 311.7) * 43758.5453123
    return s - math.floor(s)


def smoothstep_np(e0, e1, x):
    t_val = np.clip((x - e0) / (e1 - e0 + 1e-9), 0.0, 1.0)
    return t_val * t_val * (3.0 - 2.0 * t_val)


# ==============================================================================
# NUMPY VEKTÖREL MATRİKS VE DOKU HARİTALARI
# ==============================================================================
if HAS_NUMPY:
    xs = ((np.arange(COLS, dtype=np.float32) + 0.5) / COLS) * 2.0 - 1.0
    ys = ((np.arange(ROWS, dtype=np.float32) + 0.5) / ROWS) * 2.0 - 1.0
    X_BASE, Y_BASE = np.meshgrid(xs, ys)
    ASPECT = WIDTH / HEIGHT

    # Arka plan statik organik/dijital deri dokusu bileşenleri
    bg_n1 = np.sin(X_BASE * 22.0 + np.cos(Y_BASE * 18.0) * 1.6) * np.cos(Y_BASE * 31.0 - X_BASE * 9.0)
    bg_n2 = np.sin(X_BASE * 67.0 + Y_BASE * 43.0) * 0.5 + np.cos(X_BASE * 113.0 - Y_BASE * 89.0) * 0.5
    ORBIT_R_BASE = np.hypot((X_BASE / EYE_W) * 0.92, Y_BASE / (EYE_H * 1.45))
    BG_SKIN_FIELD = np.clip(
        0.125
        + 0.052 * bg_n1
        + 0.032 * bg_n2
        + 0.068 * np.exp(-(((ORBIT_R_BASE - 1.18) / 0.28) ** 2)),
        0.045,
        0.27,
    ).astype(np.float32)

    # Hücre bazlı statik mikro pürüz
    CELL_JITTER = np.sin(X_BASE * 1297.1 + Y_BASE * 3117.7) * 43758.5453
    CELL_JITTER = ((CELL_JITTER - np.floor(CELL_JITTER) - 0.5) * 0.085).astype(np.float32)

    # Sklera üzerindeki alacalı gölge ve damar haritası
    ABS_U_BASE = np.abs(X_BASE / EYE_W)
    v1 = np.sin(X_BASE * 17.0 + np.sin(Y_BASE * 14.0) * 2.4) * np.cos(Y_BASE * 21.0 + np.cos(X_BASE * 11.0) * 2.0)
    v2 = np.sin(Y_BASE * 44.0 + np.sin(X_BASE * 27.0) * 2.6)
    v3 = np.cos((X_BASE * 32.0 - Y_BASE * 38.0) + np.sin(Y_BASE * 29.0) * 1.8)
    SCLERA_MOTTLE = (0.5 + 0.30 * v1 + 0.20 * v3).astype(np.float32)
    SCLERA_VEINS = (
        np.clip((np.abs(v2) - 0.80) / 0.20, 0.0, 1.0)
        * np.clip((ABS_U_BASE - 0.20) / 0.80, 0.0, 1.0)
    ).astype(np.float32)

    rng = np.random.default_rng(42)


# ==============================================================================
# DURUM DEĞİŞKENLERİ
# ==============================================================================
look_x, look_y = 0.0, 0.0
vel_x, vel_y = 0.0, 0.0
prev_nx, prev_ny = 0.0, 0.0

pupil_scale = 1.0
pupil_target = 1.0
pupil_vel = 0.0
manual_pupil_offset = 0.0
saccade_pupil_pulse = 0.0  # Bakış sıçraması sonrası anlık sfinkter tepkisi

# Organik pupil deformasyon fazları
deform_phase_1 = 0.0
deform_phase_2 = 1.7
deform_phase_3 = 3.4
pupil_squash_x = 1.0
pupil_squash_y = 1.0

# Göz kırpma & kısma
blink_timer = 0.0
next_blink_in = 4.0
blink_amount = 0.0
is_blinking = False
blink_dir = 1

squint_amount = 0.0
squint_target = 0.0

# Anlık bakış sıçramaları (balistik sakkad & odak yoklama sistemi)
micro_timer = 0.0
micro_x, micro_y = 0.0, 0.0

dart_timer = 1.8
dart_hold_timer = 0.0
dart_active = False
dart_x, dart_y = 0.0, 0.0
snap_boost_timer = 0.0  # Sıçrama anında yay sertliğini anlık artırır

# Kamera paraziti durumu
glitch_burst_timer = 2.4
glitch_active_time = 0.0

# Özellik anahtarları
show_hud = True
bloom_on = True
noise_on = True
reflection_on = True
saccades_on = True
invert_bw = False
paused = False

hud_font = pygame.font.SysFont("consolas,couriernew,monospace", 14, bold=False)

t = 0.0
running = True

while running:
    dt = clock.tick(FPS) / 1000.0
    dt = min(dt, 0.05)
    if not paused:
        t += dt

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_SPACE and not is_blinking:
                is_blinking = True
                blink_dir = 1
            elif event.key == pygame.K_h:
                show_hud = not show_hud
            elif event.key == pygame.K_b:
                bloom_on = not bloom_on
            elif event.key == pygame.K_n:
                noise_on = not noise_on
            elif event.key == pygame.K_r:
                reflection_on = not reflection_on
            elif event.key == pygame.K_g:
                saccades_on = not saccades_on
                if not saccades_on:
                    micro_x = micro_y = dart_x = dart_y = 0.0
            elif event.key == pygame.K_i:
                invert_bw = not invert_bw
            elif event.key == pygame.K_p:
                paused = not paused
            elif event.key == pygame.K_q:
                squint_target = 0.38 if squint_target < 0.1 else 0.0
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                pupil_target = 0.58
                squint_target = 0.22
                snap_boost_timer = 0.14
            elif event.button == 3 and not is_blinking:
                is_blinking = True
                blink_dir = 1
            elif event.button == 4:
                manual_pupil_offset = clamp(manual_pupil_offset + 0.08, -0.45, 0.65)
            elif event.button == 5:
                manual_pupil_offset = clamp(manual_pupil_offset - 0.08, -0.45, 0.65)
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                pupil_target = 1.0
                squint_target = 0.0
        elif event.type == pygame.MOUSEWHEEL:
            manual_pupil_offset = clamp(manual_pupil_offset + event.y * 0.08, -0.45, 0.65)

    # Mouse pozisyonu ve ani mouse hızı algılama
    mx, my = pygame.mouse.get_pos()
    nx = (mx / WIDTH) * 2.0 - 1.0
    ny = (my / HEIGHT) * 2.0 - 1.0
    dist_m = math.hypot(nx, ny)
    if dist_m > 1.0:
        nx /= dist_m
        ny /= dist_m

    mouse_delta = math.hypot(nx - prev_nx, ny - prev_ny) / max(dt, 1e-4)
    prev_nx, prev_ny = nx, ny

    # Mouse hızlı hareket ettiğinde anlık balistik yakalama tetikle
    if mouse_delta > 3.2:
        snap_boost_timer = 0.10
        dart_active = False
        dart_x = dart_y = 0.0

    # ==========================================================================
    # ANLIK BAKIŞ SIÇRAMALARI (Balistik Sakkad & Refleks Odak Yoklamaları)
    # ==========================================================================
    if not paused and saccades_on:
        # 1. Keskin mikro-sakkadlar (odak noktası etrafında milisaniyelik sıçramalar)
        micro_timer -= dt
        if micro_timer <= 0.0:
            micro_timer = 0.18 + hash_1d(t * 13.37) * 0.65
            ang = hash_1d(t * 29.71) * math.tau
            mag = 0.004 + hash_1d(t * 43.19) * 0.014
            micro_x = math.cos(ang) * mag
            micro_y = math.sin(ang) * mag * 0.75
            snap_boost_timer = max(snap_boost_timer, 0.06)

        # 2. Belirgin anlık bakış sıçramaları (kısa süreli çevresel yoklama ve geri kilitlenme)
        if dart_active:
            dart_hold_timer -= dt
            if dart_hold_timer <= 0.0:
                dart_active = False
                dart_x, dart_y = 0.0, 0.0
                snap_boost_timer = 0.11
                saccade_pupil_pulse = -0.055  # Odak geri döndüğünde göz bebeği hafif kasılır
        else:
            dart_timer -= dt
            if dart_timer <= 0.0 and mouse_delta < 1.2:
                dart_active = True
                # 75 ms - 190 ms arası çok çevik bakış yoklaması
                dart_hold_timer = 0.075 + hash_1d(t * 19.1) * 0.115
                dart_timer = 1.1 + hash_1d(t * 7.73) * 2.8
                ang = hash_1d(t * 53.9) * math.tau
                # Yatayda daha geniş, dikeyde daha kontrollü gerçekçi göz sıçraması
                amp = 0.035 + (hash_1d(t * 61.3) ** 1.4) * 0.085
                dart_x = math.cos(ang) * amp
                dart_y = math.sin(ang) * amp * 0.55
                snap_boost_timer = 0.11
                saccade_pupil_pulse = 0.045

    if snap_boost_timer > 0.0:
        snap_boost_timer = max(0.0, snap_boost_timer - dt)

    # Göz hareketi (normalde akıcı, sıçrama anında çok yüksek ivmeli balistik kilitlenme)
    max_ox = 0.30
    max_oy = 0.14
    target_x = clamp(nx * max_ox + micro_x + dart_x, -0.34, 0.34)
    target_y = clamp(ny * max_oy + micro_y + dart_y, -0.165, 0.165)

    if snap_boost_timer > 0.0:
        stiffness = 540.0
        damping = 42.0
    else:
        stiffness = 135.0
        damping = 21.0

    vel_x += ((target_x - look_x) * stiffness - vel_x * damping) * dt
    vel_y += ((target_y - look_y) * stiffness - vel_y * damping) * dt
    look_x += vel_x * dt
    look_y += vel_y * dt

    # ==========================================================================
    # ORGANİK GÖZ BEBEĞİ DİNAMİĞİ VE SFİNKTER DEFORMASYONU
    # ==========================================================================
    saccade_pupil_pulse *= math.exp(-8.5 * dt)
    hippus = 0.032 * math.sin(t * 2.05) + 0.016 * math.cos(t * 5.1) + 0.009 * math.sin(t * 9.3)
    gaze_effort = clamp(math.hypot(vel_x, vel_y) * 0.035, 0.0, 0.08)
    desired_pupil = clamp(
        pupil_target + manual_pupil_offset + hippus + saccade_pupil_pulse - gaze_effort,
        0.40,
        1.58,
    )

    # Yaylı organik sfinkter kasılması
    p_acc = (desired_pupil - pupil_scale) * 78.0 - pupil_vel * 14.5
    pupil_vel += p_acc * dt
    pupil_scale += pupil_vel * dt

    squint_amount += (squint_target - squint_amount) * min(1.0, 7.5 * dt)

    if not paused:
        # Kasılma hızına bağlı olarak sfinkter fazları hafif hızlanır
        deform_speed = 1.0 + abs(pupil_vel) * 3.5
        deform_phase_1 += dt * 1.15 * deform_speed
        deform_phase_2 -= dt * 0.82 * deform_speed
        deform_phase_3 += dt * 1.75 * deform_speed

        # Sıçrama yönünde çok hafif organik eliptik esneme
        target_sq_x = 1.0 + clamp(abs(vel_x) * 0.045 - abs(vel_y) * 0.025, -0.06, 0.08)
        target_sq_y = 1.0 + clamp(abs(vel_y) * 0.045 - abs(vel_x) * 0.025, -0.06, 0.08)
        pupil_squash_x += (target_sq_x - pupil_squash_x) * min(1.0, 14.0 * dt)
        pupil_squash_y += (target_sq_y - pupil_squash_y) * min(1.0, 14.0 * dt)

    # Otomatik göz kırpma
    if not paused:
        blink_timer += dt
        if blink_timer >= next_blink_in and not is_blinking:
            is_blinking = True
            blink_dir = 1
            blink_timer = 0.0
            next_blink_in = 3.0 + hash_1d(t * 17.3) * 4.3

        if is_blinking:
            spd = 13.5 if blink_dir > 0 else 8.6
            blink_amount += blink_dir * spd * dt
            if blink_amount >= 1.0:
                blink_amount = 1.0
                blink_dir = -1
            elif blink_amount <= 0.0:
                blink_amount = 0.0
                is_blinking = False

    # Kamera parazit patlaması zamanlayıcısı (ara sıra çok hafif analog sinyal dalgalanması)
    if not paused and noise_on:
        if glitch_active_time > 0.0:
            glitch_active_time = max(0.0, glitch_active_time - dt)
        else:
            glitch_burst_timer -= dt
            if glitch_burst_timer <= 0.0:
                glitch_active_time = 0.06 + hash_1d(t * 31.7) * 0.14
                glitch_burst_timer = 1.8 + hash_1d(t * 14.9) * 3.8
    else:
        glitch_active_time = 0.0

    screen.fill((0, 0, 0))

    effective_close = clamp(blink_amount + squint_amount * (1.0 - blink_amount), 0.0, 1.0)
    lid_open = max(0.015, 1.0 - effective_close)
    pupil_r = PUPIL_BASE_R * pupil_scale
    lid_follow = look_y * 0.28

    if HAS_NUMPY:
        # Hafif kamera satır kayması (sadece parazit anında birkaç rastgele satırda 1-2 hücre jitter)
        if noise_on and glitch_active_time > 0.0:
            row_jitter = np.zeros((ROWS, 1), dtype=np.float32)
            glitch_mask = rng.random((ROWS, 1)) < 0.14
            row_jitter[glitch_mask] = rng.uniform(-0.022, 0.022, size=int(np.sum(glitch_mask))).astype(np.float32)
            X = X_BASE + row_jitter
        else:
            X = X_BASE
        Y = Y_BASE

        U = X / EYE_W
        ABS_U = np.abs(U)
        EYE_ARCH_TOP = np.maximum(0.0, 1.0 - (ABS_U ** 1.85))
        EYE_ARCH_BOT = np.maximum(0.0, 1.0 - (ABS_U ** 1.90))

        # 1. Kapak sınırları ve kalın siyah göz çerçevesi
        upper_inner = -EYE_ARCH_TOP * EYE_H * lid_open + lid_follow * 0.55
        lower_inner = EYE_ARCH_BOT * EYE_H * (0.94 * lid_open) + lid_follow * 0.30

        outer_scale_x = 1.13
        U_OUT = X / (EYE_W * outer_scale_x)
        ABS_U_OUT = np.abs(U_OUT)
        OUT_ARCH_TOP = np.maximum(0.0, 1.0 - (ABS_U_OUT ** 1.78))
        OUT_ARCH_BOT = np.maximum(0.0, 1.0 - (ABS_U_OUT ** 1.82))

        rim_pad_top = 0.14 + 0.05 * lid_open
        rim_pad_bot = 0.12 + 0.04 * lid_open
        upper_outer = -(OUT_ARCH_TOP * (EYE_H * lid_open + rim_pad_top)) + lid_follow * 0.45
        lower_outer = (OUT_ARCH_BOT * (EYE_H * 0.94 * lid_open + rim_pad_bot)) + lid_follow * 0.25

        # Arka plan koyu ASCII matris dokusu
        live_wave = 0.016 * np.sin(Y * 16.0 - t * 1.8 + np.sin(X * 8.0 + t * 0.7))
        bg_val = np.clip(BG_SKIN_FIELD + live_wave + CELL_JITTER * 0.45, 0.04, 0.32)

        dist_to_outer_top = smoothstep_np(upper_outer - 0.05, upper_outer + 0.04, Y)
        dist_to_outer_bot = smoothstep_np(lower_outer + 0.05, lower_outer - 0.04, Y)
        outer_x_fade = smoothstep_np(1.05, 0.88, ABS_U_OUT)
        dark_ring_mask = np.clip(dist_to_outer_top * dist_to_outer_bot * outer_x_fade, 0.0, 1.0)

        brightness = bg_val * (1.0 - 0.96 * dark_ring_mask)

        # 2. Göz İçi Açıklığı & Sklera
        inside_open = (ABS_U < 0.995) & (Y > upper_inner) & (Y < lower_inner)

        inner_top_ao = smoothstep_np(0.0, 0.11, Y - upper_inner)
        inner_bot_ao = smoothstep_np(0.0, 0.10, lower_inner - Y)
        inner_corner_ao = smoothstep_np(0.995, 0.56, ABS_U)
        eye_opening_ao = inner_top_ao * inner_bot_ao * inner_corner_ao

        center_glow = smoothstep_np(0.96, 0.32, ABS_U)
        sclera_raw = (0.34 + 0.62 * center_glow) * (0.68 + 0.36 * SCLERA_MOTTLE)
        sclera_raw = sclera_raw * (1.0 - 0.52 * SCLERA_VEINS)
        sclera_val = np.clip(sclera_raw * eye_opening_ao + CELL_JITTER * 0.75, 0.0, 1.0)

        # 3. 3B Perspektifli İris & Organik Deformasyonlu Göz Bebeği
        gaze_cos_x = math.sqrt(max(0.52, 1.0 - (look_x * 1.55) ** 2))
        gaze_cos_y = math.sqrt(max(0.58, 1.0 - (look_y * 1.80) ** 2))

        dx = ((X - look_x) * (ASPECT * 0.54)) / gaze_cos_x
        dy = ((Y - look_y) * 0.56) / gaze_cos_y
        d = np.hypot(dx, dy)
        angle = np.arctan2(dy, dx)
        norm_d = d / IRIS_R

        # Organik göz bebeği (çok harmonikli canlı sfinkter kası deformasyonu)
        # Düşük frekanslı asimetrik kas gerilimi + orta frekanslı anatomik kıvrımlar + ince pupiller fırfır
        dp_x = dx / pupil_squash_x
        dp_y = dy / pupil_squash_y
        d_pupil = np.hypot(dp_x, dp_y)
        ang_p = np.arctan2(dp_y, dp_x)

        organic_wave = (
            0.048 * np.sin(ang_p * 2.0 + deform_phase_1)
            + 0.042 * np.cos(ang_p * 3.0 + deform_phase_2)
            + 0.030 * np.sin(ang_p * 5.0 - deform_phase_1 * 1.3)
            + 0.024 * np.cos(ang_p * 9.0 + deform_phase_3)
            + 0.032 * np.sin(ang_p * 17.0 + np.sin(ang_p * 4.0 + deform_phase_2) * 1.8)
            + 0.018 * np.cos(ang_p * 27.0 - 0.6)
        )
        # Göz bebeği büyüdükçe veya hızlı kasılırken asimetrik deformasyon hafif belirginleşir
        deform_amp = 0.85 + 0.35 * clamp(abs(pupil_vel), 0.0, 1.0)
        pupil_contour = pupil_r * (1.0 + organic_wave * deform_amp)
        pupil_mask = smoothstep_np(pupil_contour * 0.91, pupil_contour * 1.05, d_pupil)

        # Pupiller kenar halkası (sfinkter kıvrımlarının hemen dışındaki ince organik kabartı)
        sphincter_ridge = np.exp(-(((d_pupil - pupil_contour * 1.09) / (pupil_r * 0.16 + 1e-4)) ** 2)) * 0.24

        # İris lifleri (göz bebeğinin organik deformasyonuna uyum sağlayarak büzülüp açılır)
        radial_warp = angle + 0.09 * np.sin(norm_d * 14.0 + np.cos(angle * 4.0 + deform_phase_1))
        rad_1 = 0.5 + 0.5 * np.sin(radial_warp * 22.0 + np.sin(norm_d * 16.0) * 1.7)
        rad_2 = 0.5 + 0.5 * np.cos(radial_warp * 47.0 - norm_d * 21.0)
        blotch = 0.5 + 0.5 * np.sin(dx * 28.0 + np.cos(dy * 31.0) * 1.9) * np.cos(dy * 24.0 - dx * 19.0)
        iris_tex = 0.40 * rad_1 + 0.28 * rad_2 + 0.32 * blotch

        # Kornea içi içbükey kostik aydınlanma (sağ-alt/sol-alt yönlü kırılma ışığı)
        directional_light = np.clip(0.50 - dx * 0.90 + dy * 0.88, 0.15, 1.18)
        mid_ring_boost = np.exp(-(((norm_d - 0.58) / 0.22) ** 2)) * 0.40

        iris_inner_brightness = (0.15 + 0.56 * iris_tex + mid_ring_boost + sphincter_ridge) * directional_light
        iris_inner_brightness = np.clip(iris_inner_brightness + CELL_JITTER * 1.0, 0.04, 0.95)

        # Kalın simsiyah dış iris hendeği (limbal ring)
        thick_limbal_trench = smoothstep_np(0.76, 0.88, norm_d) * (1.0 - smoothstep_np(1.01, 1.10, norm_d))

        iris_combined = iris_inner_brightness * pupil_mask * (1.0 - 0.97 * thick_limbal_trench)
        iris_lid_shade = smoothstep_np(0.0, 0.08, Y - upper_inner) * smoothstep_np(0.0, 0.07, lower_inner - Y)
        iris_combined *= (0.25 + 0.75 * iris_lid_shade)

        iris_region_alpha = 1.0 - smoothstep_np(0.98, 1.07, norm_d)
        eye_interior = sclera_val * (1.0 - iris_region_alpha) + iris_combined * iris_region_alpha

        # ======================================================================
        # 4. GERÇEKÇİ 3B KUBBELİ KORNEA YANSIMASI (Curved Corneal Catchlight)
        # ======================================================================
        if reflection_on:
            # Kornea kubbesi dışbükey olduğu için ışık kaynağı bakış hızının ~%44'ü kadar kayar (gerçekçi paralaks!)
            cx = (X - look_x * 0.44) * (ASPECT * 0.54)
            cy = (Y - look_y * 0.44) * 0.56
            cr2 = (cx / (IRIS_R * 1.08)) ** 2 + (cy / (IRIS_R * 1.08)) ** 2
            cornea_dome_mask = 1.0 - smoothstep_np(0.88, 1.35, np.sqrt(cr2))

            # Küresel yüzey bükülmesi (pencere yansımasını kornea eğrisine sarar)
            dome_warp = 1.0 + 0.42 * np.minimum(1.4, cr2)
            w_cx = cx * dome_warp
            w_cy = cy * dome_warp

            # Sol-üst kavisli 2x2 pencere catchlight yansıması (pupil-iris sınırına oturur, derinlik katar)
            # Hafif perspektif yamulması ile gerçek cam yüzey yansıması
            win_u = ((w_cx + 0.088) + 0.16 * (w_cy + 0.078)) / 0.046
            win_v = ((w_cy + 0.078) - 0.10 * (w_cx + 0.088)) / 0.038

            # Yumuşatılmış kavisli pencere kenarı (süper-elips)
            win_dist = (np.abs(win_u) ** 3.2 + np.abs(win_v) ** 3.2) ** (1.0 / 3.2)
            win_shape = 1.0 - smoothstep_np(0.76, 1.04, win_dist)

            # Pencere doğraması (ince karanlık artı kayıt çizgileri)
            mullion_x = 1.0 - 0.78 * np.exp(-((win_u / 0.115) ** 2))
            mullion_y = 1.0 - 0.78 * np.exp(-((win_v / 0.125) ** 2))
            # Pencere içi doğal parlaklık gradyanı (üst kısım gökyüzü gibi daha parlak)
            sky_grad = np.clip(1.08 - 0.22 * win_v - 0.12 * win_u, 0.55, 1.25)

            primary_catchlight = win_shape * mullion_x * mullion_y * sky_grad * 1.05
            # Cam kornea etrafındaki yumuşak ıslak ışık halesi (bloom/glare)
            cornea_sheen = np.exp(-(win_u * win_u + win_v * win_v) * 0.55) * 0.22

            # Sağ-alt kavisli ince kornea kenar yansıması (Fresnel rim highlight)
            rim_ang = np.arctan2(cy, cx)
            rim_arc = np.exp(-(((np.sqrt(cr2) - 0.74) / 0.085) ** 2)) * np.exp(-(((rim_ang - 0.68) / 0.52) ** 2)) * 0.44

            # İkincil küçük noktasal yansıma (sağ üst-orta hafif dolgu ışığı)
            pin_d2 = ((w_cx - 0.072) / 0.015) ** 2 + ((w_cy + 0.036) / 0.013) ** 2
            pin_catchlight = np.exp(-pin_d2) * 0.68

            # Alt göz kapağı birleşimindeki ıslak gözyaşı menisküsü şeridi
            meniscus = (
                np.exp(-(((Y - (lower_inner - 0.016)) / 0.011) ** 2))
                * smoothstep_np(0.84, 0.18, ABS_U)
                * (0.34 + 0.22 * np.sin(X * 42.0 + look_x * 12.0) ** 2)
            )

            # Üst kapak yansımayı gerçekçi şekilde örter ve gölgeler
            reflection_occl = smoothstep_np(0.005, 0.055, Y - upper_inner) * smoothstep_np(0.0, 0.03, lower_inner - Y)
            total_reflection = (
                (primary_catchlight + cornea_sheen + rim_arc + pin_catchlight) * cornea_dome_mask * reflection_occl
                + meniscus
            )

            # Kornea yansıması simsiyah göz bebeğinin de üstünde cam gibi parlar
            eye_interior = np.clip(np.maximum(eye_interior, total_reflection * 0.96) + total_reflection * 0.18, 0.0, 1.0)

        brightness = np.where(inside_open, eye_interior, brightness)

        # Kontrast S-Eğrisi
        brightness = np.clip(brightness, 0.0, 1.0)
        brightness = smoothstep_np(0.035, 0.92, brightness)

        # ======================================================================
        # 5. HAFİF KAMERA PARAZİTİ (CCTV Sensör Kumlanması & Tarama Bandı)
        # ======================================================================
        if noise_on:
            # a) Aşağı doğru yavaşça akan hafif analog tarama/hum bandı
            hum_y_1 = ((t * 0.38) % 1.4) * 2.0 - 1.4
            hum_bar = np.exp(-(((Y_BASE - hum_y_1) / 0.16) ** 2)) * 0.038

            # b) Dinamik hafif sensör kumlanması (karanlık gözetleme kamerası dokusu)
            burst_mult = 1.85 if glitch_active_time > 0.0 else 1.0
            sensor_grain = rng.uniform(-0.034, 0.034, size=(ROWS, COLS)).astype(np.float32) * burst_mult

            # c) Parazit anında tek-çift yatay ince parazit çizgisi (tuz-biber / sync cızırtısı)
            if glitch_active_time > 0.0:
                sync_row = int(hash_1d(t * 97.3) * ROWS) % ROWS
                sensor_grain[sync_row, :] += rng.uniform(0.04, 0.16, size=COLS).astype(np.float32)

            # d) Çok hafif sinyal titremesi (flicker)
            flicker = 1.0 + 0.022 * math.sin(t * 37.0) * math.cos(t * 19.0)

            # Simsiyah göz çerçevesinin tam boşluğunu çok bozmadan ama hafif sensör tabanı vererek uygula
            active_signal_mask = 0.35 + 0.65 * smoothstep_np(0.0, 0.12, brightness)
            brightness = np.clip(brightness * flicker + hum_bar * active_signal_mask + sensor_grain * active_signal_mask, 0.0, 1.0)

        # Hızlı karakter çizimi
        active_rows, active_cols = np.where(brightness > 0.016)
        char_indices = (brightness[active_rows, active_cols] * (NUM_CHARS - 1)).astype(np.int32)
        lvl_indices = (brightness[active_rows, active_cols] * (LEVELS - 1)).astype(np.int32)

        blit_list = [
            (glyph_cache[c_i][l_i], (X_POS[col], Y_POS[row]))
            for row, col, c_i, l_i in zip(
                active_rows.tolist(),
                active_cols.tolist(),
                char_indices.tolist(),
                lvl_indices.tolist(),
            )
        ]
        screen.blits(blit_list, doreturn=0)

    else:
        # NumPy yoksa saf Python yedeği
        aspect = WIDTH / HEIGHT
        hum_y_1 = ((t * 0.38) % 1.4) * 2.0 - 1.4
        for r in range(ROWS):
            y = ((r + 0.5) / ROWS) * 2.0 - 1.0
            py = Y_POS[r]
            row_shift = (random.uniform(-0.018, 0.018) if (noise_on and glitch_active_time > 0.0 and random.random() < 0.12) else 0.0)
            for c in range(COLS):
                x = ((c + 0.5) / COLS) * 2.0 - 1.0 + row_shift
                u = x / EYE_W
                abs_u = abs(u)
                u_out = x / (EYE_W * 1.13)
                abs_u_out = abs(u_out)

                b = 0.12 + 0.04 * math.sin(x * 20.0 + y * 25.0)
                out_top = -max(0.0, 1.0 - abs_u_out ** 1.8) * (EYE_H * lid_open + 0.16) + lid_follow * 0.45
                out_bot = max(0.0, 1.0 - abs_u_out ** 1.8) * (EYE_H * 0.94 * lid_open + 0.14) + lid_follow * 0.25
                if abs_u_out < 1.03 and out_top < y < out_bot:
                    b = 0.0

                in_top = -max(0.0, 1.0 - abs_u ** 1.85) * EYE_H * lid_open + lid_follow * 0.55
                in_bot = max(0.0, 1.0 - abs_u ** 1.90) * EYE_H * 0.94 * lid_open + lid_follow * 0.30
                if abs_u < 0.99 and in_top < y < in_bot:
                    dx = (x - look_x) * (aspect * 0.54)
                    dy = (y - look_y) * 0.56
                    d = math.hypot(dx, dy)
                    ang = math.atan2(dy, dx)
                    nd = d / IRIS_R
                    p_cont = pupil_r * (
                        1.0
                        + 0.05 * math.sin(ang * 2.0 + deform_phase_1)
                        + 0.04 * math.cos(ang * 3.0 + deform_phase_2)
                        + 0.03 * math.sin(ang * 15.0)
                    )
                    if d < p_cont:
                        b = 0.0
                    elif nd < 0.82:
                        b = 0.24 + 0.46 * (0.5 + 0.5 * math.sin(ang * 22.0))
                    elif nd < 1.04:
                        b = 0.0
                    else:
                        b = 0.72 * (1.0 - abs_u ** 1.6)

                    if reflection_on:
                        cx = (x - look_x * 0.44) * (aspect * 0.54)
                        cy = (y - look_y * 0.44) * 0.56
                        wu = (cx + 0.088) / 0.044
                        wv = (cy + 0.078) / 0.036
                        if abs(wu) < 1.0 and abs(wv) < 1.0:
                            mul = (0.25 if abs(wu) < 0.13 or abs(wv) < 0.14 else 1.0)
                            b = max(b, 0.95 * mul)

                if noise_on:
                    b += math.exp(-(((y - hum_y_1) / 0.16) ** 2)) * 0.03 + random.uniform(-0.025, 0.025)

                b = clamp(b, 0.0, 1.0)
                if b > 0.02:
                    c_i = int(b * (NUM_CHARS - 1))
                    l_i = int(b * (LEVELS - 1))
                    screen.blit(glyph_cache[c_i][l_i], (X_POS[c], py))

    # Hafif siyah-beyaz glow ve yatay satır çizgileri
    if bloom_on:
        bw, bh = max(1, int(WIDTH * 0.24)), max(1, int(HEIGHT * 0.24))
        s1 = pygame.transform.smoothscale(screen, (bw, bh))
        b1 = pygame.transform.smoothscale(s1, (WIDTH, HEIGHT))
        b1.set_alpha(46)
        screen.blit(b1, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)

    screen.blit(scanline_surf, (0, 0))

    if invert_bw:
        inv = pygame.Surface((WIDTH, HEIGHT))
        inv.fill((255, 255, 255))
        screen.blit(inv, (0, 0), special_flags=pygame.BLEND_SUB)

    if show_hud:
        info = (
            f"FPS:{clock.get_fps():5.1f} | v1 SURVEILLANCE | PUPIL:{pupil_scale:.2f} | "
            f"[R] Cornea:{'ON' if reflection_on else 'OFF'} [G] Saccade:{'ON' if saccades_on else 'OFF'} "
            f"[N] Noise:{'ON' if noise_on else 'OFF'} [B] Glow [Q] Squint [H] HUD"
        )
        hud_surf = hud_font.render(info, True, (150, 150, 150))
        screen.blit(hud_surf, (14, HEIGHT - 24))

    pygame.display.flip()

pygame.quit()
sys.exit()
