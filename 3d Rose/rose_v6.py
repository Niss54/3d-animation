"""
Dotted 3D rose that blooms while rotating  (v6: full bud -> flower bloom)

  pip install numpy scipy matplotlib
  python rose_v6.py            -> live preview window
  python rose_v6.py --save     -> writes rose.mp4   (needs ffmpeg installed)
  python rose_v6.py --fast     -> smaller/faster (720x900), combine with --save if you like
  python rose_v6.py --png 200  -> save one frame (frame 200) as rose_frame.png
"""
import sys, subprocess
import numpy as np
from scipy.ndimage import gaussian_filter, minimum_filter, zoom

FAST = "--fast" in sys.argv
K = 1.0 if FAST else 1.5                  # resolution factor
W, H = int(720 * K), int(900 * K)
FRAMES = 390                              # 13 s at 30 fps
SCALE = 224 * K
CX, CY = W / 2, H * 0.355
ELEV = 0.42                               # camera looks slightly down into the cup
smooth = lambda t: t * t * (3 - 2 * t)
rng = np.random.default_rng(5)

# ======================================================================
# PETALS: every petal is a curved patch of a (stretched) spherical shell.
# Inner layers are small and tall, outer layers wide and low -> bowl shape.
# ======================================================================
LAYERS = 6
GOLD = np.deg2rad(137.5)
petal_list, a0 = [], 0.0
for l in range(LAYERS):
    t = l / (LAYERS - 1)
    n = 3 if l < 2 else (4 if l < 4 else 5)
    for k in range(n):
        alpha = a0 + 2 * np.pi * k / n + 0.18 * rng.standard_normal()
        petal_list.append((t, alpha, np.pi / n * 1.40, int(520 + 1150 * t ** 1.2)))
    a0 += GOLD

cols = [[] for _ in range(6)]
for t, alpha, beta, npts in petal_list:
    u = rng.random(npts) ** 0.8
    v = rng.uniform(-1, 1, npts)
    e = rng.random(npts)
    side = e < 0.07
    top = (e >= 0.07) & (e < 0.17)
    v = np.where(side, np.sign(rng.random(npts) - 0.5), v)
    u = np.where(top, 1.0, u)
    for c, arr in zip(cols, (np.full(npts, t), np.full(npts, alpha), np.full(npts, beta), u, v,
                             (side | top).astype(float))):
        c.append(arr)
T, AL, BE, U, V, EDGE = [np.concatenate(c) for c in cols]
NPET = len(T)

UE = U * (1 - 0.18 * V ** 2)                      # rounded petal tips
WS = 0.35 + 0.65 * np.sqrt(UE)                    # petals narrow toward the base
PSI = AL + V * BE * WS
R_L = 0.30 + 0.56 * T ** 0.9                      # shell radius
STRETCH = 0.88 + 0.90 * (1 - T) ** 1.2             # inner petals taller
PHI0 = 0.28
PHI_CLOSED = 2.55 - 0.30 * T                      # bud: petals wrap over the top
PHI_OPEN = 2.25 - 0.85 * T ** 0.8                 # open: outer petals lay back
FLARE = 0.34 * T ** 1.1                           # outer petal lips curl outward
RIPPLE = rng.uniform(0, 6.28, NPET)

bright = 0.55 + 0.45 * rng.random(NPET)
SPARK = rng.random(NPET) < 0.03

def petals(b):
    bl = smooth(np.clip(1.8 * b - 0.8 * (1 - T), 0, 1))     # outer petals open first
    phimax = PHI_CLOSED + (PHI_OPEN - PHI_CLOSED) * bl
    phi = PHI0 + UE * (phimax - PHI0)
    s, c = np.sin(phi), np.cos(phi)
    g = 0.40 + 0.60 * bl                                    # bud is small, flower is big
    st = STRETCH * (1.30 - 0.30 * bl)                       # bud is tall and slim
    rho = R_L * g * s
    z = R_L * g * st * (np.cos(PHI0) - c)
    lip = np.clip((UE - 0.72) / 0.28, 0, 1)
    rho = rho + FLARE * bl ** 1.5 * lip ** 1.6                     # curled lip
    z = z + 0.05 * T * bl * lip + 0.035 * T * np.sin(4 * PSI + RIPPLE) * lip * bl ** 2
    P = np.stack([rho * np.cos(PSI), rho * np.sin(PSI), z], 1)
    nrm = np.stack([s * np.cos(PSI), s * np.sin(PSI), -c / st], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return P, nrm, g

# ======================================================================
# STEM, SEPALS, LEAVES, TENDRIL
# ======================================================================
def stem_x(z): return 0.06 * np.sin(-z * 1.4)

NS = 3600
sz = -0.10 - 1.95 * rng.random(NS)
a = rng.random(NS) * 2 * np.pi
STEM = np.stack([stem_x(sz) + 0.034 * np.cos(a), 0.034 * np.sin(a), sz], 1)

SEP_U, SEP_AZ, SEP_V = [], [], []
for k in range(5):
    SEP_U.append(rng.random(260)); SEP_V.append(rng.uniform(-1, 1, 260))
    SEP_AZ.append(np.full(260, 2 * np.pi * k / 5 + 0.3))
SEP_U, SEP_AZ, SEP_V = map(np.concatenate, (SEP_U, SEP_AZ, SEP_V))

def sepals(b):
    sb = smooth(np.clip((b - 0.10) * 2.0, 0, 1))              # sepals open early, fold down
    u = SEP_U
    w = 0.11 * np.sin(np.pi * u ** 0.6) * SEP_V
    rr = 0.09 + 0.72 * u * (0.28 + 0.72 * sb)
    ang = SEP_AZ + w / (rr + 0.05)
    z = (-0.04 + 0.16 * u ** 2 * sb - 0.30 * u * sb
         + (0.10 + 0.55 * u) * (1 - sb))
    return np.stack([rr * np.cos(ang), rr * np.sin(ang), z], 1)

RECEPT = rng.standard_normal((700, 3)) * [0.10, 0.10, 0.06] + [0, 0, -0.08]
NSEP = len(SEP_U)

def leaf(az, z0, length, width, n=2600):
    u = rng.random(n); v = rng.uniform(-1, 1, n)
    edge = rng.random(n) < 0.12
    v = np.where(edge, np.sign(v), v)
    vein = rng.random(n) < 0.09
    sv = rng.random(n) < 0.12
    v = np.where(vein, 0.0, v)
    v = np.where(sv, np.sign(v) * np.clip(u * 1.1, 0, 1) * 0.85, v)
    shape = np.sin(np.pi * u ** 0.7) * (1 + 0.07 * np.sin(38 * u))
    d = np.array([np.cos(az), np.sin(az), 0]); p = np.array([-np.sin(az), np.cos(az), 0])
    P = np.array([stem_x(z0), 0, z0]) + (u * length)[:, None] * d + (v * width * shape)[:, None] * p
    P[:, 2] += 0.55 * u - 0.85 * u ** 2 - 0.12 * np.abs(v) * shape
    br = 0.55 + 0.45 * rng.random(n) + 0.6 * (edge | vein)
    return P, br

lv = [leaf(2.85, -0.80, 1.05, 0.36), leaf(0.20, -1.20, 1.00, 0.34),
      leaf(2.35, -1.60, 0.85, 0.28), leaf(-0.55, -0.45, 0.60, 0.22, 1400)]
LEAF = np.concatenate([x[0] for x in lv]); LEAF_B = np.concatenate([x[1] for x in lv])

# animated swirl: a glowing comet-like arc that circles the stem, widens and fades
NT = 2800
TS = np.sort(rng.random(NT))
TJ = 0.004 * rng.standard_normal((NT, 3))

def swirl(f):
    tau = (f - 0.30 * FRAMES) / (0.62 * FRAMES)
    if tau <= 0 or tau >= 1:
        return None, None
    env = np.sin(np.pi * tau) ** 0.6
    head = 2 * np.pi * 1.5 * tau + 0.8
    tail = np.pi * (0.9 + 1.3 * np.sin(np.pi * tau))
    th = head - TS * tail
    rad = (0.14 + 0.62 * smooth(tau)) * (0.75 + 0.25 * (1 - TS))
    zc = -1.15 + 0.55 * tau
    P = np.stack([stem_x(zc) + rad * np.cos(th), rad * np.sin(th) * 0.8,
                  zc + 0.10 * rad * np.sin(th) + 0.12 * TS], 1) + TJ
    fade = (1 - TS) ** 1.3 * env
    keep = fade > 0.04
    col = np.stack([0.32 * fade, 1.9 * fade, 0.57 * fade], 1)
    return P[keep], col[keep]

G_PTS = np.concatenate([STEM, RECEPT, LEAF])
g_b = np.concatenate([0.75 + 0.25 * rng.random(NS), 0.65 + 0.35 * rng.random(len(RECEPT)),
                      LEAF_B])
G_COL = np.stack([0.10 * g_b, 1.0 * g_b, 0.20 * g_b], 1)
NG = len(G_PTS)

# floating dots
M = 280
D0 = np.stack([rng.uniform(-1.9, 1.9, M), rng.uniform(-1.9, 1.9, M), rng.uniform(-0.6, 2.6, M)], 1)
D_SPEED = rng.uniform(0.004, 0.012, M); D_PH = rng.random(M) * 6.28
D_GREY = rng.random(M) < 0.18

# ======================================================================
# RENDERING
# ======================================================================
LIGHT = np.array([-0.40, -0.55, 0.75]); LIGHT /= np.linalg.norm(LIGHT)

def cam(P, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    x = P[:, 0] * c - P[:, 1] * s
    y = P[:, 0] * s + P[:, 1] * c
    ce, se = np.cos(ELEV), np.sin(ELEV)
    return x, y * ce - P[:, 2] * se, y * se + P[:, 2] * ce        # right, depth, up

def project(P, yaw):
    x, depth, up = cam(P, yaw)
    f = 1 / (1 + 0.10 * depth)
    return CX + x * f * SCALE, CY - up * f * SCALE, depth

def deposit(acc, ix, iy, col, w):
    ok = (ix >= 0) & (ix < W - 1) & (iy >= 0) & (iy < H - 1)
    idx = iy[ok] * W + ix[ok]
    for c in range(3):
        acc[..., c] += np.bincount(idx, weights=(col[:, c] * w)[ok], minlength=W * H).reshape(H, W)

def frame(f):
    r = np.random.default_rng(1000 + f)
    global ELEV
    b = smooth(min(f / (FRAMES * 0.68), 1.0))
    ELEV = 0.20 + 0.22 * b                                   # camera tilts up to look into the flower
    yaw = 0.7 + f * 2 * np.pi * 0.80 / FRAMES

    # --- geometry + lighting
    Pp, Np, gp = petals(b)
    Pp = Pp + 0.004 * r.standard_normal(Pp.shape)
    nx, nd, nu = cam(Np, yaw)
    diff = np.abs(nx * LIGHT[0] + nd * LIGHT[1] + nu * LIGHT[2])
    pb = (bright * (0.30 + 1.05 * diff) * (0.60 + 0.40 * UE) + 0.55 * EDGE) * (0.65 + 0.35 * gp)
    pcol = np.stack([0.95 * pb, 0.04 * pb + 0.10 * SPARK, 0.07 * pb + 0.10 * SPARK], 1)
    pcol[SPARK] += 0.35

    Sp = sepals(b)
    sc = np.stack([0.10 * 0.9 * np.ones(NSEP), 0.9 * np.ones(NSEP), 0.18 * np.ones(NSEP)], 1)
    sc = sc * (0.6 + 0.4 * r.random(NSEP))[:, None]
    P = np.concatenate([Pp, Sp, G_PTS]); C = np.concatenate([pcol, sc * (0.55 + 0.25 * b), G_COL * (0.55 + 0.20 * b)])
    Ts, Tc = swirl(f)
    if Ts is not None:
        P = np.concatenate([P, Ts]); C = np.concatenate([C, Tc])
    sx, sy, depth = project(P, yaw)
    ix, iy = sx.astype(int), sy.astype(int)

    # --- depth buffer: dots hidden behind nearer dots are dimmed (gives a solid look)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    order = np.argsort(-depth)
    order = order[ok[order]]
    zb = np.full(W * H, 1e3)
    zb[iy[order] * W + ix[order]] = depth[order]                  # nearest written last
    zmin = minimum_filter(zb.reshape(H, W), size=int(9 * K))
    occ = depth - zmin[np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)]
    vis = np.clip(1.0 - (occ - 0.03) / 0.10, 0.12, 1.0)
    shade = (0.78 + 0.22 * np.clip(-depth / 1.2, -1, 1)) * vis

    acc = np.zeros((H, W, 3))
    deposit(acc, ix, iy, C, shade)

    # floating dots
    d = D0.copy()
    d[:, 2] = (d[:, 2] + 0.6 + f * D_SPEED * 8) % 3.2 - 0.6
    d[:, 0] += 0.10 * np.sin(f * 0.03 + D_PH)
    dsx, dsy, _ = project(d, 0.3)
    tw = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(f * 0.11 + D_PH * 3))
    dc = np.where(D_GREY[:, None], np.array([0.55, 0.55, 0.6]), np.array([1.0, 0.16, 0.22])) * tw[:, None]
    dacc = np.zeros((H, W, 3))
    deposit(dacc, dsx.astype(int), dsy.astype(int), dc, np.ones(M) * 1.2)

    # --- dots + glow
    sig = 0.95 * K
    dots = gaussian_filter(acc + dacc, (sig, sig, 0)) * (2 * np.pi * sig ** 2) * 0.95
    lo = acc[::4, ::4]
    glow = gaussian_filter(lo, (2.2 * K, 2.2 * K, 0))
    glow = zoom(glow, (4, 4, 1), order=1)[:H, :W]
    glow = np.pad(glow, ((0, H - glow.shape[0]), (0, W - glow.shape[1]), (0, 0)))
    out = dots + 3.2 * glow
    out = 1 - np.exp(-out * 1.25)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)

# ======================================================================
def save_video(path="rose.mp4"):
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "17",
                          "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for f in range(FRAMES):
        p.stdin.write(frame(f).tobytes())
    p.stdin.close(); p.wait()
    print("saved", path)

if __name__ == "__main__":
    if "--save" in sys.argv:
        save_video()
    elif "--png" in sys.argv:
        import matplotlib.pyplot as plt
        n = int(sys.argv[sys.argv.index("--png") + 1])
        plt.imsave("rose_frame.png", frame(n))
    else:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        fig = plt.figure(figsize=(W / 150, H / 150), facecolor="black")
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
        im = ax.imshow(frame(0))
        anim = FuncAnimation(fig, lambda f: [im.set_data(frame(f)), im][1:], frames=FRAMES, interval=33, blit=True)
        plt.show()
