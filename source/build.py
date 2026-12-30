"""Builds the 15 weather icons: one cloud picture (src/cloud.png, transparent) plus sun, moon, rain, snow, hail, lightning,
wind, fog and sign, which are all computed here. No other picture is used."""
import numpy as np, os, sys
from scipy.ndimage import gaussian_filter, zoom, map_coordinates
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f'{HERE}/png', exist_ok=True); W, H = 704, 600
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
sm = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))

def field(h, w, cell, seed, octaves=6, gain=.55, sx=1):
    rng = np.random.default_rng(seed); out = np.zeros((h, w)); amp = 1
    for o in range(octaves):
        c = cell/2**o
        if c < 1.5: break
        g = rng.standard_normal((int(h/c)+5, int(w/c/sx)+5)); u = np.mgrid[0:h, 0:w].astype(float)
        out += amp*map_coordinates(g, [u[0]/c+1.5, u[1]/c/sx+1.5], order=3); amp *= gain
    return out/out.std()

def layer(rgb, a): a = np.clip(a, 0, 1)[..., None]; return np.concatenate([np.clip(np.broadcast_to(rgb, (H, W, 3)), 0, 1)*a, a], 2)
def over(*ls):
    o = ls[0]
    for l in ls[1:]: o = o + l*(1-o[..., 3:])
    return o

# ---------- cloud ----------
C = Image.open(f'{HERE}/src/cloud.png').convert('RGBa')
def cloud(x, foot, w, flip=False, tone=(1, 1, 1), gamma=1.):
    """x: left edge, foot: lower edge, w: width"""
    c = C.transpose(Image.FLIP_LEFT_RIGHT) if flip else C
    h = round(C.height*w/C.width); c = c.resize((w, h), Image.LANCZOS)
    big = Image.new('RGBa', (W, H)); big.paste(c, (x, foot-h)); p = np.asarray(big, float)/255; a = p[..., 3:]
    rgb = np.where(a > 0, p[..., :3]/np.maximum(a, 1e-3), 0).clip(0, 1)**gamma*np.array(tone); return np.concatenate([rgb*a, a], 2)
STORM = dict(tone=(.66, .70, .80), gamma=1.25); GREY = dict(tone=(.86, .89, .96), gamma=1.1)

# ---------- sun ----------
def sun(cx, cy, r):
    n = 420; v, u = np.mgrid[-1:1:n*1j, -1:1:n*1j]; q = np.hypot(u, v); z = np.sqrt(np.clip(1-q*q, 0, 1))
    lon, lat = np.arctan2(u, z), np.arcsin(np.clip(v, -1, 1)); S = 700
    base = lambda cell, seed, o=6, g=.6: field(S, S, cell, seed, o, g)
    wx, wy = base(120, 1, 4), base(120, 2, 4); X = (lon/np.pi+.5)*S*.8+70; Y = (lat/np.pi+.5)*S*.8+70
    at = lambda f, k=0: map_coordinates(f, [Y + k*map_coordinates(wy, [Y, X], order=1), X + k*map_coordinates(wx, [Y, X], order=1)], order=1, mode='reflect')
    gran = 1-np.abs(at(base(34, 3, 5, .65), 9))*.9; big = at(base(150, 4, 5, .55), 14); fine = at(base(13, 5, 3, .7), 4)
    heat = .64 + .15*gran + .12*big + .045*fine
    for a, b, s in ((-.42, .24, .060), (-.33, .28, .035), (.46, -.30, .050)):
        heat -= .55*np.exp(-(((u-a)/1.25)**2 + (v-b)**2)/s**2)
    heat = heat*(.50+.50*z**.55); heat = np.clip(heat, 0, 1)
    ks = [0, .22, .42, .60, .78, 1]; col = np.stack([np.interp(heat, ks, c) for c in ([.30, .72, .95, 1, 1, 1], [.05, .20, .43, .66, .87, .98], [.0, .02, .05, .14, .42, .82])], 2)
    a = sm(1.0, .985, q); d = Image.fromarray((np.dstack([col*a[..., None], a])*255).astype(np.uint8), 'RGBa').resize((2*r, 2*r), Image.LANCZOS)
    big_ = Image.new('RGBa', (W, H)); big_.paste(d, (cx-r, cy-r)); disc = np.asarray(big_, float)/255
    dd = np.hypot(xx-cx, yy-cy)/r; an = np.arctan2(yy-cy, xx-cx); ring = field(1, 720, 60, 8, 5, .7)[0]; ring = ring*np.hanning(720)**.3
    rag = np.interp((an/np.pi+1)*359.5, np.arange(720), gaussian_filter(ring, 3, mode='wrap'))
    e = np.clip(dd-1, 0, 9); al = .85*np.exp(-e/.045) + .50*np.exp(-e/(.16+.035*np.clip(rag, -2, 2))); al *= sm(.78, .30, e)
    m = np.clip(e/.35, 0, 1)[..., None]; glow = layer(np.array((1, .66, .22))*(1-m) + np.array((.95, .36, .06))*m, np.clip(al, 0, .9))
    return over(disc, glow)

# ---------- moon ----------
SEAS = [(-16, 33, 19, 17), (17.5, 28, 10.5, 10), (31, 8.5, 13, 11), (59, 17, 8, 6.5), (51, -8, 8, 12), (35, -15, 5.5, 5.5), (-17, -21, 12, 9), (-38.6, -24, 6.5, 6.5),
        (-23, -10, 7, 6), (-55, 20, 14, 24), (-46, 0, 15, 11), (-30, 7, 10, 8), (-20, 57, 22, 4), (18, 56, 18, 4), (3.6, 13, 5, 4.5), (0, 2, 6, 3), (-55, 50, 12, 6)]
RAYS = [(-11, -43, 1.5, 62, .55), (-20, 9.6, 2.0, 15, .55), (-38, 8, 1.1, 10, .5), (-47.5, 23.7, 1.4, 6, .8), (61, -9, 1.8, 9, .3), (46.8, 16, 1, 8, .5), (39, -72, 1.6, 14, .3), (-1, 74, 1.5, 16, .35)]
def moon(cx, cy, r, phase=52):
    n = 520; v, u = np.mgrid[-1:1:n*1j, -1:1:n*1j]; q = np.hypot(u, v); z = np.sqrt(np.clip(1-q*q, 0, 1)); y = -v
    lon, lat = np.degrees(np.arctan2(u, z)), np.degrees(np.arcsin(np.clip(y, -1, 1))); f1, f2 = field(n, n, 70, 21, 6, .6), field(n, n, 70, 22, 6, .6)
    lo, la = lon+3.6*f1, lat+3.6*f2; sea = np.full((n, n), -9.)
    for a, b, p, t in SEAS: sea = np.maximum(sea, (1-np.hypot((lo-a)/p, (la-b)/t))*min(p, t)/8)
    dark = gaussian_filter(sm(-.22, .42, sea), 5)*(.86+.17*field(n, n, 60, 23, 6, .65)); hi = field(n, n, 40, 24, 6, .7); alb = .77 + .040*hi + .03*field(n, n, 9, 25, 3)
    alb = alb*(1-.54*np.clip(dark, 0, 1.1)); vec = lambda a, b: np.array((np.cos(np.radians(b))*np.sin(np.radians(a)), np.sin(np.radians(b)), np.cos(np.radians(b))*np.cos(np.radians(a))))
    P = np.stack([u, y, z], 2); rng = np.random.default_rng(5)
    for a, b, s, reach, k in RAYS:
        c = vec(a, b); g = np.degrees(np.arccos(np.clip(P@c, -1, 1))); e = np.cross(c, (0, 1, 0)); e /= np.linalg.norm(e); t = np.arctan2(P@np.cross(e, c), P@e)
        ang = sum(rng.uniform(.4, 1)*np.exp(-((np.angle(np.exp(1j*(t-w))))/rng.uniform(.035, .11))**2) for w in rng.uniform(-np.pi, np.pi, 13))
        alb += k*.34*np.exp(-g/reach*1.7)*np.clip(ang, 0, 1.2)*(g > s) + k*.42*np.exp(-(g/(s*2.4))**2)
    alb -= .22*np.exp(-(np.hypot((lon+9)/3.4, (lat-51.6)/2.2))**4) + .22*np.exp(-(np.hypot((lon+68)/3, (lat+5)/5))**4)
    L = np.array((np.sin(np.radians(phase)), .10, np.cos(np.radians(phase)))); L /= np.linalg.norm(L); hgt = np.zeros((n, n))
    for _ in range(620):                                   # small craters, fewer in the seas
        c = rng.normal(size=3); c[2] = abs(c[2]); c /= np.linalg.norm(c); i, j = int((1-c[1])/2*(n-1)), int((c[0]+1)/2*(n-1))
        if dark[i, j] > .5 and rng.random() < .85: continue
        s = min(.0085*rng.pareto(1.9)+.009, .062); g = np.arccos(np.clip(P@c, -1, 1))/s
        hgt += s*(np.where(g < 1, .55*(g**2-1)+.16, .16*np.exp(-((g-1)/.28)**2)))*(g < 2.2)
    gy, gx = np.gradient(gaussian_filter(hgt + .0035*hi, .7), 2/n); N = P.copy(); N[..., 0] -= gx*z*.55; N[..., 1] += gy*z*.55; N /= np.linalg.norm(N, axis=2, keepdims=True)
    mu = np.clip(N@L, 0, 1); lit = np.clip(mu**.62*1.12, 0, 1.1); g = np.clip(alb*lit, 0, 1)
    a = sm(1, .985, q); shade = sm(-.02, .22, P@L); opa = a; col = np.stack([g*1.0, g*.985, g*.95], 2) + (1-shade)[..., None]*np.array((.030, .035, .050))
    d = np.dstack([np.clip(col, 0, 1)*opa[..., None], opa]); d = Image.fromarray((d*255).astype(np.uint8), 'RGBa').resize((2*r, 2*r), Image.LANCZOS)
    big = Image.new('RGBa', (W, H)); big.paste(d, (cx-r, cy-r)); disc = np.asarray(big, float)/255
    dd = np.hypot(xx-cx, yy-cy)/r; side = .5+.5*((xx-cx)/np.maximum(np.hypot(xx-cx, yy-cy), 1)); glow = layer((.80, .86, 1), .34*np.exp(-np.clip(dd-1, 0, 9)/.075)*sm(.45, .1, dd-1)*(dd > .97)*side)
    return over(disc, glow)

# ---------- what falls ----------
def under(x, seed=0):                                      # the lower edge of the cloud
    return FOOT-10+6*np.sin(x/37+seed)
def rain(n, x0, x1, y1, seed=1, ln=(38, 78), w=2.5, lean=-.07, alpha=.85):
    rng = np.random.default_rng(seed); al = np.zeros((H, W)); xs = np.linspace(x0, x1, n)+rng.uniform(-9, 9, n); rows = max(2, round(n/24))
    for i, x in enumerate(xs):
        l = rng.uniform(*ln); lane = (i*7 % 11)/10; y = under(x)+(y1-under(x)-l)*lane*rng.uniform(.75, 1); a = alpha*rng.uniform(.5, 1)
        i0, i1 = int(max(0, x-14)), int(min(W, x+14)); X, Y = xx[:, i0:i1], yy[:, i0:i1]; t = (Y-y)/l; d = np.abs(X-x-lean*(Y-y)); ww = w*(.35+.75*np.clip(t, 0, 1))
        k = np.clip((ww-d)/1.6+.5, 0, 1)*np.where((t >= 0) & (t <= 1), np.clip(t, 0, 1)**.9, 0); drop = np.clip((w*1.25-np.hypot(d, (Y-y-l)*.6))/1.6+.5, 0, 1)
        al[:, i0:i1] = np.maximum(al[:, i0:i1], a*np.maximum(k*.8, drop))
    return layer((.86, .92, 1), al)

def crystal(cx, cy, r, turn, w):
    X, Y = xx-cx, yy-cy; an = np.arctan2(Y, X)+turn; q = np.hypot(X, Y); s = np.pi/3; f = np.abs((an % s)-s/2); f = s/2-f         # folded into one half arm
    x, y = q*np.cos(f), q*np.sin(f); out = np.where(x < r, y, np.hypot(x-r, y)); 
    for k, l in ((.42, .30), (.68, .24)):
        ax, ay = k*r, 0; t = np.clip(((x-ax)*.5+(y-ay)*.866)/(l*r), 0, 1); out = np.minimum(out, np.hypot(x-ax-t*l*r*.5, y-ay-t*l*r*.866))
    return np.clip((w-out)/1.5+.5, 0, 1)*(q < r*1.2)
def scatter(n, x0, x1, y1, gap, seed):
    rng = np.random.default_rng(seed); pts = []
    for _ in range(9000):
        x = rng.uniform(x0, x1); y = rng.uniform(under(x)+20, y1)
        if all(np.hypot(x-a, y-b) > gap for a, b in pts): pts.append((x, y))
        if len(pts) == n: break
    return pts, rng
def snow(n, x0, x1, y1, seed=3, gap=44):
    pts, rng = scatter(n, x0, x1, y1, gap, seed); al = np.zeros((H, W))
    for i, (x, y) in enumerate(pts):
        q = np.hypot(xx-x, yy-y)
        if i % 5 < 2: r = rng.uniform(13, 27); a = np.maximum(crystal(x, y, r, rng.uniform(0, 1), .055*r+.35), .34*np.exp(-(q/(r*.6))**2))*rng.uniform(.75, 1)
        else: r = rng.uniform(4, 11); a = rng.uniform(.45, .95)*np.exp(-(q/r)**2)
        al = np.maximum(al, a)
    for _ in range(n): x = rng.uniform(x0, x1); y = rng.uniform(under(x)+8, y1); al = np.maximum(al, rng.uniform(.4, .8)*np.exp(-(np.hypot(xx-x, yy-y)/3)**2))
    return layer((.95, .98, 1), al)
def hail(n, x0, x1, y1, seed=4, gap=47):
    pts, rng = scatter(n, x0, x1, y1, gap, seed); out = np.zeros((H, W, 4))
    for x, y in pts:
        r = rng.uniform(9, 18); X, Y = (xx-x)/r, (yy-y)/r; an = np.arctan2(Y, X); p = rng.uniform(0, 6, 3); q = np.hypot(X, Y)*(1+.05*np.sin(2*an+p[0])+.05*np.sin(3*an+p[1])+.03*np.sin(5*an+p[2]))
        a = np.clip((1-q)*r/1.5+.5, 0, 1); z = np.sqrt(np.clip(1-q*q, 0, 1)); l = np.clip(-.45*X-.60*Y+.62*z, 0, 1)
        g = .34+.52*l+.30*np.clip(q-.62, 0, 1)*(Y > 0)+.45*np.exp(-((X+.36)**2+(Y+.40)**2)/.035)+.10*np.exp(-((X-.1)**2+(Y-.1)**2)/.12)
        streak = .30*np.exp(-((xx-x+.07*(y-yy))/(r*.45))**2)*np.clip((yy-y+r*3.6)/(r*3.6), 0, 1)*(yy < y); out = over(layer(np.stack([g*.93, g*.98, g*1.04], 2), a*.94), layer((.8, .9, 1), streak), out)
    return out

# ---------- lightning ----------
def lightning(x, y, y1, seed=11, lean=.10):
    rng = np.random.default_rng(seed); segs = []
    def way(a, b, amp, k):
        if k == 0: return [a, b]
        m = (a+b)/2; d = b-a; m = m+np.array((-d[1], d[0]))*rng.normal()*amp; return way(a, m, amp*.9, k-1)[:-1]+way(m, b, amp*.9, k-1)
    def grow(a, b, w, depth):
        pts = way(np.array(a, float), np.array(b, float), .11, 5 if depth == 0 else 4); n = len(pts)-1
        for i in range(n): segs.append((pts[i], pts[i+1], w*(1-(.45 if depth == 0 else .8)*i/n)))
        if depth < 2:
            for f in ((.18, .34, .50, .66, .82) if depth == 0 else (.35, .65)):
                i = int(f*n); side = 1 if rng.random() < .5 else -1
                if depth == 0: side = 1 if int(f*100) % 32 == 2 or f == .66 else -1
                l = np.hypot(*(np.array(b)-a))*rng.uniform(.24, .42); t = np.radians(90-side*rng.uniform(28, 58)); grow(pts[i], pts[i]+l*np.array((np.cos(t), np.sin(t))), w*(.42 if depth == 0 else .55), depth+1)
    grow((x, y), (x+lean*(y1-y), y1), 6.2, 0); core = np.zeros((H, W)); near = core.copy(); far = core.copy()
    for a, b, w in segs:
        d = b-a; t = np.clip(((xx-a[0])*d[0]+(yy-a[1])*d[1])/(d@d), 0, 1); q = np.hypot(xx-a[0]-t*d[0], yy-a[1]-t*d[1])
        core = np.maximum(core, np.clip((w-q)/1.6+.5, 0, 1)*min(1, .35+w/3)); near = np.maximum(near, min(1, w/4)*np.exp(-q/(w*1.7+2))); far = np.maximum(far, min(1, w/6)*np.exp(-q/26))
    return over(layer((1, 1, 1), core), layer((.66, .78, 1), near*.85), layer((.36, .50, 1), far*.42)), np.exp(-(((xx-x)/105)**2+((yy-y)/80)**2))
def lit_cloud(c, g, k=.75): return np.concatenate([np.minimum(c[..., :3]+c[..., 3:]*g[..., None]*k*np.array((.62, .74, 1)), c[..., 3:]), c[..., 3:]], 2)

# ---------- air ----------
def wind():
    rng = np.random.default_rng(7); al = np.zeros((H, W)); X = np.arange(W)
    for band, (y, amp, x0, x1, sp, k) in enumerate(((388, 26, 60, 700, 24, 30), (452, 30, 0, 640, 30, 34), (522, 22, 110, 690, 20, 24))):
        for _ in range(k):
            o = rng.normal(); a0 = x0+rng.uniform(0, 170); a1 = x1-rng.uniform(0, 170); t = np.clip((X-a0)/(a1-a0), 0, 1); f = np.sin(np.pi*t)**1.3
            c = y+amp*np.sin(X/118+band*.9+.10*o)+o*sp*(.30+.70*np.abs(np.sin(X/240+band+.4)))+4*np.sin(X/60+rng.uniform(0, 6)); w = rng.uniform(1.1, 3.4) if rng.random() < .75 else rng.uniform(6, 12)
            s = rng.uniform(.10, .42)*(1 if w < 4 else .40)*np.exp(-o*o*.18); al = 1-(1-al)*(1-s*f[None, :]*np.exp(-((yy-c[None, :])/w)**2))
    return layer((.90, .94, .99), np.clip(al*1.1, 0, .92))
def fog():
    """Flat banks: the cloud drawn wide and low, blurred along the wind, thinned out by drifting gaps."""
    out = np.zeros((H, W, 4))
    for i, (x, foot, w, h, flip, s, b) in enumerate(((120, 268, 560, 62, False, .55, 20), (0, 352, 680, 84, True, .85, 17), (40, 440, 664, 84, False, .85, 17), (10, 520, 600, 66, True, .62, 20))):
        c = C.transpose(Image.FLIP_LEFT_RIGHT) if flip else C; c = c.crop((0, int(C.height*.30), C.width, C.height)).resize((w, h), Image.LANCZOS)
        big = Image.new('RGBa', (W+200, H)); big.paste(c, (x+100, foot-h)); p = gaussian_filter(np.asarray(big, float)/255, (4.5, b, 0))[:, 100:-100]
        n = field(H, W, 80, 40+i, 5, .55, 3.0); t = np.clip((xx-x)/w, 0, 1); f = np.clip(np.sin(np.pi*t), 0, 1)**.45*np.clip(.95+.24*n, .25, 1.25)*s*sm(0, 40, xx)*sm(W, W-40, xx)
        p[..., :3] *= (.86, .92, 1.0); p = np.clip(p*np.clip(f, 0, 1)[..., None], 0, 1); out = over(p, out)
    return out

# ---------- sign ----------
def sign(cx, cy, s):
    k = 3; Y, X = np.mgrid[0:H*k, 0:W*k].astype(np.float32); X = (X+.5)/k-cx; Y = (Y+.5)/k-cy
    def tri(r, rnd): 
        d = np.maximum(np.maximum(Y-r*.5, -.5*Y+.866*X-r*.5), -.5*Y-.866*X-r*.5); cx_ = np.abs(X); base = r-rnd*2
        qx, qy = np.abs(X)-base*.866, Y-base*.5; px, py = np.abs(X), Y; e = [((0, -base), (base*.866, base*.5)), ((-1, base*.5), (base*.866, base*.5))]; inside = np.maximum(Y-base*.5, -.5*Y+.866*np.abs(X)-base*.5)
        dist = np.minimum(*[np.hypot(px-a[0]-np.clip(((px-a[0])*(b[0]-a[0])+(py-a[1])*(b[1]-a[1]))/((b[0]-a[0])**2+(b[1]-a[1])**2), 0, 1)*(b[0]-a[0]), py-a[1]-np.clip(((px-a[0])*(b[0]-a[0])+(py-a[1])*(b[1]-a[1]))/((b[0]-a[0])**2+(b[1]-a[1])**2), 0, 1)*(b[1]-a[1])) for a, b in e])
        return np.where(inside < 0, -dist, dist)-rnd
    d = tri(s, s*.13); cov = lambda v: np.clip(.5-v*k/2, 0, 1); body = cov(d); v = np.clip((Y+s)/(1.5*s), 0, 1)[..., None]
    col = np.array((1, .80, .20))*(1-v)+np.array((.93, .50, .04))*v; rim = np.exp(-((d+s*.035)/(s*.022))**2)[..., None]; col = col*(1-.65*rim)+rim*.65*np.array((1, .93, .70)); edge = cov(-(d+s*.012))[..., None]; col = col*(1-edge)+edge*np.array((.42, .20, .02))
    bar = np.hypot(X*(1+.0*Y), np.maximum(np.abs(Y+s*.06)-s*.20, 0))-s*(.085-.028*np.clip((Y+s*.06)/(s*.25), -1, 1)); dot = np.hypot(X, Y-s*.36)-s*.082; ink = np.maximum(cov(bar), cov(dot))[..., None]; col = col*(1-ink)+ink*np.array((.13, .09, .06))
    im = np.dstack([col*body[..., None], body]).reshape(H, k, W, k, 4).mean((1, 3)); sh = np.exp(-(np.hypot((xx-cx)/(s*1.05), (yy-cy-s*.22)/(s*.75)))**4)*.45
    return over(im, layer((0, 0, 0), sh))

# ---------- icons ----------
FOOT = 345
def full(**k): return cloud(22, FOOT, 660, **k)
def icon(n):
    if n == 'sunny': return sun(352, 300, 215)
    if n == 'clear_night': return moon(352, 300, 262)
    if n == 'cloudy': return over(cloud(0, 500, 600, tone=(1, 1, 1)), cloud(215, 345, 480, True, **STORM))
    if n == 'partlycloudy_sun': return over(cloud(10, 520, 684), sun(498, 235, 128))
    if n == 'partlycloudy_moon': return over(cloud(10, 520, 684, tone=(.86, .89, .97)), moon(498, 235, 145))
    if n == 'fog': return fog()
    if n == 'windy': return over(wind(), full())
    if n == 'rainy': return over(full(**GREY), rain(34, 95, 610, 590, 1))
    if n == 'pouring': return over(full(**STORM), rain(84, 70, 640, 596, 2, (55, 110), 2.8, -.10, .9))
    if n == 'snowy': return over(full(), snow(46, 85, 625, 580, 3, 34))
    if n == 'snowy_rainy': return over(full(**GREY), snow(26, 85, 625, 580, 6, 46), rain(24, 90, 620, 590, 5))
    if n == 'hail': return over(full(**GREY), hail(27, 95, 615, 575))
    if n in ('lightning', 'lightning_rainy', 'exceptional'):
        l, g = lightning(300, 285, 566); c = lit_cloud(full(**STORM), g); o = over(l, c)
        if n != 'lightning': o = over(o, rain(30, 85, 620, 590, 9))
        return over(sign(560, 480, 98), o) if n == 'exceptional' else o

ALL = 'clear_night cloudy exceptional fog hail lightning lightning_rainy partlycloudy_moon partlycloudy_sun pouring rainy snowy snowy_rainy sunny windy'.split()
if __name__ == '__main__':
    for n in sys.argv[1:] or ALL:
        p = np.clip(np.nan_to_num(icon(n)), 0, 1); a = p[..., 3:]; rgb = np.where(a > 0, np.minimum(p[..., :3]/np.maximum(a, 1e-4), 1), 0)
        Image.fromarray((np.concatenate([rgb, a], 2)*255+.5).astype(np.uint8), 'RGBA').save(f'{HERE}/png/{n}.png')
