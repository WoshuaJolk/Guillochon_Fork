"""The candidate on ESO/MPG 2.2 m + WFI images of 2000-04-05 (La Silla).

Six raw 300 s Rc-band frames of NGC 4696 contain the candidate, all on CCD 6 (FITS extension 6).

  measure  RAW_DIR   solve each frame against Gaia DR3 (proper motions applied to 2000), measure the moving source.
                     Writes data/wfi_2000.json, results/wfi_2000_positions.csv, results/figures/wfi_2000.png
  orbit              fit an orbit to the Gaia + DECam positions only, predict 2000, then refit with the WFI positions.
                     Writes data/wfi_2000_orbit.json

RAW_DIR holds the uncompressed raw frames named WFI.<DATE-OBS>.fits, from the ESO archive
(https://dataportal.eso.org/dataPortal/file/WFI.<DATE-OBS>, public, delivered Unix-compressed).
`measure` finds the mover near the place given by SEARCH below; it does not use the orbit.
Orbit model: barycentric Cartesian state, Sun (with the inner planets' mass) and four giant planets, DOP853.
"""
import csv, io, json, os, sys, urllib.parse, urllib.request
import numpy as np
from astropy.coordinates import EarthLocation, get_body_barycentric, solar_system_ephemeris
from astropy.io import fits
from astropy.time import Time
import astropy.units as u
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, median_filter, zoom
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FRAMES = ["2000-04-05T06:54:03.227", "2000-04-05T07:00:24.399", "2000-04-05T07:06:37.299",
          "2000-04-05T07:12:52.375", "2000-04-05T07:19:06.036", "2000-04-05T07:25:26.200"]
EXT, PIX = 6, 0.238                       # CCD and nominal pixel scale (arcsec)
SEARCH = (192.0327, -41.3917, 8.0)        # deg, deg, arcsec: where the moving source is looked for
LA_SILLA = EarthLocation.from_geodetic(-70.7346 * u.deg, -29.2543 * u.deg, 2347 * u.m)


def tangent(ra, dec, ra0, dec0):
    a, d, d0 = np.radians(ra - ra0), np.radians(dec), np.radians(dec0)
    k = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a)
    return (np.degrees(np.cos(d) * np.sin(a) / k) * 3600,
            np.degrees((np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a)) / k) * 3600)


def untangent(x, y, ra0, dec0):
    x, y, d0 = np.radians(x / 3600), np.radians(y / 3600), np.radians(dec0)
    q = np.cos(d0) - y * np.sin(d0)
    return ra0 + np.degrees(np.arctan2(x, q)), np.degrees(np.arctan((np.sin(d0) + y * np.cos(d0)) / np.hypot(x, q)))


def gaia_stars():
    r, d, _ = SEARCH
    q = (f"select ra,dec,pmra,pmdec,phot_g_mean_mag from gaiadr3.gaia_source where ra between {r-.35} and {r+.35} "
         f"and dec between {d-.35} and {d+.35} and pmra is not null and phot_g_mean_mag<20.5")
    body = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q)).encode()
    txt = urllib.request.urlopen("https://gea.esac.esa.int/tap-server/tap/sync", body, timeout=120).read().decode()
    t = np.genfromtxt(io.StringIO(txt), delimiter=",", names=True)
    e = 2000.26 - 2016.0
    return (t["ra"] + t["pmra"] * e / 3.6e6 / np.cos(np.radians(d)), t["dec"] + t["pmdec"] * e / 3.6e6,
            t["phot_g_mean_mag"])


def centroid(img, x, y, h=4):
    X, Y = int(round(x)), int(round(y))
    v = np.clip(img[Y-h:Y+h+1, X-h:X+h+1], 0, None)
    yy, xx = np.mgrid[-h:h+1, -h:h+1]
    v = v * (np.hypot(xx, yy) < h + .5)
    return (X + (v * xx).sum() / v.sum(), Y + (v * yy).sum() / v.sum()) if v.shape == xx.shape and v.sum() > 0 else (x, y)


def aperture(img, x, y, r=8):
    X, Y = int(round(x)), int(round(y))
    v = img[Y-17:Y+18, X-17:X+18]
    if v.shape != (35, 35):
        return np.nan
    yy, xx = np.mgrid[-17:18, -17:18]
    rr = np.hypot(xx - (x - X), yy - (y - Y))
    return (v - np.median(v[(rr > 11) & (rr < 16)]))[rr < r].sum()


def solve_frame(path, cat):
    """Background-subtracted CCD and its affine tangent-plane solution from Gaia stars."""
    with fits.open(path) as h:
        p, e = h[0].header, h[EXT]
        img, crx, cry = e.data.astype("f4")[:, 48:2096], e.header["CRPIX1"] - 48, e.header["CRPIX2"] - 10
    img = np.where(np.isfinite(img), img, np.nanmedian(img))[10:4110]
    z = median_filter(np.median(img[:4096].reshape(64, 64, 32, 64), axis=(1, 3)), 3)
    img = img - np.pad(zoom(z, 64, order=1), ((0, 4), (0, 0)), mode="edge")
    f = gaussian_filter(img, 1.8)
    sig = 1.4826 * np.median(abs(f[::5, ::5]))
    y, x = np.where((f == maximum_filter(f, 11)) & (f > 10 * sig))
    k = (x > 8) & (y > 8) & (x < 2039) & (y < 4091)
    x, y = x[k], y[k]
    o = np.argsort(-f[y, x])[:700]
    det = np.array([centroid(img, a, b) for a, b in zip(x[o], y[o])])
    ra, dec, g = cat
    sky = np.c_[tangent(ra, dec, p["RA"], p["DEC"])]
    a = np.array([[-1 / PIX, 0], [0, 1 / PIX]])                     # north up, east left
    b = np.array([4288.0 + crx, 4128.0 + cry])
    s = sky @ a + b
    q = (g < 19.5) & (abs(s - [1024, 2050]) < [1430, 2450]).all(1)
    d = (det[:, None] - s[q][None]).reshape(-1, 2)
    d = d[(abs(d) < 400).all(1)]
    hist, ex, ey = np.histogram2d(*d.T, bins=160, range=[[-400, 400]] * 2)
    i = np.unravel_index(gaussian_filter(hist, .8).argmax(), hist.shape)
    b = b + [ex[i[0]] + 2.5, ey[i[1]] + 2.5]
    tree, use = cKDTree(det), g < 20
    for tol in (12, 8, 5, 3, 2, 1.5, 1.5):
        dd, j = tree.query(sky @ a + b)
        m = use & (dd < tol)
        c, *_ = np.linalg.lstsq(np.c_[sky[m], np.ones(m.sum())], det[j[m]], rcond=None)
        a, b = c[:2], c[2]
    dd, j = tree.query(sky @ a + b)
    m = use & (dd < 1.5)
    zp = np.nanmedian([gg + 2.5 * np.log10(max(aperture(img, *xy), 1)) for gg, xy in zip(g[m], det[j[m]])
                       if img[int(xy[1]), int(xy[0])] < 45000])
    return dict(img=img, f=f, sig=sig, a=a, b=b, c=(p["RA"], p["DEC"]), n=int(m.sum()), rms=float(np.median(dd[m]) * PIX),
                zp=float(zp), mjd=p["MJD-OBS"] + p["EXPTIME"] / 2 / 86400, exp=p["EXPTIME"])


def measure(raw):
    cat = gaia_stars()
    r0, d0, rad = SEARCH
    cd = np.cos(np.radians(d0))
    fr, src = [], []
    for name in FRAMES:
        s = solve_frame(os.path.join(raw, f"WFI.{name}.fits"), cat)
        x0, y0 = np.array(tangent(r0, d0, *s["c"])) @ s["a"] + s["b"]
        h, f = int(rad / PIX) + 3, s["f"]
        X, Y = int(round(x0)), int(round(y0))
        w = f[Y-h:Y+h+1, X-h:X+h+1]
        out = []
        for yy, xx in np.argwhere((w == maximum_filter(w, 9)) & (w > 20 * s["sig"])):
            x, y = centroid(s["img"], X - h + xx, Y - h + yy)
            ra, dec = untangent(*((np.array([x, y]) - s["b"]) @ np.linalg.inv(s["a"])), *s["c"])
            if np.hypot((ra - r0) * cd, dec - d0) * 3600 < rad:
                out.append(dict(ra=float(ra), dec=float(dec), snr_peak=float(w[yy, xx] / s["sig"]),
                                mag=float(s["zp"] - 2.5 * np.log10(aperture(s["img"], x, y)))))
        fr.append(s)
        src.append(out)
        print(name, "stars", s["n"], "rms", round(s["rms"], 3), "sources", len(out))
    # the mover: one source per frame on a straight line (first to last frame), not at rest
    t = np.array([s["mjd"] for s in fr])
    best = None
    for p in src[0]:
        for q in src[-1]:
            pick, err = [], 0
            for ti, o in zip(t, src):
                w = (ti - t[0]) / (t[-1] - t[0])
                e = [np.hypot((c["ra"] - p["ra"] - w * (q["ra"] - p["ra"])) * cd,
                              c["dec"] - p["dec"] - w * (q["dec"] - p["dec"])) * 3600 for c in o]
                if not e or min(e) > .3:
                    break
                pick.append(o[int(np.argmin(e))])
                err += min(e)
            else:
                move = np.hypot((q["ra"] - p["ra"]) * cd, q["dec"] - p["dec"]) * 3600
                if move > .5 and (best is None or err < best[0]):
                    best = (err, pick)
    if best is None:
        sys.exit("no moving source found")
    rows = [dict(frame=n, mjd_utc=s["mjd"], exptime=s["exp"], ref_stars=s["n"], ref_rms_arcsec=s["rms"],
                 sigma_arcsec=0.05, **c) for n, s, c in zip(FRAMES, fr, best[1])]
    json.dump(rows, open(os.path.join(ROOT, "data", "wfi_2000.json"), "w"), indent=1)
    with open(os.path.join(ROOT, "results", "wfi_2000_positions.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["utc_start", "mjd_utc_mid", "exptime_s", "ra_deg", "dec_deg", "mag_on_gaia_G_scale", "snr_peak",
                    "ref_stars", "ref_rms_arcsec"])
        for r in rows:
            w.writerow([r["frame"], f"{r['mjd_utc']:.6f}", f"{r['exptime']:.1f}", f"{r['ra']:.6f}", f"{r['dec']:.6f}",
                        f"{r['mag']:.2f}", f"{r['snr_peak']:.0f}", r["ref_stars"], f"{r['ref_rms_arcsec']:.3f}"])
    print(open(os.path.join(ROOT, "results", "wfi_2000_positions.csv")).read())
    figure(fr, rows)


def figure(fr, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = np.arange(-9, 9.01, .2)
    r0, d0 = rows[0]["ra"], rows[0]["dec"]
    fig, ax = plt.subplots(2, 3, figsize=(10, 7.2), sharex=True, sharey=True)
    for a, s, r in zip(ax.flat, fr, rows):
        x0, y0 = tangent(r0, d0, *s["c"])
        xx, yy = np.meshgrid(g, g)
        p = np.c_[xx.ravel() + x0, yy.ravel() + y0] @ s["a"] + s["b"]
        im = map_coordinates(s["img"], [p[:, 1], p[:, 0]], order=1).reshape(xx.shape)
        n = 1.4826 * np.median(abs(im - np.median(im)))
        a.imshow(im, origin="lower", extent=[-9, 9, -9, 9], cmap="gray_r", vmin=-2 * n, vmax=25 * n)
        a.axvline(0, color="tab:blue", lw=.5), a.axhline(0, color="tab:blue", lw=.5)
        a.plot((r["ra"] - r0) * np.cos(np.radians(d0)) * 3600, (r["dec"] - d0) * 3600, "o", mfc="none", mec="tab:red", ms=17)
        a.set_title(r["frame"][11:19] + " UT", fontsize=10)
        a.set_xlim(9, -9)
    fig.supxlabel("East offset from first position (arcsec)"), fig.supylabel("North offset (arcsec)")
    fig.suptitle("ESO/MPG 2.2 m + WFI, Rc, 2000-04-05 (red: measured source)")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "figures", "wfi_2000.png"), dpi=130)


GM = 2.9591220828559093e-4
BODIES = {"sun": 1 + 1 / 408523.7 + 1 / 328900.6 + 1 / 3098708., "jupiter": 1 / 1047.3486, "saturn": 1 / 3497.898,
          "uranus": 1 / 22902.98, "neptune": 1 / 19412.24}
T0 = 58000.0


def orbit():
    days = np.arange(51500, 59100, 10.0)
    pos = {b: CubicSpline(days, get_body_barycentric(b, Time(days, format="mjd", scale="tdb")).xyz.to_value("au").T)
           for b in BODIES}

    def rhs(t, y):
        acc = np.zeros(3)
        for b, m in BODIES.items():
            d = pos[b](t) - y[:3]
            acc += GM * m * d / (d @ d) ** 1.5
        return np.r_[y[3:], acc]

    # observations: time (TDB-like MJD), unit weights, observer position
    obs = []
    eph = {}
    for yr in range(2014, 2020):
        for ln in open(os.path.join(ROOT, "data", "gaia_dr4_root", "ephem", f"gaia_bary_{yr}.txt")):
            c = [v.strip() for v in ln.split(",")]
            try:
                eph[float(c[0]) - 2400000.5] = [float(v) for v in c[2:5]]
            except (ValueError, IndexError):
                pass
    et = np.array(sorted(eph))
    gaia_xyz = CubicSpline(et, np.array([eph[t] for t in et]))
    for r in csv.DictReader(open(os.path.join(ROOT, "results", "candidate_positions_all.csv"))):
        t = Time(float(r["mjd_utc"]), format="mjd", scale="utc").tdb.mjd
        if et[0] <= t <= et[-1]:
            obs.append(("gaia", t, float(r["ra_deg"]), float(r["dec_deg"]), .09, gaia_xyz(t)))

    def ground(t_utc, loc):
        t = Time(t_utc, format="mjd", scale="utc")
        return t.tdb.mjd, (get_body_barycentric("earth", t).xyz + loc.get_gcrs_posvel(t)[0].xyz).to_value("au")

    ctio = EarthLocation.from_geodetic(-70.806 * u.deg, -30.169 * u.deg, 2215 * u.m)
    for r in json.load(open(os.path.join(ROOT, "data", "decam_astrometry_gdr4.json"))):
        t, o = ground(r["mjd_utc"], ctio)
        obs.append(("decam", t, r["ra"], r["dec"], max(.03, r["sigma_arcsec"]), o))
    n_old = len(obs)
    for r in json.load(open(os.path.join(ROOT, "data", "wfi_2000.json"))):
        t, o = ground(r["mjd_utc"], LA_SILLA)
        obs.append(("wfi", t, r["ra"], r["dec"], r["sigma_arcsec"], o))
    kind = np.array([o[0] for o in obs])
    t, ra, dec, sig = (np.array([o[i] for o in obs], float) for i in (1, 2, 3, 4))
    site, cd = np.array([o[5] for o in obs]), np.cos(np.radians(dec))

    def offsets(state):
        kw = dict(method="DOP853", rtol=1e-11, atol=1e-14, dense_output=True)
        fwd, back = solve_ivp(rhs, (T0, 59050), state, **kw).sol, solve_ivp(rhs, (T0, 51550), state, **kw).sol
        out = np.empty((len(t), 2))
        for i in range(len(t)):
            lt = .25
            for _ in range(3):
                e = t[i] - lt
                q = (fwd if e >= T0 else back)(e)[:3] - site[i]
                lt = np.linalg.norm(q) / 173.14463
            out[i] = (((ra[i] - np.degrees(np.arctan2(q[1], q[0]))) + 180) % 360 - 180) * cd[i] * 3600, \
                     (dec[i] - np.degrees(np.arcsin(q[2] / np.linalg.norm(q)))) * 3600
        return out

    # start: 43.5 au from the barycentre in the mean direction, circular speed towards the later positions
    late = np.argsort(abs(t - T0))[0]
    v = np.array([cd[late] * np.cos(np.radians(ra[late])), cd[late] * np.sin(np.radians(ra[late])), np.sin(np.radians(dec[late]))])
    pole = np.cross(v, [np.cos(np.radians(dec[n_old-1])) * np.cos(np.radians(ra[n_old-1])),
                        np.cos(np.radians(dec[n_old-1])) * np.sin(np.radians(ra[n_old-1])), np.sin(np.radians(dec[n_old-1]))])
    vel = np.cross(pole / np.linalg.norm(pole), v) * np.sqrt(GM / 43.5)
    x = np.r_[43.5 * v, vel if t[n_old-1] > T0 else -vel]
    scale, res = np.r_[np.ones(3) * .1, np.ones(3) * 1e-5], {}
    for label, use in (("gaia+decam", kind != "wfi"), ("gaia+decam+wfi", np.ones(len(t), bool))):
        s = least_squares(lambda p: (offsets(p)[use] / sig[use, None]).ravel(), x, x_scale=scale, diff_step=1e-6, max_nfev=60)
        x, off = s.x, offsets(s.x)
        cov = np.linalg.inv((s.jac / 1).T @ s.jac)
        w = kind == "wfi"
        J = np.array([(offsets(x + dx)[w].mean(0) - off[w].mean(0)) / dx[i] for i, dx in enumerate(np.diag(np.r_[np.ones(3) * 1e-4, np.ones(3) * 1e-8]))]).T
        pred = np.sqrt(np.diag(J @ cov @ J.T))
        rms = {k: round(float(np.sqrt((off[kind == k] ** 2).sum(1).mean())), 4) for k in ("gaia", "decam", "wfi")}
        r, vv = np.linalg.norm(x[:3]), x[3:] @ x[3:]
        mu = GM * sum(BODIES.values())
        res[label] = dict(n=int(use.sum()), chi2=round(float(2 * s.cost), 1), dof=int(2 * use.sum() - 6), rms_total_arcsec=rms,
                          wfi_mean_offset_E_N=np.round(off[w].mean(0), 3).tolist(),
                          wfi_prediction_sigma_E_N=np.round(pred, 3).tolist(),
                          a_bary_au=round(1 / (2 / r - vv / mu), 5), state_bary_icrf_mjd58000_tdb=x.tolist())
        print(label, json.dumps({k: v for k, v in res[label].items() if k[:5] != "state"}))
    json.dump(res, open(os.path.join(ROOT, "data", "wfi_2000_orbit.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["measure"] and len(sys.argv) == 3:
        measure(sys.argv[2])
    elif sys.argv[1:] == ["orbit"]:
        orbit()
    else:
        sys.exit(__doc__)
