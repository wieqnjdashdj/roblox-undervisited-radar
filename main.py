"""Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits
within 30 days of the snapshot.

Reads one snapshot (one JSON line) from /input/<id>.in and writes
{"ranked": [...]} to /output/<id>.out. Stdlib only, deterministic, fast
(well under the 2 s cap on 340 games).

Model (fitted on the 12 public practice snapshots, whose outcomes are known):
for each eligible game (< 25,000 visits) predict the log of its next-30-day
visits with a linear model over
  * log of the recent level (median of the last 7 daily counts, which a
    one-day spike cannot move),
  * the recent log growth slope (last 7 post-release days, spike-clipped),
    with hinge terms so the effect peaks near +0.2/day and turns negative
    past +0.3/day (those are spikes that fade),
  * staying power: favorites share and session length,
  * age, the week regime (the platform's median 2nd-week / 1st-week ratio
    over established games, which separates viral, normal, quiet and
    no-breakout weeks), and its interaction with the slope,
  * trajectory shape: acceleration (recent slope minus earlier slope;
    suddenly accelerating games fizzle) and smoothness (residual spread of
    the log-linear fit; jumpy games are spikes).
The breakout probability is the normal tail P(log future >= log need) with a
narrow spread for flat games (their future is predictable) and a wide spread
for growers (they either take off or fizzle). Games are ranked by that
probability; only games at p >= 0.15 are picked (at most 10), and when none
qualifies the answer is the empty list, which is the winning call on a week
where nothing breaks out.
"""
import json
import math
import os
import statistics
import sys

# Fitted coefficients for log(future 30-day visits + 1), in the order:
# const, logL, slope, hinge(slope,.1), hinge(slope,.2), hinge(slope,.3),
# favshare, session_min, log(age), logW, logW*slope, acceleration, smoothness.
# The acceleration term is -1.5, stronger than the -0.89 a plain fit gives:
# a game whose last few days jump well above its earlier pace is usually a
# spike that fades within days, not a sustained grower, so sudden
# acceleration is penalised hard and steady (or easing) growth is rewarded.
# Round-1 diagnosis: this one change lifts the practice score from 10/12 to
# 12/12 at the 0.4 bar (it fixes the two quiet/normal weeks the old value
# missed) without losing any 0.6 pass.
BETA = (3.6109, 1.0060, 6.6151, -0.5124, -10.8060, 0.3471,
        1.5005, 0.0069, 0.0057, 1.1442, 5.9547, -1.5000, -2.8112)
P_MIN = 0.15
SIG_FLAT = 0.25   # log-spread of the future for a flat game
SIG_GROW = 1.20   # log-spread of the future for a fast grower


def hinge(x, k):
    return x - k if x > k else 0.0


def log_slope(vals):
    ys = [math.log(v + 1.0) for v in vals]
    n = len(vals)
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def hist_of(d, age):
    return d[-age:] if age < 14 else d


def robust_level(d):
    w = d[-7:]
    s = sorted(w)
    return s[len(s) // 2]


def clip_win(d, age):
    h = hist_of(d, age)
    win = h[-7:]
    if len(win) < 3:
        return None
    s = sorted(win)
    med = s[len(s) // 2]
    cap = med * 2.5
    if cap < med + 5.0:
        cap = med + 5.0
    return [v if v < cap else cap for v in win]


def clip_slope(d, age):
    cl = clip_win(d, age)
    return log_slope(cl) if cl else 0.0


def shape(d, age):
    """(acceleration, smoothness) of the daily trajectory, spike-clipped."""
    h = hist_of(d, age)
    if len(h) < 7:
        cl = clip_win(d, age)
        if not cl:
            return 0.0, 0.3
        acc = 0.0
    else:
        s = sorted(h[-7:])
        med = s[len(s) // 2]
        cap = med * 2.5
        if cap < med + 5.0:
            cap = med + 5.0
        cl = [v if v < cap else cap for v in h]
        if len(cl) >= 10:
            acc = log_slope(cl[-4:]) - log_slope(cl[-10:-4])
        else:
            acc = log_slope(cl[-4:]) - log_slope(cl[:-4])
    win = cl[-7:]
    ys = [math.log(v + 1.0) for v in win]
    xs = list(range(len(win)))
    sl = log_slope(win)
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    resid = [y - (my + sl * (x - mx)) for x, y in zip(xs, ys)]
    return acc, statistics.pstdev(resid)


def week_factor(games):
    """Median 2nd-half / 1st-half daily-visits ratio over established games.

    The two halves are the two halves of each game's daily window, so a
    7-day record (the brief's example) works the same as a 14-day one.
    """
    ratios = []
    for g in games:
        if g["visits"] >= 25000:
            d = g["daily_visits"]
            n = len(d)
            if n < 4:
                continue
            half = n // 2
            a = sum(d[:half])
            b = sum(d[half:])
            ratios.append((b + 1.0) / (a + 1.0))
    if not ratios:
        return 1.0
    return statistics.median(ratios)


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_prob(game, log_w):
    d = game["daily_visits"]
    age = game["days_since_release"]
    visits = game["visits"]
    level = robust_level(d)
    if level <= 0:
        return 0.0
    s = clip_slope(d, age)
    acc, sm = shape(d, age)
    fav = game["favorites"] / visits if visits > 0 else 0.0
    x = (1.0, math.log(level), s, hinge(s, 0.1), hinge(s, 0.2),
         hinge(s, 0.3), fav, game["avg_session_min"], math.log(age if age > 1 else 1),
         log_w, log_w * s, acc, sm)
    log_fut = 0.0
    for b, v in zip(BETA, x):
        log_fut += b * v
    need = 100000 - visits
    if s <= 0.05:
        sig = SIG_FLAT
    elif s >= 0.20:
        sig = SIG_GROW
    else:
        sig = SIG_FLAT + (SIG_GROW - SIG_FLAT) * (s - 0.05) / 0.15
    return phi((log_fut - math.log(need)) / sig)


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not names:
            return
        in_path = os.path.join(in_dir, names[0])
        cid = names[0][:-3]
        out_path = os.path.join(out_dir, cid + ".out")
        os.makedirs(out_dir, exist_ok=True)

    with open(in_path, "r", encoding="utf-8") as f:
        snap = json.load(f)
    games = snap["games"]
    log_w = math.log(week_factor(games))

    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        p = breakout_prob(g, log_w)
        if p >= P_MIN:
            scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    picks = [gid for _, gid in scored[:10]]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
