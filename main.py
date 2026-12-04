"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON (games with total visits, favorites, session
length, age and 14 daily visit counts) and writes {"ranked": [...]} with
at most 10 eligible game ids (visits < 25000) expected to pass 100,000
visits within the next 30 days, likeliest first.

Method (fitted on the 12 public practice snapshots):
  * Per game, 25 features are built from its daily series: recent level,
    log-linear growth slope and its fit quality over the whole window and
    over the last 7 days, growth ratios between windows, a spike penalty,
    favorites share and session length (staying power), age, how many days
    of history exist, a 30-day projection of daily visits under a
    persistence-discounted growth rate versus the visits still needed to
    reach 100k, and whether the game is still at its recent peak.
  * A logistic model (weights fitted offline on the practice snapshots)
    turns the features into a breakout probability.
  * Games with 4 or fewer days of history are never ranked in the main
    list: a launch that young has no readable growth trend and is a
    lottery ticket, not a forecast.
  * The platform's own drift is measured from the established games
    (visits >= 25000): the ratio of their last-day to first-day daily
    visits, averaged with the same ratio over 3-day windows.  In a week
    where nothing broke out the platform drifts down hard (about 0.83 on
    the practice data) while breakout weeks sit at 0.96 or above, so
    below 0.90 the answer is empty unless a candidate is overwhelming.
    The list length also follows the drift: quiet weeks get at most 3
    picks, middling weeks 5, strong weeks 10, because every wrong pick
    dilutes the score when few games break out.

Pure standard library, deterministic, no network, no randomness.
"""

import json
import math
import os
import sys

# Logistic-model weights fitted on the 12 public practice snapshots
# (leave-one-case-out: 11 of 12 practice cases at or above the 0.4 bar).
# Feature order:
#   log_last3, log_last1, slope, r2, slope7, r27, growth37, growth77,
#   growth33, fav, sess, log_age, log_ndays, spike, log_gap, cv7,
#   recency, new2, new4, slope_r2, proj_ratio, persist, peak_ratio,
#   log_vol14, fav_sess
WEIGHTS = [
    0.2841216619282326, 0.38252478756376296, 0.10684901437242057,
    0.12935038139496638, -0.5271847684980261, 0.055429563784872175,
    -0.05685285371836198, -0.11532056964303135, -0.18737345082902845,
    0.17123769352770224, 2.0057405892614144e-05, -0.1489431331037818,
    -0.05292997859079503, -0.34575358380370563, -0.2507756457970711,
    -0.13747468684152755, 0.5300901190021415, -0.1836778344445113,
    -0.01929116041843473, 0.5344810492947, 0.43004459284316393,
    0.2839044740631306, 0.5507221495826712, 0.13495974262098887,
    -0.03230724400989971,
]
BIAS = -4.509663368778146
MEANS = [
    4.712228743890272, 4.727516067341359, 0.016293598712833982,
    0.41832357327651326, 0.01559417031287601, 0.39344892101456136,
    1.4754517356889858, 1.0811038166182692, 0.601462396010138,
    0.052467210006016916, 13.898709677419369, 3.5727746340272803,
    2.353294406023037, 0.6484715458156963, 6.765210320473103,
    0.4739525166030247, 0.015287323451066254, 0.056344086021505375,
    0.12731182795698925, 0.008524883227448701, 0.11377758640896363,
    0.6013686510842834, -0.29707157432305537, 7.052963413626127,
    0.08678214957649823,
]
SCALES = [
    1.5461124279882394, 1.5710085786189376, 0.10113394735029553,
    0.3449632016108163, 0.15212091515647652, 0.32997679817583414,
    2.42192233138663, 1.9313307467941019, 1.7139246756892148,
    0.029846974926636672, 7.748135707201991, 1.5817431155028097,
    0.6219803434936496, 0.7985118190255456, 1.6219018898674147,
    0.5280774949767808, 0.3049777470544995, 0.23058497347378823,
    0.33332195610135823, 0.08375880117789933, 0.45880943462219836,
    0.34181420906349635, 0.45160450874900926, 1.471542055260952,
    0.08428996265822372,
]

PROB_MIN = 0.12        # minimum breakout probability to list a game
PROB_OVERWHELMING = 0.8  # ... unless the week looks empty, then only this
DRIFT_EMPTY = 0.90     # below this the platform looks like a no-breakout week


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _log_fit(points):
    """Least-squares slope and R^2 of log daily visits against day index."""
    if len(points) < 2:
        return 0.0, 0.0
    n = len(points)
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    den = sum((p[0] - mx) ** 2 for p in points)
    if den <= 0:
        return 0.0, 0.0
    slope = sum((p[0] - mx) * (p[1] - my) for p in points) / den
    ss_tot = sum((p[1] - my) ** 2 for p in points)
    ss_res = sum((p[1] - (my + slope * (p[0] - mx))) ** 2 for p in points)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def _features(game):
    d = [max(0, int(x)) for x in game.get("daily_visits", [])]
    n = len(d)
    visits = int(game.get("visits", 0))
    fav = game.get("favorites", 0) / max(1, visits)
    sess = float(game.get("avg_session_min", 0.0))

    pts = [(i, math.log(x)) for i, x in enumerate(d) if x > 0]
    slope, r2 = _log_fit(pts)
    slope7, r27 = _log_fit(
        [(i, math.log(x)) for i, x in enumerate(d[-7:]) if x > 0]
    )

    last3 = _mean(d[-3:])
    last7 = _mean(d[-7:])
    first3 = _mean(d[:3])
    prev3 = _mean(d[-6:-3]) if len(d) >= 6 else first3
    prev7 = _mean(d[-14:-7]) if n >= 14 else last7

    nonzero = sorted(x for x in d if x > 0)
    med = nonzero[len(nonzero) // 2] if nonzero else 0

    # Staying power discounts the raw growth rate: a game whose players
    # favorite it and stay long keeps growing; one that does not fades.
    persist = max(0.0, min(1.0, fav / 0.06)) * max(0.0, min(1.0, sess / 15.0))
    growth = max(0.0, min(0.22, slope)) * (0.35 + 0.65 * persist)
    if growth <= 0.001:
        projected = last3 * 30.0
    else:
        projected = last3 * ((1.0 + growth) ** 30 - 1.0) / growth

    need = 100000 - visits
    if n >= 3:
        peak3 = max(_mean(d[i:i + 3]) for i in range(n - 2))
    else:
        peak3 = last3
    last7_var = _mean([(x - last7) ** 2 for x in d[-7:]])

    return [
        math.log(last3 + 1.0),                      # log_last3
        math.log(d[-1] + 1.0) if d else 0.0,        # log_last1
        slope,                                      # slope
        r2,                                         # r2
        slope7,                                     # slope7
        r27,                                        # r27
        math.log((last3 + 1.0) / (first3 + 1.0)),   # growth37
        math.log((last7 + 1.0) / (prev7 + 1.0)),    # growth77
        math.log((last3 + 1.0) / (prev3 + 1.0)),    # growth33
        fav,                                        # fav
        sess,                                       # sess
        math.log(max(1, int(game.get("days_since_release", 1)))),  # log_age
        math.log(max(1, len(pts))),                    # log_ndays
        math.log(max(d) / max(1, med)) if med else 0.0,  # spike
        math.log(max(1.0, need / max(1.0, last3))),  # log_gap
        math.sqrt(last7_var) / max(1.0, last7),     # cv7
        math.log((d[-1] + 1.0) / (last3 + 1.0)) if d else 0.0,  # recency
        1.0 if len(pts) <= 2 else 0.0,             # new2
        1.0 if len(pts) <= 4 else 0.0,             # new4
        slope * r2,                                 # slope_r2
        math.log(max(1.0, projected / max(1.0, need))),  # proj_ratio
        persist,                                    # persist
        math.log((last3 + 1.0) / (peak3 + 1.0)),    # peak_ratio
        math.log(sum(d) + 1.0),                     # log_vol14
        fav * sess / 10.0,                         # fav_sess
    ]


def _probability(feats):
    z = BIAS
    for w, m, s, f in zip(WEIGHTS, MEANS, SCALES, feats):
        z += w * (f - m) / s
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    e = math.exp(z)
    return e / (1.0 + e)


def _platform_drift(games):
    """Established games' daily-visit drift: last day vs first day,
    averaged with the same ratio over 3-day windows."""
    pool = [g for g in games if int(g.get("visits", 0)) >= 25000]
    if len(pool) < 5:
        pool = games
    if not pool:
        return 1.0
    width = max((len(g.get("daily_visits", [])) for g in pool), default=0)
    if width == 0:
        return 1.0
    totals = []
    for j in range(width):
        totals.append(sum(
            g["daily_visits"][j] for g in pool
            if j < len(g.get("daily_visits", []))
        ))
    if totals[0] <= 0 or _mean(totals[:3]) <= 0:
        return 1.0
    d1 = totals[-1] / totals[0]
    d3 = _mean(totals[-3:]) / _mean(totals[:3])
    return (d1 + d3) / 2.0


def rank(snapshot):
    games = snapshot.get("games", [])
    drift = _platform_drift(games)

    scored = []
    for game in games:
        if int(game.get("visits", 0)) >= 25000:
            continue
        feats = _features(game)
        ndays = math.exp(feats[12])  # len(pts), stored as log_ndays
        scored.append((game["id"], _probability(feats), ndays))
    scored.sort(key=lambda t: (-t[1], t[0]))

    if drift < DRIFT_EMPTY:
        # A week where nothing breaks out: stay silent unless a
        # candidate is overwhelming.
        return [gid for gid, p, nd in scored
                if p >= PROB_OVERWHELMING and nd > 4][:2]

    if drift < 1.05:
        limit = 3
    elif drift < 1.20:
        limit = 5
    else:
        limit = 10
    return [gid for gid, p, nd in scored
            if p >= PROB_MIN and nd > 4][:limit]


def _find_cases():
    """Return [(input_path, output_path), ...] for this run.

    The grader mounts the case at /input/<id>.in and collects
    /output/<id>.out; on the process driver the same mounts arrive as
    MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR environment variables.
    """
    if len(sys.argv) >= 3:
        return [(sys.argv[1], sys.argv[2])]
    out_env = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(sys.argv) == 2:
        src = sys.argv[1]
        return [(src, os.path.join(out_env,
                                   os.path.basename(src)[:-3] + ".out"))]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = out_env
    for in_d, out_d in ((in_dir, out_dir), ("input", "output")):
        if os.path.isdir(in_d):
            names = sorted(f for f in os.listdir(in_d)
                           if f.endswith(".in"))
            if names:
                return [(os.path.join(in_d, f),
                         os.path.join(out_d, f[:-3] + ".out"))
                        for f in names]
    names = sorted(f for f in os.listdir(".") if f.endswith(".in"))
    return [(f, f[:-3] + ".out") for f in names]


def main():
    for src, dst in _find_cases():
        with open(src, "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        ranked = rank(snapshot)
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
