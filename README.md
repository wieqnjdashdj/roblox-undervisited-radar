# roblox-undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that ranks the Roblox games most likely to pass 100,000 visits within 30 days of a snapshot. It reads one snapshot and writes a ranked shortlist of at most 10 eligible games (under 25,000 visits), likeliest first — or an empty list when the week looks like one where nothing will break out.

The model predicts each game's next-30-day visits from its 14 daily counts: a spike-robust recent level, the recent growth slope (which peaks near +0.2/day and turns negative past +0.3/day, where one-day spikes fade), staying power from favorites share and session length, the trajectory's acceleration and smoothness, and the week's overall regime measured from established games. It ranks by the probability that the forecast reaches the visits still needed, with a narrow spread for flat games and a wide one for growers. Sudden acceleration is penalised hard: a game whose last few days jump well above its earlier pace is usually a spike that fades, not a sustained grower. Practice results on the kit's 12 public snapshots: 12/12 pass at the 0.2 bar, 12/12 at 0.4, 8/12 at 0.6, and all three no-breakout weeks correctly answered with an empty list.

## Run it

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
```

Stdlib only, deterministic (same bytes on a repeat run), about 0.06 s on a 320-game snapshot.
