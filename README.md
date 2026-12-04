# Undervisited Radar — Roblox breakout forecaster

`main.py` reads one snapshot JSON and writes a ranked shortlist of the
eligible games (under 25,000 visits) most likely to pass 100,000 visits
within the next 30 days.

## How it works

1. **Features per game (25).** Built from the 14 daily visit counts:
   recent level (last 3 days / last day), log-linear growth slope and
   fit quality over the whole window and over the last 7 days, growth
   ratios between early/middle/recent windows, a one-day-spike penalty,
   favorites share and average session length (staying power), age,
   number of days with history, and a 30-day projection of daily visits
   under a persistence-discounted growth rate compared with the visits
   still needed to reach 100,000.
2. **Logistic model.** The features feed a logistic regression whose
   weights were fitted on the 12 public practice snapshots. A game is a
   breakout candidate when its probability is at least 0.12.
3. **Young launches excluded.** Games with 4 or fewer days of history
   never enter the main list: with no readable trend they are lottery
   tickets, and on the practice data they crowded out steadier growers.
4. **Week-type gate.** The platform drift is measured from the
   established games (25,000+ visits): the ratio of their last-day to
   first-day daily visits, averaged with the same ratio over 3-day
   windows. No-breakout weeks drift down hard (about 0.83 on practice
   data) while breakout weeks sit at 0.96+, so below 0.90 the answer is
   an empty list unless a candidate is overwhelming (probability ≥ 0.8).
   The list length follows the drift too — at most 3 picks in quiet
   weeks, 5 in middling weeks, 10 in strong weeks — because each wrong
   pick dilutes the score when few games break out.

## Running

The grader runs `python3 -P -s main.py` with the case mounted at
`/input/<id>.in`; the answer is written to `/output/<id>.out`. For local
testing, `main.py <input> <output>` also works. Pure standard library,
deterministic, no network, well under the 2-second cap.

## Validation (leave-one-case-out on the 12 practice snapshots)

11 of 12 practice cases score at or above the 0.4 bar (mean score about
0.70), including all three no-breakout weeks answered with an empty list.
