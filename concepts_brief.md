# Storm controller: what else can raise the score

* **Author:** Mushfiqur Rahman
* **Date:** 2026-12-28

## Overview

**Question:** can the controller gain at least 50 more points per map while following the rulebook?

**Answer: no. The tested gain is +19.1 ± 3.3 points per map.** This was measured on 56 new maps that no earlier test had used. (± is one standard error.)

Three bots were compared on the same maps:

| Bot | Average | Round score | Public maps round | Gain per map |
|---|---|---|---|---|
| Old bot | 659.2 | 635.8 | 646.9 | – |
| **New bot (now the submission file)** | **678.3** | **651.7** | **670.3** | **+19.1 ± 3.3** |
| From-scratch design | 670.4 | 647.4 | 643.7 | +11.2 ± 2.9 |

"Round score" copies the judging: 0.7 × average + 0.3 × worst map, over 7 maps at a time.

With 60% on private maps and 10% on public maps, this is worth about **12 points** in the weighted total, if the private maps resemble the test maps.

## Analysis

### Weak points first

1. **+50 is close to the best anyone could do here.** A planner that knew every future order, with no weather and no limit on charging pads, beat the old bot by 46.5 ± 6.3. A real bot sees none of that in advance. That planner's result is the best plan it found, not a proven limit.
2. **Long-distance maps are still weak.** They average 580, against 689 for all other maps. In 14 of 15 simulated rounds the worst map was a long-distance one, and the worst map carries 30% of each round.
3. **Private maps may differ from the test maps.** The test maps copy the order timing, weights, rewards and deadlines of the four public maps, and the themes named in the guide. Any other surprise in the private maps is untested.
4. **Orders over 7.5 kg are mostly lost.** They cost the old bot about 132–156 of 700 points per map. Only a Heavy can carry them, and an ideal Heavy earns just 27–31 points from them, so buying more does not pay.

### What changed the picture

Earlier tuning used random maps that did not look like the real ones. They had 12 orders waiting at the start (real maps: 0–2), the wrong weight mix, and the same reward for every priority. Once the test maps matched the public ones, several old choices turned out to be wrong.

### What was added

| Change | Why it helps | Evidence |
|---|---|---|
| Removed the bonus for landing near many orders | It changed which trip was picked but never paid off | +10.0 ± 3.2 |
| Even mix of Scouts and Runners, plus 1 Heavy | Scouts are cheaper and faster, and about half the orders are light | +7.2 ± 2.8 |
| Charging pads go to the drone that can leave soonest | Crowded pads were wasting time | +3.4 ± 1.7 |
| A drone's time costs less when little of the waiting cargo fits it | Scouts were refusing small jobs because heavy orders were waiting | about +5 |
| A drone's time also costs less on long-distance maps | A tick earns less when every trip is long | +6.7 ± 3.8 on 20 new long-distance maps, no change on other types |
| The last tick of a flight also moves toward the next stop | Saves a tick on some flights | about +2 |
| A drone remembers the detour it is flying | It could forget the detour halfway and fly into the storm | Fixes a crash |
| Lowest-battery route when the battery is tight | The faster route could run it empty | Fixes a crash |
| Drops all cargo if that is the only safe way home | It flew home fully loaded and ran out of battery | Fixes a crash |

The gains overlap, so they do not add up to the total.

### The from-scratch design

It plans up to three trips ahead for every drone and keeps reshuffling the whole plan. It was built without looking at the current bot. It beat the old bot clearly, but scored below the new bot on average, on round score and on the public maps.

Two very different designs landed close together. That suggests the remaining limit is not knowing future orders, rather than the choice of algorithm.

## Goals vs. Non-Goals

* **In-Scope Goals:**
  * Raise the average and the worst map without crashes or invalid actions.
  * Stay far below the 30 s CPU limit (now 2–5 s per map).
  * Use only information the rulebook gives the controller.
* **Out-of-Scope Non-Goals:**
  * Rules tuned to one map, reading hidden state, or exploiting the engine.
  * The video. Its script and replays are kept in `video/`.

## Alternatives Weighed

All were rejected on test results. Gains are per map, against the version current at the time.

| Idea | Result | Decision |
|---|---|---|
| Replace the bot with the from-scratch design | +11.2 against +19.1, and 27 points lower on the public maps | Rejected |
| Plan chains of trips | −4.2 ± 1.8 | Rejected |
| Hold orders back for a better load | −6.3 ± 2.0 | Rejected |
| Leave an order to a drone that suits it better | −1.6 ± 2.5 | Rejected, no gain |
| Price orders like a market | −12.7 ± 3.6 | Rejected |
| Park idle drones where orders are expected | −6.9 ± 3.7 | Rejected |
| Choose landing hubs with a demand grid | −15.4 ± 3.7 (old test maps) | Rejected |
| 2 Heavies | −2.0 ± 3.9 | Rejected, no gain |
| 65% Scouts / 40% Scouts | −2.4 ± 5.1 / −3.2 ± 2.2 | Rejected, no gain |
| 65% Scouts on long-distance maps only | −12.3 ± 3.5 | Rejected |
| Search more trips per drone | −0.4 ± 0.6 | Rejected, no gain |
| Scan recon zones on purpose | +1.3 ± 2.1 | Rejected: 17 of 18 zones are already scanned in passing |
| Test plans against sampled future orders | Level on public maps, 10–20 s CPU | Rejected: slow, no gain shown |

### Published work behind these ideas

Most of these were read as page summaries, not in full.

* Pricing orders by who else could take them: [EURO-NeurIPS 2022 winner](https://ar5iv.labs.arxiv.org/html/2304.00789), [truckload dispatch preprint](https://arxiv.org/abs/2607.16891)
* Waiting or leaving now: [Klapp et al.](https://c14750.wpmucdn.com/1474/files/2020/09/DDWP-IA_v2.pdf)
* Testing plans on sampled futures: [Lan et al.](https://ar5iv.labs.arxiv.org/html/2308.14476)
* Planning several trips per vehicle: [Azi et al.](https://www.cirrelt.ca/documentstravail/cirrelt-2010-44.pdf)
* Tuning a simple rule by simulation: [Perkins and Powell](https://ar5iv.arxiv.org/html/1703.04644)
* Fast search for team routing: [Souffriau et al.](https://econpapers.repec.org/RePEc:inm:ortrsc:v:47:y:2013:i:1:p:53-63)

## Key Decisions & Staging for Next Steps

**Decided**

1. Submit the new bot as `DD-2026-CF1AA10D.py`. The previous one is kept as `storm_bot_old.py`.
2. Judge every change on many maps at once. Single maps misled twice: one idea gained 30 points on one map and lost 12.7 on average.
3. Fix crashes even when the average does not move. One crash costs 25 safety points plus the drone and its cargo.

**Next, in this order**

1. **Record the video.** It is 30% of the final score. The script and replays in `video/` now match the new bot.
2. **Keep working on long-distance maps.** This is the best remaining lead, because they are almost always the worst map of a round.
3. **Do not spend more time on tuning settings for all maps at once.** The last two sweeps found nothing clearly better. The only late gain came from studying one weak map type.
