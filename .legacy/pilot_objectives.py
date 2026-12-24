"""Pilots of the direct agents on each isolated grid objective (no economic term), in that order, two at a time.

Run python pilot_objectives.py. Results in results/<case>/<objective>/<agent>/ and results/pilots/.
"""
import pilot_dell


EPISODES = {"sac": 39, "td3": 39, "ppo": 156}
OBJECTIVES = ("voltage", "unbalance", "overload")
WAVES = [{f"{agent}-{term}": n for term in OBJECTIVES for agent, n in EPISODES.items()}]
OPTIONS = {f"{agent}-{term}": dict(objectives=(term,)) for agent in EPISODES for term in OBJECTIVES}
pilot_dell.WORKERS, pilot_dell.MIN_FREE_GIB = 2, 3  # two runs at a time, about 2.2 GiB


def main(short=False, waves=WAVES):
    pilot_dell.main(waves, short, OPTIONS)


if __name__ == "__main__":
    main()
