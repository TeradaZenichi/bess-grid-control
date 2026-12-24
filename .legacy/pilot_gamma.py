"""Unbalance pilots with a shorter horizon (gamma 0.99, about one day), against pilot_objectives.py (0.999).

TD3 also gets the penalty on saturated actions. Run python pilot_gamma.py.
"""
import pilot_objectives


SHORT = dict(objectives=("unbalance",), gamma=0.99)
OPTIONS = {"sac-gamma": SHORT, "td3-gamma": SHORT | dict(logit_penalty=0.01), "ppo-gamma": SHORT}
WAVES = [{"sac-gamma": 39, "td3-gamma": 39, "ppo-gamma": 156}]


def main(short=False, waves=WAVES):
    pilot_objectives.pilot_dell.main(waves, short, OPTIONS)


if __name__ == "__main__":
    main()
