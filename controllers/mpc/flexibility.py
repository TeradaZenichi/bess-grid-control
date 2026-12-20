"""Quote, accept, deliver and settle firm total-P profiles at the BESS AC terminal (contract D, steps P1-P5).

A commitment is a set of firm PowerLimits windows [p - tolerance, p + tolerance], one per step: the MPC,
the residual and report() already read windows, so execution needs nothing else. First version: one option
per request, zero margin over the opportunity cost, no counteroffer, at most one commitment per step.
"""
import numpy as np
import pandas as pd

from .node_cost import solve

FIELDS = {"offer": ("offer_id", "request_id", "start", "steps", "step_s", "p_kw", "tolerance_kw", "valid_until",
                    "price_chf", "recovery_h"),
          "response": ("request_id", "offer_id", "status", "reason"),
          "report": ("request_id", "start", "p_kw", "error_kw"),
          "settlement": ("request_id", "amount_chf", "expected_chf", "status")}
VALID_S = 900  # offer validity
RECOVERY_KWH = 0.5  # stored-energy band around the reference that ends the recovery
DELIVERY_KW = 1e-3  # a step is delivered when the executed P is this close to its band


def public(kind, message):
    """I2 message: only the listed keys leave the BESS (no SoC, energy or private cost)."""
    return {key: message.get(key) for key in FIELDS[kind]}


class Flexibility:
    """Mixin for an MPC with PowerLimits, case and problem(*state) (solve() arguments and horizon timestamps);
    a state starts with the step index of case.timestamps, the current time."""

    offers = responses = delivered = settlements = None

    def now(self, state):
        return pd.Timestamp(self.case.timestamps[int(state[0])])

    def quote(self, state, windows=()):
        """solve() over this step's horizon with the stored windows plus extra firm ones; stored windows unchanged."""
        problem, times = self.problem(*state)
        stored = self.windows
        for window in windows:
            self.set_limits(window, now=self.now(state), firm=True)
        limits, self.windows = self.horizon_limits(times), stored
        return solve(**problem, limits=limits), pd.DatetimeIndex(times), problem["dt"]

    def firm_conflict(self, times):
        return any(hard and start <= t < end for t in times for start, end, *_, hard in (self.windows or {}).values())

    def offer(self, request, state):
        """Price a firm profile (absolute p_kw, or reduction_kw below the reference plan) or reject it."""
        reference, times, dt = self.quote(state)
        step = pd.Timedelta(seconds=request.get("step_s", 900))
        when = pd.Timestamp(request["start"]) + step * np.arange(request["steps"])
        inside, reason = times.isin(when), None
        if reference is None or inside.sum() < len(when) or step != pd.Timedelta(hours=dt):
            reason = "outside_horizon"
        elif self.firm_conflict(when):
            reason = "conflict"
        else:
            target = (reference["power"][inside] - request["reduction_kw"] if "reduction_kw" in request
                      else np.broadcast_to(request["p_kw"], len(when)))
            tolerance = request.get("tolerance_kw", 0.)
            windows = [dict(id=f"{request['request_id']}/{k}", start=t, steps=1, step_s=step.seconds,
                            p_min_kw=p - tolerance, p_max_kw=p + tolerance) for k, (t, p) in enumerate(zip(when, target))]
            option = self.quote(state, windows)[0]
            reason = "infeasible" if option is None else None
        if reason:
            return public("response", request | {"status": "rejected", "reason": reason})
        end = np.flatnonzero(inside)[-1] + 1  # first step after the service
        back = np.flatnonzero(np.abs(option["energy"] - reference["energy"])[end - 1:] <= RECOVERY_KWH)
        offer = request | {"offer_id": f"{request['request_id']}/1", "step_s": step.seconds, "tolerance_kw": tolerance,
                           "p_kw": option["power"][inside].tolist(), "windows": windows,
                           "valid_until": self.now(state) + pd.Timedelta(seconds=VALID_S),
                           "price_chf": float(max(0., sum(option["cost"].values()) - sum(reference["cost"].values()))),
                           "recovery_h": back[0] * dt if len(back) else None}
        self.offers = {**(self.offers or {}), offer["offer_id"]: offer}
        return public("offer", offer)

    def respond(self, selection, state):
        """Accept a selected offer once: still valid, paid at least its price, feasible from the current state.

        The same selection again returns the recorded response; other content under the same request_id is rejected.
        """
        key, now = selection["request_id"], self.now(state)
        if key in (self.responses or {}):
            stored, response = self.responses[key]
            return response if stored == selection else public("response", selection | {"status": "rejected",
                                                                                         "reason": "changed"})
        offer = (self.offers or {}).get(selection.get("offer_id"))
        reason = ("unknown" if offer is None or offer["request_id"] != key else
                  "expired" if now >= offer["valid_until"] else
                  "price" if selection.get("payment_chf", 0.) < offer["price_chf"] else
                  "conflict" if self.firm_conflict(w["start"] for w in offer["windows"]) else
                  "infeasible" if self.quote(state, offer["windows"])[0] is None else None)
        if reason is None:
            for window in offer["windows"]:
                self.set_limits(window, now=now, firm=True)
        response = public("response", selection | {"status": "rejected" if reason else "accepted", "reason": reason})
        self.responses = {**(self.responses or {}), key: (selection, response)}
        return response

    def accepted(self, key):
        """The selection and offer of an accepted request, or None."""
        selection, response = (self.responses or {}).get(key, (None, {}))
        if response.get("status") == "accepted":
            return selection, self.offers[selection["offer_id"]]

    def deliver(self, start, power):
        """Public delivery records of the step starting at `start` with executed total P `power` (kW), one per
        commitment active in it."""
        records = []
        for name in self.limits_at(start)[2]:
            key, _, k = name.rpartition("/")
            if self.accepted(key):
                window = self.accepted(key)[1]["windows"][int(k)]
                error = max(window["p_min_kw"] - power, power - window["p_max_kw"], 0.)
                self.delivered = {**(self.delivered or {}), (key, int(k)): error}
                records.append(public("report", dict(request_id=key, start=start, p_kw=power, error_kw=error)))
        return records

    def settle_service(self, settlement):
        """Reconcile the buyer's amount with the agreed payment times the delivered share of steps.

        Settled once (later calls return the record); pending while a step has no report; disputed if it differs.
        """
        key = settlement["request_id"]
        if key in (self.settlements or {}):
            return self.settlements[key]
        if not self.accepted(key):
            return public("settlement", settlement | {"status": "unknown"})
        selection, offer = self.accepted(key)
        errors = [(self.delivered or {}).get((key, k)) for k in range(len(offer["windows"]))]
        if None in errors:
            return public("settlement", settlement | {"status": "pending"})
        expected = float(selection.get("payment_chf", 0.) * np.mean([e <= DELIVERY_KW for e in errors]))
        status = "settled" if abs(settlement["amount_chf"] - expected) <= .01 else "disputed"
        record = public("settlement", settlement | {"expected_chf": expected, "status": status})
        if status == "settled":
            self.settlements = {**(self.settlements or {}), key: record}
        return record
