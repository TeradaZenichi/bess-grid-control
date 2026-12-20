"""Contract D, steps P1-P5: quote, accept, keep, deliver and settle firm total-P profiles (controllers.mpc.flexibility)
in the economic MPC, from its state (t, soc, load)."""
import json
import unittest

import numpy as np
import pandas as pd
from opendss_environment import Action
from powerflow_torch_environment import MicrogridEnv as TorchEnv, NamedEnvironment

from controllers.base import ROOT
from controllers.mpc.flexibility import FIELDS
from controllers.mpc.tools.named import NodeCostMPC

CASE = ROOT / "data/switzerland/5bus_v3/config.json"
BESS = json.loads(CASE.with_name("devices.json").read_text())["bess"][0]


class FlexibilityTest(unittest.TestCase):
    def setUp(self):
        adapter, env = NodeCostMPC(BESS), NamedEnvironment(TorchEnv(CASE))
        env.reset()
        self.policy, self.state = adapter.mpc, adapter.state(env.observe_controller(BESS["bus"], {"bess": ["b1"]},
                                                                                 extra_features=("branches",)))
        self.start = self.policy.now(self.state) + pd.Timedelta(hours=1)

    def request(self, key, hours=1, **values):
        return dict(request_id=key, start=self.start + pd.Timedelta(hours=hours - 1), steps=4, tolerance_kw=.5) | values

    def test_reference_is_free(self):
        offer = self.policy.offer(self.request("r", reduction_kw=0.), self.state)
        self.assertEqual(tuple(offer), FIELDS["offer"])
        self.assertAlmostEqual(offer["price_chf"], 0., places=6)
        self.assertEqual(offer["recovery_h"], 0.)

    def test_rejections(self):
        policy, state = self.policy, self.state
        for request, reason in [(self.request("far", hours=48, p_kw=0.), "outside_horizon"),
                                (self.request("full", steps=40, p_kw=40.), "infeasible")]:
            response = policy.offer(request, state)
            self.assertEqual((tuple(response), response["reason"]), (FIELDS["response"], reason))
        self.assertIsNone(policy.windows)

    def test_offer_accept_repeat(self):
        policy, state = self.policy, self.state
        act = lambda: policy.act([state[0]], [state[1]], [state[2]])
        power = act()
        offer = policy.offer(self.request("r1", p_kw=-30.), state)
        other = policy.offer(self.request("other", p_kw=-30.), state)
        self.assertIsNone(policy.windows)  # quoting stores nothing and keeps the dispatch
        np.testing.assert_array_equal(act(), power)
        self.assertGreaterEqual(offer["price_chf"], 0.)
        self.assertTrue(all(abs(p + 30) <= .5 + 1e-6 for p in offer["p_kw"]))
        selection = dict(request_id="r1", offer_id=offer["offer_id"], payment_chf=offer["price_chf"])
        accepted = policy.respond(selection, state)
        self.assertEqual((tuple(accepted), accepted["status"]), (FIELDS["response"], "accepted"))
        self.assertEqual(policy.limits_at(self.start)[:2], (-30.5, -29.5))
        self.assertIs(policy.respond(dict(selection), state), accepted)
        duplicate = dict(request_id="other", offer_id=other["offer_id"], payment_chf=other["price_chf"])
        self.assertEqual(policy.respond(duplicate, state)["reason"], "conflict")
        self.assertEqual(policy.limits_at(self.start)[2], ["r1/0"])
        self.assertEqual(policy.respond(selection | dict(payment_chf=9.), state)["reason"], "changed")
        self.assertEqual(policy.offer(self.request("r2", p_kw=0.), state)["reason"], "conflict")

        later = policy.offer(self.request("r3", hours=3, p_kw=10.), state)
        self.assertEqual(policy.respond(dict(request_id="r3", offer_id=later["offer_id"],
                                             payment_chf=later["price_chf"] - 1), state)["reason"], "price")
        expired = policy.offer(self.request("r4", hours=3, p_kw=10.), state)
        policy.offers[expired["offer_id"]]["valid_until"] = policy.now(state)
        self.assertEqual(policy.respond(dict(request_id="r4", offer_id=expired["offer_id"]), state)["reason"], "expired")
        self.assertEqual(policy.respond(dict(request_id="r5", offer_id="r4/1"), state)["reason"], "unknown")


class ScriptedBuyerTest(unittest.TestCase):
    def test_closed_loop(self):
        """Torch closed loop through the named adapter: request, offer, accept, deliver four steps, settle once."""
        adapter, env = NodeCostMPC(BESS), NamedEnvironment(TorchEnv(CASE))
        policy, (obs, _) = adapter.mpc, env.reset()
        local = lambda: adapter.state(env.observe_controller(BESS["bus"], {"bess": ["b1"]}, extra_features=("branches",)))
        start = pd.Timestamp(obs["timestamp"]) + pd.Timedelta(hours=1)
        offer = policy.offer(dict(request_id="s", start=start, steps=4, p_kw=-20., tolerance_kw=.5), local())
        payment = offer["price_chf"] + 1.
        policy.respond(dict(request_id="s", offer_id=offer["offer_id"], payment_chf=payment), local())
        self.assertEqual(policy.settle_service(dict(request_id="s", amount_chf=payment))["status"], "pending")
        records = []
        for _ in range(8):
            action = adapter.act(env.observe_controller(BESS["bus"], {"bess": ["b1"]}, extra_features=("branches",)))
            info = env.step(env.compose_actions(Action(bess={"b1": action})))[-1]
            adapter.record(info)
            report = adapter.report(info)
            records += policy.deliver(report["start"], sum(report["executed_p_kw"].values()))
        self.assertEqual([pd.Timestamp(r["start"]) for r in records], list(pd.date_range(start, periods=4, freq="15min")))
        self.assertTrue(all(tuple(r) == FIELDS["report"] and r["error_kw"] <= 1e-3 and abs(r["p_kw"] + 20) <= .5 + 1e-3
                            for r in records))
        amount = payment * sum(r["error_kw"] <= 1e-3 for r in records) / 4  # the buyer's own count
        self.assertEqual(policy.settle_service(dict(request_id="s", amount_chf=amount - 1))["status"], "disputed")
        settled = policy.settle_service(dict(request_id="s", amount_chf=amount))
        self.assertEqual((tuple(settled), settled["status"]), (FIELDS["settlement"], "settled"))
        self.assertIs(policy.settle_service(dict(request_id="s", amount_chf=amount)), settled)  # paid at most once
        self.assertEqual(policy.settle_service(dict(request_id="x", amount_chf=1.))["status"], "unknown")


if __name__ == "__main__":
    unittest.main()
