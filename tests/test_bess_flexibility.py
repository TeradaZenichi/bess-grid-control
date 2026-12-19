"""Contract D, steps P1-P3: quote, accept and keep firm total-P profiles (controllers.mpc.flexibility)."""
import json
import unittest

import pandas as pd
from opendss_environment import Action
from powerflow_torch_environment import MicrogridEnv as TorchEnv, NamedEnvironment

from controllers.base import ROOT
from controllers.mpc.flexibility import FIELDS
from controllers.mpc.node_cost import NodeCostMPC

CASE = ROOT / "data/switzerland/5bus_v3/config.json"
BESS = json.loads(CASE.with_name("devices.json").read_text())["bess"][0]


class FlexibilityTest(unittest.TestCase):
    def setUp(self):
        self.policy, env = NodeCostMPC(BESS), NamedEnvironment(TorchEnv(CASE))
        env.reset()
        self.obs = env.observe_controller(BESS["bus"], {"bess": ["b1"]}, extra_features=("branches",))
        self.start = pd.Timestamp(self.obs["timestamp"]) + pd.Timedelta(hours=1)

    def request(self, key, hours=1, **values):
        return dict(request_id=key, start=self.start + pd.Timedelta(hours=hours - 1), steps=4, tolerance_kw=.5) | values

    def test_reference_is_free(self):
        offer = self.policy.offer(self.request("r", reduction_kw=0.), self.obs)
        self.assertEqual(tuple(offer), FIELDS["offer"])
        self.assertAlmostEqual(offer["price_chf"], 0., places=6)
        self.assertEqual(offer["recovery_h"], 0.)

    def test_rejections(self):
        policy, obs = self.policy, self.obs
        for request, reason in [(self.request("far", hours=48, p_kw=0.), "outside_horizon"),
                                (self.request("full", steps=40, p_kw=40.), "infeasible")]:
            response = policy.offer(request, obs)
            self.assertEqual((tuple(response), response["reason"]), (FIELDS["response"], reason))
        self.assertIsNone(policy.windows)

    def test_offer_accept_repeat(self):
        policy, obs = self.policy, self.obs
        power = NodeCostMPC(BESS).act(obs).p_pu
        offer = policy.offer(self.request("r1", p_kw=-30.), obs)
        self.assertIsNone(policy.windows)  # quoting stores nothing and keeps the dispatch
        self.assertEqual(policy.act(obs).p_pu, power)
        self.assertGreaterEqual(offer["price_chf"], 0.)
        self.assertTrue(all(abs(p + 30) <= .5 + 1e-6 for p in offer["p_kw"]))
        selection = dict(request_id="r1", offer_id=offer["offer_id"], payment_chf=offer["price_chf"])
        accepted = policy.respond(selection, obs)
        self.assertEqual((tuple(accepted), accepted["status"]), (FIELDS["response"], "accepted"))
        self.assertEqual(policy.limits_at(self.start)[:2], (-30.5, -29.5))
        self.assertIs(policy.respond(dict(selection), obs), accepted)
        self.assertEqual(policy.respond(selection | dict(payment_chf=9.), obs)["reason"], "changed")
        self.assertEqual(policy.offer(self.request("r2", p_kw=0.), obs)["reason"], "conflict")

        later = policy.offer(self.request("r3", hours=3, p_kw=10.), obs)
        self.assertEqual(policy.respond(dict(request_id="r3", offer_id=later["offer_id"],
                                             payment_chf=later["price_chf"] - 1), obs)["reason"], "price")
        expired = policy.offer(self.request("r4", hours=3, p_kw=10.), obs)
        policy.offers[expired["offer_id"]]["valid_until"] = pd.Timestamp(obs["timestamp"])
        self.assertEqual(policy.respond(dict(request_id="r4", offer_id=expired["offer_id"]), obs)["reason"], "expired")
        self.assertEqual(policy.respond(dict(request_id="r5", offer_id="r4/1"), obs)["reason"], "unknown")


class ScriptedBuyerTest(unittest.TestCase):
    def test_closed_loop(self):
        """Torch closed loop: request, offer, accept, deliver four steps, settle once."""
        policy, env = NodeCostMPC(BESS), NamedEnvironment(TorchEnv(CASE))
        obs, _ = env.reset()
        local = lambda: env.observe_controller(BESS["bus"], {"bess": ["b1"]}, extra_features=("branches",))
        start = pd.Timestamp(obs["timestamp"]) + pd.Timedelta(hours=1)
        offer = policy.offer(dict(request_id="s", start=start, steps=4, p_kw=-20., tolerance_kw=.5), local())
        payment = offer["price_chf"] + 1.
        policy.respond(dict(request_id="s", offer_id=offer["offer_id"], payment_chf=payment), local())
        self.assertEqual(policy.settle_service(dict(request_id="s", amount_chf=payment))["status"], "pending")
        records = []
        for _ in range(8):
            action = policy.act(local())
            info = env.step(env.compose_actions(Action(bess={"b1": action})))[-1]
            records += policy.deliver(policy.report(info))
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
