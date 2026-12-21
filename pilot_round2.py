"""Windows pilots for TD3 saturation and SAC economics. Run python pilot_round2.py."""
import json

import pilot_dell


LR = dict(actor_lr=1e-4)
OPTIONS = {
    "sac": {}, "td3": {}, "residual_td3": {},
    "sac-zero": dict(zero_centered=True), "td3-lr": LR, "residual_td3-lr": LR,
    "sac-scale": dict(reward_scale=.25), "td3-reg": LR | dict(logit_penalty=.01),
    "residual_td3-reg": LR | dict(logit_penalty=.01),
    "sac-past": dict(past_bill=True), "td3-init": LR | dict(small_init=True),
    "td3-noise": LR | dict(reflect_noise=True), "residual_td3-noise": LR | dict(reflect_noise=True),
}
WAVES = (dict(sac=39, td3=39, residual_td3=78),
         {"sac-zero": 39, "td3-lr": 39, "residual_td3-lr": 78},
         {"sac-scale": 39, "td3-reg": 39, "residual_td3-reg": 78},
         {"sac-past": 39, "td3-noise": 39, "residual_td3-noise": 78},
         {"td3-init": 39})


def instrument(trainer):
    """Keep diagnostics local to the pilot. Use the same frozen actor and critics for each validation."""
    from copy import deepcopy
    import torch

    prepare, update, validate = trainer.prepare, trainer.update, trainer._validate
    count = 0

    def setup():
        nonlocal critic
        sizes = prepare()
        critic = deepcopy(trainer.critic).eval()
        return sizes

    def measured(batch):
        nonlocal count
        losses = update(batch)
        count += 1
        if count == 2 or count % 500 == 0:
            row = dict(update=count, reward_std=batch["reward"][:, 0].std(unbiased=False).item())
            for name in ("actor", "critic"):
                grads = [p.grad.flatten() for p in getattr(trainer, name).parameters() if p.grad is not None]
                row[name + "_grad"] = torch.cat(grads).norm().item()
            with trainer.checkpoint.with_name("gradients.jsonl").open("a") as stream:
                print(json.dumps(row, allow_nan=False), file=stream)
        return losses

    @torch.no_grad()
    def audit(output, actor, weights, episode, training_steps):
        states, logits = [], []
        def capture(_, inputs, values):
            states.append(inputs[0])
            logits.append(values)
        hook = actor.network.register_forward_hook(capture)
        result = validate(output, actor, weights, episode, training_steps)
        hook.remove()
        x, z = torch.cat(states), torch.cat(logits)
        if trainer.config.controller_type == "sac":
            z = z.chunk(2, 1)[0]
        u = z.tanh()
        soc = x[:, -trainer.config.history_steps - len(trainer.FEATURES) + trainer.FEATURES.index("soc_frac")]
        row = dict(steps=training_steps, soc_mean=soc.mean().item(), soc_low=(soc < .2).float().mean().item(),
                   soc_high=(soc > .9).float().mean().item(), saturation=(u.abs() > .999).float().mean(0).tolist(),
                   z_quantiles=z.quantile(torch.tensor([.05, .5, .95]), dim=0).tolist(),
                   action_quantiles=u.quantile(torch.tensor([.05, .5, .95]), dim=0).tolist())
        if hasattr(actor, "reflect_noise"):
            noise = torch.randn(u.shape, generator=torch.Generator().manual_seed(trainer.config.seed))
            noisy = u + (trainer.config.exploration_noise * noise).clamp(-1, 1)
            explored = actor.bound(noisy)
            row["noise_outside"] = (noisy.abs() > 1).float().mean().item()
            row["explored_saturation"] = (explored.abs() > .999).float().mean().item()
        critic.load_state_dict(weights)
        for key, action in [("actor", actor.project(x, u)), ("idle", torch.zeros_like(u))]:
            row[key] = [q(x, action).mean().item() for q in (critic.q1, critic.q2)]
        if u.shape[1] == 1:
            for key, sign in [("discharge", -1), ("charge", 1)]:
                action = actor.project(x, torch.full_like(u, sign))
                row[key] = [q(x, action).mean().item() for q in (critic.q1, critic.q2)]
        with (output / "diagnostics.jsonl").open("a") as stream:
            print(json.dumps(row, allow_nan=False), file=stream)
        return result

    critic = None
    trainer.prepare, trainer.update, trainer._validate = setup, measured, audit
    train = trainer.train
    def save_last(**kwargs):
        result = train(**kwargs)
        torch.save(dict(actor=trainer.actor.state_dict(), critic=trainer.critic.state_dict(),
                        settings=vars(trainer.config)), trainer.checkpoint.with_name("last.pt"))
        return result
    trainer.train = save_last


def main(short=False, waves=WAVES):
    pilot_dell.main(waves, short, OPTIONS)


if __name__ == "__main__":
    main()
