def policy(path, factory):
    """Deterministic actor of a saved run (actor.pt) with the physical dispatch of its collector."""
    import torch
    from .torch_collection import stack_states
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    specialist = factory(checkpoint["settings"])
    _, _, scopes = specialist.prepare()
    specialist.actor.load_state_dict(checkpoint["actor"])
    specialist.actor.eval()

    @torch.no_grad()
    def act(m):
        obs = m["obs"]
        if act.collector is None:
            act.collector = specialist.COLLECTOR(specialist, len(obs.index), scopes)
        collector = act.collector
        collector.encode(obs, obs.active, loads=m["forecast"][obs.active.numpy()])
        lanes = obs.active.nonzero().flatten()
        action = specialist.actor.deterministic_action(stack_states(collector._states(lanes.tolist()).values()))
        dispatch = collector.dispatch(lanes, action, obs)
        return dispatch[:, collector.target].numpy() * collector.env.base_kva
    act.specialist, act.collector = specialist, None
    return act
