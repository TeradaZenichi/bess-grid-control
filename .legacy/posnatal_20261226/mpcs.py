from . import run
for term, letter in (("voltage", "V"), ("overload", "O"), ("unbalance", "U")):
    run.torch.set_num_threads(2)
    run.baseline(f"mpc_local_E{letter}", f"mpc_economic_{term}")
