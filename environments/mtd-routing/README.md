# Moving Target Defence Routing in a 5G SDN

A Gymnasium environment for evaluating defensive path selection in a simulated software-defined 5G network. The agent acts as the SDN controller, selecting a node-disjoint route between a gNB and the UPF.

## Environment design

- **State:** Per-path normalised latency, availability, attacker knowledge and current-path indicator.
- **Action:** Select one of the available candidate paths.
- **Reward:** Service quality, penalised by route-switching costs and simulated attack events.
- **Dynamics:** Link utilisation changes over time, links can fail or recover, and attacker knowledge accumulates on the active path and decays elsewhere.

The script includes static, random and one-step greedy baseline policies, reporting average episode return and attack hits.

## Run

```bash
pip install gymnasium networkx numpy
python mtd_routing_env.py
```

[Python environment implementation](mtd_routing_env.py)
