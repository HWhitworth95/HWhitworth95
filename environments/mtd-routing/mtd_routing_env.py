"""Moving Target Defence routing in a 5G SDN. Requires: gymnasium, networkx, numpy.

The agent is the SDN controller. Each step it picks one of K paths for a flow
from a base station (gNB) to the core (UPF). Staying put lets an attacker learn
the route; moving costs flow-table updates; link loads and failures keep changing.
"""
import gymnasium as gym
import networkx as nx
import numpy as np


class MTDRoutingEnv(gym.Env):
    def __init__(self, n_nodes=12, k_paths=4, max_steps=100,
                 attack_cost=2.0, switch_cost=0.1, topology_seed=0):
        self.max_steps, self.attack_cost, self.switch_cost = max_steps, attack_cost, switch_cost

        # Fixed topology; node 0 is the gNB, node n//2 is the UPF
        gnb, upf = 0, n_nodes // 2
        self.graph = nx.random_regular_graph(4, n_nodes, seed=topology_seed)
        self.graph.remove_edges_from([(gnb, upf)])  # traffic must cross at least one switch
        links = {frozenset(e): i for i, e in enumerate(self.graph.edges)}
        # Paths share no switches, so moving really does escape the attacker (at most 4 exist)
        self.paths = sorted(nx.node_disjoint_paths(self.graph, gnb, upf), key=len)[:k_paths]
        self.path_links = [[links[frozenset(e)] for e in zip(p, p[1:])] for p in self.paths]
        self.max_hops = max(map(len, self.path_links))
        self.k, self.n_nodes, self.n_links = len(self.paths), n_nodes, len(links)

        # Action: which path to use. Observation, per path: latency, is up, attacker intel, in use
        self.action_space = gym.spaces.Discrete(self.k)
        self.observation_space = gym.spaces.Box(0, 1, (4 * self.k,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.load = self.np_random.uniform(0.1, 0.6, self.n_links)  # link utilisation
        self.up = np.ones(self.n_links, bool)                       # link is working
        self.intel = np.zeros(self.n_nodes)                         # attacker knowledge per switch
        self.current, self.t = 0, 0
        return self._obs(), {}

    def step(self, action):
        action = int(action)
        switched = action != self.current
        self.current = action
        latency, up, risk = self._path_state(action)

        # Reward: good service, minus the cost of moving and of being hit
        hit = bool(self.np_random.random() < risk)
        reward = (1 - latency if up else -1) - self.switch_cost * switched - self.attack_cost * hit

        # Attacker learns the switches in use and its knowledge of the others goes stale
        used = self.paths[action][1:-1]
        learned = np.minimum(self.intel[used] + 0.1, 1)
        self.intel *= 0.8
        self.intel[used] = learned

        # Network changes: loads drift, links fail (2%) and recover (20%)
        self.load += 0.1 * (0.4 - self.load) + self.np_random.normal(0, 0.08, self.n_links)
        self.load = self.load.clip(0, 1)
        r = self.np_random.random(self.n_links)
        self.up = np.where(self.up, r > 0.02, r < 0.2)

        self.t += 1
        info = {"latency": latency, "up": up, "hit": hit, "switched": switched}
        return self._obs(), float(reward), False, self.t >= self.max_steps, info

    def _path_state(self, i):
        links = self.path_links[i]
        latency = (0.2 + 0.8 * self.load[links]).sum() / self.max_hops
        risk = self.intel[self.paths[i][1:-1]].max(initial=0)  # weakest switch on the path
        return latency, bool(self.up[links].all()), risk

    def _obs(self):
        return np.array([[*self._path_state(i), i == self.current] for i in range(self.k)],
                        np.float32).ravel()


if __name__ == "__main__":
    env = MTDRoutingEnv()

    def greedy(obs):  # best expected reward for the next step only
        latency, up, risk, used = obs.reshape(-1, 4).T
        return np.argmax(np.where(up, 1 - latency, -1) - env.attack_cost * risk
                         - env.switch_cost * (1 - used))

    policies = {"static": lambda obs: 0,
                "random": lambda obs: env.action_space.sample(),
                "greedy": greedy}
    env.action_space.seed(0)
    for name, policy in policies.items():
        total, hits = 0, 0
        for ep in range(100):
            obs, _ = env.reset(seed=ep)
            done = False
            while not done:
                obs, reward, _, done, info = env.step(policy(obs))
                total, hits = total + reward, hits + info["hit"]
        print(f"{name:7s} return {total / 100:7.1f}   hits/episode {hits / 100:5.1f}")
