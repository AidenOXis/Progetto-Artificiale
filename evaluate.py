"""Play many games without the interface and count how often each detective is right.

Usage: python evaluate.py [games]
"""
import random
import sys

from app import DetectiveL, DetectiveNear, Kira, SocialNetwork


def play(seed, people, turns):
    random.seed(seed)
    network = SocialNetwork(people)
    kira = Kira(network)
    kira.assign(random.choice(network.nodes))
    detective_l, near = DetectiveL(network), DetectiveNear(network)
    for _ in range(turns):
        network.simulate_interactions()
        kira.act()
        network.simulate_declarations()
        detective_l.analyze()
        near.analyze()
        alive = sum(not network.graph.nodes[n]["is_victim"] for n in network.nodes)
        if alive <= 1:
            break
    # The last value is the chance of finding Kira by picking a survivor at random.
    return detective_l.guess_kira() == kira.node, near.guess_kira() == kira.node, 1 / alive


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    for people, turns in ((10, 5), (20, 10)):
        results = [play(seed, people, turns) for seed in range(games)]
        l, near, chance = (100 * sum(column) / games for column in zip(*results))
        print(f"{people} people, {turns} turns: L {l:.0f}%, Near {near:.0f}%, random {chance:.0f}%")
