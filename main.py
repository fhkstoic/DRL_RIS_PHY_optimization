"""Mean sum rate of exhaustive search, AO, DQN and DDPG at 0, 10 and 20 dB."""
import argparse

import agents
from system import (P_TX, SNR_DB, TEST, alternating_optimization, draw_channels, exhaustive, rate_of,
                    rng_stream)

N_TEST = 5000


def evaluate(paths):
    points = [2, 4, 6]                              # 0, 10 and 20 dB
    models = [agents.load(path) for path in paths]
    rows = [("Bound", []), ("AO", [])] + [(agent.name, []) for agent, _ in models]
    for i in points:
        ch = draw_channels(rng_stream(TEST, i), N_TEST)
        rows[0][1].append(exhaustive(ch, P_TX[i]).mean())
        rows[1][1].append(alternating_optimization(ch, P_TX[i]).mean())
        for (agent, scale), (_, values) in zip(models, rows[2:]):
            psi = agent.configuration(agent.act(agents.state(ch, i, scale)))
            values.append(rate_of(ch, psi, P_TX[i]).mean())

    print(f"Mean sum rate (bit/s/Hz), {N_TEST} test draws per SNR")
    print("SNR (dB)" + "".join(f"{SNR_DB[i]:9.0f}" for i in points))
    for name, values in rows:
        print(f"{name:8s}" + "".join(f"{v:9.3f}" for v in values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["dqn_model.pt", "ddpg_model.pt"],
                        help="trained models to evaluate")
    parser.add_argument("--train", choices=["dqn", "ddpg"], help="train a new model instead")
    parser.add_argument("--save", default="new_model.pt", help="file for the new model")
    parser.add_argument("--steps", type=int, default=1_000_000, help="training steps")
    args = parser.parse_args()
    if args.train:
        agents.train(args.train, args.save, args.steps)
    else:
        evaluate(args.models)
