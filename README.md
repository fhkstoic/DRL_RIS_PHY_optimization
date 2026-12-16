# Reference code: DQN and DDPG for RIS configuration
Code for the running example in "Deep Reinforcement Learning for RIS-Assisted Physical-Layer Optimization: Foundations, Methods, and Research Directions" (M = 2 antennas, K = 2 users, N = 4 RIS elements, 2-bit phases).

- `system.py`: channel model, WMMSE precoder, alternating optimization (AO), exhaustive search (the bound)
- `agents.py`: DQN and DDPG agents with discount 0, and their training
- `main.py`: prints the mean sum rate of the bound, AO, DQN and DDPG at 0, 10 and 20 dB
- `dqn_model.pt`, `ddpg_model.pt`: for each agent, one of the five training runs in the paper. The paper reports the mean of the five runs, so its DQN and DDPG values differ slightly.

Python 3.13. Run from this folder:

    pip install -r requirements.txt
    python main.py                      # about 2 minutes on a 10-core CPU
    python main.py --train ddpg         # optional, or dqn; then: python main.py --models new_model.pt
Not included: discount 0.9, the battery and secrecy examples, tuning, confidence intervals and plots.
