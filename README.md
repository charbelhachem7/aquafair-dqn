# aquafair-dqn

How much does the weight given to **fairness** in the reward (β) change what a DQN agent learns when it distributes scarce, unreliable water between 4 neighborhoods, compared with simple hand-written strategies?

A custom Gymnasium environment simulates a city with 4 neighborhoods and one reservoir. Every hour a Stable-Baselines3 DQN agent picks which neighborhood gets water. N2 has leaky pipes (40% loss), N4 has the hospital. We train DQN with β ∈ {0, 1, 5, 20} and compare it with hand-written baselines.

**Team:** Charbel (environment), Matteo (baselines + evaluation), Kris (training + plots).

👉 **Who does what, the shared interface, git workflow and timeline: [TEAM_TASKS.md](TEAM_TASKS.md).**

Sections to be filled in as the code lands:

1. Setup
2. How to run
3. Environment spec and design decisions
4. Results
