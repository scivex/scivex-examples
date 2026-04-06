"""RL: CartPole with pyscivex."""
import pyscivex as sv


def main():
    print("=== RL: CartPole ===\n")

    # 1. Create environment
    print("--- Environment ---")
    env = sv.rl.CartPole()
    state = env.reset()
    print(f"  Initial state dim: {len(state)}")
    print(f"  State: [{', '.join(f'{s:.4f}' for s in state)}]")

    # 2. Random agent
    print("\n--- Random Agent (10 episodes) ---")
    import random
    random.seed(42)
    rewards = []
    for ep in range(10):
        state = env.reset()
        total = 0.0
        for step in range(200):
            action = random.randint(0, 1)
            result = env.step(action)  # returns dict
            state = result['observation']
            reward = result['reward']
            done = result['done']
            total += reward
            if done:
                break
        rewards.append(total)

    avg = sum(rewards) / len(rewards)
    print(f"  Episode rewards: {[int(r) for r in rewards]}")
    print(f"  Average reward: {avg:.1f}")

    # 3. Simple heuristic agent (push toward center)
    print("\n--- Heuristic Agent (10 episodes) ---")
    heuristic_rewards = []
    for ep in range(10):
        state = env.reset()
        total = 0.0
        for step in range(500):
            # Push in direction of pole angle
            action = 1 if state[2] > 0 else 0
            result = env.step(action)
            state = result['observation']
            reward = result['reward']
            done = result['done']
            total += reward
            if done:
                break
        heuristic_rewards.append(total)

    avg_h = sum(heuristic_rewards) / len(heuristic_rewards)
    print(f"  Episode rewards: {[int(r) for r in heuristic_rewards]}")
    print(f"  Average reward: {avg_h:.1f}")
    print(f"  Improvement over random: {avg_h - avg:.1f}")


if __name__ == "__main__":
    main()
