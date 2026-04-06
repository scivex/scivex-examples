"""GridWorld reinforcement learning with pyscivex."""
import pyscivex as sv

# Create a 5x5 GridWorld
env = sv.rl.GridWorld(5)
state = env.reset()
print(f"GridWorld 5x5, initial state: {state}")

# Run a simple episode with random-ish actions
total_reward = 0
for step in range(20):
    action = step % 4  # 0=up, 1=right, 2=down, 3=left
    result = env.step(action)
    if isinstance(result, tuple):
        state, reward, done = result[0], result[1], result[2]
    else:
        state = result
        reward = 0
        done = False
    total_reward += reward
    if done:
        print(f"  Episode done at step {step + 1}, total reward: {total_reward}")
        break
else:
    print(f"  Episode ended after 20 steps, total reward: {total_reward}")

# CartPole
print("\n--- CartPole ---")
cart = sv.rl.CartPole()
obs = cart.reset()
print(f"Initial observation: {obs}")

steps = 0
done = False
while not done and steps < 200:
    action = 0 if steps % 2 == 0 else 1
    result = cart.step(action)
    done = result[2] if isinstance(result, tuple) else False
    steps += 1
print(f"CartPole survived {steps} steps")

# Replay buffer
print("\n--- ReplayBuffer ---")
buf = sv.rl.ReplayBuffer(1000)
for i in range(50):
    buf.push([float(i), 0.0, 0.0, 0.0], i % 2, 1.0,
             [float(i + 1), 0.0, 0.0, 0.0], False)
batch = buf.sample(8)
print(f"Sampled batch of 8 from buffer with 50 transitions")
