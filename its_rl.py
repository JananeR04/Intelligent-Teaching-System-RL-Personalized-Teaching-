import numpy as np
import pandas as pd
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import os

# --- 1. Data Loading and Normalization ---
# NOTE: This assumes your CSV file "ITS_Combined_RL_Dataset.csv" is available.
try:
    df = pd.read_csv("ITS_Combined_RL_Dataset.csv")
except FileNotFoundError:
    print("Error: 'ITS_Combined_RL_Dataset.csv' not found. Please ensure the file is in the current directory.")
    exit()

# List all possible numeric columns and filter to those present in the DataFrame
possible_num_cols = ["GPA", "Engagement_Score", "Distraction_Events", "Time_Spent_Minutes",
                     "Quiz_Accuracy", "Satisfaction_Score", "Math_Score", "Science_Score", "English_Score"]
num_cols = [col for col in possible_num_cols if col in df.columns]

# The columns used in your original notebook were:
# ['GPA', 'Engagement_Score', 'Distraction_Events', 'Time_Spent_Minutes']
state_features = ['GPA', 'Engagement_Score', 'Distraction_Events', 'Time_Spent_Minutes']
num_actions = 5 # Based on your action_map in the deployment code

# Normalize numeric columns
scaler = MinMaxScaler()
for col in num_cols:
    df[col] = scaler.fit_transform(df[[col]])

print("Numeric columns used as state features:", state_features)


# --- 2. ITS Environment Class (Simulation) ---

class ITS_Environment:
    def __init__(self, data):
        self.data = data
        self.state_dim = len(state_features)
        self.action_dim = num_actions
        self.reset()

    def reset(self):
        # Sample a random student state from the dataset
        row = self.data.sample(1).iloc[0]
        # Ensure state uses only the defined features and is float type
        self.state = row[state_features].values.astype(float) 
        self.reward = 0
        self.t = 0
        return self.state

    def step(self, action_index):
        # --- Simplified Simulation Logic ---
        # Simulate next state by adding small random noise
        next_state = self.state + np.random.uniform(-0.01, 0.03, len(self.state))
        next_state = np.clip(next_state, 0, 1) # Keep values within the normalized range [0, 1]

        # Reward based on simulated mastery and engagement improvement
        # Assuming index 3 (Time_Spent_Minutes) is a proxy for Mastery/Quiz_Accuracy
        # Assuming index 1 (Engagement_Score) is a proxy for Engagement
        mastery_gain = next_state[3] - self.state[3]
        engagement_bonus = next_state[1] * 0.1
        
        # Action index is ignored in this simplified simulation, which is common 
        # in initial RL environments built on static data.
        
        reward = mastery_gain + engagement_bonus

        self.state = next_state
        self.t += 1
        done = self.t >= 20 # Episode ends after 20 steps
        return self.state, reward, done, {}


# --- 3. DQN Model and Agent Classes ---

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
    def forward(self, x):
        # Ensure the input is a FloatTensor
        if not isinstance(x, torch.Tensor):
            x = torch.FloatTensor(x)
        return self.model(x)

class DQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.95, tau=0.01):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.q_net = QNetwork(state_dim, action_dim)
        self.target_net = QNetwork(state_dim, action_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.memory = deque(maxlen=10000)
        self.gamma = gamma
        self.tau = tau  # Soft update factor
        self.batch_size = 64

    def select_action(self, state, eps=0.1):
        if random.random() < eps:
            return random.randint(0, self.action_dim - 1)
        
        with torch.no_grad():
            # Convert state (numpy array) to tensor for network input
            q_values = self.q_net(torch.FloatTensor(state)) 
        return torch.argmax(q_values).item()

    def remember(self, s, a, r, s_next, done):
        self.memory.append((s, a, r, s_next, done))

    def replay(self):
        if len(self.memory) < self.batch_size:
            return
            
        # Sample batch and convert to tensors
        batch = random.sample(self.memory, self.batch_size)
        s, a, r, s_next, done = zip(*batch)
        s = torch.FloatTensor(np.array(s)) # Use np.array for faster conversion
        a = torch.LongTensor(a)
        r = torch.FloatTensor(r)
        s_next = torch.FloatTensor(np.array(s_next))
        done = torch.FloatTensor(done)

        # Compute Q-values and Target
        q_values = self.q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
        next_q = self.target_net(s_next).max(1)[0]
        target = r + self.gamma * next_q * (1 - done)

        # Perform Gradient Descent Step
        loss = nn.MSELoss()(q_values, target.detach())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Soft update target network
        for target_param, param in zip(self.target_net.parameters(), self.q_net.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)


# --- 4. Training Loop and Model Saving ---

env = ITS_Environment(df)
agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_dim)

episodes = 200
all_rewards = []
eps_start = 1.0
eps_end = 0.05
eps_decay = 0.995

print("\n--- Starting DQN Training ---")
for episode in range(episodes):
    state = env.reset()
    total_reward = 0
    eps = max(eps_end, eps_start * (eps_decay ** episode)) # decay epsilon

    for t in range(20):
        action = agent.select_action(state, eps)
        next_state, reward, done, _ = env.step(action)
        agent.remember(state, action, reward, next_state, done)
        agent.replay()
        state = next_state
        total_reward += reward
        if done:
            break

    all_rewards.append(total_reward)
    if (episode + 1) % 10 == 0 or episode == episodes - 1:
        print(f"Episode {episode+1}/{episodes}: Total Reward = {total_reward:.3f}, Epsilon = {eps:.3f}")

# Save the trained Q-network weights
torch.save(agent.q_net.state_dict(), "dqn_its_model.pth")
print("\n✅ Model saved as dqn_its_model.pth")

# Plotting the results (like in your notebook Cell 9)
window = 5
smoothed_rewards = np.convolve(all_rewards, np.ones(window)/window, mode='valid')

plt.figure(figsize=(10,6))
plt.plot(all_rewards, label='Total Reward per Episode (Raw)', alpha=0.5)
plt.plot(smoothed_rewards, label=f'{window}-episode Moving Average', color='red', linewidth=2)
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.title('Learning Curve: ITS Agent Reward Over Episodes')
plt.grid(True)
plt.legend()
plt.show()