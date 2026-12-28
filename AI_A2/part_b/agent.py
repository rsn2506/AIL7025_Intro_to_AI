import time as tm
import random
from collections import defaultdict

class Agent:
    def __init__(self, env, discount_factor=0.99):
        """
        Initialize the agent.
        """
        self.env = env
        self.gamma = discount_factor
        self.alpha = 0.15  
        
        # Reverting to the proven 5.0 optimistic initialization. 
        # It perfectly balances exploration without breaking the convergence scale.
        self.q_table = defaultdict(lambda: [5.0] * 5)

    def learn_policy(self, time_limit):
        """
        Learn a policy for controlling the car using Tabular Q-learning.
        """
        start_time = tm.time()
        safe_time_limit = time_limit - 1.5 
        
        # Compress exploration to the first 60% of the time limit.
        # This guarantees the agent spends the final 40% of its time running 
        # purely optimal trajectories to perfectly fine-tune the Q-values.
        decay_duration = safe_time_limit * 0.60 
        
        while True:
            elapsed = tm.time() - start_time
            if elapsed >= safe_time_limit:
                break
                
            # Linear decay schedule
            if elapsed < decay_duration:
                epsilon = 1.0 - (elapsed / decay_duration) * 0.99
            else:
                epsilon = 0.01
                
            raw_state = self.env.reset()
            state = (raw_state[0], raw_state[1], tuple(raw_state[2]))
            
            done = False
            step_count = 0
            
            while not done:
                # Periodic clock check inside long surviving episodes
                if step_count % 100 == 0:
                    if tm.time() - start_time >= safe_time_limit:
                        return
                        
                # Inline Epsilon-Greedy selection for maximum loop speed
                if random.random() < epsilon:
                    action = random.randint(0, 4)
                else:
                    q_vals = self.q_table[state]
                    max_q = max(q_vals)
                    # Random tie-breaking during training is good for exploration
                    action = random.choice([a for a, q in enumerate(q_vals) if q == max_q])
                    
                # Execute action
                next_raw_state, reward, done = self.env.step(action)
                next_state = (next_raw_state[0], next_raw_state[1], tuple(next_raw_state[2]))
                
                current_q = self.q_table[state][action]
                max_next_q = max(self.q_table[next_state])
                
                # Standard Bellman Update (Reverted the terminal zero-out to prevent penalizing survival)
                self.q_table[state][action] = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q)
                
                state = next_state
                step_count += 1

    def get_action(self, speed, lane, min_dist):
        """
        Select an action for the current state using the learned policy.
        """
        state = (speed, lane, tuple(min_dist))
        q_vals = self.q_table[state]
        
        # DETERMINISTIC EVALUATION: 
        # Using .index(max()) always returns the first action that achieves the max value.
        # Removing random.choice here prevents the car from randomly swerving when multiple 
        # actions appear equally safe, completely eliminating unforced errors during testing.
        return q_vals.index(max(q_vals))