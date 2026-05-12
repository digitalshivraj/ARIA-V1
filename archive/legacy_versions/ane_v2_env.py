import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import os

class AurumEnvV2(gym.Env):
    """V2 Institutional Environment for ANE"""
    metadata = {'render_modes': ['console']}

    def __init__(self):
        super(AurumEnvV2, self).__init__()
        
        print("Loading XAUUSD V2 Institutional Data...")
        current_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(current_dir, "XAUUSD_V2_Training_Data.csv")
        self.df = pd.read_csv(file_path)
        
        # Actions: 0 = Hold, 1 = Buy, 2 = Sell, 3 = Close Position
        self.action_space = spaces.Discrete(4)
        
        # State: The AI now looks at 15 distinct dimensions of the market
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32)
        
        self.current_step = 0
        self.balance = 10000.0 
        self.position = 0 
        self.entry_price = 0.0
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.balance = 10000.0
        self.position = 0
        self.entry_price = 0.0
        return self._get_obs(), {}
        
    def _get_obs(self):
        # We extract exactly 15 features for the AI to process every minute
        row = self.df.iloc[self.current_step]
        obs = np.array([
            row['close'],          # 1. Price
            row['hour'],           # 2. Session Time
            row['minute'],         # 3. Exact Minute
            row['EMA_20'],         # 4. Micro Trend
            row['EMA_50'],         # 5. Macro Trend
            row['MACD_line'],      # 6. Momentum Engine
            row['MACD_signal'],    # 7. Momentum Trigger
            row['MACD_hist'],      # 8. MACD Divergence
            row['ATR_14'],         # 9. Institutional Volatility
            row['volume_anomaly'], # 10. Order Flow Spikes
            row['body_size'],      # 11. Candle Body
            row['upper_wick'],     # 12. Top Rejection
            row['lower_wick'],     # 13. Bottom Rejection
            row['fvg_bullish'],    # 14. SMC Bullish Gap
            row['fvg_bearish']     # 15. SMC Bearish Gap
        ], dtype=np.float32)
        return obs
        
    def step(self, action):
        self.current_step += 1
        reward = 0.0
        terminated = False
        
        if self.current_step >= len(self.df) - 1:
            terminated = True
            return self._get_obs(), reward, terminated, False, {}
            
        current_price = self.df.iloc[self.current_step]['close']
        
        # Trade Logic
        if action == 1 and self.position == 0: # BUY
            self.position = 1
            self.entry_price = current_price
        elif action == 2 and self.position == 0: # SELL
            self.position = -1
            self.entry_price = current_price
        elif action == 3 and self.position != 0: # CLOSE
            profit = (current_price - self.entry_price) if self.position == 1 else (self.entry_price - current_price)
            self.balance += profit
            self.position = 0
            
            # Asymmetrical Reward system protecting investor capital
            reward = profit * 2 if profit > 0 else profit * 3
                
        # Holding penalty to force decisive trading
        if self.position != 0:
            reward -= 0.1 

        # Hard Kill Switch (Account blows if drops below 80% equity)
        if self.balance < 8000:
            reward = -1000
            terminated = True
            
        return self._get_obs(), reward, terminated, False, {}

# --- Quick Test ---
if __name__ == "__main__":
    env = AurumEnvV2()
    obs, _ = env.reset()
    print("\n--- ANE V2 ENVIRONMENT TEST ---")
    print(f"Observation Array Size: {len(obs)} dimensions loaded successfully.")
    print(f"Sample MACD Hist: {obs[7]:.4f} | ATR: {obs[8]:.4f} | Vol Anomaly: {obs[9]:.2f}x")
    print("V2 Institutional Gym is completely operational.")
