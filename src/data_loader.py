import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

class DataLoader:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.app_usage = None
        self.personality_scores = None

    def generate_dummy_data(self, n_users=500, n_sessions_per_user=50):
        """Generate dummy app usage and personality data"""
        np.random.seed(42)

        # Common app names
        apps = ['Instagram', 'WhatsApp', 'YouTube', 'Gmail', 'Twitter', 'Facebook',
                'LinkedIn', 'Spotify', 'Netflix', 'VS Code', 'Chrome', 'Slack',
                'Telegram', 'TikTok', 'Reddit', 'Discord', 'Zoom', 'Teams']

        # Generate app usage data
        app_usage_data = []
        for user_id in range(1, n_users + 1):
            for _ in range(n_sessions_per_user):
                app_name = np.random.choice(apps)
                start_time = datetime(2024, 1, 1) + timedelta(
                    days=np.random.randint(0, 90),
                    hours=np.random.randint(0, 24),
                    minutes=np.random.randint(0, 60)
                )
                duration_minutes = np.random.gamma(shape=2, scale=15) + 1
                end_time = start_time + timedelta(minutes=duration_minutes)

                app_usage_data.append({
                    'user_id': user_id,
                    'app_name': app_name,
                    'start_time': start_time,
                    'end_time': end_time
                })

        self.app_usage = pd.DataFrame(app_usage_data)

        # Generate personality scores (Big Five)
        personality_data = []
        for user_id in range(1, n_users + 1):
            personality_data.append({
                'user_id': user_id,
                'Extraversion': np.random.uniform(0, 1),
                'Agreeableness': np.random.uniform(0, 1),
                'Conscientiousness': np.random.uniform(0, 1),
                'Neuroticism': np.random.uniform(0, 1),
                'Openness': np.random.uniform(0, 1)
            })

        self.personality_scores = pd.DataFrame(personality_data)
        return self.app_usage, self.personality_scores

    def load_data(self, use_dummy=True):
        """Load app usage and personality scores"""
        if use_dummy:
            return self.generate_dummy_data()

        # Load from CSV files
        app_usage_path = os.path.join(self.data_dir, 'raw', 'app_usage.csv')
        personality_path = os.path.join(self.data_dir, 'raw', 'personality_scores.csv')

        self.app_usage = pd.read_csv(app_usage_path)
        self.personality_scores = pd.read_csv(personality_path)

        self.app_usage['start_time'] = pd.to_datetime(self.app_usage['start_time'])
        self.app_usage['end_time'] = pd.to_datetime(self.app_usage['end_time'])

        return self.app_usage, self.personality_scores

    def save_dummy_data(self):
        """Save dummy data to CSV for reference"""
        os.makedirs(os.path.join(self.data_dir, 'raw'), exist_ok=True)
        self.app_usage.to_csv(os.path.join(self.data_dir, 'raw', 'app_usage.csv'), index=False)
        self.personality_scores.to_csv(os.path.join(self.data_dir, 'raw', 'personality_scores.csv'), index=False)
