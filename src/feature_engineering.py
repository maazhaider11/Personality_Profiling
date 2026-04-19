import pandas as pd
import numpy as np
from scipy.stats import entropy

class FeatureEngineer:
    def __init__(self, app_usage_df):
        self.app_usage = app_usage_df

    def engineer_features(self):
        """Extract features from app usage data"""
        features = []

        for user_id in self.app_usage['user_id'].unique():
            user_sessions = self.app_usage[self.app_usage['user_id'] == user_id]
            features.append(self._extract_user_features(user_id, user_sessions))

        return pd.DataFrame(features)

    def _extract_user_features(self, user_id, sessions_df):
        """Extract features for a single user"""
        features = {'user_id': user_id}

        # Total usage metrics
        sessions_df['duration_minutes'] = (sessions_df['end_time'] - sessions_df['start_time']).dt.total_seconds() / 60
        features['total_sessions'] = len(sessions_df)
        features['total_usage_hours'] = sessions_df['duration_minutes'].sum() / 60
        features['avg_session_duration'] = sessions_df['duration_minutes'].mean()
        features['std_session_duration'] = sessions_df['duration_minutes'].std()

        # App diversity
        app_counts = sessions_df['app_name'].value_counts()
        features['unique_apps'] = len(app_counts)
        features['app_diversity'] = entropy(app_counts.values)

        # Top apps
        top_3_apps = sessions_df['app_name'].value_counts().head(3)
        features['top_app_usage_ratio'] = top_3_apps.iloc[0] / len(sessions_df) if len(top_3_apps) > 0 else 0

        # App categories (social, productivity, entertainment)
        social_apps = {'Instagram', 'WhatsApp', 'Twitter', 'Facebook', 'TikTok', 'Reddit', 'Discord'}
        productivity_apps = {'VS Code', 'Gmail', 'Slack', 'Teams', 'LinkedIn'}
        entertainment_apps = {'YouTube', 'Netflix', 'Spotify'}

        features['social_app_ratio'] = self._calculate_app_ratio(sessions_df, social_apps)
        features['productivity_app_ratio'] = self._calculate_app_ratio(sessions_df, productivity_apps)
        features['entertainment_app_ratio'] = self._calculate_app_ratio(sessions_df, entertainment_apps)

        # Time-based features
        sessions_df['hour'] = sessions_df['start_time'].dt.hour
        sessions_df['day_of_week'] = sessions_df['start_time'].dt.dayofweek

        features['morning_usage_ratio'] = (sessions_df['hour'] < 12).sum() / len(sessions_df)
        features['night_usage_ratio'] = (sessions_df['hour'] >= 20).sum() / len(sessions_df)
        features['weekday_ratio'] = (sessions_df['day_of_week'] < 5).sum() / len(sessions_df)

        # App switching behavior
        features['app_switching_frequency'] = self._calculate_switching_frequency(sessions_df)

        return features

    def _calculate_app_ratio(self, sessions_df, app_set):
        """Calculate ratio of sessions from a set of apps"""
        matching_sessions = sessions_df[sessions_df['app_name'].isin(app_set)]
        return len(matching_sessions) / len(sessions_df) if len(sessions_df) > 0 else 0

    def _calculate_switching_frequency(self, sessions_df):
        """Calculate how often user switches between apps"""
        sorted_sessions = sessions_df.sort_values('start_time')
        app_sequence = sorted_sessions['app_name'].values
        switches = np.sum(app_sequence[:-1] != app_sequence[1:]) if len(app_sequence) > 1 else 0
        return switches / (len(app_sequence) - 1) if len(app_sequence) > 1 else 0
