import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb
import joblib
import os

class PersonalityProfiler:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_names = None
        self.personality_traits = ['Extraversion', 'Agreeableness', 'Conscientiousness', 'Neuroticism', 'Openness']

    def train(self, features_df, personality_df, test_size=0.2, random_state=42):
        """Train separate XGBoost models for each personality trait"""
        # Merge with personality scores
        X = features_df.merge(personality_df[['user_id'] + self.personality_traits], on='user_id', how='inner')
        X_features = X.drop(['user_id'] + self.personality_traits, axis=1)
        self.feature_names = X_features.columns.tolist()

        results = {}
        for trait in self.personality_traits:
            print(f"\nTraining model for {trait}...")
            y = X[trait]

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X_features, y, test_size=test_size, random_state=random_state
            )

            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Train XGBoost
            model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                reg_lambda=1.0,
                reg_alpha=0.5,
                verbosity=0
            )
            model.fit(X_train_scaled, y_train, eval_set=[(X_test_scaled, y_test)], verbose=False)

            # Evaluate
            y_pred = model.predict(X_test_scaled)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            self.models[trait] = model
            self.scalers[trait] = scaler

            results[trait] = {
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2,
                'n_train': len(X_train),
                'n_test': len(X_test)
            }

            print(f"  RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

        return results

    def predict(self, features_df):
        """Predict personality traits for new users"""
        X = features_df.drop('user_id', axis=1)
        X = X[self.feature_names]  # Ensure feature order

        predictions = {}
        for trait in self.personality_traits:
            scaler = self.scalers[trait]
            model = self.models[trait]
            X_scaled = scaler.transform(X)
            predictions[trait] = model.predict(X_scaled)

        results_df = pd.DataFrame({
            'user_id': features_df['user_id'],
            **predictions
        })
        return results_df

    def save_models(self, model_dir='models'):
        """Save trained models and scalers"""
        os.makedirs(model_dir, exist_ok=True)
        for trait in self.personality_traits:
            joblib.dump(self.models[trait], os.path.join(model_dir, f'{trait}_model.pkl'))
            joblib.dump(self.scalers[trait], os.path.join(model_dir, f'{trait}_scaler.pkl'))

    def load_models(self, model_dir='models'):
        """Load trained models and scalers"""
        for trait in self.personality_traits:
            self.models[trait] = joblib.load(os.path.join(model_dir, f'{trait}_model.pkl'))
            self.scalers[trait] = joblib.load(os.path.join(model_dir, f'{trait}_scaler.pkl'))
