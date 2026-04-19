import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from train import PersonalityProfiler
import pandas as pd

def main():
    print("=" * 60)
    print("Digital Personality Profiling with XGBoost")
    print("=" * 60)

    # Load data
    print("\n[1] Loading data...")
    loader = DataLoader(data_dir='data')
    app_usage, personality_scores = loader.load_data(use_dummy=True)
    loader.save_dummy_data()
    print(f"  Loaded {len(app_usage)} app sessions for {len(personality_scores)} users")

    # Feature engineering
    print("\n[2] Engineering features...")
    engineer = FeatureEngineer(app_usage)
    features = engineer.engineer_features()
    print(f"  Extracted {len(features.columns) - 1} features per user")
    print(f"  Features: {features.columns.tolist()[1:10]}...")

    # Train models
    print("\n[3] Training XGBoost models...")
    profiler = PersonalityProfiler()
    results = profiler.train(features, personality_scores)

    # Save models
    print("\n[4] Saving models...")
    profiler.save_models(model_dir='models')
    print("  Models saved to ./models/")

    # Make predictions on test data
    print("\n[5] Making predictions...")
    predictions = profiler.predict(features)
    print(f"  Generated predictions for {len(predictions)} users")
    print("\nSample predictions (first 5 users):")
    print(predictions.head())

    # Save results
    os.makedirs('results', exist_ok=True)
    predictions.to_csv('results/predictions.csv', index=False)
    print("\n[6] Results saved to ./results/predictions.csv")

    print("\n" + "=" * 60)
    print("Training Summary:")
    print("=" * 60)
    for trait, metrics in results.items():
        print(f"\n{trait}:")
        for metric, value in metrics.items():
            if isinstance(value, float):
                print(f"  {metric}: {value:.4f}")
            else:
                print(f"  {metric}: {value}")

if __name__ == '__main__':
    main()
