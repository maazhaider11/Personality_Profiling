# Digital Personality Profiling with XGBoost

XGBoost-based system to predict Big Five personality traits from app usage patterns.

## Project Structure

```
├── src/
│   ├── data_loader.py          # Data loading and dummy data generation
│   ├── feature_engineering.py  # Feature extraction from app usage
│   └── train.py                # XGBoost model training
├── data/
│   ├── raw/                    # Raw CSV files (generated or user-provided)
│   └── processed/              # Processed features
├── models/                     # Trained model artifacts
├── results/                    # Prediction outputs
├── main.py                     # Main orchestration script
├── Dockerfile                  # Docker container config
├── docker-compose.yml          # Docker Compose configuration
└── requirements.txt            # Python dependencies
```

## Data Format

### App Usage (app_usage.csv)
```csv
user_id,app_name,start_time,end_time
1,Instagram,2024-01-01 09:00:00,2024-01-01 09:15:30
1,YouTube,2024-01-01 09:30:00,2024-01-01 10:00:45
```

### Personality Scores (personality_scores.csv)
```csv
user_id,Extraversion,Agreeableness,Conscientiousness,Neuroticism,Openness
1,0.65,0.72,0.58,0.41,0.78
2,0.45,0.68,0.71,0.55,0.62
```

## Features Extracted

- **Usage Metrics**: total_sessions, total_usage_hours, avg_session_duration, std_session_duration
- **App Diversity**: unique_apps, app_diversity, top_app_usage_ratio
- **App Categories**: social_app_ratio, productivity_app_ratio, entertainment_app_ratio
- **Time Patterns**: morning_usage_ratio, night_usage_ratio, weekday_ratio
- **Behavior**: app_switching_frequency

## Quick Start

### Option 1: Docker (Recommended)

```bash
docker-compose up --build
```

This will:
1. Build the Docker image
2. Generate dummy data
3. Train XGBoost models
4. Save predictions to `results/predictions.csv`

### Option 2: Local Python

```bash
pip install -r requirements.txt
python main.py
```

## Using Your Own Data

1. Place your CSV files in `data/raw/`:
   - `app_usage.csv`
   - `personality_scores.csv`

2. Modify `main.py`:
   ```python
   app_usage, personality_scores = loader.load_data(use_dummy=False)
   ```

3. Run:
   ```bash
   docker-compose up
   # or
   python main.py
   ```

## Model Output

- **models/**: Trained XGBoost models and scalers
- **results/predictions.csv**: Personality predictions for input users

## Training Results

The system outputs per-trait metrics:
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of Determination
- **n_train / n_test**: Training/test set sizes
