CONFIG = {
    "input_path": "s3://my-bucket/datasets/medical.parquet",
    "output_path": "s3://my-bucket/tabr-benchmark/",

    "label_column": "diagnosis",

    "feature_columns": [
        "age",
        "blood_pressure",
        "glucose",
        "cholesterol",
        "bmi"
    ],

    "split": {
        "train": 0.70,
        "validation": 0.15,
        "test": 0.15,
        "seed": 42
    },

    "tabr": {
        "hidden_dim": 128,
        "top_k": 32,
        "batch_size": 1024,
        "epochs": 10,
        "learning_rate": 0.001,
        "num_processes": 2
    },

    "xgboost": {
        "num_workers": 2,
        "max_depth": 8,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    },

    "benchmark": {
        "run_tabr": True,
        "run_xgboost": True
    }
}

