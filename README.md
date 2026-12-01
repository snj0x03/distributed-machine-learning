# Spark EMR Project

## Project Structure

```
PV-ML-HPPK/
├── notebooks/
│   └── *.ipynb          
├── data/
│   ├── raw
│   └── processed
├── results/
│   └── *.csv
├── src/
│   ├── preprocess
│   │   └── preprocess.py
│   ├── pipeline
│   │   │── tabr/
│   │   │   │── model.py
│   │   │   │── train.py
│   │   │   └── pipeline.py
│   │   └── xgboost
│   │       └── pipeline.py
│   ├── evaluation
│   │   │── metrics.py
│   │   └── benchmark.py
│   ├── utils
│   │   └── helper.py
│   ├── config.py
│   └── main.py
├── app/
├── requirements.txt
├── pyproject.toml
├── LICENSE 
└── README.md
```
