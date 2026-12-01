# Spark EMR Project

## Project Structure

```
distributed-machine-learning/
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
│   │   │   │── retrival.py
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
├── requirements.txt
├── LICENSE 
└── README.md
```
