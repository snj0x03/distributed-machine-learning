# Spark EMR Project

The project conducts experiments on clustering models using the SUSY and HIGGS dataset obtained from the UCI machine learning repository. Additionally, the distributed spark pipeline is executed on AWS EMR to measure theruntime benchmark.

## Project Structure

```
distributed-machine-learning/
├── notebooks/
│   ├── Clustering_SUSY.ipynb
│   └── Clustering_HIGGS.ipynb          
├── data/
│   ├── raw/
│   ├── processed/
│   └── results/
├── src/
│   ├── dataset 
│   │   └── load.py
│   ├── pipeline
│   │   │── gmm.py
│   │   │── kmeans.py
│   │   └── kmeansplus.py
│   ├── evaluation
│   │   └── evaluate.py
│   └── main.py
├── srcipts/
│   ├── getConf.py 
│   └── preprocess.py
├── requirements.txt
├── LICENSE 
└── README.md
```

## Preprocessing 

Run the following command the check the default configuration on AWS EMR.```bash 
pythong scripts/preprocess.py 
```

## Running the pipeline


## EMR Spark Configuration 


