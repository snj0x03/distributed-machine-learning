# Spark EMR Project

The project conducts experiments on clustering models using the SUSY and HIGGS dataset obtained from the UCI machine learning repository. Additionally, the distributed spark pipeline is executed on AWS EMR to measure theruntime benchmark.

Dataset Resources: [HIGGS](https://archive.ics.uci.edu/dataset/280/higgs) & [SUSY](https://archive.ics.uci.edu/dataset/279/susy)

Demonstration: [Video](https://drive.google.com/file/d/18m9gmU8FVllw6tU-sitM69zgGyf1hPOw/view?usp=drive_link)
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
├── scripts/
│   ├── getConf.py 
│   └── preprocess.py
├── requirements.txt
├── LICENSE 
└── README.md
```

## Preprocessing 

Run the following command to preprocess the dataset and save the train and test split in parquet format for later training.

```bash 
python scripts/preprocess.py \
  --input s3://<bucket>/input/[HIGGS or SUSY].csv \ 
  --output s3://<bucket>/input/processed \
  --name [HIGGS or SUSY]
```

## Running the pipeline

The distributed spark pipeline will execute the Gaussian Mixture Model, K-Means, and K-Means++ in a single run. Run the following command to execute the pipeline.

```bash
python src/main.py \
  --input s3://<bucket>/input/processed \
  --output s3://<bucket>/output \
  --name [HIGGS or SUSY] \
  --node [1, 2, or 3]
```

## EMR Spark Configuration 

Run the following command to check the default configuration on AWS EMR.

```bash 
python scripts/getConf.py
```

The following spark-submit configuration specify the environment in which the project was conducted. The dependenices.zip is a compressed file containing the dataset, pipeline, and evaluation folder as they are required to execute the pipeline.

```bash 
spark-submit --py-files s3://<bucket>/code/dependencies.zip \
  --driver-memory 2g \
  --driver-cores 1 \
  --executor-memory 6g \
  --executor-cores 2
```
