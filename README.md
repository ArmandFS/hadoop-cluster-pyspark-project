# Big Data Machine Learning with Hadoop & PySpark

## Overview

This repository contains my individual project for the **Big Data** course. The project demonstrates the use of a **Hadoop cluster** and the **PySpark Machine Learning (MLlib)** library to perform large-scale data processing and machine learning.

The repository includes implementations for both a distributed Hadoop cluster environment and a local execution environment, allowing the project to be reproduced regardless of the available infrastructure.

## Project Contents

```
.
├── cluster/                 # PySpark ML scripts for Hadoop cluster execution
├── local/                   # PySpark ML scripts for local execution
├── preprocessing/           # Data preprocessing scripts
├── results/                 # Output text files containing experiment results
├── dataset/                 # Dataset (if included)
└── README.md
```

## Features

- Data preprocessing using PySpark
- Machine learning implementation using PySpark MLlib
- Hadoop cluster version for distributed computing
- Local version for standalone execution
- Experimental results saved as text files for analysis

## Technologies Used

- Python
- Apache Spark (PySpark)
- PySpark MLlib
- Hadoop
- HDFS
- Jupyter Notebook / Python Scripts

## Project Structure

### Cluster Version

Contains scripts configured to run on a Hadoop cluster using Spark. These files are intended for distributed processing of large datasets.

### Local Version

Contains equivalent implementations that can be executed on a local machine without requiring a Hadoop cluster.

### Preprocessing

Includes scripts responsible for:

- Data cleaning
- Data transformation
- Feature preparation
- Dataset formatting for machine learning

### Results

Contains the output generated from the experiments, including performance metrics and model evaluation results stored as `.txt` files.

## How to Run

### Local Execution

1. Install the required dependencies.
2. Start a local Spark session.
3. Run the preprocessing script.
4. Execute the desired machine learning script.

Example:

```bash
python preprocessing/preprocess.py
python local/train_model.py
```

### Hadoop Cluster Execution

1. Upload the dataset to HDFS.
2. Submit the Spark job to the cluster.

Example:

```bash
spark-submit cluster/train_model.py
```

## Requirements

- Python 3.x
- Apache Spark
- PySpark
- Hadoop (for cluster execution)

## Repository Purpose

This project was developed as an individual coursework submission to demonstrate:

- Big data processing using Apache Spark
- Distributed computing with Hadoop
- Machine learning using PySpark MLlib
- Data preprocessing techniques
- Performance comparison between local and distributed execution

## Author

**Armand**
Master of Data Science
Victoria University of Wellington
