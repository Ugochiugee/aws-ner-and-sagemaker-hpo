# AWS ML Projects: Serverless NER and SageMaker Tuning

Two small projects built on AWS for my AI with Machine Learning program at Humber College (AIGC 5003, Machine Learning in Cloud Computing).

## Project 1: Serverless Named Entity Recognition

A Python AWS Lambda function that takes English text in a JSON payload, sends it to Amazon Comprehend, and returns the people, organizations, places and dates it finds.

**Stack:** AWS Lambda (Python 3.12, 128 MB), Amazon Comprehend `DetectEntities`, CloudWatch Logs

**How it works**
1. The handler reads `event["text"]` and rejects empty input with a 400.
2. Comprehend's pre-trained English entity model finds the entities.
3. The function keeps the text, type and confidence score for each entity, prints the result to CloudWatch, and returns it.

**Result:** about 230 ms per call using 89 MB of memory. At this text length, Comprehend is over 99% of the cost (about $0.0003 per call because of its 300-character minimum). Lambda itself costs well under a millionth of a dollar per call.

Files: `problem1-serverless-ner/lambda_function.py`, `test_event.json`

## Project 2: Titanic survival pipeline with SageMaker and hyperparameter tuning

An end-to-end pipeline run from a SageMaker notebook with the SageMaker Python SDK.

**Stack:** SageMaker notebook instance, Amazon S3, SageMaker built-in XGBoost and Linear Learner, SageMaker Automatic Model Tuning, scikit-learn, pandas

**Steps**
1. Load the Titanic dataset with `sklearn.datasets.fetch_openml`.
2. Clean and encode 7 features (9 after one-hot encoding). Split 80/20 with stratification. Fill missing values using training-set medians only, to avoid leakage.
3. Upload train and validation CSVs to S3.
4. Train XGBoost and Linear Learner in parallel on ml.m5.large.
5. Compare validation accuracy and pick the winner.
6. Tune the winner with a Bayesian tuning job (9 trials, 3 in parallel).
7. Clean up the S3 bucket and notebook instance.

**Results**

| Model | Validation accuracy |
|---|---|
| XGBoost (untuned) | 0.8206 |
| Linear Learner (untuned) | 0.8321 |
| Linear Learner (best tuned trial) | 0.8359 |

XGBoost overfit: about 92% on training data but 82% on validation. Linear Learner generalised better on this small dataset (1,047 training rows), so I tuned it.

Best settings: learning_rate 0.094, wd 0.00025, l1 close to 0, mini_batch_size 186. Learning rate mattered most. Trials with very low learning rates scored around 0.68, close to always guessing "did not survive" (0.62).

The tuning gain was small (one more correct passenger out of 262). The main value was confirming the baseline was already near the best a linear model can do with these features.

**Cost:** about $0.17 in total. The idle notebook cost more than all 11 training jobs together (about 18 minutes of ml.m5.large time).

Files: `problem2-sagemaker-hpo/titanic_sagemaker_pipeline.ipynb`

## What I would do next
- Score a separate held-out test set with Batch Transform, since the validation set was also used for tuning.
- Use k-fold cross-validation for more stable estimates on a small dataset.
- Regularise XGBoost (shallower trees, fewer rounds) and compare it again.
