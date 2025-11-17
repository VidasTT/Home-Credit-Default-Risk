# DS.v2.5.3.4.1

Project was made according old requirements. Agreed with Turing college.

Project Home Credit Default Risk

All data for the analysis taken: https://www.kaggle.com/competitions/home-credit-default-risk/data


## 1. The aim of this project to make model which could predict people who may have financial difficulties repaying credits

## 2. Objectives of this project

- Translating business requirements into data science tasks.
- Performing EDA.
- Applying statistical inference procedures.
- Using machine learning solve business problems.
- Deploying  machine learning model on Google Cloud.


## 3. Project parts

- Project consist from 4 files:
    - credit_prj.ipynb - Exploratory Data Analysis of the file train.csv
    - Feature_engineering.ipynb - Exploratory Data Analysis and feature engineering of the files:
        - bureau.csv
        - bureau_balance.csv
        - POS_CASH_balance.csv
        - credit_card_balance.csv
        - previous_application.csv
        - installments_payments.csv
    - model_select.ipynb - baseline two models Catboost and LightLGBM. Selection of the one for the final model.
    - model_LGBM4.ipynb - final model for predicting people who have financial difficulties.

## 4. Technical model data

- Main used model LightLGBM
- Model deplyment on cloud: https://credit-model-1006586719334.europe-central2.run.app This endpoint accepts a JSON POST request and returns the model’s prediction.
- The model expects a JSON input with the same structure as the training data after preprocessing. You can generate a valid example by running:  prepare_input.py
- This script will create: sample_input.json
- Send a Request:
curl -X POST \
  -H "Content-Type: application/json" \
  -d @sample_input.json \
  https://credit-model-1006586719334.europe-central2.run.app/predict

