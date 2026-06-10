# NLP and Regression Approaches in ESG Analysis

## Overview

This project involved 2 parts:

1. [Calculating the ESG score](#regression-tests) for different companies using the fraction of relevant sentences in the reports and data about the financial resources each company holds
2. [Gauging the sentiment](#sentiment-analysis) of sentences in Sustainability reports of different companies

## Regression Tests

* Performed Lasso Regression on the 100 available numeric features of 100 companies, including financial factors like income, shares, assets, expenses, etc., to determine weights of the features to choose the most relevant features for training regression models.
* Selected 9 features, and combined with the fraction of relevant **Environment (E)**, **Social (S)**, and **Governance (G)** sentences, giving 12 total features to train models on. Target variables are the actual scores obtained from online sources (_SASB_, _GRI_).
* Performed Linear, Ridge, and Lasso Regression with different polynomial degrees to estimate the order of the fit. First-order fit had the least RMSE; therefore, it is the best fit.
* Finally, performed regression at first order with 14 different models to compare RMSE, and hence, determine the best model for calculating **ESG score**. _Gradient Boosted Machine_, _Random Forests_, and _XG Boost_ performed best.

However, these regression models do not take into consideration the sentiment of the relevant **E**, **S**, and **G** sentences, but only the proportion of these sentences within the company's entire sustainability report. The next part of the project addressed determining the sentiment, whether _Positive_, _Negative_ or _Neutral_, of the relevant sentences.

## Sentiment Analysis

* Tested lexicon-based Sentiment Analysis Tool, **VADER**, on 30 **ESG** sentences (10 **E**, 10 **S**, and 10 **G**). As it is not attuned to Sustainablity jargon, it performed poorly with **F1-scores** as **E** (_Positive_: **0.57**, _Negative:_ **0.5**, _Neutral:_ **0.44**), **S** (_Positive_: **0.286**, _Negative:_ **0.857**, _Neutral:_ **0**), and **G** (_Positive_: **0.67**, _Negative:_ **0.67**, _Neutral:_ **0.4**).
* Hence, looked at encoder LLM, BERT. Fine-tuned `bert-base-uncased` on ClimateBERT's `climate_sentiment` dataset to classify **Environmental** sentences as _Positive_, _Negative_, and _Neutral_. The fine-tuned model was renamed as `bert-esg-sentiment`.
* Tested `bert-esg-sentiment` on 10 environmental sentences. The model classified _Negative_ and _Neutral_ sentences perfectly, achieving an **F1-score** of **1**. However, it classified _Positive_ sentences with perfect **Precision**, but low **Recall (0.4)**.
