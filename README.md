# Estimating international education costs

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PritishDC/international-education-cost-ml/blob/main/comparison.ipynb)

How closely can we estimate tuition plus rent from the location, university, program and local cost indicators? This Python project compares 11 regression models on [Cost of International Education by adilshamim8](https://www.kaggle.com/datasets/adilshamim8/cost-of-international-education).

**What the estimate means** — The target adds Tuition_USD and Rent_USD exactly as reported. It includes one rent amount. Verify the billing periods before interpreting this as a budget. Visa and insurance fees are predictors, excluded from the sum. Neither target component is an input.

## What the original run showed

The saved Colab run contained 907 rows, 12 complete columns and no exact duplicate rows. Master's programs were the largest group.

![Counts by degree level in the original dataset](levels.png)

Selected mean absolute errors from the [original experiment](original.ipynb), in USD per record, rounded to the nearest dollar.

| Model | Historical MAE |
| --- | ---: |
| XGBoost | $2,087 |
| Random forest | $2,675 |
| Bagging | $2,682 |
| Decision tree | $4,215 |
| Linear regression | $8,659 |

XGBoost had the lowest valid recorded error among the models scored with their own predictions. Treat this as exploratory. Scaling used the entire dataset before the split, and integer codes imposed arbitrary ordering on categories. The KNN cell scored the previous XGBoost predictions because Python distinguishes y_predict from Y_predict. Its reported score is excluded. The historical notebook retains these steps for comparison with outputs removed and installation consolidated.

## Revised evaluation

[comparison.ipynb](comparison.ipynb) splits rows 80/20 with seed 42, then fits one-hot encoding and numeric scaling on training rows only. Each model produces its own predictions. A training-median baseline gives a reference point for MAE. The notebook also reports MSE, RMSE and R². Revised scores are pending execution.

A random split can put the same university on both sides. To assess performance at unfamiliar institutions, split by university and keep a separate test set for the final model.

## Run the comparison

1. Open the Colab badge above and choose **Runtime → Run all**. The first cell installs dependencies.
2. KaggleHub downloads International_Education_Costs.csv. Internet access is required. If prompted, authenticate with Kaggle privately. The latest dataset may differ from the original snapshot.
3. Check the split sizes and the share of test rows from known universities. The final table should contain 12 rows including the baseline. Lower MAE means a smaller average dollar error.

For a local run, use Python 3.11 in a virtual environment and run these commands from the repository root.

~~~bash
python -m pip install -r requirements.txt
python -m jupyter notebook comparison.ipynb
~~~

If the missing-value check fails, inspect the new dataset before training. Package versions and the data snapshot are unpinned, so exact historical scores may vary.
