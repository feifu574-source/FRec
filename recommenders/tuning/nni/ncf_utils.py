# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import pandas as pd

from recommenders.evaluation.python_evaluation import (
    rmse,
    mae,
    rsquared,
    exp_var,
    auc,
    logloss,
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    map_at_k,
)
from recommenders.utils.constants import DEFAULT_K

_METRIC_REGISTRY = {
    "rmse": rmse,
    "mae": mae,
    "rsquared": rsquared,
    "exp_var": exp_var,
    "auc": auc,
    "logloss": logloss,
    "precision_at_k": precision_at_k,
    "recall_at_k": recall_at_k,
    "ndcg_at_k": ndcg_at_k,
    "map_at_k": map_at_k,
}


def _resolve_metric(metric):
    """Resolve a metric by name or callable.

    Args:
        metric: A callable or a string naming a known metric function.

    Returns:
        callable: The metric function.

    Raises:
        ValueError: If the metric string is not in the registry.
    """
    if callable(metric):
        return metric
    if isinstance(metric, str):
        func = _METRIC_REGISTRY.get(metric)
        if func is None:
            raise ValueError(
                "Unknown metric '{}'. Registered metrics: {}".format(
                    metric, list(_METRIC_REGISTRY.keys())
                )
            )
        return func
    raise TypeError("metric must be a callable or a string, got {}".format(type(metric)))


def compute_test_results(
    model, train, test, rating_metrics, ranking_metrics, k=DEFAULT_K
):
    """Compute the test results using a trained NCF model.

    Args:
        model (object): TF model.
        train (pandas.DataFrame): Train set.
        test (pandas.DataFrame): Test set.
        rating_metrics (list): List of rating metrics (callables or registered names).
        ranking_metrics (list): List of ranking metrics (callables or registered names).
        k (int): top K recommendations

    Returns:
        dict: Test results.

    """
    test_results = {}

    # Rating Metrics
    predictions = [
        [row.userID, row.itemID, model.predict(row.userID, row.itemID)]
        for (_, row) in test.iterrows()
    ]

    predictions = pd.DataFrame(predictions, columns=["userID", "itemID", "prediction"])
    predictions = predictions.astype(
        {"userID": "int64", "itemID": "int64", "prediction": "float64"}
    )

    for metric in rating_metrics:
        metric_fn = _resolve_metric(metric)
        test_results[metric] = metric_fn(test, predictions)

    # Ranking Metrics
    users, items, preds = [], [], []
    item = list(train.itemID.unique())
    for user in train.userID.unique():
        user = [user] * len(item)
        users.extend(user)
        items.extend(item)
        preds.extend(list(model.predict(user, item, is_list=True)))

    all_predictions = pd.DataFrame(
        data={"userID": users, "itemID": items, "prediction": preds}
    )

    merged = pd.merge(train, all_predictions, on=["userID", "itemID"], how="outer")
    all_predictions = merged[merged.rating.isnull()].drop("rating", axis=1)

    for metric in ranking_metrics:
        metric_fn = _resolve_metric(metric)
        test_results[metric] = metric_fn(
            test, all_predictions, col_prediction="prediction", k=k
        )

    return test_results


def combine_metrics_dicts(*metrics):
    """Combine metrics from dicts.

    Args:
        metrics (dict): Metrics

    Returns:
        pandas.DataFrame: Dataframe with metrics combined.
    """
    df = pd.DataFrame(metrics[0], index=[0])
    for metric in metrics[1:]:
        df = df.append(pd.DataFrame(metric, index=[0]), sort=False)
    return df
