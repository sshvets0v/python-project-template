import logging

from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def split_data(
    df_dataset,
    target_col,
    test_size=0.2,
    random_state=42,
):
    logger.info("Dataset shape: %s", df_dataset.shape)
    X = df_dataset.drop(columns=target_col)
    y = df_dataset[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    logger.info("Train shape: %s, test shape: %s", X_train.shape, X_test.shape)
    return X_train, X_test, y_train.to_frame(), y_test.to_frame()
