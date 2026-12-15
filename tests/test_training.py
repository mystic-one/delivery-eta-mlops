import numpy as np
import pandas as pd

from src.training.promote import should_promote
from src.training.train import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, build_preprocessor


def test_preprocessor_handles_unseen_categories() -> None:
    train_df = pd.DataFrame(
        {
            **{col: ["cat_a", "cat_b"] for col in CATEGORICAL_FEATURES},
            **{col: [1.0, 2.0] for col in NUMERICAL_FEATURES},
        }
    )
    infer_df = pd.DataFrame(
        {
            **{col: ["unseen_category"] for col in CATEGORICAL_FEATURES},
            **{col: [1.5] for col in NUMERICAL_FEATURES},
        }
    )

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(train_df)
    X_infer_t = preprocessor.transform(infer_df)

    assert X_train_t.shape[0] == 2
    assert X_infer_t.shape == (1, X_train_t.shape[1])
    assert not np.isnan(X_infer_t).any()


def test_should_promote_first_champion() -> None:
    promoted, _ = should_promote(challenger_mae=2.9936, champion_mae=None, baseline_mae=3.076)
    assert promoted is True

    rejected, _ = should_promote(challenger_mae=3.10, champion_mae=None, baseline_mae=3.076)
    assert rejected is False


def test_should_promote_against_existing_champion() -> None:
    promoted, _ = should_promote(challenger_mae=2.9300, champion_mae=2.9936, min_improvement=0.05)
    assert promoted is True

    rejected_noise, _ = should_promote(
        challenger_mae=2.9736, champion_mae=2.9936, min_improvement=0.05
    )
    assert rejected_noise is False

    rejected_worse, _ = should_promote(
        challenger_mae=3.0200, champion_mae=2.9936, min_improvement=0.05
    )
    assert rejected_worse is False
