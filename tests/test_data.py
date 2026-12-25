"""Test data objects."""

import numpy as np
import pandas as pd
from riskslim.utils import Stats
from riskslim.bounds import Bounds
from riskslim.data import BinaryClassificationDataset, NumericBinarizer
from riskslim.data.processor import Feature, GroupAttribute, Label, Processor


def test_bounds():

    bounds = Bounds(objval_min=0., objval_max=1., loss_min=0., loss_max=1.,
                    min_size=1, max_size=10)

    assert bounds.objval_min == bounds.loss_min == 0.
    assert bounds.objval_max == bounds.loss_max == 1.
    assert bounds.min_size == 1 and bounds.max_size == 10

    bounds = bounds.asdict()
    assert isinstance(bounds, dict)



def test_stats():

    incumbent = np.zeros(10)

    stats = Stats(incumbent)

    stats_dict = stats.asdict()
    assert isinstance(stats_dict, dict)

    stats = Stats(incumbent)

    for k in stats_dict.keys():
        val = getattr(stats, k)

        if k == 'incumbent':
            assert np.all(val == incumbent)
        elif k == 'bounds':
            assert isinstance(val, Bounds)
        else:
            assert hasattr(stats, k)
            assert isinstance(val, (int, float))
            assert (val == 0) or not np.isfinite(val)


def test_read_csv_without_data_suffix_infers_columns(tmp_path):
    # a file not named *_data.csv has no implied helper file, so column roles come from the data
    data_file = tmp_path / "x_binarized.csv"
    data_file.write_text("y,a,b\n" + "0,1,0\n1,0,1\n" * 5)

    data = BinaryClassificationDataset.read_csv(data_file)

    assert data.names.y == "y" and data.names.X == ["a", "b"]


def make_dataset_with_groups_and_a_carried_over_column():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "age": rng.integers(18, 80, 60),
        "score": rng.integers(0, 2, 60).astype(float),
        "sex": rng.choice(["F", "M"], 60),
        "out": np.where(rng.random(60) < 0.3, 1, -1),
    })
    processor = Processor({"out": Label(), "age": NumericBinarizer(thresholds=[30, 50]),
                           "sex": GroupAttribute(), "score": Feature(include=False)})
    return BinaryClassificationDataset(df_raw=df, processor=processor)


def test_processor_changes_keep_classes_groups_and_included_features():
    data = make_dataset_with_groups_and_a_carried_over_column()

    data.update_classes((0, 1))
    data.processor["age"] = NumericBinarizer(thresholds=[40])
    assert set(data.y) == {0, 1}

    data.processor["sex"] = GroupAttribute()
    assert data.names.G == ["sex"]

    data.include("score")
    assert data.names.X == ["age_geq_40", "score"]


def test_oversample_keeps_group_attributes():
    data = make_dataset_with_groups_and_a_carried_over_column()

    oversampled = data.oversample(random_state=0)

    assert list(oversampled.G.columns) == ["sex"]
    assert len(oversampled.G) == oversampled.n > data.n


def test_boolean_binarizer_primary_value_fixes_the_column_across_frames():
    from riskslim.data import BooleanBinarizer

    mostly_f, mostly_m = np.array(["F", "F", "M"]), np.array(["F", "M", "M"])

    assert list(BooleanBinarizer().apply(mostly_f, "sex")) != list(BooleanBinarizer().apply(mostly_m, "sex"))
    pinned = BooleanBinarizer(primary_value="M")
    assert pinned.apply(mostly_f, "sex")["sex_is_M"].tolist() == [False, False, True]
    assert pinned.apply(mostly_m, "sex")["sex_is_M"].tolist() == [False, True, True]
