from src.common import load_heart


def test_shape_and_no_missing():
    df = load_heart()
    assert df.shape[0] == 302 and df.isna().sum().sum() == 0


def test_label_direction_is_clinically_sensible():
    df = load_heart()
    g = df.groupby("disease")[["thalach", "exang", "oldpeak", "ca"]].mean()
    assert g.loc[1, "thalach"] < g.loc[0, "thalach"]
    assert g.loc[1, "exang"] > g.loc[0, "exang"] and g.loc[1, "oldpeak"] > g.loc[0, "oldpeak"]
