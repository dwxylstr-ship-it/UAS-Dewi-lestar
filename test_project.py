"""Uji sederhana tanpa server; jalankan python test_project.py."""
import numpy as np
from ml import FEATURES, load_data, fit_models, prepare_data

raw = load_data()
assert raw.shape == (303,14)
assert raw.isna().sum().sum() == 6
df = prepare_data(raw)
assert set(df.target) == {0,1}
for ratio in (.20, .25, .30):
    result = fit_models(raw, test_size=ratio)
    assert not set(result["X_train"].index) & set(result["X_test"].index)
    assert len(result["X_train"]) + len(result["X_test"]) == len(df)
    for name, output in result["outputs"].items():
        assert output["cm"].sum() == len(result["y_test"])
        assert np.isfinite(output["prob"]).all()
        assert ((output["prob"] >= 0) & (output["prob"] <= 1)).all()
        sample = raw[FEATURES].iloc[[0,87]]
        assert result["models"][name].predict(sample).shape == (2,)
    assert result["best"] == result["metrics"].drop(index="Baseline (mayoritas)")["CV F1"].idxmax()
    print(f"Split test {ratio:.0%} lulus - {result['best']}")
print("Semua pengujian data dan model lulus.")
