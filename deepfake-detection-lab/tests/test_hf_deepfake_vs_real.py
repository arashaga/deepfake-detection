from deepfake_detection_lab.data.hf_deepfake_vs_real import _select_entries


def test_hf_subset_selection_is_balanced_and_stratified() -> None:
    entries_by_label = {
        "real": [f"deepfake-vs-real-60k/Real/{index}.jpg" for index in range(20)],
        "fake": [f"deepfake-vs-real-60k/Fake/{index}.jpg" for index in range(20)],
    }

    selections = _select_entries(entries_by_label, images_per_label=10, seed=123)

    assert len(selections) == 20
    assert {selection.label for selection in selections} == {"real", "fake"}
    assert sum(selection.label == "real" for selection in selections) == 10
    assert sum(selection.label == "fake" for selection in selections) == 10
    assert {selection.split for selection in selections} == {"train", "val", "test"}
    assert all(selection.relative_path.startswith("images/") for selection in selections)