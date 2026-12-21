from eval.evaluation import new_run_id


def test_runs_started_in_the_same_second_get_different_folders(tmp_path):
    ids = [new_run_id("compare", results=tmp_path) for _ in range(3)]
    assert len(set(ids)) == 3
    assert all((tmp_path / i).is_dir() for i in ids)
    assert all(i.startswith("compare-") and len(i.split("-")[-1]) == 7 for i in ids)
