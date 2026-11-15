from onprem_llm_evals.host import parse_swapusage


def test_swapusage_is_read_in_megabytes():
    text = "total = 13312.00M  used = 12241.88M  free = 1070.12M  (encrypted)"

    assert parse_swapusage(text) == {"total_mb": 13312.0, "used_mb": 12241.88}


def test_unreadable_swapusage_is_unknown():
    assert parse_swapusage("nonsense") == {"unknown": "unrecognized vm.swapusage: 'nonsense'"}
