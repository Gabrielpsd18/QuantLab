"""Checks for chronological admission and complete, nonduplicated CPCV paths."""
from itertools import combinations
import pandas as pd
import pytest
from scripts.build_v3_independent_sample import sample_group
from scripts.evaluate_v3_orchestration import path_schedule


def test_e4_keeps_first_open_position_even_when_it_loses():
    clock=pd.date_range("2024",periods=8,freq="h",tz="UTC")
    source=pd.DataFrame({"episode_id":["filtered","first","overlap","touching","next"],
                         "entry_date":[None,clock[0],clock[1],clock[4],clock[5]],
                         "exit_date":[None,clock[4],clock[2],clock[5],clock[7]],
                         "episode_return_R_net":[None,-1.,12.,8.,0.]})
    result=sample_group(source.sample(frac=1,random_state=17))
    assert result.episode_id.tolist()==["first","next"]
    assert result.uniqueness_score.eq(1).all()
    assert result.sample_weight.sum()==pytest.approx(1)


def test_e7_each_path_covers_each_block_once():
    schedule=path_schedule()
    assert set(schedule)==set(combinations(range(8),2))
    for path in range(7):
        assert sorted(block for pair,index in schedule.items() if index==path for block in pair)==list(range(8))
