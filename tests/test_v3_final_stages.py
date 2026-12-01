import json
from types import SimpleNamespace
import pandas as pd
import pytest

from scripts.close_v3_validation import seal, sha, verify, partial
from scripts.evaluate_v3_execution_hypotheses import comparison
from scripts.evaluate_v3_margin import adverse_exit, simulate


def test_block_comparison_uses_paired_months_and_includes_losses():
    frame = pd.DataFrame({"decision_date":pd.date_range("2023",periods=4,freq="MS",tz="UTC").repeat(2),
                          "episode_return_R_net":[1.,-3.]*4})
    result = comparison(frame,[True,False]*4,.9)
    assert result["control"]["n"]==8 and result["selected"]["n"]==4
    assert result["ci"]==[2.,2.]
    assert comparison(frame,[False]*8,.9)["ci"] is None
    assert partial([.01,.02,.4,1.],3)==.8


@pytest.mark.parametrize("side,stop,target,liq,opening,high,low,reason,price",[
    ("largo",98,104,70,100,105,97,"Stop",98),
    ("largo",98,104,70,99,99,69,"Liquidación",70),
    ("corto",102,96,130,135,137,134,"Liquidación",135),
    ("corto",102,96,130,104,107,95,"Stop",104),
])
def test_intrabar_conservative_exit(side,stop,target,liq,opening,high,low,reason,price):
    assert adverse_exit(side,SimpleNamespace(open=opening,high=high,low=low),stop,target,liq)==(reason,price)


def test_quarter_hour_stop_precedes_later_crash_and_equity_reconciles():
    clock = pd.date_range("2025",periods=2,freq="h",tz="UTC")
    pred = pd.DataFrame([dict(entry_date=clock[0],exit_date=clock[1],edge=.01,symbol="A",style="tactical",
                              eligible=True,entry=100.,sign=1,atr_relative=.02)])
    bars = pd.DataFrame(dict(open=[100.,72.],high=[101.,73.],low=[60.,70.],close=[72.,71.]),index=clock)
    sub = pd.DataFrame(dict(open=[100.,97.,61.,72.],high=[101.,98.,75.,73.],
                            low=[96.,60.,60.,70.],close=[97.,61.,72.,72.]),
                       index=pd.date_range(clock[0],periods=4,freq="15min"))
    eq,trades = simulate(pred,clock,{"A":bars},{"A":pd.Series(dtype=float,index=clock[:0])},
                          pd.DataFrame({"A":[.95]},index=clock[:1]),{"A":sub})
    assert trades.exit_reason.tolist()==["Stop"]
    assert trades.iloc[0].exit_date==clock[0]+pd.Timedelta(minutes=15)
    assert trades.iloc[0].asset_pct==pytest.approx(.1)
    assert eq.equity.iloc[-1]==pytest.approx(10000+trades.pnl.sum())
    assert trades.iloc[0].fees>0


def test_sealed_disposition_verifies_original_inputs_and_refuses_overwrite(tmp_path):
    evidence = tmp_path/"source"
    evidence.write_bytes(b"version 1")
    decision = {"evidence":{"source":sha(evidence)}}
    path = tmp_path/"e10/decision.json"
    seal(path,decision)
    seal(path,decision)
    assert verify(path,tmp_path)==decision
    with pytest.raises(ValueError,match="sellado"):
        seal(path,{"evidence":{}})
    evidence.write_bytes(b"version 2")
    with pytest.raises(ValueError,match="source"):
        verify(path,tmp_path)
    assert json.loads(path.read_bytes())==decision
