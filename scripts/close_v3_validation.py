"""Summarize the pre-specified experiments and seal the disposition of the existing V3."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
from scipy.stats import false_discovery_control

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data_engine.reserved_assets import load_reserved_assets

OUT = ROOT/"reports/validation"
STYLES = ("tactical","swing_short","swing_positional","swing_3d","swing_7d")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def partial(p,required):
    """Bonferroni partial conjunction, valid without independence among folds."""
    values = sorted(p)
    return min(1.,(len(values)-required+1)*values[required-1])


def summarize():
    e8 = OUT/"e8"
    folds = {s:read(e8/f"models_{s}.json") for s in STYLES}
    for s,rows in folds.items():
        if [(r["style"],r["year"]) for r in rows] != [(s,y) for y in range(2021,2025)]:
            raise ValueError(f"Faltan pliegues de {s}")
    ex = read(e8/"execution.json")
    e7 = read(OUT/"e7_orchestration/summary.json")
    if {r["style"] for r in e7}!=set(STYLES) or any(r["paths"]<6 for r in e7):
        raise ValueError("Evidencia combinatoria incompleta")
    entries = []
    def record(code,title,result,evidence,p):
        entries.append(dict(id=code,title=title,result=result,evidence=evidence,raw_p=float(p)))
    h1 = [sum(r["xgb"]["mae"]<.95*r["atr"]["mae"] for r in rows) for rows in folds.values()]
    null = [sum(r["shuffled"]["mae"]<.95*r["atr"]["mae"] for r in rows) for rows in folds.values()]
    record("H1","¿Se puede predecir el rango mejor que con ATR?",
        "El control barajado también alcanza el umbral" if sum(n>=3 for n in null)>=2 else
        ("Cumple en validación" if sum(n>=3 for n in h1)>=2 else "No alcanza el umbral"),
        f"Pliegues con mejora superior al 5 % en táctico, corto y posicional: {h1}. Control barajado: {null}.",
        partial([partial([r["range_gain_p"] for r in rows],3) for rows in folds.values()],2))
    h2 = ex["H2"]
    record("H2","¿El filtro de costes mejora la expectativa?",
        "Cumple en validación" if any(r["ci"][0]>0 for r in h2.values()) else "Sin mejora demostrada",
        f"{sum(r['control']['n'] for r in h2.values()):,} planes comparables en F3 y F4. "
        f"{sum(r['ci'][0]>0 for r in h2.values())} de 3 estilos con límite inferior positivo.",
        partial([r["p"] for r in h2.values()],1))
    advantages = [[sum(r["gru_advantage_ci90_loss_auc_pinball"][i][0]>0 for r in rows) for i in range(3)]
                  for rows in folds.values()]
    record("H3","¿La GRU supera a XGBoost de forma consistente?",
        "Ventaja de la GRU en alguna métrica" if np.max(advantages)>2 else "Sin superioridad consistente de la GRU",
        f"Pliegues favorables a la GRU en log loss, AUC y P50, por estilo: {advantages}.",
        partial([partial([r["gru_superiority_p"][i] for r in rows],3) for rows in folds.values() for i in range(3)],1))
    timing = sum(r["ci"][0]*r["ci"][1]>0 for r in ex["H4"].values())
    importance = np.mean([r["clock"]["permutation_loss_increase"] for r in folds["tactical"]])
    record("H4","¿Aportan información la hora y la cercanía al funding?",
        "Cumple en validación" if importance>0 and timing>=2 else "Sin mejora demostrada",
        f"Importancia media por permutación {importance:.5f}. Diferencias de horario en {timing}/4 pliegues.",
        max(partial([r["clock"]["importance_p"] for r in folds["tactical"]],1),
            partial([r["p"] for r in ex["H4"].values()],2)))
    passed = sum(f["passed"] for r in e7 for f in r["h5"].values())
    record("H5","¿El régimen HMM mejora la elección del experto?",
        "Se observa mejora" if passed else "Sin mejora demostrada",
        f"{passed}/6 comparaciones superan conjuntamente log loss y expectativa neta.",
        1.)  # The H5 fold artifact has intervals but no joint p-value. Conservative for FDR.
    record("H6","¿La red supera al promedio o a Hedge?",
        "Sin superioridad demostrada","Se evaluaron seis políticas por estilo. La abstención limita la comparación económica.",
        partial([v["return_p"] for r in e7 for k,v in r["h6"].items() if k in ("Uniforme","Hedge","Fixed Share")],1))
    counts = [sum(r["sampling"]["cusum"]["uniqueness"]>.6 and
                  r["sampling"]["cusum"]["auc_common"]>r["sampling"]["uniform"]["auc_common"] for r in rows)
              for rows in folds.values()]
    record("H7","¿CUSUM mejora la unicidad y la predicción?",
           "Alcanza el umbral en algún estilo" if max(counts)>=3 else "Sin mejora consistente",
           f"Pliegues con unicidad >0,60 y mayor AUC sobre los mismos cierres: {counts}.",
           partial([partial([r["sampling_gain_p"] for r in rows],3) for rows in folds.values()],1))
    h8 = ex["H8"]
    record("H8","¿Ayuda la confirmación diaria en swing corto?",
        "Mejora exploratoria" if h8["ci"][0]>0 and h8["delta"]>.05*abs(h8["control"]["mean"]) else "Sin mejora demostrada",
        f"IC 80 % de la mejora en R: [{h8['ci'][0]:.3f}, {h8['ci'][1]:.3f}] en {h8['control']['n']:,} operaciones.",h8["p"])
    styles,ps = [],[]
    for rows in folds.values():
        coins = sorted(set.union(*(set(r["leaders"]) for r in rows))-{"ALL"})
        def test(coin):
            vals = [r["leaders"].get(coin,{}) for r in rows]
            return (sum(bool(v) and v["auc"]>1.02*v["ablated_auc"] for v in vals),
                    partial([v.get("gain_p",1.) for v in vals],3))
        n,p = test("ALL")
        per_coin = [test(c) for c in coins]
        styles.append(n>=3 and sum(count>=3 for count,_ in per_coin)>=.6*len(coins))
        ps.append(max(p,partial([v for _,v in per_coin],int(np.ceil(.6*len(coins))))))
    record("H9","¿Los retornos previos de BTC y ETH ayudan en otras monedas?",
        "Alcanza el umbral en algún estilo" if any(styles) else "Sin mejora consistente",
        f"{sum(styles)}/3 estilos superan el umbral conjunto por pliegues y contratos. Se publican AUC y P50 por moneda.",
        partial(ps,1))
    for row,q in zip(entries,false_discovery_control([e["raw_p"] for e in entries])):
        row["adjusted_p"] = float(q)
    return dict(hypotheses=entries,cpcv=[dict(style=r["style"],splits=len(r["splits"]),paths=r["paths"],
            observations=r["observations"],policies=r["policies"]) for r in e7],
            cpcv_description="Por estilo se evaluaron 28 particiones con purga y siete trayectorias. "
            "El informe conserva el Sharpe deflactado por política y los resultados por pliegue.",
            inference="Los p ajustados corresponden al contraste de ventaja (de la red en H3 y H6). "
            "H5 aporta p conservador de 1 por la ausencia de variación económica. Un umbral descriptivo no prueba ventaja operativa.")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def seal(path,data):
    """Publish once; simultaneous identical builds verify the same complete decision."""
    encoded = json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False).encode("utf8")
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        tmp.write(encoded)
    staged = Path(tmp.name)
    try:
        try:
            if os.name=="nt":
                os.rename(staged,path)  # Windows refuses an existing destination.
            else:
                os.link(staged,path)
        except FileExistsError:
            if path.read_bytes()!=encoded:
                raise ValueError("El dictamen sellado pertenece a otra evidencia. Verifica la edición original.")
    finally:
        staged.unlink(missing_ok=True)


def disposition():
    original = OUT/(OUT/"integrated_current.txt").read_text().strip()
    margin = OUT/(OUT/"margin_current.txt").read_text().strip()
    report, risk = read(original/"report.json"),read(margin/"report.json")
    historical = report["confirmation"]
    if risk["source"]!=original.name or set(historical["reserved_assets"])!=set(load_reserved_assets()):
        raise ValueError("Las ediciones o los activos no coinciden.")
    reasons = list(historical["reasons"])
    if risk["eligible"]["liquidations"] or risk["eligible"]["admission_breaches"] or risk["eligible"]["missing_funding"]:
        reasons.append("La cartera histórica incumple un control de riesgo o cobertura de financiación.")
    audited = [original/f for f in ("report.json","forecasts.parquet","equity.parquet","trades.parquet",
               "control_equity.parquet","control_trades.parquet")]
    audited += [margin/f for f in ("report.json","equity.parquet","trades.parquet","control_equity.parquet","control_trades.parquet")]
    audited += [ROOT/"config/reserved_assets_v2.json",ROOT/"config/validation_e8_v3.json",OUT/"e8/summary.json",
                OUT/"e7_orchestration/summary.json",ROOT/"Reformulacion/v3/17_hipotesis_y_experimentos.md"]
    audited += sorted((OUT/"e8").glob("models_*.json"))+[OUT/"e8/execution.json"]
    audited += sorted((OUT/"e8").glob("h2_*.parquet"))
    audited += [ROOT/p for p in ("scripts/evaluate_v3_model_hypotheses.py","scripts/evaluate_v3_execution_hypotheses.py",
                "scripts/evaluate_v3_margin.py","scripts/evaluate_integrated_v3.py","src/meta_model/research_v3.py",
                "src/risk/portfolio_risk_manager.py","src/validation/confirmation_v3.py")]
    return dict(edition="V3",period=["2025-01-01","2026-01-01"],assets=sorted(load_reserved_assets()),
        previously_inspected=historical["holdout_previously_inspected"],independent_confirmation=False,
        deployment=False,reasons=reasons,conclusion=(
        "La política V3 queda descartada para despliegue. El ensayo de 2025 incumplió los criterios de admisión. "
        if reasons else "La política requiere una réplica independiente antes de considerar el despliegue. ")+
        "Los cinco contratos de 2025 ya fueron examinados. Una confirmación independiente requiere otra muestra "
        "y el registro previo de una política elegible.",
        evidence={p.relative_to(ROOT).as_posix():sha(p) for p in audited})


def verify(path,root):
    decision = read(path)
    for name,expected in decision["evidence"].items():
        if sha(root/name)!=expected:
            raise ValueError(f"La evidencia ha cambiado: {name}")
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true",help="Verifica la edición sellada sin recalcular el ensayo.")
    if parser.parse_args().verify:
        print(verify(OUT/"e10/decision.json",ROOT)["conclusion"])
        return
    summary = summarize()
    path = OUT/"e8/summary.json"
    with tempfile.NamedTemporaryFile(dir=path.parent,mode="w",encoding="utf8",delete=False) as f:
        json.dump(summary,f,ensure_ascii=False,indent=2,allow_nan=False)
    os.replace(f.name,path)
    decision = disposition()
    seal(OUT/"e10/decision.json",decision)
    print(decision["conclusion"])


if __name__=="__main__":
    main()
