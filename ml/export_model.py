"""
Export the proposed model for the Flask ML service (ml-service/).

Model: LightGBM, setting S4 of the paper (IPL + earlier PSL seasons, 30 paper features + 7 chase-state
features + league flag). It is trained exactly as in the 2026 step of the rolling evaluation
(run_experiments.py e3): IPL 2008-2019 + PSL 2016-2025, so PSL 2026 stays unseen and is used as the
demo set in the dashboard.

    python ml/export_model.py      # writes ml-service/model/, ml-service/data/ and backend/data/psl_2026_matches.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiments as R  # noqa: E402
from features import PAPER_FEATURES  # noqa: E402

TEST_SEASON = 2026
BACKEND = HERE.parent / "ml-service"


def main():
    ipl, _ = R.load_league("ipl")
    psl, m = R.load_league("psl")
    ipl["league"], psl["league"] = 0, 1
    feats = PAPER_FEATURES + R.CHASE_FEATURES + ["league"]
    tr = pd.concat([ipl, psl[psl.season < TEST_SEASON]], ignore_index=True)
    te = psl[psl.season == TEST_SEASON]

    model = R.classical("LightGBM").fit(tr[feats], tr["result"])
    p = model.predict_proba(te[feats])[:, 1]
    s = R.scores(te["result"].to_numpy(), p)

    (BACKEND / "model").mkdir(parents=True, exist_ok=True)
    (BACKEND / "data").mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(BACKEND / "model" / "model.txt"))
    meta = {
        "model": "LightGBM",
        "setting": "S4 proposed: IPL + PSL transfer, paper + chase-state features, league flag",
        "train": "IPL 2008-2019 + PSL 2016-2025",
        "train_rows": int(len(tr)),
        "test": f"PSL {TEST_SEASON} (unseen)",
        "features": feats,
        "test_metrics": {k: round(float(v), 4) for k, v in s.items()},
    }
    (BACKEND / "model" / "meta.json").write_text(json.dumps(meta, indent=2))

    # demo data: PSL 2026 ball-by-ball features + match info (no raw Cricsheet files needed)
    te[["match_id", "season", "result"] + feats].to_csv(BACKEND / "data" / "psl_2026_features.csv", index=False)
    info = m[m.season == TEST_SEASON][["id", "date", "team1", "team2", "winner", "venue"]]
    chase = (pd.read_csv(HERE.parent / "data" / "psl" / "deliveries.csv")
             .query("inning == 2").groupby("match_id")["batting_team"].first())
    info = info.assign(chasing_team=info["id"].map(chase)).dropna(subset=["chasing_team"])
    info = info[info["id"].isin(te["match_id"].unique())]
    info.to_csv(BACKEND / "data" / "psl_2026_matches.csv", index=False)
    info.to_csv(HERE.parent / "backend" / "data" / "psl_2026_matches.csv", index=False)   # PHP serves the list
    print(json.dumps(meta["test_metrics"], indent=2), len(info), "matches")


if __name__ == "__main__":
    main()
