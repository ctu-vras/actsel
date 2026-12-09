#!/usr/bin/env bash
# ACTSEL demo: paper Sec. IV-C (Fig. 7/8) on the public IPALM measurements.
#  1) Optimising Category vs Random action selection, termination off,
#     5 repetitions x all available objects x 5 steps.
#  2) (ACTSEL_FIG6=1, default) Action statistics with termination on for the
#     Category and Material optimisation modes (paper Fig. 6 A/C).
set -eo pipefail
cd /actsel
DATA=${ACTSEL_DATA:-/actsel/data/source/experiment_17_objects_clean}
OUT=${ACTSEL_OUT:-/actsel/data/logs}
if [ ! -f "$DATA/summary.json" ]; then
  echo "[demo] fetching measurements from the IPALM database ..."
  python3 docker/fetch_ipalm_data.py "$DATA"
fi
t0=$(date +%s)
ACTSEL_DATA=$DATA ACTSEL_MODES=Category,Random ACTSEL_TERMINATE=0 ACTSEL_LOGDIR=$OUT/fig7_noterm \
  python3 docker/run_actsel.py
echo "[demo] Fig.7/8 run took $(( $(date +%s) - t0 )) s"
if [ "${ACTSEL_FIG6:-1}" = "1" ]; then
  t1=$(date +%s)
  ACTSEL_DATA=$DATA ACTSEL_MODES=Category,Material ACTSEL_TERMINATE=1 ACTSEL_LOGDIR=$OUT/fig6_term \
    python3 docker/run_actsel.py
  echo "[demo] Fig.6 run took $(( $(date +%s) - t1 )) s"
  echo; echo "########## Fig. 6 analogue (termination on) ##########"
  python3 docker/analyze.py $OUT/fig6_term | grep -v "RESULT: DONE" || true
fi
echo; echo "########## Fig. 7/8 analogue (termination off) ##########"
python3 docker/analyze.py $OUT/fig7_noterm
