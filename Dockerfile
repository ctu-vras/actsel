# ACTSEL (IROS 2024) - interactive learning of physical object properties.
# Offline replication of the paper's experiments on the public IPALM object
# database (https://cmp.felk.cvut.cz/ipalm/, CC-BY 4.0, anonymous REST API).
#
# Build:  docker build --progress=plain -t osrr/ctu-vras__actsel:demo .
# Run:    docker run --rm --cpus=3 --name osrr_actsel osrr/ctu-vras__actsel:demo
#         -> runs Category-optimising ACTSEL vs random action selection
#            (paper Fig. 7/8) and Fig. 6 action statistics, ends with
#            "[demo] RESULT: PASS|FAIL".
# Keep logs:  add -v $PWD/logs:/actsel/data/logs
# Options (env): ACTSEL_FIG6=0 skip the termination-on run; ACTSEL_ITERS=N
#            repetitions; ACTSEL_SEED=N; ACTSEL_QUIET=0 show main.py output.
# Re-fetch data at run time: -e ACTSEL_DATA=/tmp/ipalm
# CPU only; no GPU needed.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl \
    OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3

# 2024-era stack (np.trapz is gone in NumPy >= 2.4)
RUN pip install numpy==1.26.4 scipy==1.11.4 scikit-learn==1.4.2 \
        pandas==2.1.4 matplotlib==3.8.4

WORKDIR /actsel
COPY . /actsel

# Measurement tree expected by src/experiments.py, rebuilt from the database
RUN python3 docker/fetch_ipalm_data.py data/source/experiment_17_objects_clean \
 && mkdir -p data/logs && chmod -R a+rwX data

CMD ["bash", "docker/run_demo.sh"]
