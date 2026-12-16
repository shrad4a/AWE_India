# Deployment

## Local (recommended for research)
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env            # optional settings / credentials
python -m pytest -q             # 52 tests, ~40 s
streamlit run app/Home.py       # http://localhost:8501
```

## Docker
```bash
cp .env.example .env
docker compose build
docker compose up atlas                       # http://localhost:8501
docker compose --profile test run --rm tests  # run test suite in the container
```
Data and outputs are bind-mounted (`./data`, `./outputs`) so raw downloads and experiment records persist.
Credentials: either variables in `.env` or uncomment the `~/.cdsapirc` / `~/.netrc` mounts in `docker-compose.yml`.

## Notes
* Python 3.11 is the target; the core engine was also tested on 3.13.
* zarr-python 3 is required by current xarray releases; it reads the (zarr v2-format) ARCO-ERA5 stores.
* PyTorch is optional (`pip install torch`) and only needed for PINN experiments.
