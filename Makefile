.PHONY: install install-all test lint data benchmark benchmark-neural serve ui

install:            ## core + vector stores + API
	pip install -e ".[stores,api,pdf,dev]"

install-all:        ## everything, including neural models and the Streamlit UI
	pip install -e ".[all]"

data:               ## rebuild the corpus and evaluation sets
	python scripts/build_corpus.py && python scripts/build_eval.py

test:
	pytest -q

lint:
	ruff check src tests

benchmark:          ## offline benchmark (no downloads)
	scholarrag benchmark --config configs/benchmark.yaml

benchmark-neural:   ## neural embedders + cross-encoders (downloads models)
	scholarrag benchmark --config configs/benchmark_neural.yaml

serve:
	scholarrag serve

ui:
	streamlit run app/streamlit_app.py
