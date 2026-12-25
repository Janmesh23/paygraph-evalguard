.PHONY: test demo benchmark router traces eval ablation all docker-up docker-down

PYTHONPATH := paygraph/src:evalguard/src

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -v

demo:
	PYTHONPATH=paygraph/src python3 paygraph/scripts/run_smoke_demo.py

benchmark:
	PYTHONPATH=$(PYTHONPATH) python3 paygraph/scripts/run_benchmark.py

router:
	PYTHONPATH=paygraph/src python3 paygraph/scripts/eval_router.py

traces:
	PYTHONPATH=paygraph/src python3 paygraph/scripts/export_adjudication_traces.py

eval:
	PYTHONPATH=$(PYTHONPATH) python3 evalguard/scripts/run_eval_demo.py

ablation:
	PYTHONPATH=$(PYTHONPATH):evalguard python3 evalguard/research/reproduce_rag_ablations.py

all: test demo benchmark router traces eval ablation

docker-up:
	docker compose up -d

docker-down:
	docker compose down
