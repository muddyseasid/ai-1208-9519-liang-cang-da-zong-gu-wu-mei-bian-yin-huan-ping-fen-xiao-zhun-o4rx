PYTHONPATH := src
PYTHON := python3

.PHONY: test demo bench fuzz serve clean

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m granary_spoil_stat.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m granary_spoil_stat.cli bench --items 600

fuzz:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m granary_spoil_stat.cli fuzz --seed 42 --iterations 40

serve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m granary_spoil_stat.cli serve --host 0.0.0.0 --port 8000

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
