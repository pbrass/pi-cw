.PHONY: all setup check demo test

all: setup

setup:
	./setup.sh

check:
	@test -x .venv/bin/python || { echo 'Run ./setup.sh first to create .venv.' >&2; exit 1; }
	.venv/bin/python check_deps.py

demo: check
	.venv/bin/python live.py wav demo.wav

test: check
	.venv/bin/python -m unittest discover -v
