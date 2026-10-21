# scfc v1.0.0 — every target delegates to reproduce.sh (single source of truth). See docs/REPRODUCE.md.
# Never set SCFC_CONFIRMATORY_UNLOCK except for fetch-confirmatory, confirmatory and decide.
SHELL := /bin/bash
TARGETS := env test fetch-exploration sa-axis exploration benchmark-smoke benchmark-v1 \
           fetch-confirmatory confirmatory decide figures manuscript release-check all-exploratory
.PHONY: help $(TARGETS)

help:
	@echo "targets: $(TARGETS)"
	@echo "variables: ENV_NAME=scfc PYTHON=python WORKERS=<n> ACCEPT_HCP_TERMS=yes"
	@echo "details and runtimes: docs/REPRODUCE.md"

$(TARGETS):
	@./reproduce.sh $@
