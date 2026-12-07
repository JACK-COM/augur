PIECE = augur
VERSION_FILE = src/augur/augur.py
include piece.mk

test: ## | Check the panoply-lib copies and the types, then run tests/ and the install smoke check
	../panoply-lib/sync.sh --check augur
	$(MYPY)
	python3 -m unittest discover -s tests -t .
	python3 src/augur/augur.py selftest
