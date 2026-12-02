.PHONY: test eval episodes insights view

test:
	uv run pytest -q && uv run ruff check src/ tests/

eval:
	@test -n "$(SUITE)" || { echo "Usage: make eval SUITE=research/<suite>.yaml" >&2; exit 2; }
	PHERAGENT_AUTO_APPROVE=1 uv run --env-file .env python -m pheragent.evaluation run "$(SUITE)"

episodes:
	uv run python -m pheragent.evaluation episodes

insights:
	uv run --env-file .env python -m pheragent.evaluation insights

view:
	uv run python -m pheragent.evaluation view
