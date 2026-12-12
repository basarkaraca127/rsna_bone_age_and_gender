PYTHON ?= .venv/bin/python
IMAGE ?= example.png
DEVICE ?= cuda

.PHONY: help gender male-boneage female-boneage predict test test-single

help:
	@echo "Single-model test commands:"
	@echo "  make gender IMAGE=example.png"
	@echo "  make female-boneage IMAGE=example.png"
	@echo "  make male-boneage IMAGE=example.png"
	@echo "  make test MODEL=gender IMAGE=example.png"
	@echo "  make test-single MODEL=gender IMAGE=example.png"
	@echo "Options: DEVICE=cpu or DEVICE=cuda, IMAGE=image-path"

gender:
	@test -f "$(IMAGE)" || { echo "Image not found: $(IMAGE)"; exit 2; }
	@$(PYTHON) main.py gender "$(IMAGE)" --device "$(DEVICE)"

female-boneage:
	@test -f "$(IMAGE)" || { echo "Image not found: $(IMAGE)"; exit 2; }
	@$(PYTHON) main.py female-boneage "$(IMAGE)" --device "$(DEVICE)"

male-boneage:
	@test -f "$(IMAGE)" || { echo "Image not found: $(IMAGE)"; exit 2; }
	@$(PYTHON) main.py male-boneage "$(IMAGE)" --device "$(DEVICE)"

predict: test-single

test: test-single

test-single:
	@test -n "$(MODEL)" || { echo "MODEL is required: MODEL=gender|female-boneage|male-boneage"; exit 2; }
	@test -f "$(IMAGE)" || { echo "Image not found: $(IMAGE)"; exit 2; }
	@$(PYTHON) main.py "$(MODEL)" "$(IMAGE)" --device "$(DEVICE)"
