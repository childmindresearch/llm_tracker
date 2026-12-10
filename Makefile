DOCS_BUILD_DIR := docs_build
TUTORIAL_NOTEBOOKS := $(wildcard tutorials/*.ipynb)

.PHONY: docs clean-docs

docs: clean-docs
	mkdir -p $(DOCS_BUILD_DIR)/assets $(DOCS_BUILD_DIR)/tutorials
	cp docs/index.html docs/site.css $(DOCS_BUILD_DIR)/
	cp docs/images/embeddings_map.png tutorials/construct_demo.png tutorials/workflow.png $(DOCS_BUILD_DIR)/assets/
	cp $(TUTORIAL_NOTEBOOKS) $(DOCS_BUILD_DIR)/tutorials/
	python -m nbconvert --to html --HTMLExporter.embed_images=True --output-dir $(DOCS_BUILD_DIR)/tutorials $(TUTORIAL_NOTEBOOKS)
	pdoc src/llm_tracker -o $(DOCS_BUILD_DIR)/api -t docs/pdoc-theme --docformat google

clean-docs:
	rm -rf $(DOCS_BUILD_DIR)
