PANDOC ?= pandoc
BUILD_DIR ?= build
GUIDES := \
	R3_guide \
	S1R2_guide \
	T3_guide \
	PDS_guide \
	R3_zoom_in \
	S1R2_zoom_in \
	PDS_zoom_in
PDFS := $(addprefix $(BUILD_DIR)/,$(addsuffix .pdf,$(GUIDES)))

.PHONY: all clean
all: $(PDFS)

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/%_guide.pdf: ../topologies/%_guide.md guide-template.tex | $(BUILD_DIR)
	$(PANDOC) --standalone --template=guide-template.tex --pdf-engine=xelatex \
		-V geometry:margin=25mm -M title="$*" -o "$@" "$<"

$(BUILD_DIR)/%_zoom_in.pdf: ../zoom-in/%_zoom_in.md guide-template.tex | $(BUILD_DIR)
	$(PANDOC) --standalone --template=guide-template.tex --pdf-engine=xelatex \
		-V geometry:margin=25mm -M title="$*" -o "$@" "$<"

clean:
	rm -rf "$(BUILD_DIR)"
