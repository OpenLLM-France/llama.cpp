set -e

SRCDIR=$(dirname "$0")

usage() {
    cat <<EOF
Usage: bash convert.sh <input_folder> [--name <name>] [--output <output_folder>]
                       [--complete] [--test-vocab] [--skip-gguf]
                       [--transformers-fp8] [--transformers-fp4] [--transformers-fp4a16]
                       [--renderer NAME] [--parser NAME]
                       [--thinking | --no-thinking]

  input_folder         HF-format model directory to convert
  --name NAME          basename used for output files (default: basename of input_folder)
  --output DIR         output directory (default: <input_folder>-GGUF)
  --complete           full build (all standard + dynamic quants), sets COMPLETE=1
  --test-vocab         only build a vocab-only GGUF and exit, sets TEST_VOCAB=1
  --skip-gguf          do not build any GGUF (skips the base conversion, imatrix,
                       quants and the GGUF model-card assets). Combine with a
                       --transformers-* flag to produce only that quantization.
  --transformers-fp8   also run convert_hf_to_fp8.py; FP8 output goes to
                       <input_folder>-FP8, or <output_folder>/FP8 if --output is set
  --transformers-fp4   also run convert_hf_to_fp4.py (NVFP4 w4a4, for Blackwell);
                       output goes to <input_folder>-FP4, or <output_folder>/FP4.
                       Needs a GPU (runs a bilingual EN+FR calibration pass).
  --transformers-fp4a16 also run convert_hf_to_fp4.py with --outtype nvfp4a16
                       (weight-only NVFP4, data-free — no calibration, no GPU);
                       output goes to <input_folder>-FP4A16, or <output_folder>/FP4A16.
  --renderer NAME      Ollama Modelfile RENDERER directive (overrides auto-detect)
  --parser NAME        Ollama Modelfile PARSER directive   (overrides auto-detect)
  --thinking           treat the model as thinking-capable (overrides auto-detect)
  --no-thinking        treat the model as non-thinking      (overrides auto-detect)

Auto-detected defaults for the Ollama directives (both overridable):

              regular Nemotron            NemotronH*
  non-thinking  (none)                    RENDERER=qwen3-vl-instruct
                                          PARSER=qwen3-vl-instruct
  thinking      RENDERER=qwen3-vl-thinking (defensive: Ollama's Jinja engine may
                PARSER=qwen3-vl-thinking    choke on {%- generation %} blocks)

  Thinking auto-detected by looking for </think> in chat_template.jinja or
  tokenizer_config.json's chat_template field.
EOF
    exit 1
}

INPUT_PATH=""
NAME=""
OUTPUT_PATH=""
OUTPUT_SPECIFIED=0
RUN_FP8=0
RUN_FP4=0
RUN_FP4A16=0
SKIP_GGUF=0
OLLAMA_RENDERER=""
OLLAMA_PARSER=""
OLLAMA_RENDERER_SET=0
OLLAMA_PARSER_SET=0
IS_THINKING=""
IS_THINKING_SET=0

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help)           usage ;;
        --name)              NAME=$2;                              shift 2 ;;
        --output)            OUTPUT_PATH=$2; OUTPUT_SPECIFIED=1;   shift 2 ;;
        --complete)          COMPLETE=1;                           shift ;;
        --test-vocab)        TEST_VOCAB=1;                         shift ;;
        --transformers-fp8)  RUN_FP8=1;                            shift ;;
        --transformers-fp4)  RUN_FP4=1;                            shift ;;
        --transformers-fp4a16) RUN_FP4A16=1;                       shift ;;
        --skip-gguf)         SKIP_GGUF=1;                          shift ;;
        --renderer)          OLLAMA_RENDERER=$2; OLLAMA_RENDERER_SET=1; shift 2 ;;
        --parser)            OLLAMA_PARSER=$2;   OLLAMA_PARSER_SET=1;   shift 2 ;;
        --thinking)          IS_THINKING=1; IS_THINKING_SET=1;     shift ;;
        --no-thinking)       IS_THINKING=0; IS_THINKING_SET=1;     shift ;;
        --)                  shift;                                break ;;
        -*) echo "unknown option: $1" >&2; usage ;;
        *)
            if [ -z "$INPUT_PATH" ]; then
                INPUT_PATH=$1
                shift
            else
                echo "unexpected positional argument: $1" >&2
                usage
            fi
            ;;
    esac
done

[ -z "$INPUT_PATH" ] && usage
[ -d "$INPUT_PATH" ] || { echo "input folder not found: $INPUT_PATH" >&2; exit 1; }

INPUT_PATH=${INPUT_PATH%/}
: "${NAME:=$(basename "$INPUT_PATH")}"
: "${OUTPUT_PATH:=${INPUT_PATH}-GGUF}"

# --skip-gguf only makes sense alongside a transformers quantization, otherwise
# the run would produce nothing at all.
if [ $SKIP_GGUF -eq 1 ] && [ $RUN_FP8 -eq 0 ] && [ $RUN_FP4 -eq 0 ] && [ $RUN_FP4A16 -eq 0 ]; then
    echo "--skip-gguf skips the GGUF build, but no --transformers-fp8/fp4/fp4a16 was given: nothing to do." >&2
    exit 1
fi

# Flags ------------------------------------------------------------------
# TEST_VOCAB=1          : only build a vocab-only GGUF and exit (sanity check)
# COMPLETE=0            : minimal build (F16 base + Q4_K_M)
# COMPLETE=1            : full build (BF16 + F16 base, all standard quants,
#                         plus unsloth-style "dynamic" _L / _XL variants)
# STRIP_CHAT_TEMPLATE=0 : drop tokenizer.chat_template from the converted
#                         GGUF. Experiment to see if Ollama's nemotron_h
#                         hardcoded-template path can be sidestepped (lets the
#                         Modelfile TEMPLATE take effect). WARNING: llama-server
#                         loses /apply-template and /v1/chat/completions support.
# CLI --test-vocab / --complete override these; the assignments here are just defaults.
: "${TEST_VOCAB:=0}"
: "${COMPLETE:=0}"
STRIP_CHAT_TEMPLATE=0

# Base type used as source for all quantizations.
# F16 is the de-facto base; BF16 is safer for models trained in bf16.
BASE_TYPE="bf16"

# Detect the HF architecture from config.json, if any.
HF_ARCH=""
if [ -f "$INPUT_PATH/config.json" ]; then
    HF_ARCH=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); a=d.get('architectures') or ['']; print(a[0])" "$INPUT_PATH/config.json" 2>/dev/null || echo "")
fi

# Detect whether the source has a thinking-capable chat template.
# The naive "contains </think>" check misfires: non-thinking templates that
# support parsing legacy thinking-annotated history (Luciole's non-thinking
# variant does exactly this) contain '</think>' inside a split() call in
# their assistant-parsing branch. Signals that are actually distinctive:
#   1. `enable_thinking` — the API toggle standard HF thinking templates
#      expose; absent from non-thinking variants.
#   2. `<think>\n\n</think>` — the empty-thought fenced block emitted when
#      thinking is disabled at render time; only thinking templates emit it.
# Either signal is enough. --thinking / --no-thinking overrides on the CLI.
if [ $IS_THINKING_SET -eq 0 ]; then
    IS_THINKING=$(python3 - "$INPUT_PATH" <<'PY' 2>/dev/null || echo 0
import json, os, sys
p = sys.argv[1]
tmpl = ""
jinja = os.path.join(p, "chat_template.jinja")
if os.path.isfile(jinja):
    with open(jinja) as f:
        tmpl = f.read()
else:
    tc = os.path.join(p, "tokenizer_config.json")
    if os.path.isfile(tc):
        try:
            with open(tc) as f:
                tmpl = json.load(f).get("chat_template", "") or ""
        except Exception:
            pass
is_thinking = "enable_thinking" in tmpl or "<think>\\n\\n</think>" in tmpl
print(1 if is_thinking else 0)
PY
)
fi

# Case matrix for the two Ollama Modelfile directives (only applied when the
# caller hasn't overridden them via --renderer/--parser):
#
#              regular Nemotron       NemotronH*
# non-thinking (none)                  qwen3-vl-instruct / qwen3-vl-instruct
# thinking     qwen3-vl-thinking       qwen3-vl-thinking / qwen3-vl-thinking
#              / qwen3-vl-thinking     (both same)
#
# For the thinking case we also route away from Ollama's built-in Jinja engine
# even on regular nemotron, because Luciole's thinking template uses
# {%- generation %} / {%- endgeneration %} blocks that Ollama's Jinja support
# has historically been shaky on.
case "$HF_ARCH" in
    NemotronHForCausalLM|NemotronHForConditionalGeneration|NemotronH*)
        if [ "$IS_THINKING" = "1" ]; then
            [ $OLLAMA_RENDERER_SET -eq 0 ] && OLLAMA_RENDERER="qwen3-vl-thinking"
            [ $OLLAMA_PARSER_SET   -eq 0 ] && OLLAMA_PARSER="qwen3-vl-thinking"
        else
            # Non-thinking: use the qwen3-vl-instruct parser, NOT passthrough.
            # Both suppress Ollama's nemotron-3-nano thinking mode, but
            # passthrough declares no tool support, so Ollama drops the "tools"
            # capability and POST /api/chat with a tools array returns HTTP 400
            # ("does not support tools"). The instruct parser keeps tool-calling
            # (parses <tool_call> tags into structured tool_calls) with no
            # thinking regression. Verified on ollama 0.40.22.
            [ $OLLAMA_RENDERER_SET -eq 0 ] && OLLAMA_RENDERER="qwen3-vl-instruct"
            [ $OLLAMA_PARSER_SET   -eq 0 ] && OLLAMA_PARSER="qwen3-vl-instruct"
        fi
        ;;
    NemotronForCausalLM|Nemotron*)
        if [ "$IS_THINKING" = "1" ]; then
            [ $OLLAMA_RENDERER_SET -eq 0 ] && OLLAMA_RENDERER="qwen3-vl-thinking"
            [ $OLLAMA_PARSER_SET   -eq 0 ] && OLLAMA_PARSER="qwen3-vl-thinking"
        fi
        # non-thinking regular nemotron: no override needed — Ollama routes
        # to llama-server's /v1/chat/completions and llama.cpp applies the
        # GGUF's Jinja template cleanly.
        ;;
esac
echo "[detect] HF_ARCH=$HF_ARCH IS_THINKING=$IS_THINKING RENDERER=${OLLAMA_RENDERER:-(none)} PARSER=${OLLAMA_PARSER:-(none)}"

# Calibration text for importance matrix (imatrix).
# Required for IQ1_*, IQ2_*, IQ3_XXS and recommended for all other quants
# (matches unsloth's "Dynamic Quants 2.0" recipe). Set to "" to disable.
IMATRIX_DATA="$SRCDIR/calibration.txt"

# Quants that REQUIRE an imatrix (will be skipped if none is available).
IMATRIX_REQUIRED_QUANTS=(IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ2_M IQ3_XXS)

needs_imatrix() {
    local q=$1
    for r in "${IMATRIX_REQUIRED_QUANTS[@]}"; do
        [ "$q" = "$r" ] && return 0
    done
    return 1
}

# Quant types — matches unsloth/Llama-3.3-70B-Instruct-GGUF exactly.
# Other types supported by llama-quantize are listed below (commented out).
QUANTS_STD=(
    Q4_K_M
    Q5_K_M
    Q8_0
    # Q6_K
    # Q5_K_S
    # Q4_K_S
    # Q4_0   Q4_1
    # Q3_K_M Q3_K_S
    # Q2_K
    # IQ4_NL IQ4_XS
    # IQ3_XXS
    # IQ2_M  IQ2_XXS
    # IQ1_M  IQ1_S
    # Q3_K_L                # extra K-quant tier (between Q3_K_M and Q4_K_S)
    # Q2_K_S                # smaller Q2_K variant
    # Q5_0   Q5_1           # legacy 5-bit quants (superseded by Q5_K_*)
    # IQ3_M  IQ3_S  IQ3_XS  # extra IQ3 tiers
    # IQ2_S  IQ2_XS         # extra IQ2 tiers
    # TQ1_0  TQ2_0          # ternary quants (~1.7 / ~2.1 bpw, niche)
    # MXFP4_MOE             # MoE-only 4-bit
)

# Unsloth-style "dynamic" variants: keep token_embd and/or output at higher
# precision than the body. Format: "<NAME>:<TOK_TYPE>:<OUT_TYPE>".
# - _L  : token embeddings bumped to Q8_0
# - _XL : token embeddings AND output bumped to Q8_0 (or BF16 for Q8_K_XL)
QUANTS_DYNAMIC=(
    # "Q2_K_L:q8_0:"
    # "Q2_K_XL:q8_0:q8_0"
    # "Q3_K_XL:q8_0:q8_0"
    # "Q4_K_XL:q8_0:q8_0"
    # "Q5_K_XL:q8_0:q8_0"
    # "Q6_K_XL:q8_0:q8_0"
    # "Q8_K_XL:bf16:bf16"
)

# -----------------------------------------------------------------------

# The -GGUF output folder is only needed for the GGUF build; --skip-gguf leaves
# it uncreated (the transformers-* blocks make their own output dirs).
if [ $SKIP_GGUF -eq 0 ]; then
    mkdir -p "$OUTPUT_PATH"
fi
cd "$SRCDIR"

QUANTIZE=./build/bin/llama-quantize
IMATRIX_BIN=./build/bin/llama-imatrix

# Per-model imatrix path (set after $NAME / $OUTPUT_PATH are known).
IMATRIX=""

build_imatrix() {
    # Generate the importance matrix from $BASE_TYPE GGUF + calibration text.
    # No-op if disabled, already built, or calibration file missing.
    if [ -z "$IMATRIX_DATA" ]; then
        echo "[imatrix] disabled (IMATRIX_DATA empty)"
        IMATRIX=""
        return
    fi
    if [ ! -f "$IMATRIX_DATA" ]; then
        echo "[imatrix] WARNING: calibration file $IMATRIX_DATA not found — skipping imatrix"
        IMATRIX=""
        return
    fi
    IMATRIX=$OUTPUT_PATH/$NAME-imatrix.gguf
    if [ -f "$IMATRIX" ]; then
        echo "[skip] $IMATRIX already exists"
        return
    fi
    local base=$OUTPUT_PATH/$NAME-$(echo "$BASE_TYPE" | tr '[:lower:]' '[:upper:]').gguf
    CMD="$IMATRIX_BIN -m $base -f $IMATRIX_DATA -o $IMATRIX --process-output"
    echo "$CMD"
    eval $CMD
}

convert_hf() {
    # outtype is the CLI arg for --outtype (lowercase: bf16/f16/f32);
    # the filename uses the uppercase form (BF16/F16/F32) to match unsloth/bartowski.
    local outtype=$1
    local suffix=$(echo "$outtype" | tr '[:lower:]' '[:upper:]')
    local outfile=$OUTPUT_PATH/$NAME-$suffix.gguf
    if [ -f "$outfile" ]; then
        echo "[skip] $outfile already exists"
        return
    fi
    CMD="STRIP_CHAT_TEMPLATE=$STRIP_CHAT_TEMPLATE python3 convert_hf_to_gguf.py $INPUT_PATH --outfile $outfile --outtype $outtype"
    echo "$CMD"
    eval $CMD
}

quantize_std() {
    local quant=$1
    local base=$OUTPUT_PATH/$NAME-$(echo "$BASE_TYPE" | tr '[:lower:]' '[:upper:]').gguf
    local outfile=$OUTPUT_PATH/$NAME-$quant.gguf
    if [ -f "$outfile" ]; then
        echo "[skip] $outfile already exists"
        return
    fi
    local imat=""
    if [ -n "$IMATRIX" ] && [ -f "$IMATRIX" ]; then
        imat="--imatrix $IMATRIX"
    elif needs_imatrix "$quant"; then
        echo "[skip] $quant requires imatrix but none available"
        return
    fi
    CMD="$QUANTIZE $imat $base $outfile $quant"
    echo "$CMD"
    eval $CMD
}

quantize_dynamic() {
    # spec format: NAME:TOK_TYPE:OUT_TYPE  (TOK_TYPE or OUT_TYPE may be empty)
    local spec=$1
    local name=${spec%%:*}
    local rest=${spec#*:}
    local tok_type=${rest%%:*}
    local out_type=${rest#*:}

    # Derive the underlying base quant from the variant name:
    # Q2_K_L -> Q2_K, Q4_K_XL -> Q4_K, Q8_K_XL -> Q8_0 (special)
    local base_quant=${name%_XL}
    base_quant=${base_quant%_L}
    [ "$name" = "Q8_K_XL" ] && base_quant=Q8_0

    local base=$OUTPUT_PATH/$NAME-$(echo "$BASE_TYPE" | tr '[:lower:]' '[:upper:]').gguf
    local outfile=$OUTPUT_PATH/$NAME-$name.gguf
    if [ -f "$outfile" ]; then
        echo "[skip] $outfile already exists"
        return
    fi
    local flags=""
    [ -n "$tok_type" ] && flags="$flags --token-embedding-type $tok_type"
    [ -n "$out_type" ] && flags="$flags --output-tensor-type $out_type"
    if [ -n "$IMATRIX" ] && [ -f "$IMATRIX" ]; then
        flags="$flags --imatrix $IMATRIX"
    elif needs_imatrix "$base_quant"; then
        echo "[skip] $name (base $base_quant) requires imatrix but none available"
        return
    fi
    CMD="$QUANTIZE $flags $base $outfile $base_quant"
    echo "$CMD"
    eval $CMD
}

# -----------------------------------------------------------------------

if [ $TEST_VOCAB -eq 1 ] && [ $SKIP_GGUF -eq 0 ]; then
    CMD="python3 convert_hf_to_gguf.py $INPUT_PATH --outfile $OUTPUT_PATH/$NAME-vocab.gguf --vocab-only"
    echo "$CMD"
    eval $CMD
    exit 0
fi

# ---- GGUF conversion (skipped entirely with --skip-gguf) ----------------
if [ $SKIP_GGUF -eq 0 ]; then

# Always build the base precision used for quantization.
convert_hf $BASE_TYPE

# Build the importance matrix from the base GGUF (needed for IQ quants,
# recommended for all quants). Falls back gracefully if disabled / data missing.
build_imatrix

if [ $COMPLETE -eq 1 ]; then
    # Other precision bases — uncomment to publish them too (unsloth ships
    # both BF16 and F16; F32 is rarely useful and ~4x the size of BF16/F16).
    # [ "$BASE_TYPE" = "bf16" ] && convert_hf f16
    # [ "$BASE_TYPE" = "f16" ]  && convert_hf bf16
    # convert_hf f32

    # Standard quants
    for q in "${QUANTS_STD[@]}"; do
        quantize_std $q
    done

    # Dynamic (unsloth-style) variants
    for spec in "${QUANTS_DYNAMIC[@]}"; do
        quantize_dynamic $spec
    done
else
    # Minimal build: one quant
    quantize_std Q4_K_M
fi

# Copy model-card assets into the output folder, substituting <name> -> $NAME
# in text templates. Binary assets (logos, etc.) are copied verbatim.
# For the Modelfile, additionally inject RENDERER/PARSER lines after the FROM
# directive when OLLAMA_RENDERER / OLLAMA_PARSER are set (thinking-vs-not is
# encoded in those two directives, so a single Modelfile template covers both).
ASSETS_DIR="$SRCDIR/hf_assets_gguf"
if [ -d "$ASSETS_DIR" ]; then
    for src in "$ASSETS_DIR"/*; do
        [ -e "$src" ] || continue
        dst="$OUTPUT_PATH/$(basename "$src")"
        case "$(basename "$src")" in
            Modelfile)
                awk -v NAME="$NAME" \
                    -v RENDERER="$OLLAMA_RENDERER" \
                    -v PARSER="$OLLAMA_PARSER" '
                    { gsub(/<name>/, NAME) }
                    /^FROM / && !injected {
                        print
                        if (RENDERER != "") print "RENDERER " RENDERER
                        if (PARSER   != "") print "PARSER "   PARSER
                        injected = 1
                        next
                    }
                    { print }
                ' "$src" > "$dst"
                note=""
                [ -n "$OLLAMA_RENDERER" ] && note="$note, RENDERER=$OLLAMA_RENDERER"
                [ -n "$OLLAMA_PARSER"   ] && note="$note, PARSER=$OLLAMA_PARSER"
                echo "[assets] wrote $dst (<name> -> $NAME${note})"
                ;;
            README.md)
                sed "s|<name>|$NAME|g" "$src" > "$dst"
                echo "[assets] wrote $dst (with <name> -> $NAME)"
                ;;
            *)
                cp -f "$src" "$dst"
                echo "[assets] copied $dst"
                ;;
        esac
    done
fi

fi  # ---- end GGUF conversion (--skip-gguf) ----------------------------

if [ $RUN_FP8 -eq 1 ]; then
    if [ $OUTPUT_SPECIFIED -eq 1 ]; then
        FP8_PATH=$OUTPUT_PATH/FP8
    else
        FP8_PATH=${INPUT_PATH}-FP8
    fi
    mkdir -p "$FP8_PATH"
    # FP8_DYNAMIC is data-free and weight-only — no CUDA needed. Hide the GPU
    # so llmcompressor's data_free pipeline (which calls compressed_tensors'
    # dispatch_model → get_device_memory → torch.accelerator.get_memory_info)
    # doesn't trigger a CUDA context init that OOMs on unified-memory systems
    # (DGX Spark) when other processes are already holding most of the pool.
    CMD="CUDA_VISIBLE_DEVICES= python3 convert_hf_to_fp8.py $INPUT_PATH --outfile $FP8_PATH --split-max-size 5G --device cpu"
    echo "$CMD"
    eval $CMD
fi

if [ $RUN_FP4 -eq 1 ]; then
    if [ $OUTPUT_SPECIFIED -eq 1 ]; then
        FP4_PATH=$OUTPUT_PATH/FP4
    else
        FP4_PATH=${INPUT_PATH}-FP4
    fi
    mkdir -p "$FP4_PATH"
    # NVFP4 w4a4 quantizes activations too, so it runs a calibration forward
    # pass (bilingual EN+FR by default) — unlike the data-free FP8 pass, this
    # needs a GPU. Leave the GPU visible and let --device auto pick cuda.
    CMD="python3 convert_hf_to_fp4.py $INPUT_PATH --outfile $FP4_PATH --split-max-size 5G --device auto"
    echo "$CMD"
    eval $CMD
fi

if [ $RUN_FP4A16 -eq 1 ]; then
    if [ $OUTPUT_SPECIFIED -eq 1 ]; then
        FP4A16_PATH=$OUTPUT_PATH/FP4A16
    else
        FP4A16_PATH=${INPUT_PATH}-FP4A16
    fi
    mkdir -p "$FP4A16_PATH"
    # NVFP4A16 is weight-only and data-free (no calibration) — like FP8, no CUDA
    # needed. Hide the GPU so the data-free pipeline doesn't init a CUDA context
    # that OOMs on unified-memory systems (DGX Spark).
    CMD="CUDA_VISIBLE_DEVICES= python3 convert_hf_to_fp4.py $INPUT_PATH --outfile $FP4A16_PATH --outtype nvfp4a16 --split-max-size 5G --device cpu"
    echo "$CMD"
    eval $CMD
fi


# done
