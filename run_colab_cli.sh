#!/bin/bash
# =============================================================================
# YemenVision MTMC — Master execution script for google-colab-cli
# Supports professional model development on large datasets (tens of GB)
# =============================================================================

set -euo pipefail

NOTEBOOK="NoteBooks/YemenVision_MTMC_Giant_Colab_CLI.ipynb"
MODELS_DIR="models"
DATA_DIR="data"

echo "============================================================"
echo "  YemenVision MTMC — Professional Model Training"
echo "  Execution via google-colab-cli"
echo "============================================================"

# Check if google-colab-cli is installed
if ! command -v colab &> /dev/null; then
    echo "❌ google-colab-cli not installed. Installing..."
    pip install google-colab-cli
fi

# Authenticate with Google Colab (if not already authenticated)
echo ""
echo "🔐 Checking Colab authentication..."
if ! colab auth --status 2>/dev/null; then
    echo "🔑 Please authenticate with Google Colab:"
    colab auth
fi

# Verify notebook exists
if [ ! -f "$NOTEBOOK" ]; then
    echo "❌ Notebook not found: $NOTEBOOK"
    exit 1
fi

echo ""
echo "✅ Notebook found: $NOTEBOOK"
echo "✅ Models directory: $MODELS_DIR"
echo "✅ Data directory: $DATA_DIR"

# Set environment variables for Colab execution
export YV_DRIVE_ROOT="/content/drive/MyDrive/YemenVision_MTMC"
export YV_LOCAL_WORK="/content/stage_work"
export YV_DATA_ROOT="$YV_DRIVE_ROOT/data"
export YV_MODELS_OUT="$MODELS_DIR"
export YV_TIER="${YV_TIER:-XL}"
export YV_FP16="${YV_FP16:-1}"
export YV_RESUME="${YV_RESUME:-1}"
export YV_PROMOTE="${YV_PROMOTE:-1}"
export YV_MIN_REID_MAP="${YV_MIN_REID_MAP:-0.60}"
export YV_MIN_VEH_TOP1="${YV_MIN_VEH_TOP1:-0.70}"
export YV_MIN_PLATE_EXACT="${YV_MIN_PLATE_EXACT:-0.80}"

echo ""
echo "🚀 Executing notebook via google-colab-cli..."
echo "   Notebook: $NOTEBOOK"
echo "   Tier: $YV_TIER"
echo "   FP16: $YV_FP16"
echo "   Resume: $YV_RESUME"
echo "   Promote: $YV_PROMOTE"
echo ""

colab exec "$NOTEBOOK"

echo ""
echo "============================================================"
echo "  ✅ Execution complete!"
echo "  Check Google Drive for results:"
echo "    $YV_DRIVE_ROOT/runs/"
echo "    $YV_DRIVE_ROOT/final_models/"
echo "============================================================"
