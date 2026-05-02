#!/bin/bash
# ─────────────────────────────────────────────
#  Car Detection — Quick Setup & Run Script
# ─────────────────────────────────────────────

echo "================================================"
echo "  🚗 Car Detection Dashboard — Setup Script"
echo "================================================"

# 1. Create virtual environment if not exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# 2. Activate venv
source venv/bin/activate

# 3. Install dependencies
echo "📥 Installing dependencies..."
pip install --upgrade pip -q
pip install ultralytics opencv-python flask numpy -q

echo ""
echo "✅ Setup complete!"
echo ""
echo "🚀 Starting web dashboard on http://localhost:5000"
echo "   Press Ctrl+C to stop"
echo ""

# 4. Start Flask app
python app.py
