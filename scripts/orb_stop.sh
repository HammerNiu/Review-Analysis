#!/usr/bin/env bash
# Stop what scripts/orb_run.sh started inside the OrbStack Ubuntu machine.
# PostgreSQL data and the Kafka log are kept for the next run.
DEST="$HOME/review-analysis"
pkill -f "streamlit run src/dashboard.py" && echo "dashboard stopped" || true
pkill -f "src/consumer.py" && echo "consumer stopped" || true
KAFKA=$(ls -d "$DEST"/.tools/kafka_* 2>/dev/null | head -1)
[[ -n "$KAFKA" ]] && "$KAFKA/bin/kafka-server-stop.sh" 2>/dev/null && echo "kafka stopped" || true
sudo systemctl stop postgresql 2>/dev/null || sudo service postgresql stop 2>/dev/null || true
echo "postgresql stopped"
