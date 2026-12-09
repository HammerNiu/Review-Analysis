#!/usr/bin/env bash
# One-click run inside the OrbStack Ubuntu machine.
#
#   orb bash scripts/orb_run.sh      # from the project folder in a Mac terminal
#
# It copies the project to ~/review-analysis, installs Java, PostgreSQL, Kafka
# (KRaft mode, no Zookeeper) and the Python packages on first run, then starts
# the dashboard and the Spark consumer (MLlib model), streams the test set, and
# prints the scores. Stop everything with scripts/orb_stop.sh.
set -euo pipefail

SRC="$(cd "$(dirname "$0")/.." && pwd)"          # project folder on the Mac
DEST="$HOME/review-analysis"                     # working copy inside Ubuntu
TOOLS="$DEST/.tools"
KAFKA_VER=3.9.2
KAFKA="$TOOLS/kafka_2.13-$KAFKA_VER"
LOGS="$SRC/logs"                                 # on the Mac, so they are easy to read
export PYTHONUNBUFFERED=1   # so log lines reach the log files right away
export PG_DSN="host=127.0.0.1 port=5432 dbname=reviews user=reviews password=reviews"

step() { echo; echo "==== $*"; }
mkdir -p "$LOGS"
exec > >(tee "$LOGS/orb_run.log") 2>&1
echo "orb_run started $(date)"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Run this inside the OrbStack Ubuntu machine (open it with: orb), not on macOS." >&2
  exit 1
fi

# ---------- 1. system packages ----------
step "1/7 System packages (Java 17, PostgreSQL, Python venv)"
need=()
command -v java >/dev/null || need+=(openjdk-17-jdk-headless)
command -v psql >/dev/null || need+=(postgresql)
python3 -c "import venv, ensurepip" 2>/dev/null || need+=(python3-venv)
command -v rsync >/dev/null || need+=(rsync)
command -v curl >/dev/null || need+=(curl)
if ((${#need[@]})); then
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${need[@]}"
fi
java -version 2>&1 | head -1

# ---------- 2. project copy ----------
step "2/7 Copy project to $DEST"
mkdir -p "$DEST"
rsync -a --delete \
  --exclude '.venv*' --exclude '.tools' --exclude '.cache' --exclude '.kafka-data' \
  --exclude 'logs' --exclude 'results' --exclude '__pycache__' \
  "$SRC/" "$DEST/"
cd "$DEST"

# ---------- 3. python packages ----------
step "3/7 Python packages"
if [[ ! -x .venv/bin/python ]]; then python3 -m venv .venv; fi
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt
.venv/bin/python -c "import pyspark; print('pyspark', pyspark.__version__)"

# ---------- 4. PostgreSQL ----------
step "4/7 PostgreSQL"
sudo systemctl start postgresql 2>/dev/null || sudo service postgresql start
for i in $(seq 1 20); do sudo -u postgres psql -qtAc "select 1" >/dev/null 2>&1 && break; sleep 1; done
sudo -u postgres psql -qtAc "select 1 from pg_roles where rolname='reviews'" | grep -q 1 \
  || sudo -u postgres psql -qc "create role reviews login password 'reviews'"
sudo -u postgres psql -qtAc "select 1 from pg_database where datname='reviews'" | grep -q 1 \
  || sudo -u postgres psql -qc "create database reviews owner reviews"
PGPASSWORD=reviews PGOPTIONS="-c client_min_messages=warning" psql -h 127.0.0.1 -U reviews -d reviews -q -f db/init.sql
echo "predictions table ready"

# ---------- 5. Kafka ----------
step "5/7 Kafka $KAFKA_VER (KRaft)"
mkdir -p "$TOOLS"
if [[ ! -d "$KAFKA" ]]; then
  tgz="$TOOLS/kafka.tgz"
  # dlcdn is Apache's fast CDN; archive.apache.org keeps every release but is heavily throttled.
  echo "downloading Kafka (about 117 MB)..."
  # The progress bar goes to the terminal only, not into the log file.
  if { : >/dev/tty; } 2>/dev/null; then bar=/dev/tty; else bar=/dev/null; fi
  curl -fL --progress-bar --retry 3 --connect-timeout 15 -o "$tgz" \
      "https://dlcdn.apache.org/kafka/$KAFKA_VER/kafka_2.13-$KAFKA_VER.tgz" 2>"$bar" \
    || curl -fL --progress-bar --retry 3 --connect-timeout 15 -o "$tgz" \
      "https://archive.apache.org/dist/kafka/$KAFKA_VER/kafka_2.13-$KAFKA_VER.tgz" 2>"$bar"
  tar -xzf "$tgz" -C "$TOOLS" && rm "$tgz"
fi
CFG="$TOOLS/server.properties"
# Advertise 127.0.0.1 (as docker-compose.yml does): "localhost" may resolve to IPv6 ::1.
sed -e "s#^log.dirs=.*#log.dirs=$DEST/.kafka-data#" \
    -e "s#^advertised.listeners=.*#advertised.listeners=PLAINTEXT://127.0.0.1:9092,CONTROLLER://127.0.0.1:9093#" \
    "$KAFKA/config/kraft/server.properties" > "$CFG"
if [[ ! -f "$DEST/.kafka-data/meta.properties" ]]; then
  "$KAFKA/bin/kafka-storage.sh" format -t "$("$KAFKA/bin/kafka-storage.sh" random-uuid)" -c "$CFG" >/dev/null
fi
if ! "$KAFKA/bin/kafka-topics.sh" --bootstrap-server 127.0.0.1:9092 --list >/dev/null 2>&1; then
  KAFKA_HEAP_OPTS="-Xmx512M -Xms256M" "$KAFKA/bin/kafka-server-start.sh" -daemon "$CFG"
  for i in $(seq 1 30); do
    "$KAFKA/bin/kafka-topics.sh" --bootstrap-server 127.0.0.1:9092 --list >/dev/null 2>&1 && break
    sleep 2
  done
fi
"$KAFKA/bin/kafka-topics.sh" --bootstrap-server 127.0.0.1:9092 --create --if-not-exists \
  --topic sentiment-topic --partitions 1 --replication-factor 1
echo "topic ready"

# ---------- 6. dashboard, consumer ----------
step "6/7 Dashboard and Spark consumer"
pkill -f "streamlit run src/dashboard.py" 2>/dev/null || true
pkill -f "src/consumer.py" 2>/dev/null || true
sleep 1
nohup .venv/bin/streamlit run src/dashboard.py --server.headless true --server.port 8501 \
  > "$LOGS/dashboard.log" 2>&1 &
nohup .venv/bin/python src/consumer.py > "$LOGS/consumer.log" 2>&1 &
echo "waiting for the consumer (the first run downloads the Spark-Kafka connector)..."
for _ in $(seq 1 150); do
  grep -q "Listening on Kafka topic" "$LOGS/consumer.log" && break
  if ! pgrep -f "src/consumer.py" >/dev/null; then
    echo "ERROR: the consumer exited. Last lines of logs/consumer.log:"; tail -20 "$LOGS/consumer.log"; exit 1
  fi
  sleep 2
done
if grep "Listening on Kafka topic" "$LOGS/consumer.log"; then
  sleep 3
else
  echo "Consumer is still starting; waiting 20 s more before streaming."
  sleep 20
fi

# ---------- 7. stream and score ----------
step "7/7 Streaming the test set"
START=$(date -u +"%Y-%m-%d %H:%M:%S+00")
.venv/bin/python src/producer.py --delay "${DELAY:-0.05}" > "$LOGS/producer.log" 2>&1
expected=$(($(.venv/bin/python -c "import csv;print(sum(1 for _ in csv.DictReader(open('data/test.csv'))))")))
echo "sent $expected messages; open http://localhost:8501 to watch"
command -v mac >/dev/null && mac open http://localhost:8501 || true

for _ in $(seq 1 300); do
  n=$(PGPASSWORD=reviews psql -h 127.0.0.1 -U reviews -d reviews -tAc \
      "select count(*) from predictions where created_at >= '$START'")
  printf "\r  processed %s / %s" "$n" "$expected"
  [[ "$n" -ge "$expected" ]] && break
  sleep 2
done
echo

mkdir -p "$SRC/results"
cp results/predictions.csv "$SRC/results/predictions.csv"
.venv/bin/python src/evaluate.py | tee "$LOGS/evaluate.txt"

echo
echo "Done. Dashboard: http://localhost:8501 (consumer and dashboard keep running)."
echo "Stop everything with: orb bash scripts/orb_stop.sh"
