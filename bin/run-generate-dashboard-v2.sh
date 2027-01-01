#!/usr/bin/bash
docker compose run --rm --no-deps --entrypoint /bin/bash iqn-cvar \
  -c "mvn clean package -DskipTests && ./bin/generate-dashboard-v2.sh"

