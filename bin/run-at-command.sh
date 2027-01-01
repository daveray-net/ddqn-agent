#!/usr/bin/env bash
#echo "cd /home/rainbow && /usr/bin/docker compose up -d" | at now + 2 minutes
#atq
echo "cd \"$PWD\" && /usr/bin/docker compose up -d --force-recreate" | at now + 2 minutes
atq

