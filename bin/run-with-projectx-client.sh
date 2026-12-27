#!/bin/bash

# Define the path to your local dependency project directory
PATH_TO_CLIENT_PROJECT="../projectx-simple-client"

# 1. Parse the .env file from the dependency project into temporary JVM flags
JVM_FLAGS=""
ENV_FILE="${PATH_TO_CLIENT_PROJECT}/.env"

if [ -f "$ENV_FILE" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
        # Ignore comments and empty lines
        if [[ ! "$line" =~ ^# ]] && [[ -n "$line" ]]; then
            # Convert key=value to -Dkey=value
            JVM_FLAGS="$JVM_FLAGS -D$line"
        fi
    done < "$ENV_FILE"
else
    echo "Warning: .env file not found at $ENV_FILE"
fi

# 2. Extract the raw token from the dependency project and assign a JVM key
TOKEN_FILE="${PATH_TO_CLIENT_PROJECT}/.token"
if [ -f "$TOKEN_FILE" ]; then
    TOKEN_VAL=$(cat "$TOKEN_FILE" | tr -d '\r\n ')
    JVM_FLAGS="$JVM_FLAGS -Dsession.token=$TOKEN_VAL"
else
    echo "Warning: .token file not found at $TOKEN_FILE"
fi

# 3. Execute your plain Java Fat JAR with the generated flags
echo "Launching DDQN Agent with client configurations..."
exec java $JVM_FLAGS -jar ./target/ddqn-agent-0.0.1-SNAPSHOT-jar-with-dependencies.jar

