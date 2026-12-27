#!/usr/bin/bash
export JDK_JAVA_OPTIONS="-Djava.util.logging.FileHandler.pattern=$(pwd)/logs/myapp-$(date +%Y-%m-%d)-%g.log \
-Djava.util.logging.config.file=target/classes/logging.properties \
-Duser.timezone=America/New_York"

