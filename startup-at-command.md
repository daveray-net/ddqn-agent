Your docker compose up job was scheduled via at for Sunday at 17:45 EST using the exact command:
bash
```
cd /home/rainbow && /usr/bin/docker compose up -d
```
Use code with caution.

That timing lines up directly with your weekend keepalive schedule, which pauses right before the Sunday 18:00 EST Globex open (0-17 * * 0 for ping and 0-16 * * 0 for curl).


### Breakdown of How You Set It Up


* Command passed to at: ```echo "cd /home/rainbow && /usr/bin/docker compose up -d" | at 17:45 ``` (or entered interactively via at 17:45).

* System timezone: Set to ```America/New_York (EST)``` on rainbow so that 17:45 triggered 15 minutes ahead of the 18:00 EST open.

* Service persistence: You enabled ```atd``` and ```set loginctl enable-linger daveray (Linger=yes)``` so the user session and background containers would stay alive after you logged out.


### How to Re-Schedule It for Tomorrow (Sunday)


If you want to queue that exact same launch again for tomorrow's 17:45 EST pre-market window:

bash
```
echo "cd /home/rainbow && /usr/bin/docker compose up -d" | at 17:45 tomorrow
```
Use code with caution.

You can verify it is queued with ```atq``` and inspect the full job wrapper with ```at -c <job_number>```.
If you want to turn this one-off at job into a recurring weekly cron entry every Sunday at 17:45 or add file logging to capture startup output, let me know and I can provide the exact line.

---


Here is a clean, self-contained helper script you can save on your server to launch your containers and log the output with timestamps.

1. Create the Helper Script

Save this as /home/rainbow/start-rainbow.sh (or in your ~/bin directory):

bash
```
#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/rainbow"
LOG_FILE="${PROJECT_DIR}/compose-startup.log"

echo "=== Starting Docker Compose at $(date '+%Y-%m-%d %H:%M:%S %Z') ===" >> "${LOG_FILE}"

cd "${PROJECT_DIR}"
/usr/bin/docker compose up -d >> "${LOG_FILE}" 2>&1

echo "=== Startup complete ===" >> "${LOG_FILE}"
```
Use code with caution.

2. Make It Executable

Run ```chmod +x``` so ```at```, ```cron```, or your shell can execute it directly:

bash
```
chmod +x /home/rainbow/start-rainbow.sh
```
Use code with caution.

3. How to Use It


    * Schedule a one-time Sunday pre-market run via at:bash

```echo "/home/rainbow/start-rainbow.sh" | at 17:45 tomorrow```

Use code with caution.


* Or run it manually anytime:bash
```/home/rainbow/start-rainbow.sh```

Use code with caution.


* Check the startup log afterward:bash
```tail -n 20 /home/rainbow/compose-startup.log```

Use code with caution.

If you would like to add a log rotation step (using the ${DATE} copy pattern from earlier) or a shutdown script for Friday's market close, let me know and I can add that to the script.

---

---





























