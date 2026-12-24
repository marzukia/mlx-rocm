# R426 raw regime

Bank copies are scrubbed. build/ preserves the fresh build log, session environment, and symbol scan. board/r426-board-output/ preserves the complete board output, including raw face JSONs and logs. RAW-FILE-LIST.json and scrub-manifest.json record raw MD5 values and every replacement. The tracked bank is durable; /var/tmp is not relied on after reboot.
