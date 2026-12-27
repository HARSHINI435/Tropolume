import os

bind = "0.0.0.0:" + os.environ.get("PORT", "5000")
workers = 1  # one worker keeps memory under 512 MB
timeout = 120
