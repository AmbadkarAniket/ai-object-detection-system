"""Linux production settings. One worker prevents duplicated model RAM use."""
import os

bind = f"0.0.0.0:{os.getenv('PORT', '10000')}"
workers = 1
threads = 1
worker_class = 'sync'
timeout = 180
graceful_timeout = 30
accesslog = '-'
errorlog = '-'
capture_output = True
