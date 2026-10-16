FILE:   web/ (folder)
AUTHOR: Aridhya

web/index.html     the replay website (one page, no build step)
web/runs.json      recorded runs of the simulator (made by export_runs.py)
web/export_runs.py records the runs        (docs: export_runs.txt)
web/serve.py       local server            (docs: serve.txt)

Start:    python -m web.serve
Refresh:  python -m web.export_runs        (only if the simulator or the settings change)
