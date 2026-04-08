from dolphin.processor import Processor
from dolphin.analysis import Output
from dolphin.ai import Vision
from dolphin.ai import Modeler

import matplotlib.pyplot as plt
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import traceback
import os

io_directory_path = "/media/plato/nihal/github/HST_Gap/dolphin/"
band = "F814W"
log_dir = os.path.join(io_directory_path, "logs")
os.makedirs(log_dir, exist_ok=True)

lens_names = [
"SDSSJ1458-0202",
"J2015+0707",
"DECALSJ0446-3102",
"J2146-0047",
"J0028+0631",
"J2132+2603",
"J1307+0642",
"J0643+2725",
"J0628-7448",
"VDESJ0404-3625",
"J0904+3343",
]


def process_lens(lens_name):
    log_path = os.path.join(log_dir, f"{lens_name}.log")
    with open(log_path, "w") as log_file:
        def log(msg):
            print(msg)
            log_file.write(msg + "\n")
            log_file.flush()

        try:
            log(f"[START] {lens_name}")
            processor = Processor(io_directory_path)
            processor.swim(
                lens_name=lens_name,
                model_id="CASSA_MCMC_10_Iterations_1",
                log=log_file,   # pass the file handle if swim() accepts one,
            )                   # otherwise swap to log=True and capture stdout
            log(f"[DONE] {lens_name}")
            return lens_name, None
        except Exception:
            tb = traceback.format_exc()
            log(f"[FAILED] {lens_name}\n{tb}")
            return lens_name, tb


if __name__ == "__main__":
    n_workers = len(lens_names)   # 1 thread per lens
    print(f"Launching {n_workers} threads, logs → {log_dir}\n")

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(process_lens, name): name for name in lens_names}
        for future in as_completed(futures):
            lens_name, err = future.result()
            status = "✅" if err is None else "❌"
            print(f"{status} {lens_name}")

    # Summary
    print(f"\n{'='*60}")
    print("All done. Check logs/ for per-lens output.")