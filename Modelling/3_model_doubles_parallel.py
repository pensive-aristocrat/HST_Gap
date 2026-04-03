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
"J0544+4350",
"J0140+4107",
"J2341-1557",
"PSJ0557-2959",
"J2308+3201",
"J0339-6121",
"A2213-2652",
"J0440-0905",
"J154736+824512",
"J0526-3933",
"J0246-1845",
"J1623+7533",
"J1640+1045",
"J0833+0331",
"J0635+6452",
"J1949+7732",
"ULASJ0820+0812",
"J1008+0929",
"J2305+3714",
"SDSSJ1458-0202",
"J212132-082609",
"J0203+1612",
"J1041+1710",
"WISE2304-2214",
"J2015+0707",
"J0921+3020",
"J0259-2338",
"DECALSJ0446-3102",
"PSJ2122-1621",
"SDSSJ1650+4251",
"J0329-0208",
"J0247+7706",
"J2146-0047",
"J0028+0631",
"J0937+5835",
"J2147-1340",
"J2132+2603",
"J1307+0642",
"J0643+2725",
"SDSSJ0946+1835",
"J0740+0635",
"J0628-7448",
"WGD2021-4115",
"J0907+6224",
"J1233-0227",
"UNIONSJ0943+3532",
"VDESJ0404-3625",
"J0734+1915",
"WISE2329-1258",
"J0013+5119",
"J0123-0455",
"J0150-4041",
"J0504-2446",
"J1432+5104",
"DECALSJ0422-1427",
"SDSSJ1131+1915",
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