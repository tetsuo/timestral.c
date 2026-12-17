"""Warm CPU latency comparison. Both paths use FP32 and default clampsym.

Only inference is timed; parsing/model loading are excluded. Native scratch is
allocated per forecast call and is included. PyTorch uses one worker thread.
BLAS may use its own system-managed threads; set its environment before launch.
"""
import argparse
import json
import platform
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from timestral import TimestralForecaster

from binding import Native


def measure(call, repetitions):
    call()

    samples = []
    for _ in range(repetitions):
        start = time.perf_counter()
        call()
        samples.append((time.perf_counter()-start)*1000)

    return dict(median_ms=statistics.median(samples),samples_ms=samples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library',required=True,type=Path)
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--repetitions',type=int,default=5)
    p.add_argument('--output',type=Path)

    args = p.parse_args()
    if args.repetitions<1:
        p.error('repetitions must be positive')

    torch.set_num_threads(1)
    native = Native(args.library,args.model)
    reference = TimestralForecaster.from_pretrained(args.model,device='cpu')

    results = []

    try:
        for length,horizon in [(256,24),(2048,96),(32768,24),(256,1057)]:
            t = np.arange(length)
            values = (10+.002*t+np.sin(t/12)).astype(np.float32)

            a = measure(lambda:native.forecast(values,horizon),args.repetitions)
            b = measure(lambda:reference.forecast(values,horizon),args.repetitions)

            row = dict(context=length,horizon=horizon,native=a,pytorch=b)
            results.append(row)
            print(json.dumps(row),flush=True)
    finally:
        native.close()

    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(dict(platform=platform.platform(),
            processor=platform.processor(),torch_threads=1,library=str(args.library),
            results=results),indent=2)+'\n')


if __name__=='__main__':
    main()
