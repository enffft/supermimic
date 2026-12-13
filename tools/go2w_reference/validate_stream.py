"""Exercise MJLab's cached TorchArray write followed by a zero-copy Warp read."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp

from training_acceleration import ordered_physics


@wp.kernel
def read_after_write(source: wp.array(dtype=wp.float32), target: wp.array(dtype=wp.float32)):
    index = wp.tid()
    target[index] = source[index] + 1.0


def validate(mode, trace):
    from mjlab.sim.sim_data import TorchArray

    wp.init()
    torch.cuda.init()
    if mode == "legacy":
        scope = wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream()), sync_exit=True)
    else:
        scope = ordered_physics(mode, "cuda:0")
    with scope:
        n = 65536
        source = wp.zeros(n, device="cuda:0", dtype=wp.float32)
        target = wp.zeros_like(source)
        writer, reader = TorchArray(source), TorchArray(target)
        wp.launch(read_after_write, n, [source, target], device="cuda:0")
        torch.cuda.synchronize()
        samples = []
        activity = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activity) as profile:
            for i in range(64):
                torch.cuda._sleep(100_000)
                writer[:] = i * 10
                wp.launch(read_after_write, n, [source, target], device="cuda:0")
                samples.append(reader.clone())
            torch.cuda.synchronize()
        profile.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
        return {
            "execution": mode,
            "warp_stream": wp.get_stream("cuda:0").cuda_stream,
            "torch_stream": torch.cuda.current_stream().cuda_stream,
            "cached_writer_stream": writer._torch_stream.cuda_stream,
            "shared_pointer": writer.data_ptr() == source.ptr,
            "wrong_elements": [int((sample != i * 10 + 1).sum()) for i, sample in enumerate(samples)],
            "kernel_streams": sorted({(event["name"][:96], event["args"]["stream"])
                                      for event in events if event.get("cat") == "kernel"}),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution", choices=("reference", "queued", "legacy"), default="queued",
                        help="Legacy reproduces the historical stream mismatch in this synthetic probe")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.trace.exists() or args.output.resolve() == args.trace.resolve():
        parser.error("Use new, distinct output and trace paths")
    report = validate(args.execution, args.trace)
    with args.output.open("x") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    if not report["shared_pointer"] or any(report["wrong_elements"]):
        raise SystemExit("Warp read did not observe the preceding TorchArray write")


if __name__ == "__main__":
    main()
