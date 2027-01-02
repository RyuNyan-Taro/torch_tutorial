import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import torch

    return (torch,)


@app.cell
def _(torch):
    assert torch.mps.is_available()


@app.cell
def _():
    import contextlib
    from torch.mps import Stream

    return Stream, contextlib


@app.cell
def _(Stream, torch):
    s = Stream()

    torch.manual_seed(42)
    t1_cpu_pinned = torch.randn(1024*2 * 5, pin_memory=True)
    t2_cpu_paged = torch.randn(1024*2 * 5, pin_memory=False)
    t3_mps = torch.randn(1024*2 * 5, device='mps')
    return s, t1_cpu_pinned, t2_cpu_paged, t3_mps


@app.cell
def _(torch):
    device = torch.device('mps')
    return (device,)


@app.cell
def _(contextlib, device, s, t1_cpu_pinned, t2_cpu_paged, t3_mps, torch):
    def inner(pinned: bool, streamed: bool):
        with torch.mps.stream(s) if streamed else contextlib.nullcontext():
            if pinned:
                t1_mps = t1_cpu_pinned.to(device, non_blocking=True)
            else:
                t2_mps = t2_cpu_paged.to(device, non_blocking=True)
            t_star_mps_h2d_event = s.record_event()

        t3_mps_mul = t3_mps * t3_mps * t3_mps
        t3_mps_h2d_event = torch.mps.current_stream().record_event()
        t_star_mps_h2d_event.synchronize()
        t3_mps_h2d_event.synchronize()


    def benchmark_with_profiler(
        pinned, 
        streamed,
    ) -> None:
        torch._C._profiler._set_mps_sync_enabled_val(True)


@app.cell
def _(torch):
    torch._C._profiler._set_mps_sync_enabled_val(True)


@app.cell
def _(torch):
    import gc
    from torch.utils.benchmark import Timer
    import matplotlib.pyplot as plt


    def timer(cmd):
        median = (
            Timer(cmd, globals=globals())
            .adaptive_autorange(min_run_time=1.0, max_run_time=20.0)
            .median
            * 1000
        )
        print(f"{cmd}: {median: 4.4f} ms")
        return median


    # A tensor in pageable memory
    pageable_tensor = torch.randn(1_000_000)

    # A tensor in page-locked (pinned) memory
    pinned_tensor = torch.randn(1_000_000, pin_memory=True)

    # Runtimes:
    pageable_to_device = timer("pageable_tensor.to('mps')")
    pinned_to_device = timer("pinned_tensor.to('mps')")
    pin_mem = timer("pageable_tensor.pin_memory()")
    pin_mem_to_device = timer("pageable_tensor.pin_memory().to('mps')")

    # Ratios:
    r1 = pinned_to_device / pageable_to_device
    r2 = pin_mem_to_device / pageable_to_device

    # Create a figure with the results
    fig, ax = plt.subplots()

    xlabels = [0, 1, 2]
    bar_labels = [
        "pageable_tensor.to(device) (1x)",
        f"pinned_tensor.to(device) ({r1:4.2f}x)",
        f"pageable_tensor.pin_memory().to(device) ({r2:4.2f}x)"
        f"\npin_memory()={100*pin_mem/pin_mem_to_device:.2f}% of runtime.",
    ]
    values = [pageable_to_device, pinned_to_device, pin_mem_to_device]
    colors = ["tab:blue", "tab:red", "tab:orange"]
    ax.bar(xlabels, values, label=bar_labels, color=colors)

    ax.set_ylabel("Runtime (ms)")
    ax.set_title("Device casting runtime (pin-memory)")
    ax.set_xticks([])
    ax.legend()

    plt.show()

    # Clear tensors
    del pageable_tensor, pinned_tensor
    _ = gc.collect()
    return ax, gc, plt, timer


@app.cell
def _(plt, timer, torch):
    # A simple loop that copies all tensors to mps
    def copy_to_device(*tensors):
        result = []
        for tensor in tensors:
            result.append(tensor.to("mps"))
        return result


    # A loop that copies all tensors to mps asynchronously
    def copy_to_device_nonblocking(*tensors):
        result = []
        for tensor in tensors:
            result.append(tensor.to("mps", non_blocking=True))
        # We need to synchronize
        torch.mps.synchronize()
        return result


    # Create a list of tensors
    tensors = [torch.randn(1000) for _ in range(1000)]
    to_device = timer("copy_to_device(*tensors)")
    to_device_nonblocking = timer("copy_to_device_nonblocking(*tensors)")

    # Ratio
    _r1 = to_device_nonblocking / to_device

    # Plot the results
    _fig, _ax = plt.subplots()

    _xlabels = [0, 1]
    _bar_labels = [f"to(device) (1x)", f"to(device, non_blocking=True) ({_r1:4.2f}x)"]
    _colors = ["tab:blue", "tab:red"]
    _values = [to_device, to_device_nonblocking]

    _ax.bar(_xlabels, _values, label=_bar_labels, color=_colors)

    _ax.set_ylabel("Runtime (ms)")
    _ax.set_title("Device casting runtime (non-blocking)")
    _ax.set_xticks([])
    _ax.legend()

    plt.show()
    return (tensors,)


@app.cell
def _():
    from torch.profiler import profile, ProfilerActivity


    def profile_mem(cmd):
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            exec(cmd)
        print(cmd)
        print(prof.key_averages().table(row_limit=10))

    return (profile_mem,)


@app.cell
def _(profile_mem):
    print("Call to `to(device)`", profile_mem("copy_to_device(*tensors)"))


@app.cell
def _(profile_mem):
    print(
        "Call to `to(device, non_blocking=True)`",
        profile_mem("copy_to_device_nonblocking(*tensors)"),
    )


@app.cell
def _(torch):
    def pin_copy_to_device(*tensors):
        result = []
        for tensor in tensors:
            result.append(tensor.pin_memory().to("mps"))
        return result


    def pin_copy_to_device_nonblocking(*tensors):
        result = []
        for tensor in tensors:
            result.append(tensor.pin_memory().to("mps", non_blocking=True))
        # We need to synchronize
        torch.mps.synchronize()
        return result


@app.cell
def _(ax, gc, plt, tensors, timer, torch):
    test_tensors = [torch.randn(1_000_000) for _ in range(1000)]
    page_copy = timer("copy_to_device(*test_tensors)")
    page_copy_nb = timer("copy_to_device_nonblocking(*test_tensors)")

    tensors_pinned = [torch.randn(1_000_000, pin_memory=True) for _ in range(1000)]
    pinned_copy = timer("copy_to_device(*tensors_pinned)")
    pinned_copy_nb = timer("copy_to_device_nonblocking(*tensors_pinned)")

    pin_and_copy = timer("pin_copy_to_device(*test_tensors)")
    pin_and_copy_nb = timer("pin_copy_to_device_nonblocking(*test_tensors)")

    # Plot
    strategies = ("pageable copy", "pinned copy", "pin and copy")
    blocking = {
        "blocking": [page_copy, pinned_copy, pin_and_copy],
        "non-blocking": [page_copy_nb, pinned_copy_nb, pin_and_copy_nb],
    }

    x = torch.arange(3)
    width = 0.25
    multiplier = 0


    _fig, _ax = plt.subplots(layout="constrained")

    for attribute, runtimes in blocking.items():
        offset = width * multiplier
        rects = _ax.bar(x + offset, runtimes, width, label=attribute)
        ax.bar_label(rects, padding=3, fmt="%.2f")
        multiplier += 1

    # Add some text for labels, title and custom x-axis tick labels, etc.
    _ax.set_ylabel("Runtime (ms)")
    _ax.set_title("Runtime (pin-mem and non-blocking)")
    _ax.set_xticks([0, 1, 2])
    _ax.set_xticklabels(strategies)
    plt.setp(_ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    _ax.legend(loc="upper left", ncols=3)

    plt.show()

    del tensors, tensors_pinned
    _ = gc.collect()


@app.cell
def _(plt, timer, torch):
    from tensordict import TensorDict
    # import torch
    # from torch.utils.benchmark import Timer
    # import matplotlib.pyplot as plt

    # Create the dataset
    td = TensorDict({str(i): torch.randn(1_000_000) for i in range(1000)})

    # Runtimes
    copy_blocking = timer("td.to('mps', non_blocking=False)")
    copy_non_blocking = timer("td.to('mps')")
    copy_pin_nb = timer("td.to('mps', non_blocking_pin=True, num_threads=0)")
    copy_pin_multithread_nb = timer("td.to('mps', non_blocking_pin=True, num_threads=4)")

    # Rations
    _r1 = copy_non_blocking / copy_blocking
    _r2 = copy_pin_nb / copy_blocking
    _r3 = copy_pin_multithread_nb / copy_blocking

    # Figure
    _fig, _ax = plt.subplots()

    _xlabels = [0, 1, 2, 3]
    _bar_labels = [
        "Blocking copy (1x)",
        f"Non-blocking copy ({_r1:4.2f}x)",
        f"Blocking pin, non-blocking copy ({_r2:4.2f}x)",
        f"Non-blocking pin, non-blocking copy ({_r3:4.2f}x)",
    ]
    _values = [copy_blocking, copy_non_blocking, copy_pin_nb, copy_pin_multithread_nb]
    _colors = ["tab:blue", "tab:red", "tab:orange", "tab:green"]

    _ax.bar(_xlabels, _values, label=_bar_labels, color=_colors)

    _ax.set_ylabel("Runtime (ms)")
    _ax.set_title("Device casting runtime")
    _ax.set_xticks([])
    _ax.legend()

    plt.show()


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
