from pylsl import StreamInlet


def empty_out(inlet: StreamInlet):
    while True:
        stale_sample, _ = inlet.pull_sample(timeout=0.0)
        if stale_sample is None:
            break
    return


def term_color(text, c):
    return f"\033[{c}m{text}\033[0m"


def stream_names(inlet_name: str) -> dict[str, str]:
    return {
        "input": inlet_name,
        "proposal": f"{inlet_name}_proposal",
        "plotter": f"{inlet_name}_plotter",
        "posterior": f"{inlet_name}_posterior",
    }
