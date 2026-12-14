"""Instance-local cooldown telemetry for the 20261208 frozen F1 replay model."""

from inspect import unwrap
from types import FunctionType, MethodType, SimpleNamespace


def install(model, log):
    """Install after configuring F1. Call the returned reset on stream restart."""
    original = unwrap(type(model).events)
    namespace = original.__globals__.copy()
    decoder = namespace["decode"]
    processed = float("-inf")

    def reset():
        nonlocal processed
        processed = float("-inf")

    def decisions(trace, steps, entry, config, classes):
        nonlocal processed
        out = decoder.decisions(trace, steps, entry, config, classes)
        if not len(entry["t"]):
            return out
        end = round(float(entry["t"][-1]), 3)
        if end < processed:
            reset()
        if end > processed:
            _report(trace, steps, config, classes, out, processed, log)
            processed = end
        return out

    # ReplayModel.events calls module globals. Give just this instance its own
    # decoder binding and preserve the frozen torch inference_mode decorator.
    namespace["decode"] = SimpleNamespace(raw_sources=decoder.raw_sources, decisions=decisions)
    events = FunctionType(original.__code__, namespace)
    model.events = MethodType(namespace["torch"].inference_mode()(events), model)
    return reset


def _report(trace, steps, config, classes, out, processed, log):
    # F1 has rescue disabled. Rebuild the clocks from actual accepted events,
    # including old frames in the rolling window. Release vetoes never arm them.
    main, _ = steps
    accepted = {(event["t"], event["cls"]) for event in out}
    last = last_cls = None
    same = {}
    seen = set()
    for i, _, label in zip(*main):
        if (i, label) in seen:  # primary and earlier hold detector can coincide
            continue
        seen.add((i, label))
        cls = classes[label]
        t = trace.t[i]
        stamp = round(float(t), 3)
        if (stamp, cls) in accepted:
            last, last_cls = t, cls
            same[cls] = t
            continue
        if stamp <= processed or last is None:
            continue
        previous = same.get(cls)
        cross = t - last < config["cross"]
        repeat = previous is not None and t - previous < config["same"]
        if cross or repeat:
            log("decoder_cooldown", cls=cls, t=stamp, prob=float(trace.prob[i]),
                reason="both" if cross and repeat else "cross" if cross else "same",
                last_cls=last_cls, last_t=round(float(last), 3),
                same_t=None if previous is None else round(float(previous), 3),
                elapsed_ms=round(float(t - last) * 1000),
                same_elapsed_ms=None if previous is None else round(float(t - previous) * 1000),
                cross_s=config["cross"], same_s=config["same"])
