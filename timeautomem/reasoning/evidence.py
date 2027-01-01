from .policy import get_policy_instruction


def task_for_query(dataset, intent):
    if dataset.startswith(("Weather_", "Finance_", "Healthcare_")):
        return "PREDICTION"
    kind = getattr(intent, "query_type", "")
    if kind == "prediction":
        return "PREDICTION"
    if kind == "understanding":
        return "UNDERSTANDING"
    return "REASONING"


def build_prompt(pool, intent, recent, cutoff, dataset, k):
    items = pool.retrieve(intent, k)
    task = task_for_query(dataset, intent)
    question = intent.original_query
    policy = get_policy_instruction(task, dataset, intent)
    windows = recent if isinstance(recent, dict) else {None: recent}
    timeline = []
    for variable, column in windows.items():
        label = f" | Variable: {variable}" if variable is not None else ""
        intervals = [
            (
                item.time_start,
                item.time_end,
                f"M_{i}: {item.series} | Position: [{item.time_start}, {item.time_end}]{label}"
                f" | Pattern: {item.pattern_type} | Caption: {item.caption}",
            )
            for i, item in enumerate(items)
            if item.variable == variable
        ]
        if column is not None:
            first = cutoff + 1 - len(column)
            intervals.append(
                (first, cutoff, f"[Current Observation] [{first}, {cutoff}]{label}\nContent: {column}")
            )
        cursor = 0
        for start, end, text in sorted(intervals, key=lambda entry: entry[0]):
            if start > cursor:
                timeline.append(
                    (
                        cursor,
                        True,
                        f"[{cursor}, {start - 1}]{label} - no supplied evidence for {start - cursor} points",
                    )
                )
            timeline.append((start, False, text))
            cursor = max(cursor, end + 1)
    lines = [policy, "[Temporal Evidence Chain]"]
    gap = 0
    for _, missing, text in sorted(timeline, key=lambda entry: entry[0]):
        if missing:
            text = f"[Gap_{gap}] {text}"
            gap += 1
        lines.append(text)
    lines.append(f"[Question]\n{question}")
    return "\n".join(lines), items
