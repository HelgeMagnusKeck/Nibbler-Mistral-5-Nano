# expert_rank.py - lever 58 (cold experts in pinned mapped host memory): the usage record of nano_expert_use read
# three ways.
#   python -I tools\nano\expert_rank.py prompts <Nibbler-App folder> <out file>
#       the record's prompt file (nano_expert_use --prompts): the App's writing and prose tests (their texts as
#       tools/appbench.py sends them), more code requests, and requests in other languages (tests/nano/
#       hot_prompts_build.txt's), one group each
#   python -I tools\nano\expert_rank.py report <record> [--hot 0.3,0.4,0.5,0.6,0.7]
#       how the choices spread: rows per group, experts never chosen, the share of written rows' choices the most used
#       fraction of experts carries (ranked on all groups, and on all groups but the one scored: does a ranking made on
#       other text hold?), the same for prompt rows
#   python -I tools\nano\expert_rank.py rank <record> <out .inc>
#       the ranking file the engine loads by (src/nano/expert_rank.inc): the 28 x 512 routed experts of the trunk,
#       coldest first, by their share of written rows' choices over all groups (each group weighted alike), ties by
#       prompt rows' share, then by index
import argparse, os, re, struct, sys

sys.stdout.reconfigure(encoding="utf-8")


def read_record(path):
    data = open(path, "rb").read()
    magic, G, L, E = struct.unpack_from("<4i", data, 0)
    if magic != 0x3155454E:
        sys.exit("%s: not a nano_expert_use record" % path)
    off, groups = 16, []
    for _ in range(G):
        name = data[off:off + 32].split(b"\0")[0].decode("utf-8", "replace")
        prompts, prows, wrows = struct.unpack_from("<3i", data, off + 32)
        groups.append({"name": name, "prompts": prompts, "prompt_rows": prows, "written_rows": wrows})
        off += 44
    n = G * 2 * L * E
    counts = struct.unpack_from("<%dI" % n, data, off)
    # c[g][kind][l*E + e]
    c = [[list(counts[(g * 2 + k) * L * E:(g * 2 + k + 1) * L * E]) for k in range(2)] for g in range(G)]
    return groups, L, E, c


def shares(c, gsel, kind, LE):
    """Each selected group's choices as shares of its own total, averaged: groups weigh alike whatever their rows."""
    out = [0.0] * LE
    used = 0
    for g in gsel:
        tot = sum(c[g][kind])
        if tot == 0:
            continue
        used += 1
        for i, v in enumerate(c[g][kind]):
            out[i] += v / tot
    return [v / used for v in out] if used else out


def order_hot(score, tie):
    """Indices hottest first."""
    return sorted(range(len(score)), key=lambda i: (-score[i], -tie[i], i))


def covered(order, counts, frac):
    k = int(round(frac * len(order)))
    tot = sum(counts)
    return sum(counts[i] for i in order[:k]) / tot if tot else 0.0


def cmd_report(a):
    groups, L, E, c = read_record(a.record)
    G, LE = len(groups), L * E
    hot = [float(x) for x in a.hot.split(",")]
    print("record %s: %d groups, %d MoE layers x %d experts" % (a.record, G, L, E))
    for g, gr in enumerate(groups):
        print("  %-14s %3d prompts  %7d prompt rows  %6d written rows" % (gr["name"], gr["prompts"], gr["prompt_rows"], gr["written_rows"]))
    allg = list(range(G))
    for kind, kname in ((1, "written rows"), (0, "prompt rows")):
        tot = [sum(c[g][kind][i] for g in allg) for i in range(LE)]
        never = sum(1 for v in tot if v == 0)
        print("\n%s: %d choices; experts never chosen %d of %d (%.1f %%)" % (kname, sum(tot), never, LE, 100.0 * never / LE))
        per_layer = [sum(1 for e in range(E) if tot[l * E + e] == 0) for l in range(L)]
        print("  never chosen per layer: %s" % " ".join(str(x) for x in per_layer))
        sc = shares(c, allg, kind, LE)
        tie = shares(c, allg, 1 - kind, LE)
        o = order_hot(sc, tie)
        print("  share of choices the most used fraction of experts carries (ranked on all groups, each group's own share):")
        print("    %-14s %s" % ("group", " ".join("%6.0f%%" % (100 * f) for f in hot)))
        for g in allg:
            print("    %-14s %s" % (groups[g]["name"], " ".join("%6.1f%%" % (100 * covered(o, c[g][kind], f)) for f in hot)))
        print("    %-14s %s" % ("all (pooled)", " ".join("%6.1f%%" % (100 * covered(o, tot, f)) for f in hot)))
        print("  held out: ranked on the other groups, scored on the group:")
        for g in allg:
            rest = [x for x in allg if x != g]
            o2 = order_hot(shares(c, rest, kind, LE), shares(c, rest, 1 - kind, LE))
            print("    %-14s %s" % (groups[g]["name"], " ".join("%6.1f%%" % (100 * covered(o2, c[g][kind], f)) for f in hot)))
    # written rows scored by a ranking made on prompt rows and the other way round
    print("\ncross kinds (ranked on all groups):")
    ow = order_hot(shares(c, allg, 1, LE), shares(c, allg, 0, LE))
    op = order_hot(shares(c, allg, 0, LE), shares(c, allg, 1, LE))
    totw = [sum(c[g][1][i] for g in allg) for i in range(LE)]
    totp = [sum(c[g][0][i] for g in allg) for i in range(LE)]
    print("    %-30s %s" % ("written, by the written ranking", " ".join("%6.1f%%" % (100 * covered(ow, totw, f)) for f in hot)))
    print("    %-30s %s" % ("written, by the prompt ranking", " ".join("%6.1f%%" % (100 * covered(op, totw, f)) for f in hot)))
    print("    %-30s %s" % ("prompt, by the written ranking", " ".join("%6.1f%%" % (100 * covered(ow, totp, f)) for f in hot)))


def cmd_rank(a):
    groups, L, E, c = read_record(a.record)
    G, LE = len(groups), L * E
    allg = list(range(G))
    sw, sp = shares(c, allg, 1, LE), shares(c, allg, 0, LE)
    cold = list(reversed(order_hot(sw, sp)))
    rows_w = sum(g["written_rows"] for g in groups)
    rows_p = sum(g["prompt_rows"] for g in groups)
    head = ("generated by tools/nano/expert_rank.py rank from a nano_expert_use record (%d groups: %s; %d written rows, "
            "%d prompt rows): the trunk's %d routed experts as MoE layer x 512 + expert, coldest first (share of "
            "written rows' choices, each group alike; ties by prompt rows' share)"
            % (G, ", ".join(g["name"] for g in groups), rows_w, rows_p, LE))
    lines, line = [], ""
    for word in head.split():
        if len(line) + len(word) + 1 > 114:
            lines.append(line)
            line = ""
        line = (line + " " + word).strip()
    lines.append(line)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join("// %s\n" % l for l in lines))
        for i in range(0, LE, 16):
            f.write(",".join(str(x) for x in cold[i:i + 16]) + ",\n")
    print("%s: %d experts, coldest first" % (a.out, LE))


# ---------------------------------------------------------------------------------------------------- prompts

def cmd_prompts(a):
    text = open(os.path.join(a.app, "src", "server", "BenchmarkSamples.cpp"), encoding="utf-8").read()
    samples = {name: body.replace("\r", "") for name, body in
               re.findall(r'const char\*\s+(\w+)\s*\(\s*\)\s*\{\s*return\s+R"sample\((.*?)\)sample"', text, re.S)}
    cpp, cs, js, prose_source = samples["cpp"], samples["csharp"], samples["javascript"], samples["proseSource"]

    def fenced(lang, code):
        return "```" + lang + "\n" + code + "\n```\n\n"

    groups = []
    groups.append(("app-new", [
        "Write a header-only C++20 class template: a thread-safe LRU cache whose entries also expire after a TTL "
        "(std::chrono). Include doc comments, then a few GoogleTest tests.",
        "Write a C# 12 class: a thread-safe LRU cache whose entries also expire after a TTL (TimeProvider). Include XML "
        "doc comments, then a few xUnit tests.",
        "Write an ES2023 JavaScript module for Node 22: an LRU cache whose entries also expire after a TTL, with "
        "getOrLoad(key, loader) that runs the loader only once for concurrent calls. Include JSDoc comments, then a few "
        "node:test tests."]))
    groups.append(("app-think think", [
        "Implement a lock-free single-producer/single-consumer ring buffer in C++20 with try_push/try_pop and correct "
        "memory ordering. Explain the memory ordering briefly, then give the code.",
        "Implement a lock-free single-producer/single-consumer ring buffer in C# 12 with TryEnqueue/TryDequeue and "
        "correct memory ordering (Volatile, Interlocked). Explain the memory ordering briefly, then give the code.",
        "Implement a lock-free single-producer/single-consumer ring buffer in JavaScript over a SharedArrayBuffer shared "
        "by the main thread and a worker, with tryPush/tryPop and correct memory ordering (Atomics). Explain the memory "
        "ordering briefly, then give the code."]))
    groups.append(("app-file", [
        fenced("cpp", cpp) + "Return the complete header, unchanged except that the class TextIndex is renamed to "
        "Bm25Index. Output only the code.",
        fenced("csharp", cs) + "Return the complete file, unchanged except that the namespace is Shop.Ordering and every "
        "exception message is in German. Output only the code.",
        fenced("js", js) + "Return the complete file, unchanged except that the class Inventory is renamed to StockLedger "
        "and every error message is in German. Output only the code.",
        fenced("cpp", cpp) + "Change this header: add a method remove_document(std::size_t doc_id) that takes the "
        "document out of the postings and the length total (keep the ids of the others: a removed document keeps its slot "
        "with length 0, and document_count() counts only the live ones), and give search() a parameter double min_score "
        "= 0.0 after limit that drops weaker hits. Return the complete updated header. Output only the code.",
        fenced("csharp", cs) + "Change this file: add a method RemoveLine(string sku) to Order that only works on draft "
        "orders and throws KeyNotFoundException for an unknown SKU; in AddLine, reject an empty SKU and a quantity above "
        "1000 with clear messages; give OrderService an ILogger<OrderService> (Microsoft.Extensions.Logging, a third "
        "constructor parameter) and log the submitted order with its total and discount in SubmitAsync. Return the "
        "complete updated file. Output only the code.",
        fenced("js", js) + "Change this file: add a method extend(id, extraMs) to Inventory that moves a reservation's "
        "expiry back (extraMs a positive integer, InventoryError UNKNOWN_RESERVATION for an unknown or expired one, emits "
        "'extended'); let reserve take an optional third argument { ttlMs } that overrides the default lifetime; and give "
        "the constructor an optional logger (default: none) that #expireReservations uses to log every expired "
        "reservation. Return the complete updated file. Output only the code.",
        fenced("cpp", cpp) + "Write GoogleTest tests for TextIndex (adding documents, ranking, the limit, empty and "
        "unknown queries, tokenizing). Output only the test file.",
        fenced("csharp", cs) + "Write xUnit tests for Order and DiscountPolicy (state transitions, validation, "
        "discounts). Output only the test file.",
        fenced("js", js) + "Write node:test tests for Inventory (adding stock, reservations, expiry with a fake clock, "
        "validation, events). Output only the test file."]))
    groups.append(("app-prose", [
        "Write a short story of about 800 words about a lighthouse keeper who finds a message in a bottle that is "
        "addressed to them. Literary style, no title.",
        "Write an essay of about 800 words on why cities should plant more trees. Use clear paragraphs and a short "
        "conclusion.",
        "Explain to a curious 14-year-old how a refrigerator keeps food cold. About 600 words, friendly tone, no bullet "
        "lists.",
        "Write a polite but firm letter to a landlord asking for a broken heating system to be repaired within a week. "
        "About 400 words.",
        "Rewrite the following text in the present tense, keep everything else the same:\n\n" + prose_source,
        "Translate the following text into German:\n\n" + prose_source]))
    build = [l.rstrip("\n") for l in open(os.path.join(os.path.dirname(__file__), "..", "..", "tests", "nano",
                                                       "hot_prompts_build.txt"), encoding="utf-8")]
    build = [l for l in build if l and not l.startswith("#")]

    def pick(pred, n):
        return [l for l in build if pred(l)][:n]

    def cjk(l):
        return any("\u3040" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af" for ch in l)

    def latin_other(l):
        return any(l.startswith(w) for w in ("Schreibe", "Erkläre", "Fasse", "Gib ", "Écris", "Explique", "Résume", "Donne",
                                             "Escribe", "Explica", "Resume", "Da ", "Scrivi", "Spiega", "Escreva",
                                             "Schrijf", "Napisz", "Viết", "İstanbul", "Напиши", "Объясни"))

    groups.append(("code-more", [
        "Write a C++ class for a thread-safe bounded queue with push, pop and try_pop, and explain the locking.",
        "Write a Python function that parses an INI file into nested dictionaries, with error handling.",
        "Write a Rust program that reads a CSV file and prints the average of each numeric column.",
        "Write a Go HTTP handler that accepts JSON, validates two fields and stores them in a map.",
        "Write a SQL schema for a small library system with books, members and loans, and three queries.",
        "Write a TypeScript function that deep-merges two objects, with types and tests."] +
        pick(lambda l: l.startswith("Write a") and not cjk(l) and not latin_other(l), 4)))
    def kana(l):
        return any("\u3040" <= ch <= "\u30ff" for ch in l)

    def hangul(l):
        return any("\uac00" <= ch <= "\ud7af" for ch in l)

    zh = [l for l in build if cjk(l) and not kana(l) and not hangul(l)]
    groups.append(("zh-ja-ko", zh[::7][:5] + pick(kana, 3) + pick(hangul, 2)))
    def lang(*starts):
        return lambda l: any(l.startswith(w) for w in starts)

    groups.append(("europe", pick(lang("Schreibe", "Erkläre"), 2) + pick(lang("Écris", "Explique"), 2) +
                   pick(lang("Escribe", "Explica"), 2) + pick(lang("Scrivi", "Spiega"), 1) + pick(lang("Escreva"), 1) +
                   pick(lang("Напиши", "Объясни"), 1) + pick(lang("Schrijf", "Napisz"), 1)))
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("# lever 58's usage record (nano_expert_use --prompts): one prompt per line, groups by ## lines\n")
        for name, items in groups:
            f.write("## %s\n" % name)
            for p in items:
                f.write(p.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t") + "\n")
    print("%s: %s" % (a.out, ", ".join("%s %d" % (n, len(i)) for n, i in groups)))


def main():
    ap = argparse.ArgumentParser(description="lever 58: the routed experts' usage record (nano_expert_use)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("app")
    p.add_argument("out")
    p = sub.add_parser("report")
    p.add_argument("record")
    p.add_argument("--hot", default="0.3,0.4,0.5,0.6,0.7")
    p = sub.add_parser("rank")
    p.add_argument("record")
    p.add_argument("out")
    a = ap.parse_args()
    {"prompts": cmd_prompts, "report": cmd_report, "rank": cmd_rank}[a.cmd](a)


if __name__ == "__main__":
    main()
