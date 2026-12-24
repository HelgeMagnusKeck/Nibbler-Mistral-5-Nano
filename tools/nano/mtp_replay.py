# mtp_replay.py - lever 56's offline replay: MTP draft depth policies scored on records of real writing (nano_rows
# --record: at every position the head's chain of 3 drafts with their probabilities, and the tokens written) against
# the measured costs of a round's parts (nano_rows --costs: draft passes by pending rows and depth, verify windows by
# rows). Every policy keeps the same tokens; only the rounds differ, so the score is tokens per ms of round time.
#   python -I tools\nano\mtp_replay.py prompts <Nibbler-App folder> <out dir>
#       the prompt sets as nano_rows --prompts-esc files: code.txt (the App's new code, tests, edits and rewrites, one
#       more new-code prompt) and prose.txt (the App's six prose tests, two more), labels in <set>.labels
#   python -I tools\nano\mtp_replay.py tables <record> ...   the engine's prior tables (engine.cpp DepthTables)
#   python -I tools\nano\mtp_replay.py replay --costs <nano_rows --costs output, 1 slot> [--costs-s <the same at S slots>]...
#       <record>[::<labels>] ... [--copy 32]
#       the policies' tokens per ms per prompt group against fixed mtp 1, the copy drafts (engine.cpp CopyIndex and
#       choose_widths) simulated where the text repeats (copy 0 and the given copy); with --costs-s also S requests at
#       once (no copy)
#   python -I tools\nano\mtp_replay.py tree --costs <nano_rows --costs output> <record of --top2 1>[::<labels>] ...
#       [--over 0,0.3,0.6]   lever 16: the policy with and without the head's second choice for draft 1 as one more row
import argparse, bisect, collections, json, math, os, re, sys

sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- prompt sets

def build_prompts(app, out):
    text = open(os.path.join(app, "src", "server", "BenchmarkSamples.cpp"), encoding="utf-8").read()
    samples = {name: body.replace("\r", "") for name, body in
               re.findall(r'const char\*\s+(\w+)\s*\(\s*\)\s*\{\s*return\s+R"sample\((.*?)\)sample"', text, re.S)}
    cpp, cs, js, prose_source = samples["cpp"], samples["csharp"], samples["javascript"], samples["proseSource"]

    def fenced(lang, code):
        return "```" + lang + "\n" + code + "\n```\n\n"

    # the App's tests (tools/appbench.py's texts), thinking off
    code = [
        ("new C++", "Write a header-only C++20 class template: a thread-safe LRU cache whose entries also expire after a "
                    "TTL (std::chrono). Include doc comments, then a few GoogleTest tests."),
        ("new C#", "Write a C# 12 class: a thread-safe LRU cache whose entries also expire after a TTL (TimeProvider). "
                   "Include XML doc comments, then a few xUnit tests."),
        ("new JS", "Write an ES2023 JavaScript module for Node 22: an LRU cache whose entries also expire after a TTL, "
                   "with getOrLoad(key, loader) that runs the loader only once for concurrent calls. Include JSDoc "
                   "comments, then a few node:test tests."),
        ("new Python", "Write a Python function that merges overlapping time intervals, with type hints, docstrings and "
                       "pytest tests."),
        ("tests C++", fenced("cpp", cpp) + "Write GoogleTest tests for TextIndex (adding documents, ranking, the limit, "
                     "empty and unknown queries, tokenizing). Output only the test file."),
        ("tests C#", fenced("csharp", cs) + "Write xUnit tests for Order and DiscountPolicy (state transitions, "
                    "validation, discounts). Output only the test file."),
        ("tests JS", fenced("js", js) + "Write node:test tests for Inventory (adding stock, reservations, expiry with a "
                    "fake clock, validation, events). Output only the test file."),
        ("edit C++", fenced("cpp", cpp) + "Change this header: add a method remove_document(std::size_t doc_id) that "
                    "takes the document out of the postings and the length total (keep the ids of the others: a removed "
                    "document keeps its slot with length 0, and document_count() counts only the live ones), and give "
                    "search() a parameter double min_score = 0.0 after limit that drops weaker hits. Return the complete "
                    "updated header. Output only the code."),
        ("edit C#", fenced("csharp", cs) + "Change this file: add a method RemoveLine(string sku) to Order that only "
                   "works on draft orders and throws KeyNotFoundException for an unknown SKU; in AddLine, reject an "
                   "empty SKU and a quantity above 1000 with clear messages; give OrderService an ILogger<OrderService> "
                   "(Microsoft.Extensions.Logging, a third constructor parameter) and log the submitted order with its "
                   "total and discount in SubmitAsync. Return the complete updated file. Output only the code."),
        ("edit JS", fenced("js", js) + "Change this file: add a method extend(id, extraMs) to Inventory that moves a "
                   "reservation's expiry back (extraMs a positive integer, InventoryError UNKNOWN_RESERVATION for an "
                   "unknown or expired one, emits 'extended'); let reserve take an optional third argument { ttlMs } "
                   "that overrides the default lifetime; and give the constructor an optional logger (default: none) "
                   "that #expireReservations uses to log every expired reservation. Return the complete updated file. "
                   "Output only the code."),
        ("rewrite C++", fenced("cpp", cpp) + "Return the complete header, unchanged except that the class TextIndex is "
                       "renamed to Bm25Index. Output only the code."),
        ("rewrite JS", fenced("js", js) + "Return the complete file, unchanged except that the class Inventory is "
                      "renamed to StockLedger and every error message is in German. Output only the code."),
    ]
    prose = [
        ("story", "Write a short story of about 800 words about a lighthouse keeper who finds a message in a bottle that "
                  "is addressed to them. Literary style, no title."),
        ("essay", "Write an essay of about 800 words on why cities should plant more trees. Use clear paragraphs and a "
                  "short conclusion."),
        ("explain", "Explain to a curious 14-year-old how a refrigerator keeps food cold. About 600 words, friendly "
                    "tone, no bullet lists."),
        ("letter", "Write a polite but firm letter to a landlord asking for a broken heating system to be repaired "
                   "within a week. About 400 words."),
        ("rewrite prose", "Rewrite the following text in the present tense, keep everything else the same:\n\n"
                          + prose_source),
        ("translate", "Translate the following text into German:\n\n" + prose_source),
        ("explain compiler", "Explain how a compiler turns source code into machine code, for a beginner, in about 500 "
                             "words."),
        ("story violinist", "Write a short story about a violinist who loses her hearing and plays one last concert. "
                            "About 600 words."),
    ]
    os.makedirs(out, exist_ok=True)
    for name, items in (("code", code), ("prose", prose)):
        with open(os.path.join(out, name + ".txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("# lever 56 prompt set %s (nano_rows --prompts-esc 1): one prompt per line\n" % name)
            for _, p in items:
                f.write(p.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t") + "\n")
        with open(os.path.join(out, name + ".labels"), "w", encoding="utf-8") as f:
            json.dump([lab for lab, _ in items], f)
        print("%s: %d prompts" % (os.path.join(out, name + ".txt"), len(items)))


# ---------------------------------------------------------------------------------------------------- records

class Record:
    """One request of a nano_rows record: prompt ids, the tokens written x[0..n-1] (x[0] from the prompt's last row),
    and at every position g < n - 1 the head's drafts for x[g+1 ..] with their probabilities."""

    def __init__(self, label, prompt):
        self.label, self.prompt, self.x, self.d, self.p = label, prompt, [], [], []
        self.a2, self.pa2 = [], []   # nano_rows --top2: the head's second choice for draft 1, its probability

    def chain(self, g):
        """How many leading drafts of position g equal the tokens."""
        L = 0
        for j, dj in enumerate(self.d[g]):
            if g + 1 + j < len(self.x) and dj == self.x[g + 1 + j]:
                L += 1
            else:
                break
        return L


def read_records(path, labels=None):
    recs, cur = [], None
    for line in open(path, encoding="utf-8"):
        f = line.split()
        if not f:
            continue
        if f[0] == "P":
            cur = Record(labels[len(recs)] if labels else "prompt %s" % f[1], [])
            recs.append(cur)
        elif f[0] == "I":
            cur.prompt = [int(v) for v in f[1:]]
        elif f[0] == "T":
            cur.x.append(int(f[1]))
            # the drafts' ids, then their probabilities (the first field with a point); nano_rows --top2 adds the
            # head's second choice for draft 1 and its probability (lever 16)
            k = next((i - 2 for i in range(2, len(f)) if "." in f[i]), (len(f) - 2) // 2)
            cur.d.append([int(v) for v in f[2:2 + k]])
            cur.p.append([float(v) for v in f[2 + k:2 + 2 * k]])
            if len(f) >= 4 + 2 * k:
                cur.a2.append(int(f[2 + 2 * k]))
                cur.pa2.append(float(f[3 + 2 * k]))
    return recs


# ---------------------------------------------------------------------------------------------------- costs

class Costs:
    """Round parts in ms from nano_rows --costs (and its shapes for the copy windows): draft(pending, passes) and
    step(rows); passes 0 = the head-less pass that only brings the head's cache up to date."""

    def __init__(self, path):
        self.dr, self.st = collections.defaultdict(list), collections.defaultdict(list)
        self.slots = 1
        for line in open(path, encoding="utf-8"):
            m = re.match(r"cost slots (\d+) depth (\d+) keep (\d+): draft ([\d.]+) \(pending (\d+)\) step ([\d.]+) \(window (\d+)\)", line)
            if m:
                S, dep, keep, dr, pend, st, w = (float(v) for v in m.groups())
                self.slots = int(S)
                self.dr[(int(pend), int(dep))].append(dr)
                self.st[int(w)].append(st)
                continue
            m = re.match(r"(\d+)x(\d+)\s+\d+\s+([\d.]+)", line)
            if m and int(m.group(1)) == 1 and int(m.group(2)) > 4:
                self.st[int(m.group(2))].append(float(m.group(3)))
        self.dr = {k: sorted(v)[len(v) // 2] for k, v in self.dr.items()}
        self.st = {k: sorted(v)[len(v) // 2] for k, v in self.st.items()}
        # draft model: base + per pending row + head + per deeper pass, least squares over the measured points
        import numpy as np
        A = [[1, p - 1, 1 if d >= 1 else 0, max(0, d - 1)] for (p, d) in self.dr]
        b = [self.dr[k] for k in self.dr]
        self.dcoef = np.linalg.lstsq(np.array(A, float), np.array(b, float), rcond=None)[0]
        self.emit = 0.08   # choices, accept and the host between rounds (engine steplog: emit ~0.07)

    def draft(self, pending, passes):
        """passes: the draft passes with the head (0: the head-less pass only)."""
        if (pending, passes) in self.dr:
            return self.dr[(pending, passes)]
        a, bp, h, e = self.dcoef
        return a + bp * (pending - 1) + (h if passes >= 1 else 0) + e * max(0, passes - 1)

    def step(self, rows):
        ks = sorted(self.st)
        if rows in self.st:
            return self.st[rows]
        i = bisect.bisect_left(ks, rows)
        if i == 0:
            return self.st[ks[0]]
        if i == len(ks):
            lo, hi = ks[-2], ks[-1]
        else:
            lo, hi = ks[i - 1], ks[i]
        return self.st[lo] + (self.st[hi] - self.st[lo]) * (rows - lo) / (hi - lo)

    def describe(self):
        a, bp, h, e = self.dcoef
        return ("steps " + " ".join("%d:%.2f" % (k, v) for k, v in sorted(self.st.items())) +
                "; draft %.3f + %.3f per pending row + head %.3f + %.3f per deeper pass" % (a, bp, h, e))


# ---------------------------------------------------------------------------------------------------- copy drafts

class CopyIndex:
    """engine.cpp's CopyIndex: per 3-gram the latest earlier place; find() the longest match up to 64 back."""
    kGram, kMaxMatch, kTries = 3, 64, 256

    def __init__(self):
        self.seq, self.prev, self.last = [], [], {}

    def push(self, t):
        i = len(self.seq)
        self.seq.append(t)
        before = -1
        if i >= 2:
            k = (self.seq[i - 2], self.seq[i - 1], t)
            before = self.last.get(k, -1)
            self.last[k] = i
        self.prev.append(before)

    def find(self):
        n = len(self.seq)
        best_len, best_end = 0, -1
        if n < 3:
            return best_len, best_end
        j, tries, seq = self.prev[n - 1], self.kTries, self.seq
        while j >= 0 and tries > 0:
            L = 3
            while L < 64 and j - L >= 0 and seq[j - L] == seq[n - 1 - L]:
                L += 1
            if L > best_len:
                best_len, best_end = L, j
            if L >= 64:
                break
            j, tries = self.prev[j], tries - 1
        return best_len, best_end

    def propose(self, end, k):
        n = len(self.seq)
        period = n - 1 - end
        out = []
        for q in range(k):
            idx = end + 1 + q
            while idx >= n:
                idx -= period
            out.append(self.seq[idx])
        return out


def copy_bucket(m):
    return 0 if m < 8 else 1 if m < 16 else 2 if m < 32 else 3 if m < 64 else 4


def window_tokens(p, d):
    t, q = 1.0, 1.0
    for _ in range(d):
        q *= p
        t += q
    return t


# ---------------------------------------------------------------------------------------------------- policies

BINS = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995, 1.01]


def pbin(p):
    return min(len(BINS) - 2, max(0, bisect.bisect_right(BINS, p) - 1))


class Tables:
    """Acceptance of draft j (j = 0, 1, 2) given the drafts before it were kept, by the bin of its own probability; and
    of draft j + 1 given draft j was kept, by the bin of draft j's probability (the look-ahead before a pass). Counts
    with a prior; decay < 1 lets them follow a change."""

    def __init__(self, depth=3, prior_n=2.0, decay=1.0):
        nb = len(BINS) - 1
        mid = [(BINS[b] + min(1.0, BINS[b + 1])) / 2 for b in range(nb)]
        self.acc = [[prior_n * mid[b] for b in range(nb)] for _ in range(depth)]
        self.tot = [[prior_n for _ in range(nb)] for _ in range(depth)]
        self.nacc = [[prior_n * 0.6 * mid[b] for b in range(nb)] for _ in range(depth)]
        self.ntot = [[prior_n for _ in range(nb)] for _ in range(depth)]
        self.decay = decay

    def a(self, j, p):
        b = pbin(p)
        return self.acc[j][b] / self.tot[j][b]

    def ahead(self, j, p_prev):
        """Expected acceptance of draft j (j >= 1) before its pass, from draft j - 1's probability."""
        b = pbin(p_prev)
        return self.nacc[j][b] / self.ntot[j][b]

    def learn(self, probs, made, L):
        """A round's drafts: made drafts with probabilities probs, the first L of them kept."""
        for j in range(made):
            if j > 0 and j - 1 >= L:
                break   # draft j - 1 refused: draft j says nothing
            b = pbin(probs[j])
            ok = 1.0 if j < L else 0.0
            self.acc[j][b] = self.acc[j][b] * self.decay + ok
            self.tot[j][b] = self.tot[j][b] * self.decay + 1.0
            if j > 0:
                bp = pbin(probs[j - 1])
                self.nacc[j][bp] = self.nacc[j][bp] * self.decay + ok
                self.ntot[j][bp] = self.ntot[j][bp] * self.decay + 1.0


class Policy:
    """Draft depth per round. plan() -> (passes, drafts fed); passes 0: the head-less pass only. early: the copy choice
    is made after the first pass (deeper passes only for an MTP window); else after all passes (the engine today, which
    drafts all `mtp` before it looks for a copy). estimate() -> (expected tokens, passes, drafts) of the MTP window from
    the first draft alone, for the copy choice."""
    name, early = "?", True

    def __init__(self):
        self.t = Tables()

    def learn(self, rec, g, passes, k, L):
        self.t.learn(rec.p[g], passes, L)

    def copy_first(self, rec, g):
        """The acceptance of a copy window's first draft (the head's first draft) from its probability; None: the
        engine's rule (the copy bucket's acceptance for every draft)."""
        return self.t.a(0, rec.p[g][0]) if self.early else None

    def learn_first(self, rec, g, ok):
        self.t.learn(rec.p[g][:1], 1, 1 if ok else 0)

    def estimate(self, rec, g, pending, rate, C, maxd):
        """The look-ahead plan from p1: draft j + 1 counted at its look-ahead acceptance."""
        p = rec.p[g]
        c = self.t.a(0, p[0])
        E, passes, k = 1.0 + c, 1, 1
        best = (E - rate * C.step(2), E, 1, 1)
        if 1 - rate * C.step(1) > best[0]:
            best = (1 - rate * C.step(1), 1.0, 1, 0)
        prev = p[0]
        for j in range(1, maxd):
            c *= self.t.ahead(j, prev)
            prev = 0.9   # unknown: a typical draft's probability for the next look-ahead
            E2 = E + c
            v = E2 - rate * (C.draft(pending, j + 1) - C.draft(pending, 1) + C.step(j + 2))
            if v <= best[0]:
                break
            E = E2
            best = (v, E, j + 1, j + 1)
        return best[1], best[2], best[3]


class Fixed(Policy):
    early = False

    def __init__(self, k):
        super().__init__()
        self.k, self.name = k, "fixed %d" % k
        self.mtp_q = 0.6

    def plan(self, rec, g, pending, rate, C, maxd):
        k = min(self.k, maxd)
        return k, k

    def learn(self, rec, g, passes, k, L):
        if k > 0:
            self.mtp_q = 0.9 * self.mtp_q + 0.1 * min(k, L) / k

    def estimate(self, rec, g, pending, rate, C, maxd):
        k = min(self.k, maxd)
        return 1.0 + self.mtp_q * k, k, k


class Thresh(Policy):
    """Draft j is fed while p_j >= tau[j]; the next pass runs only after a draft that is fed."""

    def __init__(self, taus):
        super().__init__()
        self.taus = taus
        self.name = "thresh " + "/".join("%.2f" % t for t in taus)

    def plan(self, rec, g, pending, rate, C, maxd):
        p = rec.p[g]
        passes, k = 1, 0
        for j in range(min(maxd, len(self.taus))):
            if j > 0:
                passes += 1
            if p[j] >= self.taus[j]:
                k += 1
            else:
                break
        return passes, k


class Model(Policy):
    """Lever 56 as written: the tables' acceptance for each draft from its probability, the round's tokens against the
    measured costs at the current rate (tokens per ms of the recent rounds): a draft is fed when its expected tokens
    beat the rate times its row's cost; a pass runs when the expected tokens of the next draft (look-ahead table) beat
    the rate times the pass and its row."""

    def __init__(self, maxd=3, prior_n=2.0, decay=1.0, oracle_tables=None, margin=1.0, name=None, copy_rule="tables"):
        super().__init__()
        self.maxd = maxd
        # copy_rule "mtp1": the copy choice as the engine makes it with mtp 1 (window 1 + mtp_q, the copy buckets for
        # every copy draft), then the depth for the MTP window; "tables": the copy's first draft and the MTP window's
        # estimate from the tables
        self.copy_rule, self.mtp_q = copy_rule, 0.6
        if oracle_tables is not None:
            self.t = oracle_tables
        else:
            self.t = Tables(prior_n=prior_n, decay=decay)
        self.frozen = oracle_tables is not None
        self.margin = margin
        self.name = name or "model d%d%s%s" % (maxd, " (tables fit on all records)" if self.frozen else "",
                                               ", copy as mtp 1" if copy_rule == "mtp1" else "")

    def plan(self, rec, g, pending, rate, C, maxd):
        p = rec.p[g]
        D = min(self.maxd, maxd)
        t = self.t
        c, passes, best_k, best_v, E = 1.0, 1, 0, -rate * C.step(1), 1.0
        for j in range(D):
            if j > 0:
                # look-ahead: one more pass for draft j (only when draft j - 1 is in the window so far)
                if best_k != j:
                    break
                ahead = c * t.ahead(j, p[j - 1])
                if ahead * self.margin < rate * (C.draft(pending, j + 1) - C.draft(pending, j) + C.step(j + 2) - C.step(j + 1)):
                    break
                passes += 1
            c *= t.a(j, p[j])
            E += c
            v = E - rate * C.step(j + 2)
            if v > best_v:
                best_v, best_k = v, j + 1
        return passes, best_k

    def learn(self, rec, g, passes, k, L):
        if not self.frozen:
            self.t.learn(rec.p[g], passes, L)
        if passes >= 1:
            self.mtp_q = 0.9 * self.mtp_q + 0.1 * (1 if L >= 1 else 0)

    def learn_first(self, rec, g, ok):
        if not self.frozen:
            self.t.learn(rec.p[g][:1], 1, 1 if ok else 0)

    def copy_first(self, rec, g):
        return None if self.copy_rule == "mtp1" else Policy.copy_first(self, rec, g)

    def estimate(self, rec, g, pending, rate, C, maxd):
        if self.copy_rule == "mtp1":
            return 1.0 + self.mtp_q, 1, 1
        return Policy.estimate(self, rec, g, pending, rate, C, min(maxd, self.maxd))


class Oracle(Policy):
    def __init__(self, maxd=3):
        super().__init__()
        self.maxd, self.name = maxd, "oracle d%d" % maxd

    def plan(self, rec, g, pending, rate, C, maxd):
        L = min(rec.chain(g), self.maxd, maxd)
        return (L if L > 0 else 0), L

    def estimate(self, rec, g, pending, rate, C, maxd):
        L = min(rec.chain(g), self.maxd, maxd)
        return 1.0 + L, L, L


def fit_tables(recs, maxd=3):
    t = Tables(prior_n=0.5)
    for r in recs:
        for g in range(len(r.x) - 1):
            t.learn(r.p[g], maxd, r.chain(g))
    return t


# ---------------------------------------------------------------------------------------------------- one slot

def run_one(rec, pol, C, copy=0, state=None):
    """One request through the rounds of `pol`, with copy windows when copy > 0 (engine.cpp's copy_propose and
    choose_widths: the head's first draft must agree, the width with the most expected tokens per ms of round time
    against the MTP window's estimate). Returns (tokens, ms, rounds, copy rounds)."""
    st = state if state is not None else {}
    rate = st.setdefault("rate", [1.7, 18.0])   # tokens, ms of the recent MTP rounds (decayed)
    kept_w = st.setdefault("kept_w", [4.0] * 5)
    ref_w = st.setdefault("ref_w", [1.0] * 5)
    n = len(rec.x)
    ci = None
    if copy > 0:
        ci = CopyIndex()
        for t in rec.prompt:
            ci.push(t)
        ci.push(rec.x[0])
    g, pending, ms, rounds, crounds = 0, 1, 0.0, 0, 0
    maxd = len(rec.d[0]) if rec.d else 0
    while g < n - 1:
        R = rate[0] / rate[1]
        L = rec.chain(g)
        use_copy, kept = 0, 0
        if ci is not None:
            D = min(copy, n - g - 2)
            ml, end = ci.find()
            E_m, pass_m, k_m = pol.estimate(rec, g, pending, R, C, maxd)
            first = 1 if pass_m >= 1 or pol.early else 0   # the passes run before the copy choice
            if not pol.early:
                first = pass_m
            if D >= 2 and ml >= 3 and D > (k_m if not pol.early else 0):
                prop = ci.propose(end, D)
                if pass_m == 0 and not pol.early or prop[0] == rec.d[g][0]:
                    b = copy_bucket(ml)
                    # the copy's first draft is the head's first draft: with the tables (a1 policies) its acceptance
                    # is the head's, and the bucket learns the drafts after it (kept_w1 / ref_w1)
                    a1 = pol.copy_first(rec, g)
                    if a1 is None:
                        pk = kept_w[b] / (kept_w[b] + ref_w[b])
                        wt = lambda Dw: window_tokens(pk, Dw)
                    else:
                        kw1 = st.setdefault("kept_w1", [4.0] * 5)
                        rw1 = st.setdefault("ref_w1", [1.0] * 5)
                        pk = kw1[b] / (kw1[b] + rw1[b])
                        wt = lambda Dw: 1.0 + a1 * window_tokens(pk, Dw - 1)
                    best = E_m / (C.draft(pending, pass_m) + C.step(1 + k_m) + C.emit)
                    best_d, Dw = 0, 2
                    while Dw <= D and Dw + 1 <= 288:
                        if Dw > (k_m if not pol.early else 0):
                            v = wt(Dw) / (C.draft(pending, first) + C.step(Dw + 1) + C.emit)
                            if v > best:
                                best, best_d = v, Dw
                        Dw *= 2
                    if best_d:
                        use_copy = best_d
                        for q in range(best_d):
                            if g + 1 + q < n and prop[q] == rec.x[g + 1 + q]:
                                kept += 1
                            else:
                                break
                        kept_w[b] = kept_w[b] * 0.97 + kept
                        ref_w[b] = ref_w[b] * 0.97 + (1 if kept < best_d and g + 1 + kept < n else 0)
                        if a1 is not None:
                            pol.learn_first(rec, g, kept > 0)
                            if kept > 0:
                                kw1[b] = kw1[b] * 0.97 + kept - 1
                                rw1[b] = rw1[b] * 0.97 + (1 if kept < best_d and g + 1 + kept < n else 0)
                        rms = C.draft(pending, first) + C.step(best_d + 1) + C.emit
        if use_copy:
            keep = 1 + kept
            crounds += 1
        else:
            passes, k = pol.plan(rec, g, pending, R, C, maxd)
            keep = 1 + min(k, L)
            rms = C.draft(pending, passes) + C.step(1 + k) + C.emit
            pol.learn(rec, g, passes, k, L)
        keep = min(keep, n - 1 - g)
        if ci is not None:
            for q in range(keep):
                ci.push(rec.x[g + 1 + q])
        if not use_copy:   # the rate of MTP rounds: what a drafted token saves where no copy runs
            rate[0] = rate[0] * 0.98 + keep
            rate[1] = rate[1] * 0.98 + rms
        ms += rms
        rounds += 1
        g += keep
        pending = keep
    return n - 1, ms, rounds, crounds


# ---------------------------------------------------------------------------------------------------- several slots

class CostsS:
    """Round parts at S slots: verify steps by total rows from --costs at S slots (uniform windows S x 1..4, rows in
    between interpolated), draft passes from the S-slot and 1-slot lines: the first pass by its rows (pending rows of
    all slots), a deeper pass by its rows (the slots that go on)."""

    def __init__(self, c1, cS):
        self.c1, self.cS, self.S = c1, cS, cS.slots
        S = self.S
        self.st = {S * w: v for w, v in cS.st.items() if w <= 4}
        # first pass with the head: rows 1..4 from 1 slot, S..4S from S slots; deeper pass: 1 row and S rows
        pts = [(p, c1.dr[(p, 1)]) for p in range(1, 5) if (p, 1) in c1.dr] + [(S * p, cS.dr[(p, 1)]) for p in range(1, 5) if (p, 1) in cS.dr]
        import numpy as np
        A = np.array([[1, r] for r, _ in pts], float)
        self.first = np.linalg.lstsq(A, np.array([v for _, v in pts], float), rcond=None)[0]
        d1 = c1.dr[(1, 2)] - c1.dr[(1, 1)]
        dS = cS.dr[(1, 2)] - cS.dr[(1, 1)]
        self.deep = (d1, (dS - d1) / max(1, S - 1))   # a deeper pass: d1 + per row past the first
        self.headless = cS.dr.get((1, 0), c1.dr[(1, 0)])

    def first_pass(self, rows, head=True):
        a, b = self.first
        return a + b * rows if head else self.headless + b * rows * 0.5

    def deep_pass(self, rows):
        return 0.0 if rows <= 0 else self.deep[0] + self.deep[1] * (rows - 1)

    def step(self, rows):
        ks = sorted(self.st)
        if rows in self.st:
            return self.st[rows]
        if rows < ks[0]:
            return self.st[ks[0]] - (self.st[ks[1]] - self.st[ks[0]]) / (ks[1] - ks[0]) * (ks[0] - rows)
        i = bisect.bisect_left(ks, rows)
        lo, hi = (ks[-2], ks[-1]) if i == len(ks) else (ks[i - 1], ks[i])
        return self.st[lo] + (self.st[hi] - self.st[lo]) * (rows - lo) / (hi - lo)


def run_slots(recs, S, mode, C, tables=None, rounds_max=100000):
    """S slots busy all the time: each takes the next record when its request ends. mode: ("fixed", k) or
    ("model", maxd) or ("oracle", maxd). Returns tokens, ms."""
    queue = list(range(len(recs)))
    slots = []   # [record index, g, pending]
    nxt = 0
    for s in range(S):
        slots.append([nxt % len(recs), 0, 1])
        nxt += 1
    t = tables or Tables()
    tok, ms = 0, 0.0
    rate = [S * 1.7, 25.0]
    done = 0
    while done < len(recs) and rounds_max > 0:
        rounds_max -= 1
        R = rate[0] / rate[1]
        act = [sl for sl in slots if sl[0] is not None]
        if not act:
            break
        prow = sum(sl[2] for sl in act)
        kind, D = mode
        plan = []   # per slot: (passes, drafts fed)
        if kind == "fixed":
            cost = C.first_pass(prow, D >= 1) + sum(C.deep_pass(len(act)) for _ in range(1, D))
            plan = [(D, D) for _ in act]
            rows = len(act) * (1 + D)
        elif kind == "oracle":
            Ls = [min(recs[sl[0]].chain(sl[1]), D) for sl in act]
            cost = C.first_pass(prow, max(Ls) >= 1) + sum(C.deep_pass(sum(1 for L in Ls if L > j)) for j in range(1, D))
            plan = [(L, L) for L in Ls]
            rows = sum(1 + L for L in Ls)
        else:
            # pass 1 for all; then per pass the slots whose look-ahead beats the rate times the marginal pass and row
            cost = C.first_pass(prow, True)
            cs = [1.0] * len(act)        # chain probability so far
            going = list(range(len(act)))
            made = [1] * len(act)
            for a_i, sl in enumerate(act):
                cs[a_i] = t.a(0, recs[sl[0]].p[sl[1]][0])
            rows_plan = len(act) + sum(1 for c in cs if c > 0)   # rough: every slot's first draft counted
            for j in range(1, D):
                nxt_going, m = [], 0
                for a_i in going:
                    sl = act[a_i]
                    p = recs[sl[0]].p[sl[1]]
                    ahead = cs[a_i] * t.ahead(j, p[j - 1])
                    mpass = C.deep_pass(m + 1) - C.deep_pass(m)
                    mrow = C.step(rows_plan + 1) - C.step(rows_plan)
                    if ahead > R * (mpass + mrow):
                        nxt_going.append(a_i)
                        m += 1
                        rows_plan += 1
                cost += C.deep_pass(m)
                for a_i in nxt_going:
                    sl = act[a_i]
                    cs[a_i] *= t.a(j, recs[sl[0]].p[sl[1]][j])
                    made[a_i] = j + 1
                going = nxt_going
                if not going:
                    break
            # the window: a global greedy over (slot, draft) by chain probability, while it beats the rate times the row
            cand = []
            for a_i, sl in enumerate(act):
                c = 1.0
                p = recs[sl[0]].p[sl[1]]
                for j in range(made[a_i]):
                    c *= t.a(j, p[j])
                    cand.append((c, a_i, j))
            cand.sort(reverse=True)
            k = [0] * len(act)
            rows = len(act)
            for c, a_i, j in cand:
                if k[a_i] != j:
                    continue
                if c > R * (C.step(rows + 1) - C.step(rows)):
                    k[a_i] += 1
                    rows += 1
            plan = [(made[a_i], k[a_i]) for a_i in range(len(act))]
        cost += C.step(rows) + C.c1.emit
        ms += cost
        got = 0
        for (passes, kk), sl in zip(plan, act):
            rec = recs[sl[0]]
            L = rec.chain(sl[1])
            if kind == "model":
                t.learn(rec.p[sl[1]], kk, L)
            keep = min(1 + min(kk, L), len(rec.x) - 1 - sl[1])
            sl[1] += keep
            sl[2] = keep
            got += keep
            if sl[1] >= len(rec.x) - 1:
                done += 1
                if nxt < len(recs):
                    sl[0], sl[1], sl[2] = nxt, 0, 1
                    nxt += 1
                else:
                    sl[0] = None
        tok += got
        rate[0] = rate[0] * 0.98 + got
        rate[1] = rate[1] * 0.98 + cost
    return tok, ms


def main():
    ap = argparse.ArgumentParser(description="lever 56: MTP draft depth policies replayed on nano_rows records")
    ap.add_argument("cmd")
    ap.add_argument("records", nargs="+", help="record files, each optionally :labels-file")
    ap.add_argument("--costs", required=True)
    ap.add_argument("--copy", type=int, default=32)
    ap.add_argument("--groups", default="new,tests,edit,rewrite,story,essay,explain,letter,rewrite prose,translate")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--costs-s", action="append", default=[], help="nano_rows --costs output at S slots (several allowed)")
    a = ap.parse_args()
    C = Costs(a.costs)
    print("costs:", C.describe())
    sets = []
    for spec in a.records:
        path, _, lab = spec.partition("::")
        labels = json.load(open(lab, encoding="utf-8")) if lab else None
        sets.append((os.path.basename(path), read_records(path, labels)))
    allrecs = [r for _, rs in sets for r in rs]
    oracle_t = fit_tables(allrecs)
    # acceptance by bin (all records)
    print("\nacceptance of draft j by the bin of its probability (all records; draft j counted when the drafts before it were kept):")
    print("  bin          " + "  ".join("%11s" % ("d%d" % (j + 1)) for j in range(3)))
    for b in range(len(BINS) - 1):
        cells = []
        for j in range(3):
            n_ = oracle_t.tot[j][b] - 0.5
            cells.append("%5.3f (%4d)" % (oracle_t.acc[j][b] / oracle_t.tot[j][b], n_) if n_ > 0 else "%11s" % "-")
        print("  %.3f-%.3f  " % (BINS[b], min(1, BINS[b + 1])) + "  ".join(cells))
    make = lambda: [Fixed(0), Fixed(1), Fixed(2), Fixed(3),
            Thresh([0.0, 0.5, 0.5]), Thresh([0.3, 0.6, 0.7]), Thresh([0.3, 0.7, 0.8]), Thresh([0.5, 0.8, 0.9]),
            Model(2), Model(3), Model(3, decay=0.995, name="model d3 decay 0.995"), Model(3, oracle_tables=oracle_t),
            Model(2, copy_rule="mtp1"), Model(3, copy_rule="mtp1"), Oracle(1), Oracle(2), Oracle(3)]
    for copy in ([0, a.copy] if a.copy else [0]):
        print("\n==== copy %d ====" % copy)
        for setname, recs in sets:
            groups = collections.OrderedDict()
            for r in recs:
                groups.setdefault(r.label.split(" ")[0] if not r.label.startswith("rewrite prose") else "rewrite prose", []).append(r)
            print("\n%s: tokens per ms (x1000 = tok/s), relative to fixed 1; tokens per round" % setname)
            hdr = "  %-36s" % "policy" + "".join("%17s" % gname for gname in groups) + "%17s" % "all"
            print(hdr)
            base = {}
            for pol in make():   # fresh tables and state per set, as a fresh server
                st = {}
                row = []
                T_all, M_all = 0, 0.0
                for gname, rs in groups.items():
                    T, M, Rn = 0, 0.0, 0
                    for r in rs:
                        t, m, rn, cr = run_one(r, pol, C, copy, st)
                        T, M, Rn = T + t, M + m, Rn + rn
                    T_all, M_all = T_all + T, M_all + M
                    row.append((gname, T / M * 1000, T / Rn))
                row.append(("all", T_all / M_all * 1000, 0))
                if pol.name == "fixed 1":
                    base = {gname: v for gname, v, _ in row}
                cells = "".join("%10.1f %+5.1f%%" % (v, (v / base[gname] - 1) * 100 if base else 0) for gname, v, _ in row)
                print("  %-36s%s" % (pol.name, cells))
                if a.verbose:
                    print("  %-36s%s" % ("", "".join("%17.3f" % tpr for _, _, tpr in row[:-1])))
    # several slots, no copy: every record once, S of them at a time
    for cs_path in a.costs_s:
        CS = CostsS(C, Costs(cs_path))
        print("\n==== %d slots (no copy), every record of all sets once, %d at a time: total tokens per ms x1000 ====" % (CS.S, CS.S))
        print("  verify steps by rows " + " ".join("%d:%.2f" % (k, v) for k, v in sorted(CS.st.items())) +
              "; first pass %.3f + %.3f per row; deeper pass %.3f + %.3f per row past the first" % (CS.first[0], CS.first[1], CS.deep[0], CS.deep[1]))
        for setname, recs in sets + [("all", allrecs)]:
            res = []
            base = None
            for mode in [("fixed", 0), ("fixed", 1), ("fixed", 2), ("fixed", 3), ("model", 2), ("model", 3), ("oracle", 3)]:
                T, M = run_slots(recs, CS.S, mode, CS)
                v = T / M * 1000
                if mode == ("fixed", 1):
                    base = v
                res.append((mode, v))
            print("  %-22s " % setname + "  ".join("%s %d: %.1f (%+.1f%%)" % (m[0], m[1], v, (v / base - 1) * 100) for m, v in res))


TREE_BINS = [0, .02, .05, .1, .15, .2, .3, .4, .5]


def tree_bin(p):
    return max(b for b in range(len(TREE_BINS)) if p >= TREE_BINS[b])


def tree_replay(argv):
    """Lever 16: the depth policy (Model d3, one slot, no copy) with and without the head's second choice for draft 1 as
    one more row of the window [x, d1 .. dk, a1] (records of nano_rows --record --top2 1). a1 is offered when k >= 1 and
    its chance of being the token (learned by the bin of its probability, as the engine's tables learn) beats the rate
    times its row (the step's next row plus `over` ms for the tree's own launches); a round that takes it keeps 2
    tokens. The oracle offers it only where it is taken (a bound)."""
    ap = argparse.ArgumentParser(description="lever 16: a second draft beside draft 1, replayed")
    ap.add_argument("records", nargs="+", help="record files of nano_rows --top2 1, each optionally ::labels-file")
    ap.add_argument("--costs", required=True)
    ap.add_argument("--over", default="0,0.3,0.6", help="the tree row's own cost beside its row's step time, ms")
    a = ap.parse_args(argv)
    C = Costs(a.costs)
    print("costs:", C.describe())
    recs = []
    for spec in a.records:
        path, _, lab = spec.partition("::")
        recs += read_records(path, json.load(open(lab, encoding="utf-8")) if lab else None)
    cal, n, t1, t2 = collections.defaultdict(lambda: [0, 0]), 0, 0, 0
    for r in recs:
        if len(r.a2) < len(r.x) - 1:
            sys.exit("tree: %s has no second choices (nano_rows --top2 1)" % r.label)
        for g in range(len(r.x) - 1):
            n += 1
            b = tree_bin(r.pa2[g])
            cal[b][1] += 1
            cal[b][0] += r.x[g + 1] == r.a2[g]
            t1 += r.x[g + 1] == r.d[g][0]
            t2 += r.x[g + 1] == r.a2[g]
    print("positions %d: the token is draft 1 in %.1f %%, the second choice in %.1f %%" % (n, 100 * t1 / n, 100 * t2 / n))
    print("the second choice by its probability (bin: positions, share that is the token): " +
          ", ".join("%.2f: %d %.3f" % (TREE_BINS[b], cal[b][1], cal[b][0] / cal[b][1]) for b in sorted(cal)))

    def run(rec, mode, over, st):
        pol, rate, tab = st["pol"], st["rate"], st["tab"]
        n_, g, pending, ms, offered, taken = len(rec.x), 0, 1, 0.0, 0, 0
        while g < n_ - 1:
            R = rate[0] / rate[1]
            L = rec.chain(g)
            passes, k = pol.plan(rec, g, pending, R, C, 3)
            keep, rows, offer = 1 + min(k, L), 1 + k, False
            hit = rec.x[g + 1] == rec.a2[g]
            b = tree_bin(rec.pa2[g])
            if mode != "chain" and k >= 1:
                offer = hit if mode == "oracle" else tab[b][0] / tab[b][1] > R * (C.step(rows + 1) - C.step(rows) + over)
            if offer:
                rows += 1
                offered += 1
                if hit:
                    keep, taken = 2, taken + 1
            tab[b][0] += hit
            tab[b][1] += 1
            rms = C.draft(pending, passes) + C.step(rows) + C.emit + (over if offer else 0)
            pol.learn(rec, g, passes, k, L)
            keep = min(keep, n_ - 1 - g)
            rate[0], rate[1] = rate[0] * 0.98 + keep, rate[1] * 0.98 + rms
            ms, g, pending = ms + rms, g + keep, keep
        return n_ - 1, ms, offered, taken

    groups = collections.OrderedDict()
    for r in recs:
        w = r.label.split(" ")[0]
        groups.setdefault(w if w in ("new", "tests", "edit", "rewrite") and not r.label.startswith("rewrite prose") else "prose", []).append(r)
    for over in (float(v) for v in a.over.split(",")):
        print("tree row's own cost %.2f ms:" % over)
        for gname, rs in list(groups.items()) + [("all", recs)]:
            res = {}
            for mode in ("chain", "tree", "oracle"):
                # fresh state per mode; the second choice's table starts as 8 positions at its bin's middle
                st = {"pol": Model(3), "rate": [1.7, 18.0],
                      "tab": {b: [8 * m, 8.0] for b, m in enumerate([.01, .035, .075, .125, .175, .25, .35, .45, .6])}}
                T, M, X, A = 0, 0.0, 0, 0
                for r in rs:
                    t, m, x, y = run(r, mode, over, st)
                    T, M, X, A = T + t, M + m, X + x, A + y
                res[mode] = (T / M, X, A)
            c = res["chain"][0]
            print("  %-8s chain %.1f tok/s | tree %+.2f %% (%d offered, %d taken) | oracle %+.2f %% (%d)" % (
                gname, 1000 * c, 100 * (res["tree"][0] / c - 1), res["tree"][1], res["tree"][2],
                100 * (res["oracle"][0] / c - 1), res["oracle"][2]))


def print_tables(paths):
    """The engine's prior tables (engine.cpp DepthTables kPrior / kAhead) from records: acceptance by bin."""
    recs = [r for p in paths for r in read_records(p)]
    t = Tables(prior_n=0.0)
    nb = len(BINS) - 1
    for j in range(3):   # empty bins: a neutral start
        for b in range(nb):
            t.acc[j][b], t.tot[j][b], t.nacc[j][b], t.ntot[j][b] = 0.0, 0.0, 0.0, 0.0
    for r in recs:
        for g in range(len(r.x) - 1):
            t.learn(r.p[g], 3, r.chain(g))
    mid = [(BINS[b] + min(1.0, BINS[b + 1])) / 2 for b in range(nb)]
    print("// %d records, %d positions" % (len(recs), sum(len(r.x) - 1 for r in recs)))
    print("kPrior:")
    for j in range(3):
        print("        {" + ", ".join("%.3f" % (t.acc[j][b] / t.tot[j][b] if t.tot[j][b] > 0 else mid[b]) for b in range(nb)) + "},")
    print("kAhead:")
    for j in range(3):
        if j == 0:
            print("        {" + ", ".join("0.0" for _ in range(nb)) + "},")
            continue
        print("        {" + ", ".join("%.3f" % (t.nacc[j][b] / t.ntot[j][b] if t.ntot[j][b] > 0 else 0.5) for b in range(nb)) + "},")
    print("counts:", [[int(t.tot[j][b]) for b in range(nb)] for j in range(3)])
    print("ahead counts:", [[int(t.ntot[j][b]) for b in range(nb)] for j in range(3)])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "prompts":
        build_prompts(sys.argv[2], sys.argv[3])
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "tables":
        print_tables(sys.argv[2:])
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "tree":
        tree_replay(sys.argv[2:])
        sys.exit(0)
    main()
