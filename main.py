"""Hybrid search demo: BM25, TF-IDF cosine and reciprocal rank fusion, from scratch.

Deterministic: no randomness, and score ties are broken by doc id.
"""

import math
import re
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# SYNTHETIC CORPUS: all 26 documents below were written for this demo.
# They are labelled by topic (the id prefix) and do not describe any real
# product, company, person or policy.
CORPUS = {
    # account and security
    "sec1": "To reset your password, open the sign-in page and choose Forgot password. A reset link is emailed to you and expires after 30 minutes.",
    "sec2": "Two-factor authentication adds a six digit code from an authenticator app. Turn it on under Security settings.",
    "sec3": "After five failed login attempts the account is locked for fifteen minutes. Support staff can unlock it sooner after checking your identity.",
    "sec4": "API keys grant programmatic access to your workspace. Rotate a key immediately if it appears in a public repository.",
    "sec5": "Single sign-on lets employees authenticate through the company identity provider. It is available on the Enterprise plan.",
    "sec6": "Active sessions are listed under Security settings with device and location. You can sign out any session you do not recognise.",
    # billing
    "bil1": "Invoices are generated on the first day of each month. Download them as PDF files from the Billing page.",
    "bil2": "Refunds are issued to the original card within seven business days. Annual subscriptions can be refunded within 14 days of purchase.",
    "bil3": "If a card payment is declined, we retry it three times over one week. Update the card details to avoid suspension.",
    "bil4": "You can cancel your subscription at any time from the Billing page. Access continues until the end of the paid period.",
    "bil5": "Students with a valid university address receive a 50 percent discount. Verification is repeated every year.",
    "bil6": "Upgrading a plan mid-cycle is prorated, so you pay only the difference for the remaining days. Downgrades apply at the next renewal.",
    # sync and storage
    "syn1": "The desktop client synchronises folders every few seconds. Paused sync resumes automatically once the network returns.",
    "syn2": "When two people edit the same file offline, a conflict copy is saved next to the original. Neither version is overwritten.",
    "syn3": "Deleted files stay in the trash for 30 days. Restore them from the web app before they are purged.",
    "syn4": "Each free account has 5 GB of storage. Large videos are the most common reason the quota fills up.",
    "syn5": "Selective sync keeps chosen folders in the cloud only. This saves disk space on a laptop.",
    "syn7": "CSV export lives under Settings.",
    "syn6": "Version history keeps earlier revisions of a document for 90 days. Open the file menu to roll back to a previous revision.",
    # performance and troubleshooting
    "per1": "Error E1042 means the client could not verify the server certificate. Check that the system clock is correct and that no proxy intercepts TLS.",
    "per2": "High CPU usage usually happens during the first index of a large library. It settles after the scan completes.",
    "per3": "Upload speed can be limited in Preferences under Network. A limit helps when video calls stutter.",
    "per4": "If the app crashes on startup, delete the local cache folder and relaunch. Your files in the cloud are not affected.",
    "per5": "The mobile app drains battery when camera backup runs continuously. Restrict backup to charging time to reduce power use.",
    "per7": "To download a file, open the export dialog and pick csv, json, or pdf. Large archives are prepared in the background and a notification appears when the package is ready for pickup.",
    "per6": "Diagnostic logs can be exported from the Help menu. Attach them to a support ticket so engineers can reproduce the fault.",
}

# (query, set of relevant doc ids, style)
QUERIES = [
    ("reset password link", {"sec1"}, "keyword"),
    ("error E1042 certificate", {"per1"}, "keyword"),
    ("cancel subscription", {"bil4"}, "keyword"),
    ("conflict copy when two people edit offline", {"syn2"}, "keyword"),
    ("two-factor authentication code", {"sec2"}, "keyword"),
    ("export csv download file", {"syn7"}, "keyword"),
    ("get my money back after buying", {"bil2"}, "paraphrase"),
    ("recover something I erased by accident", {"syn3"}, "paraphrase"),
    ("program freezes and quits as soon as I open it", {"per4"}, "paraphrase"),
    ("cheaper price for people in college", {"bil5"}, "paraphrase"),
    ("my phone runs out of charge quickly", {"per5"}, "paraphrase"),
    ("go back to an older draft of my report", {"syn6"}, "paraphrase"),
]

STOPWORDS = frozenset(
    "a an and are as at be by can do for from i if in is it its me my of on or "
    "so that the them they this to us we when with you your".split()
)

K1, B, RRF_K, TOP_K = 1.5, 0.75, 60, 3


def tokenize(text):
    """Lowercase alphanumeric tokens with stopwords removed (no stemming)."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def rank(scores):
    """Doc ids with a positive score, best first. Unmatched docs are not returned."""
    return sorted((d for d, s in scores.items() if s > 0), key=lambda d: (-scores[d], d))


class BM25:
    def __init__(self, corpus):
        self.index = defaultdict(dict)  # term -> {doc_id: term frequency}
        self.length = {}
        for doc_id, text in corpus.items():
            tokens = tokenize(text)
            self.length[doc_id] = len(tokens)
            for term, tf in Counter(tokens).items():
                self.index[term][doc_id] = tf
        self.n = len(corpus)
        self.avg_length = sum(self.length.values()) / self.n

    def idf(self, term):
        df = len(self.index.get(term, {}))
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, query):
        scores = defaultdict(float)
        for term in tokenize(query):
            for doc_id, tf in self.index.get(term, {}).items():
                norm = K1 * (1 - B + B * self.length[doc_id] / self.avg_length)
                scores[doc_id] += self.idf(term) * tf * (K1 + 1) / (tf + norm)
        return rank(scores)


class TFIDF:
    def __init__(self, corpus):
        counts = {d: Counter(tokenize(t)) for d, t in corpus.items()}
        df = Counter(term for c in counts.values() for term in c)
        n = len(corpus)
        self.idf = {t: math.log((1 + n) / (1 + f)) + 1 for t, f in df.items()}
        self.vectors = {d: self.vectorize(c) for d, c in counts.items()}

    def vectorize(self, counts):
        """L2-normalised sparse vector with sublinear term frequency."""
        vec = {t: (1 + math.log(tf)) * self.idf[t] for t, tf in counts.items() if t in self.idf}
        norm = math.sqrt(sum(w * w for w in vec.values()))
        return {t: w / norm for t, w in vec.items()} if norm else {}

    def search(self, query):
        q = self.vectorize(Counter(tokenize(query)))
        return rank({d: sum(w * v.get(t, 0.0) for t, w in q.items()) for d, v in self.vectors.items()})


def rrf(rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for position, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (RRF_K + position)
    return rank(scores)


def recall_at_k(ranking, relevant):
    return len(relevant & set(ranking[:TOP_K])) / len(relevant)


def reciprocal_rank(ranking, relevant):
    return next((1.0 / i for i, d in enumerate(ranking, start=1) if d in relevant), 0.0)


def evaluate():
    bm25, tfidf = BM25(CORPUS), TFIDF(CORPUS)
    results = []
    for query, relevant, style in QUERIES:
        by_bm25, by_tfidf = bm25.search(query), tfidf.search(query)
        results.append({
            "query": query,
            "relevant": relevant,
            "style": style,
            "rankings": {"BM25": by_bm25, "TF-IDF": by_tfidf, "Hybrid": rrf([by_bm25, by_tfidf])},
        })
    return results


def mean_metrics(results, method):
    recall = sum(recall_at_k(r["rankings"][method], r["relevant"]) for r in results) / len(results)
    mrr = sum(reciprocal_rank(r["rankings"][method], r["relevant"]) for r in results) / len(results)
    return recall, mrr


def print_queries(results):
    print("PER-QUERY TOP-3 (* marks a relevant doc; fewer than 3 ids means no other doc matched)")
    for number, r in enumerate(results, start=1):
        print(f"\nQ{number} [{r['style']}] {r['query']!r}  relevant: {', '.join(sorted(r['relevant']))}")
        for method, ranking in r["rankings"].items():
            top = ", ".join(d + ("*" if d in r["relevant"] else "") for d in ranking[:TOP_K])
            print(f"  {method:<7} {top or '(no matches)'}")


def print_table(results, methods):
    print("\nMETRICS (mean over queries; MRR uses the full ranking, unmatched = 0)")
    print(f"{'subset':<12}{'n':>3}  {'method':<8}{'recall@3':>9}{'MRR':>8}")
    for subset in ("all", "keyword", "paraphrase"):
        chosen = [r for r in results if subset in ("all", r["style"])]
        for method in methods:
            recall, mrr = mean_metrics(chosen, method)
            print(f"{subset:<12}{len(chosen):>3}  {method:<8}{recall:>9.3f}{mrr:>8.3f}")


def print_failure(results):
    """Show the first query that the most methods miss in their top-3."""
    def missed(r):
        return [m for m, ranking in r["rankings"].items() if not r["relevant"] & set(ranking[:TOP_K])]

    worst = max(results, key=lambda r: len(missed(r)))
    if not missed(worst):
        print("\nNo retrieval failure in this run.")
        return
    print("\nRETRIEVAL FAILURE")
    print(f"Query: {worst['query']!r}")
    for doc_id in sorted(worst["relevant"]):
        print(f"Answer exists in {doc_id}: {CORPUS[doc_id]}")
        shared = sorted(set(tokenize(worst["query"])) & set(tokenize(CORPUS[doc_id])))
        print(f"Tokens shared by query and {doc_id}: {', '.join(shared) or 'none'}")
    for method in missed(worst):
        ranking = worst["rankings"][method]
        positions = [ranking.index(d) + 1 for d in worst["relevant"] if d in ranking]
        where = f"rank {min(positions)}" if positions else "not retrieved at all"
        print(f"  {method:<7} top-3: {', '.join(ranking[:TOP_K]) or '(no matches)'}  (relevant doc: {where})")
    print("\nContrast (concept only, no model is run here):")
    print("  Retrieval failure: the evidence is in the corpus but never reaches the context,")
    print("  so fix the search side (query rewriting, synonyms, embeddings, chunking).")
    print("  Generation failure: the evidence IS in the context, but the answer is not")
    print("  supported by it, so fix the generation side (prompting, grounding checks).")


def save_chart(results, methods, path="results.png"):
    background, gold, muted, ink = "#111111", "#d4a017", "#6b7a8f", "#e8e8e8"
    values = [mean_metrics(results, m) for m in methods]
    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=background)
    ax.set_facecolor(background)
    width = 0.36
    for offset, index, label, colour in ((-width / 2, 0, "recall@3", gold), (width / 2, 1, "MRR", muted)):
        bars = ax.bar([i + offset for i in range(len(methods))], [v[index] for v in values],
                      width - 0.02, label=label, color=colour)
        ax.bar_label(bars, fmt="%.3f", padding=3, color=ink, fontsize=9)
    ax.set_xticks(range(len(methods)), methods)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("mean score")
    ax.set_title(f"Retrieval on a synthetic corpus ({len(CORPUS)} docs, {len(results)} queries)", color=ink, pad=28)
    ax.tick_params(colors=ink, length=0)
    ax.yaxis.label.set_color(ink)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color("#555555")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=background)
    plt.close(fig)
    print(f"\nSaved chart to {path}")


def main():
    results = evaluate()
    methods = list(results[0]["rankings"])
    print_queries(results)
    print_table(results, methods)
    print_failure(results)
    save_chart(results, methods)


if __name__ == "__main__":
    main()
