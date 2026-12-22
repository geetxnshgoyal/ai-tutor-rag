"""Run:  python -m scripts.eval Sound.pdf   (Ollama must be running; the web server is not needed)"""

import sys, json
import numpy as np
from app import extract, chunker, llm, rag, images, config as C


def embed_chunks(chunks):
    return np.vstack([llm.embed(["search_document: " + c["text"] for c in chunks[i:i + 16]])
                      for i in range(0, len(chunks), 16)])


pdf = sys.argv[1]
pages = extract.extract_pages(pdf)
gold = json.load(open("tests/golden.json"))
inscope = [g for g in gold if not g.get("expect_refusal")]

# 1) chunk-size experiment: does any of the top-K chunks contain the expected words?
print("CHUNK SIZE EXPERIMENT (retrieval hit@%d on %d in-scope questions)" % (C.TOP_K, len(inscope)))
for size in (80, 140, 250):
    ch = chunker.chunk_pages(pages, target_words=size)
    V = embed_chunks(ch)
    hit = 0
    for g in inscope:
        top = " ".join(ch[i]["text"].lower() for i, _ in rag.retrieve(g["q"], ch, V))
        hit += all(w.lower() in top for w in g["expect_words"])
    print(f"  size {size:3}: {len(ch):3} chunks, hit {hit}/{len(inscope)}")

# 2) full pipeline on the default chunker
chunks = chunker.chunk_pages(pages)
vecs = embed_chunks(chunks)
items = images.load_images()
iv = images.build_image_index(items)
ok_gate = ok_img = ok_words = 0
in_scores, out_scores = [], []
print(f"\nGOLDEN SET (MIN_SIM={C.MIN_SIM}, IMG_MIN_SIM={C.IMG_MIN_SIM})")
print(f"{'question':55} top   LLM?  image    words  result")
for g in gold:
    r = rag.answer(g["q"], chunks, vecs)
    img = images.pick_image(g["q"], r["answer"], items, iv, r["grounded"])
    iid = img["id"] if img else None
    refuse = g.get("expect_refusal", False)
    (out_scores if refuse else in_scores).append(r["top_score"])
    g_ok = (not r["grounded"]) if refuse else r["grounded"]
    i_ok = iid == g["expect_image"]
    w_ok = refuse or all(w.lower() in r["answer"].lower() for w in g["expect_words"])
    ok_gate += g_ok; ok_img += i_ok; ok_words += w_ok
    flag = "OK" if (g_ok and i_ok and w_ok) else "CHECK"
    print(f"{g['q'][:55]:55} {r['top_score']:.2f}  {str(r['grounded']):5} {str(iid):8} {str(w_ok):6} {flag}")
    if flag == "CHECK":
        print(f"     -> {r['answer'][:160]}")
n = len(gold)
print(f"\nanswer gating {ok_gate}/{n} | image {ok_img}/{n} | expected words in answer {ok_words}/{n}")
print(f"in-scope top score min {min(in_scores):.3f} | out-of-scope max {max(out_scores):.3f}")
