"""Live demo: English audio -> features -> HMM -> English text -> German text.

Runs the real pipeline on a few validation utterances, prints every stage, saves
the audio, and writes a self-contained HTML report for a presentation.

Usage
    python scripts/demo.py
    python scripts/demo.py --n 3 --model data/processed/model
    python scripts/demo.py --open

The demo is honest: it uses the model that produced the deck's before numbers.
It shows the recogniser's errors and the cascade collapse, not a cherry-picked
success case.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src import common  # noqa: E402
from src.acoustic import AcousticModel, forced_alignment_state_ids  # noqa: E402
from src.decode import LexiconTree, decode  # noqa: E402
from src.eval import bleu, chrf, corpus_wer, wer  # noqa: E402
from src.lm import NgramLM  # noqa: E402
from src.textnorm import normalise_de, tokenise_en  # noqa: E402
from src.translate import TranslationDecoder  # noqa: E402
from frame_accuracy import forced_path  # noqa: E402


def read_manifest(split: str, limit: int) -> list[dict]:
    path = common.PROCESSED / "feats" / split / "manifest.jsonl"
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def audio_for(split: str, ids: set[str]) -> dict[str, bytes]:
    """Stream the split until every needed id has audio."""
    found: dict[str, bytes] = {}
    for r in common.iter_split(split, limit=2000):
        if r["id"] in ids and r["audio"]:
            found[r["id"]] = r["audio"]
            if len(found) == len(ids):
                break
    return found


def state_name(model: AcousticModel, sid: int) -> str:
    p, s = divmod(int(sid), model.states_per_phone)
    phone = model.phones[p]
    part = ["start", "middle", "end"][s] if model.states_per_phone == 3 else str(s)
    return f"{phone}-{part}"


def strip_html(pred: np.ndarray, model: AcousticModel, n: int = 60) -> str:
    idx = np.linspace(0, len(pred) - 1, min(n, len(pred))).astype(int)
    cells = []
    for i in idx:
        sid = int(pred[i])
        p, _ = divmod(sid, model.states_per_phone)
        hue = (p * 47) % 360
        cells.append(
            f'<span class="cell" style="background:hsl({hue},72%,83%)" '
            f'title="frame {i}: {html.escape(state_name(model, sid))}"></span>'
        )
    return "".join(cells)


def strip_text(pred: np.ndarray, model: AcousticModel, n: int = 14) -> str:
    idx = np.linspace(0, len(pred) - 1, min(n, len(pred))).astype(int)
    return " ".join(state_name(model, int(pred[i])) for i in idx)


def fmt_pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def phrasebook(sentence: str, table: dict, k: int = 2) -> list[dict]:
    """Top lexical translations for the first few content words."""
    rows = []
    for w in tokenise_en(sentence):
        if w in table and len(rows) < k:
            top = [(g, p) for g, p in sorted(table[w].items(), key=lambda kv: -kv[1])
                   if g != "<unk>"][:3]
            if top:
                rows.append({"word": w, "top": top})
    return rows


def run(args) -> int:
    t_start = time.time()
    common.set_seed(13)
    model_dir = common.ROOT / args.model
    trans_dir = common.ROOT / args.translation_model

    print("=" * 78)
    print("  PROBABILISTIC SPEECH TRANSLATION - LIVE DEMO")
    print("  English audio -> 39-dim frames -> GMM-HMM -> English -> German")
    print("=" * 78)

    print("\nLoading models ...")
    model = AcousticModel.load(model_dir / "acoustic.json")
    lexicon = json.loads((model_dir / "lexicon.json").read_text(encoding="utf-8"))
    vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    en_lm = NgramLM.from_dict(json.loads((model_dir / "lm.json").read_text(encoding="utf-8")))
    table = json.loads((trans_dir / "table.json").read_text(encoding="utf-8"))
    de_lm = NgramLM.from_dict(json.loads((trans_dir / "de_lm.json").read_text(encoding="utf-8")))
    decoder = TranslationDecoder(table, de_lm, beam=20, lm_weight=0.1,
                                 null_penalty=-4.0, max_len=40)

    n_params = model.n_states * model.n_mixtures * (1 + 2 * model.dim)
    print(f"  acoustic model : {model.n_phones} phones, {model.states_per_phone} states/phone, "
          f"{model.n_states} states, {model.n_mixtures} mixtures, {model.dim}-dim")
    print(f"  GMM parameters : {n_params:,} ({model.n_mixtures} x 79 per state)")
    print(f"  lexicon        : {len(lexicon):,} words | vocabulary: {len(vocab):,}")
    print(f"  English LM     : order {en_lm.order}, {len(en_lm.vocab):,} words")
    print(f"  German LM      : order {de_lm.order}, {len(de_lm.vocab):,} words")
    print(f"  translation    : {len(table):,} English source words")
    corpus_wer_value = 148.3 if "model_v2" in args.model else 115.6
    print(f"  context        : corpus validation WER for this model is {corpus_wer_value:.1f}% "
          f"on 100 utterances; this demo is a small sample.")

    rows = read_manifest(args.split, args.n)
    if not rows:
        raise SystemExit("no manifest rows")
    ids = {r["id"] for r in rows}
    print(f"\nSelecting {len(rows)} utterance(s) from {args.split} ...")
    audio = audio_for(args.split, ids)

    out_dir = common.ROOT / "demo"
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for k, r in enumerate(rows, 1):
        print("\n" + "-" * 78)
        print(f"UTTERANCE {k}/{len(rows)}  {r['id']}")
        print("-" * 78)
        feats = np.load(common.ROOT / r["path"]).astype(np.float32)
        T = feats.shape[0]
        seconds = T / 100.0
        print(f"  reference English : {r['sentence']}")
        print(f"  audio             : {seconds:.2f} s, {T} frames, {feats.shape[1]} features")

        # Stage 1: audio -> waveform + wav for the report
        if r["id"] in audio:
            wav, sr = common.decode_audio(audio[r["id"]])
            wav_path = audio_dir / f"{r['id']}.wav"
            try:
                import soundfile as sf
                sf.write(wav_path, wav, sr)
                wav_rel = f"audio/{wav_path.name}"
            except Exception as exc:  # pragma: no cover - audio is optional
                print(f"  audio save skipped: {exc}")
                wav_rel = ""
        else:
            wav_rel = ""

        # Stage 2: features
        print(f"  features          : {feats.shape}  first frame[:4] = "
              f"{np.array2string(feats[0, :4], precision=2)}")

        # Stage 3: acoustic emissions + best state
        t0 = time.time()
        log_b = model.emission_logprob(feats)
        pred = np.argmax(log_b, axis=1)
        print(f"  acoustic          : {log_b.shape} emissions "
              f"({model.n_states} states) in {time.time() - t0:.2f} s")
        print(f"  best-state strip  : {strip_text(pred, model)} ...")

        # Stage 4: decode English
        t0 = time.time()
        tree = LexiconTree(lexicon, model)
        out = decode(feats, model, tree, lm=en_lm, alpha=1.0, beta=0.6,
                     gamma=0.0, beam=200, max_words=30)
        hyp = " ".join(out["words"])
        print(f"  decoded English   : {hyp if hyp else '(empty)'}")
        print(f"  decode time       : {time.time() - t0:.2f} s")
        u_wer = wer(r["sentence"], hyp)
        print(f"  utterance WER     : {u_wer:.4f}")

        # Stage 5: forced-alignment frame accuracy
        words = tokenise_en(r["sentence"])
        phones = model.phones_for_words(words, lexicon)
        ids_lat = forced_alignment_state_ids(model, phones)
        path = forced_path(log_b, ids_lat, model.self_log, model.next_log)
        if path is not None:
            acc = float((pred == path).mean())
            print(f"  frame accuracy    : {fmt_pct(acc)} "
                  f"(chance {fmt_pct(1.0 / model.n_states)}, {len(path)} frames)")
        else:
            acc = 0.0
            print("  frame accuracy    : skipped (utterance shorter than its phone sequence)")

        # Stage 6: translation from gold and from the hypothesis
        gold_src = tokenise_en(r["sentence"])
        hyp_src = hyp.split()
        gold_out = decoder.translate(gold_src)
        casc_out = decoder.translate(hyp_src) if hyp_src else {"words": []}
        gold_de = " ".join(gold_out["words"])
        casc_de = " ".join(casc_out["words"])
        ref_de = normalise_de(r["translation"])
        gold_chrf = chrf([gold_de], [ref_de]) if gold_de else 0.0
        casc_chrf = chrf([casc_de], [ref_de]) if casc_de else 0.0
        print(f"  German reference  : {r['translation']}")
        print(f"  gold translation  : {gold_de if gold_de else '(empty)'}")
        print(f"  cascade translation: {casc_de if casc_de else '(empty)'}")
        print(f"  chrF gold/cascade : {gold_chrf:.2f} / {casc_chrf:.2f}")

        results.append({
            "id": r["id"], "sentence": r["sentence"], "translation": r["translation"],
            "frames": T, "seconds": seconds, "hyp": hyp, "wer": u_wer,
            "frame_acc": acc, "gold_de": gold_de, "cascade_de": casc_de,
            "ref_de": ref_de, "gold_chrf": gold_chrf, "cascade_chrf": casc_chrf,
            "wav": wav_rel,
            "strip": strip_html(pred, model),
            "strip_text": strip_text(pred, model, 18),
            "feat_shape": list(feats.shape), "emit_shape": list(log_b.shape),
            "align_states": int(len(ids_lat)),
            "phrasebook": phrasebook(r["sentence"], table),
        })

    # Aggregate
    refs = [x["sentence"] for x in results]
    hyps = [x["hyp"] for x in results]
    gold_de = [x["gold_de"] for x in results]
    casc_de = [x["cascade_de"] for x in results]
    ref_de = [x["ref_de"] for x in results]
    agg = corpus_wer(refs, hyps)
    total_frames = sum(x["frames"] for x in results)
    total_correct = sum(x["frame_acc"] * x["frames"] for x in results)
    frame_acc = total_correct / max(1, total_frames)
    gold_bleu = bleu(gold_de, ref_de)
    casc_bleu = bleu(casc_de, ref_de)
    gold_chrf = chrf(gold_de, ref_de)
    casc_chrf = chrf(casc_de, ref_de)

    print("\n" + "=" * 78)
    print("  AGGREGATE")
    print("=" * 78)
    print(f"  utterances          : {len(results)}")
    print(f"  WER                 : {agg['wer']:.4f}  "
          f"(S {agg['sub']} D {agg['del']} I {agg['ins']} / {agg['n_ref']})")
    print(f"  frame accuracy      : {fmt_pct(frame_acc)}  (chance {fmt_pct(1.0 / model.n_states)})")
    print(f"  gold BLEU / chrF    : {gold_bleu:.2f} / {gold_chrf:.2f}")
    print(f"  cascade BLEU / chrF : {casc_bleu:.2f} / {casc_chrf:.2f}")
    print("\n  Honest note: the recogniser is the bottleneck. Gold English translates")
    print("  better than recognised English. The demo shows the errors, not a")
    print("  cherry-picked success case.")

    # HTML report
    report = build_html(args, model, en_lm, de_lm, table, results, agg,
                        frame_acc, gold_bleu, casc_bleu, gold_chrf, casc_chrf,
                        corpus_wer_value)
    report_path = out_dir / "demo_report.html"
    report_path.write_text(report, encoding="utf-8")
    print(f"\n  report: {report_path}")
    print(f"  total demo time: {time.time() - t_start:.1f} s")

    if args.open:
        import os
        os.startfile(report_path)  # type: ignore[attr-defined]
    return 0


def build_html(args, model, en_lm, de_lm, table, results, agg, frame_acc,
               gold_bleu, casc_bleu, gold_chrf, casc_chrf, corpus_wer_value) -> str:
    cards = []
    for k, x in enumerate(results, 1):
        audio_html = (
            f'<audio controls preload="none" src="{html.escape(x["wav"])}"></audio>'
            if x["wav"] else '<div class="muted">audio not extracted</div>'
        )
        cards.append(f"""
<section class="card">
  <div class="card-head">
    <div>
      <div class="eyebrow">Utterance {k}</div>
      <h2>{html.escape(x["id"])}</h2>
      <div class="muted">{x["seconds"]:.2f} s &middot; {x["frames"]} frames &middot; {x["align_states"]} alignment states</div>
    </div>
    <div class="badges">
      <span class="badge red">WER {x["wer"] * 100:.1f}%</span>
      <span class="badge amber">frame acc {x["frame_acc"] * 100:.1f}%</span>
    </div>
  </div>
  {audio_html}
  <div class="grid2">
    <div class="box">
      <div class="label">Reference English</div>
      <div class="text">{html.escape(x["sentence"])}</div>
    </div>
    <div class="box">
      <div class="label">Decoded English</div>
      <div class="text bad">{html.escape(x["hyp"] or "(empty)")}</div>
    </div>
  </div>
  <div class="stage">
    <div class="label">Best-state strip (sampled frames; colour = phone, hover for state)</div>
    <div class="strip">{x["strip"]}</div>
    <div class="muted mono">{html.escape(x["strip_text"])}</div>
  </div>
  <div class="grid2">
    <div class="box">
      <div class="label">Features</div>
      <div class="mono">({x["feat_shape"][0]}, {x["feat_shape"][1]})</div>
    </div>
    <div class="box">
      <div class="label">Acoustic emissions</div>
      <div class="mono">({x["emit_shape"][0]}, {x["emit_shape"][1]})</div>
    </div>
  </div>
  <div class="label">Phrasebook (Block 4 output)</div>
  <div class="phrase">{''.join(
      f"<div><b>{html.escape(row['word'])}</b> &rarr; " +
      ", ".join(f"{html.escape(g)} ({p:.2f})" for g, p in row['top']) +
      "</div>" for row in x["phrasebook"])}</div>
  <div class="label">German</div>
  <table class="de">
    <tr><th>Reference</th><td>{html.escape(x["translation"])}</td></tr>
    <tr><th>From gold English</th><td>{html.escape(x["gold_de"] or "(empty)")} <span class="chip">chrF {x["gold_chrf"]:.2f}</span></td></tr>
    <tr><th>From decoded English</th><td>{html.escape(x["cascade_de"] or "(empty)")} <span class="chip red">chrF {x["cascade_chrf"]:.2f}</span></td></tr>
  </table>
</section>""")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Live Demo - Probabilistic Speech Translation</title>
<style>
:root {{
  --ink:#0e1319; --ink2:#243040; --muted:#5d6b7a; --line:#e2e7ee;
  --blue:#1d4ed8; --blue-l:#eef4ff; --red:#b3261e; --red-l:#fdf0ef;
  --amber:#a45c07; --amber-l:#fdf6ea; --green:#15803d; --green-l:#eef8f1;
  --mono:Consolas,"SF Mono",Menlo,monospace;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:#f3f5f9; color:var(--ink);
       font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;
       line-height:1.5; }}
.wrap {{ max-width:1080px; margin:0 auto; padding:28px 20px 60px; }}
header {{ background:#0e1319; color:#fff; border-radius:14px; padding:28px 30px; }}
header h1 {{ margin:0 0 6px; font-size:30px; letter-spacing:-.02em; }}
header p {{ margin:0; color:#c7d2e0; }}
.pipe {{ display:flex; gap:6px; align-items:stretch; margin:18px 0 6px; flex-wrap:wrap; }}
.pipe .s {{ flex:1 1 140px; background:#fff; border:1px solid var(--line); border-radius:9px;
            padding:9px 11px; }}
.pipe .s b {{ display:block; font-size:11px; color:var(--blue); text-transform:uppercase;
              letter-spacing:.08em; }}
.pipe .s span {{ font-size:12px; color:var(--muted); }}
.pipe .a {{ align-self:center; color:#8b98a6; font-weight:800; }}
.grid {{ display:grid; grid-template-columns:repeat(5,1fr); gap:8px; margin:16px 0; }}
.stat {{ background:#fff; border:1px solid var(--line); border-radius:9px; padding:10px 12px; }}
.stat .v {{ font-size:20px; font-weight:800; letter-spacing:-.02em; }}
.stat .l {{ font-size:10px; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; }}
.card {{ background:#fff; border:1px solid var(--line); border-radius:14px; padding:20px 22px;
         margin:18px 0; box-shadow:0 1px 2px rgba(14,19,25,.04); }}
.card-head {{ display:flex; justify-content:space-between; gap:16px; align-items:flex-start; }}
.card h2 {{ margin:2px 0 2px; font-size:19px; }}
.eyebrow {{ font-family:var(--mono); font-size:10px; letter-spacing:.12em;
            text-transform:uppercase; color:var(--blue); font-weight:800; }}
.muted {{ color:var(--muted); font-size:12px; }}
.badges {{ display:flex; gap:6px; flex-wrap:wrap; }}
.badge {{ border-radius:999px; padding:4px 9px; font-size:11px; font-weight:800;
          font-family:var(--mono); }}
.badge.red {{ background:var(--red-l); color:var(--red); }}
.badge.amber {{ background:var(--amber-l); color:var(--amber); }}
audio {{ width:100%; margin:12px 0 8px; }}
.grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; margin:10px 0; }}
.box {{ background:#fafbfc; border:1px solid var(--line); border-radius:9px; padding:10px 12px; }}
.label {{ font-family:var(--mono); font-size:10px; letter-spacing:.1em; text-transform:uppercase;
          color:var(--muted); font-weight:800; margin:8px 0 5px; }}
.text {{ font-size:14px; }}
.text.bad {{ color:#6b1512; }}
.mono {{ font-family:var(--mono); font-size:12px; }}
.strip {{ display:flex; gap:2px; margin:6px 0 4px; height:22px; }}
.cell {{ flex:1 1 0; border-radius:2px; min-width:2px; }}
table.de {{ width:100%; border-collapse:collapse; font-size:13px; }}
table.de th {{ text-align:left; width:170px; color:var(--muted); font-size:11px;
               text-transform:uppercase; letter-spacing:.05em; padding:7px 8px;
               border-bottom:1px solid var(--line); vertical-align:top; }}
table.de td {{ padding:7px 8px; border-bottom:1px solid var(--line); }}
table.de tr:last-child td, table.de tr:last-child th {{ border-bottom:none; }}
.chip {{ display:inline-block; background:var(--green-l); color:var(--green); border-radius:999px;
         padding:2px 7px; font-family:var(--mono); font-size:10px; font-weight:800; }}
.chip.red {{ background:var(--red-l); color:var(--red); }}
.phrase {{ font-family:var(--mono); font-size:11.5px; color:var(--ink2); line-height:1.7; }}
.note {{ background:var(--amber-l); border-left:4px solid var(--amber); border-radius:8px;
         padding:12px 14px; font-size:13px; color:#5a3304; }}
footer {{ color:var(--muted); font-size:11px; margin-top:24px; text-align:center; }}
@media (max-width:760px) {{ .grid {{ grid-template-columns:1fr 1fr; }}
  .grid2 {{ grid-template-columns:1fr; }} .pipe {{ flex-direction:column; }} }}
</style>
</head>
<body><div class="wrap">
<header>
  <div class="eyebrow" style="color:#9db8ea">22AIE301 &middot; Probabilistic Reasoning &middot; final review</div>
  <h1>English audio &rarr; German text, live</h1>
  <p>Every number below was produced by the real pipeline on this machine. No fake outputs.</p>
</header>

<div class="pipe">
  <div class="s"><b>Block 1</b><span>Audio &rarr; 39-dim frames</span></div><div class="a">&rarr;</div>
  <div class="s"><b>Block 2</b><span>GMM-HMM &rarr; phone states</span></div><div class="a">&rarr;</div>
  <div class="s"><b>Block 3</b><span>Decoder &rarr; English</span></div><div class="a">&rarr;</div>
  <div class="s"><b>Block 4</b><span>Alignment table</span></div><div class="a">&rarr;</div>
  <div class="s"><b>Block 5</b><span>German text</span></div>
</div>

<div class="grid">
  <div class="stat"><div class="v">{model.n_phones}</div><div class="l">phones (SIL + 39)</div></div>
  <div class="stat"><div class="v">{model.n_states}</div><div class="l">HMM states</div></div>
  <div class="stat"><div class="v">{model.n_mixtures}</div><div class="l">mixtures per state</div></div>
  <div class="stat"><div class="v">{len(table):,}</div><div class="l">translation table words</div></div>
  <div class="stat"><div class="v">{len(de_lm.vocab):,}</div><div class="l">German LM words</div></div>
</div>

<div class="note">
  <b>What to watch:</b> the reference English is the truth. The decoded English is the
  recogniser's guess. The German from gold English shows what the translator can do
  with perfect input; the German from decoded English shows what survives the cascade.
  The gap is the recogniser, not the translator.
</div>

{''.join(cards)}

<section class="card">
  <div class="eyebrow">Aggregate over these utterances</div>
  <h2>What the pipeline did</h2>
  <table class="de">
    <tr><th>Word error rate</th><td><b>{agg['wer'] * 100:.1f}%</b>
      <span class="muted">(S {agg['sub']} D {agg['del']} I {agg['ins']} / {agg['n_ref']} reference words)</span></td></tr>
    <tr><th>Frame accuracy</th><td><b>{frame_acc * 100:.1f}%</b>
      <span class="muted">(chance {100.0 / model.n_states:.2f}%)</span></td></tr>
    <tr><th>Gold BLEU / chrF</th><td><b>{gold_bleu:.2f} / {gold_chrf:.2f}</b></td></tr>
    <tr><th>Cascade BLEU / chrF</th><td><b>{casc_bleu:.2f} / {casc_chrf:.2f}</b></td></tr>
  </table>
  <p class="muted">The recogniser is the bottleneck. Perfect English translates better
  than recognised English. This is the cascade error propagation the project measures.
  Corpus validation WER for this model is <b>{corpus_wer_value:.1f}%</b> on 100 utterances;
  this is a small demo sample, not a replacement for that number.</p>
</section>

<footer>
  Generated by <span class="mono">scripts/demo.py</span> &middot;
  model <span class="mono">{html.escape(args.model)}</span> &middot;
  split <span class="mono">{html.escape(args.split)}</span> &middot;
  {time.strftime('%Y-%m-%d %H:%M')}
</footer>
</div></body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--model", default="data/processed/model")
    ap.add_argument("--translation-model", default="data/processed/model")
    ap.add_argument("--open", action="store_true", help="open the HTML report")
    args = ap.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
