"""Command line: python -m voc_reco <command> [options]. Run with -h for the list."""
import argparse
import logging

from voc_reco import config


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m voc_reco", description=__doc__)
    p.add_argument("--config", default=None, help="path to config.yaml (default: ./config.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="check LLM, embeddings, reranker, Qdrant and MySQL")
    sub.add_parser("extract", help="phase 1: read source VoC, clean, group duplicates")
    c = sub.add_parser("cluster", help="phase 2a: cluster distinct cause/resolution texts")
    c.add_argument("field", choices=["cause", "resolution"])
    c.add_argument("--min-size", type=int, default=None)
    c = sub.add_parser("name", help="phase 2b: LLM names clusters -> draft taxonomy")
    c.add_argument("field", choices=["cause", "resolution"])
    c = sub.add_parser("apply-taxonomy", help="draft -> active taxonomy (new version), remap labels")
    c.add_argument("field", choices=["cause", "resolution"])
    c.add_argument("--src", default=None, help="draft file inside work_dir (default <field>_taxonomy_draft.xlsx)")
    c = sub.add_parser("label", help="phase 3: label distinct texts with taxonomy codes")
    c.add_argument("field", choices=["cause", "resolution"])
    c.add_argument("--force", action="store_true", help="relabel everything")
    c = sub.add_parser("check-taxonomy", help="no-expert quality checks + suggested merges")
    c.add_argument("field", choices=["cause", "resolution"])
    sub.add_parser("summarize", help="phase 5a: LLM summary per VoC (cached)")
    sub.add_parser("playbook", help="phase 4: build the playbook from all labeled rows")
    c = sub.add_parser("customer-steps-template",
                       help="optional: sheet of resolution x product rows to fill with product-specific customer steps")
    c.add_argument("--min-rows", type=int, default=20, help="list a product only if it has this many VoCs for the code")
    c = sub.add_parser("train-classifier", help="optional: train the cause classifier (third signal)")
    c.add_argument("--all", action="store_true",
                   help="train on all labeled rows for the service (default: train split, for evaluate)")
    c = sub.add_parser("index", help="phase 5b: load labeled VoCs into Qdrant")
    c.add_argument("--keep", action="store_true", help="upsert into the existing collection instead of recreating it")
    c = sub.add_parser("evaluate", help="phase 8: metrics and baselines on valid/test")
    c.add_argument("--split", default="valid", choices=["valid", "test"])
    c.add_argument("-n", type=int, default=300)
    c.add_argument("--old-rag-file", default=None, help="CSV/XLSX with voc_id, answer from the current system")
    c = sub.add_parser("review-replies", help="customer reply drafts for n held-out VoCs -> Excel review sheet")
    c.add_argument("--split", default="test", choices=["valid", "test"])
    c.add_argument("-n", type=int, default=50)
    c = sub.add_parser("judge", help="Qwen judge: system reply vs the resolution text support actually sent")
    c.add_argument("--split", default="test", choices=["valid", "test"])
    c.add_argument("-n", type=int, default=200)
    c = sub.add_parser("judge-agreement", help="judge vs human verdicts on the spot-checked rows of judge.xlsx")
    c.add_argument("file", help="path to judge.xlsx with human_verdict filled")
    c = sub.add_parser("compare", help="old RAG vs old RAG + playbook vs revised RAG + playbook -> report.md")
    c.add_argument("--split", default="test", choices=["valid", "test"])
    c.add_argument("-n", type=int, default=300)
    c.add_argument("--no-judge", action="store_true", help="codes only, skip the Qwen judge")
    sub.add_parser("publish", help="write taxonomy, playbook and labels to MySQL")
    sub.add_parser("weekly", help="extract -> label -> summarize -> playbook -> [train-classifier --all] -> index -> publish")
    c = sub.add_parser("serve", help="run the REST API")
    c.add_argument("--port", type=int, default=None)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config.load(args.config)
    from voc_reco.config import CFG

    if args.cmd == "doctor":
        from voc_reco.app.doctor import run
        run()
    elif args.cmd == "extract":
        from voc_reco.offline.extract import run
        run()
    elif args.cmd == "cluster":
        from voc_reco.offline.cluster import run
        run(args.field, args.min_size)
    elif args.cmd == "name":
        from voc_reco.offline.name import run
        run(args.field)
    elif args.cmd == "apply-taxonomy":
        from voc_reco.offline.apply_taxonomy import run
        run(args.field, args.src)
    elif args.cmd == "label":
        from voc_reco.offline.label import run
        run(args.field, args.force)
    elif args.cmd == "check-taxonomy":
        from voc_reco.offline.check import run
        run(args.field)
    elif args.cmd == "summarize":
        from voc_reco.offline.summarize import run
        run()
    elif args.cmd == "playbook":
        from voc_reco.offline.playbook import run
        run()
    elif args.cmd == "customer-steps-template":
        from voc_reco.core.customer_steps import write_template
        write_template(args.min_rows)
    elif args.cmd == "train-classifier":
        from voc_reco.offline.train_classifier import run
        run("all" if args.all else "train")
    elif args.cmd == "index":
        from voc_reco.offline.index import run
        run(recreate=not args.keep)
    elif args.cmd == "evaluate":
        from voc_reco.evaluation.evaluate import run
        run(args.split, args.n, args.old_rag_file)
    elif args.cmd == "review-replies":
        from voc_reco.evaluation.evaluate import review_replies
        review_replies(args.split, args.n)
    elif args.cmd == "judge":
        from voc_reco.evaluation.judge import run
        run(args.split, args.n)
    elif args.cmd == "judge-agreement":
        from voc_reco.evaluation.judge import agreement
        agreement(args.file)
    elif args.cmd == "compare":
        from voc_reco.evaluation.compare import run
        run(args.split, args.n, judge=not args.no_judge)
    elif args.cmd == "publish":
        from voc_reco.offline.publish import run
        run()
    elif args.cmd == "weekly":
        from voc_reco.offline import extract, index, label, playbook, publish, summarize
        extract.run()
        label.run("cause")
        label.run("resolution")
        summarize.run()
        playbook.run()
        if (CFG.get("trained_classifier") or {}).get("enabled"):
            from voc_reco.offline import train_classifier
            train_classifier.run("all")
        index.run(recreate=False)
        publish.run()
    elif args.cmd == "serve":
        import uvicorn
        s = CFG["service"]
        uvicorn.run("voc_reco.app.service:app", host=s.get("host", "0.0.0.0"), port=args.port or s.get("port", 8090))


if __name__ == "__main__":
    main()
